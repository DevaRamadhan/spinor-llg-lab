"""
Sprint 2 — Track 2A: 2D Astrophysical PDE Shootout (RTX 4060).

Two exact-ground-truth 2D PDEs testing grid-size OOD extrapolation (16x16 -> 32x32 -> 64x64),
K-tick test-time refinement (with randomized K_train per Cloud Sprint 1 audit), 0% vs 40% buried
readout MLP unburying, Larmor precession in 2D waves, and zero-calibration Q1.15 / W8A8 / W4A4:

  1. Task 2A-1: 2D Dirichlet Gravitational Poisson  nabla^2 Phi = 4*pi*G * rho,  Phi|_{dOmega} = 0
     - Exact 2D DST-I ground truth on [0, 1]^2 (4*pi*G = 10.0)
     - 5 models at exact ~24K parameter parity (< 1.5% spread):
         su2_unburied (0.2%), su2_buried (41.3%), d4cnn_unburied (0.2%), d4cnn_buried (41.3%), fno_2d
     - Evaluates 16x16 (ID), 32x32 (2x OOD), 64x64 (4x OOD), K in {2,4,6,8,12,16}, and W8A8/W4A4!

  2. Task 2A-2: 2D Nonlinear Shallow-Water Gravity Wave PDE  d_t^2 eta = c^2 nabla^2 eta + beta nabla^2(eta^2)
     - Exact 2/3-dealiased pseudo-spectral RK4 ground truth on periodic [0, 1)^2, scalar state (eta, d_t eta)
     - 5 models at exact ~24K parameter parity:
         su2_overdamped (gamma=0), su2_sympllg (gamma>0), su2_gated, d4cnn_unburied, fno_2d
     - Evaluates closed-loop multi-step rollout (1, 4, 16, 32 steps), energy drift |dE/E0|,
       16x16 -> 32x32 resolution OOD, and W8A8/W4A4 rollout stability!
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params  # noqa: E402
from cloud_lab.receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    save_receipt_v2,
)
from gpu_lab.models_2d import (  # noqa: E402
    D4LoopedCNN2D,
    FNO2D,
    SpinorLLG2D,
    dst1_2d,
    readout_param_fraction,
)
from gpu_lab.audit_2d import audit_2d_physics  # noqa: E402


# =============================================================================
# 1. Exact 2D Gravitational Poisson Generator (Dirichlet DST-I on [0, 1]^2)
# =============================================================================

@torch.no_grad()
def generate_poisson_batch(n_samples: int, N: int, seed: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate smooth multi-clump astrophysical mass densities rho & exact Dirichlet potential Phi."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    coords = torch.linspace(1.0 / (N + 1), N / (N + 1), N, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")  # [N, N]
    xx = xx.to(device)
    yy = yy.to(device)

    rhos = torch.zeros((n_samples, N, N), device=device, dtype=torch.float32)
    n_clumps = 5
    cx = (0.15 + 0.70 * torch.rand((n_samples, n_clumps), generator=gen)).to(device)
    cy = (0.15 + 0.70 * torch.rand((n_samples, n_clumps), generator=gen)).to(device)
    amp = (0.5 + 1.5 * torch.rand((n_samples, n_clumps), generator=gen)).to(device)
    # Mix positive & occasional dipole clumps to stress boundary Green's accuracy
    sign = torch.where(torch.rand((n_samples, n_clumps), generator=gen) > 0.25, 1.0, -1.0).to(device)
    sig = (0.06 + 0.08 * torch.rand((n_samples, n_clumps), generator=gen)).to(device)

    for c in range(n_clumps):
        r2 = (xx[None] - cx[:, c, None, None]) ** 2 + (yy[None] - cy[:, c, None, None]) ** 2
        rhos = rhos + (sign[:, c] * amp[:, c])[:, None, None] * torch.exp(-r2 / (2.0 * sig[:, c, None, None] ** 2))

    # Exact discrete Dirichlet Laplacian eigenvalues on [0, 1]^2
    m = torch.arange(1, N + 1, device=device, dtype=torch.float32)
    lam1d = 4.0 * ((N + 1) ** 2) * (torch.sin(math.pi * m / (2.0 * (N + 1))) ** 2)
    eig = lam1d[:, None] + lam1d[None, :]  # [N, N] > 0
    # Solve -nabla^2 (-Phi) = 4*pi*G * rho  with 4*pi*G = 20.0 -> Phi in O(1)
    phi = -20.0 * dst1_2d(dst1_2d(rhos) / eig[None])
    return rhos.unsqueeze(-1), phi.unsqueeze(-1)  # [B, N, N, 1]


def rel_l2_error(pred: torch.Tensor, target: torch.Tensor) -> float:
    num = (pred - target).float().pow(2).sum(dim=(1, 2, 3)).sqrt()
    den = target.float().pow(2).sum(dim=(1, 2, 3)).sqrt().clamp_min(1e-8)
    return float((num / den).mean().item())


# =============================================================================
# 2. Exact 2D Nonlinear Shallow-Water Gravity Wave PDE (Periodic RK4 Spectral)
# =============================================================================

@torch.no_grad()
def _wave2d_rhs(eta: torch.Tensor, vel: torch.Tensor, lap_eig: torch.Tensor, dealias: torch.Tensor, c2: float = 1.0, beta_nl: float = 0.12):
    """d_t eta = vel,  d_t vel = c^2 nabla^2 eta + beta_nl * nabla^2(eta^2) (2/3-dealiased)."""
    eta_hat = torch.fft.rfft2(eta)
    eta2_hat = torch.fft.rfft2(eta * eta) * dealias
    acc = torch.fft.irfft2(-lap_eig * (c2 * eta_hat + beta_nl * eta2_hat), s=eta.shape[-2:])
    return vel, acc


@torch.no_grad()
def generate_wave2d_trajectories(n_samples: int, N: int, n_steps: int, dt: float, seed: int, device: torch.device) -> torch.Tensor:
    """Return trajectories [n_samples, n_steps + 1, N, N, 2] of (eta, d_t eta)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    coords = torch.linspace(0.0, 1.0 - 1.0 / N, N, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    xx, yy = xx.to(device), yy.to(device)

    # Low-frequency smooth initial wave packets (modes 1..3) so 16x16 and 32x32 represent identical physics!
    eta = torch.zeros((n_samples, N, N), device=device, dtype=torch.float32)
    vel = torch.zeros((n_samples, N, N), device=device, dtype=torch.float32)
    for kx in range(-2, 3):
        for ky in range(-2, 3):
            if kx == 0 and ky == 0:
                continue
            scale = 0.25 / (kx * kx + ky * ky)
            a_r = (torch.randn(n_samples, generator=gen) * scale).to(device)
            a_i = (torch.randn(n_samples, generator=gen) * scale).to(device)
            b_r = (torch.randn(n_samples, generator=gen) * scale * 2.0).to(device)
            phase = 2.0 * math.pi * (kx * xx[None] + ky * yy[None])
            eta = eta + a_r[:, None, None] * torch.cos(phase) + a_i[:, None, None] * torch.sin(phase)
            vel = vel + b_r[:, None, None] * torch.cos(phase)

    # Normalize initial RMS to ~0.5
    rms = eta.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    eta = 0.45 * eta / rms
    vel = 0.45 * vel / rms

    ky_f = torch.fft.fftfreq(N, d=1.0 / N, device=device) * (2.0 * math.pi)
    kx_f = torch.fft.rfftfreq(N, d=1.0 / N, device=device) * (2.0 * math.pi)
    lap_eig = ky_f[:, None] ** 2 + kx_f[None, :] ** 2  # [N, N//2+1]
    k_cut = (2.0 * math.pi * N) / 3.0
    dealias = ((ky_f[:, None].abs() <= k_cut) & (kx_f[None, :].abs() <= k_cut)).to(torch.float32)

    traj = [torch.stack([eta, vel], dim=-1)]
    sub_steps = 4
    h = dt / sub_steps
    for _ in range(n_steps):
        for _ in range(sub_steps):
            k1e, k1v = _wave2d_rhs(eta, vel, lap_eig, dealias)
            k2e, k2v = _wave2d_rhs(eta + 0.5 * h * k1e, vel + 0.5 * h * k1v, lap_eig, dealias)
            k3e, k3v = _wave2d_rhs(eta + 0.5 * h * k2e, vel + 0.5 * h * k2v, lap_eig, dealias)
            k4e, k4v = _wave2d_rhs(eta + h * k3e, vel + h * k3v, lap_eig, dealias)
            eta = eta + (h / 6.0) * (k1e + 2.0 * k2e + 2.0 * k3e + k4e)
            vel = vel + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        traj.append(torch.stack([eta, vel], dim=-1))
    return torch.stack(traj, dim=1)  # [B, n_steps+1, N, N, 2]


@torch.no_grad()
def wave2d_energy(state: torch.Tensor) -> torch.Tensor:
    """Linear wave energy E = 0.5 * mean(vel^2 + |nabla eta|^2) per sample [B]."""
    eta = state[..., 0].float()
    vel = state[..., 1].float()
    N = eta.shape[-1]
    ky_f = torch.fft.fftfreq(N, d=1.0 / N, device=eta.device) * (2.0 * math.pi)
    kx_f = torch.fft.rfftfreq(N, d=1.0 / N, device=eta.device) * (2.0 * math.pi)
    lap_eig = ky_f[:, None] ** 2 + kx_f[None, :] ** 2
    ehat = torch.fft.rfft2(eta, norm="ortho")
    # Account for Hermitian symmetry of rfft2: interior kx modes count twice
    w_r = torch.ones_like(kx_f)
    if N % 2 == 0:
        w_r[1:-1] = 2.0
    else:
        w_r[1:] = 2.0
    grad_e = ((ehat.real ** 2 + ehat.imag ** 2) * lap_eig[None] * w_r[None, None, :]).sum(dim=(1, 2)) / (N * N)
    kin_e = vel.pow(2).mean(dim=(1, 2))
    return 0.5 * (kin_e + grad_e)


# =============================================================================
# 3. Exact ~24K Parameter-Parity Model Factory for Track 2A
# =============================================================================

def build_pde_model(name: str, in_dim: int, out_dim: int, bc: str) -> nn.Module:
    if name == "su2_unburied":
        return SpinorLLG2D(in_dim, out_dim, n_heads=16, d_ff=68, K=6, use_precession=True, torque_gated=True, spatial_mode="pde", bc=bc, k_micro=5, buried_mlp=False)
    elif name == "su2_overdamped":
        return SpinorLLG2D(in_dim, out_dim, n_heads=16, d_ff=68, K=6, use_precession=False, torque_gated=False, spatial_mode="pde", bc=bc, k_micro=5, buried_mlp=False)
    elif name == "su2_sympllg":
        return SpinorLLG2D(in_dim, out_dim, n_heads=16, d_ff=68, K=6, use_precession=True, torque_gated=False, spatial_mode="pde", bc=bc, k_micro=5, buried_mlp=False)
    elif name == "su2_buried":
        return SpinorLLG2D(in_dim, out_dim, n_heads=12, d_ff=55, K=6, use_precession=True, torque_gated=True, spatial_mode="pde", bc=bc, k_micro=5, buried_mlp=True, buried_hidden=82)
    elif name == "d4cnn_unburied":
        return D4LoopedCNN2D(in_dim, out_dim, d_model=48, n_groups=16, d_ff=68, K=6, spatial_mode="pde", bc=bc, k_micro=5, buried_mlp=False)
    elif name == "d4cnn_buried":
        return D4LoopedCNN2D(in_dim, out_dim, d_model=36, n_groups=12, d_ff=55, K=6, spatial_mode="pde", bc=bc, k_micro=5, buried_mlp=True, buried_hidden=82)
    elif name == "fno_2d":
        return FNO2D(in_dim, out_dim, width=11, modes=4, n_layers=3)
    raise ValueError(name)


# =============================================================================
# 4. Run Task 2A-1: 2D Dirichlet Gravitational Poisson
# =============================================================================

def run_poisson_shootout(steps: int, seed: int, out_dir: str, device: torch.device) -> List[dict]:
    print("\n================ TRACK 2A-1: 2D GRAVITATIONAL POISSON (16x16 -> 32x32 -> 64x64) ================", flush=True)
    tr_x, tr_y = generate_poisson_batch(4096, 16, seed=100 + seed, device=device)
    va16_x, va16_y = generate_poisson_batch(256, 16, seed=2001, device=device)
    va32_x, va32_y = generate_poisson_batch(128, 32, seed=2002, device=device)
    va64_x, va64_y = generate_poisson_batch(64, 64, seed=2003, device=device)

    models = ["su2_unburied", "su2_buried", "d4cnn_unburied", "d4cnn_buried", "fno_2d"]
    recs = []
    batch_size = 32
    lr = 2.5e-3

    for mname in models:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats()
        rng = np.random.default_rng(seed)

        model = build_pde_model(mname, in_dim=1, out_dim=1, bc="dirichlet").to(device)
        n_p, kb = count_params(model)
        buried_pct = readout_param_fraction(model)
        is_looped = bool(getattr(model, "looped", False))
        lam_fp = 0.05 if is_looped else 0.0
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        warmup = max(50, steps // 15)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            idx = torch.from_numpy(rng.integers(0, len(tr_x), size=batch_size)).to(device)
            xb, yb = tr_x[idx], tr_y[idx]
            # Randomize K in {4,5,6,7,8} during training (Cloud Sprint 1 audit fix for K-tick refinement!)
            K_step = int(rng.integers(4, 9)) if is_looped else 6

            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
                1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
            )
            for g in opt.param_groups:
                g["lr"] = lr * lr_s

            opt.zero_grad(set_to_none=True)
            out = model(xb, K=K_step)
            mse = F.mse_loss(out["pred"], yb)
            fp_w = lam_fp * min(1.0, max(0.0, (step - int(0.15 * steps)) / max(1, int(0.2 * steps))))
            loss = mse + fp_w * out["rho_term"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        peak_vram = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if device.type == "cuda" else 0.0

        @torch.no_grad()
        def _eval_rel(mod, x_e, y_e, K_e=6):
            mod.eval()
            preds = []
            bs = 32 if x_e.shape[1] <= 32 else 16
            for i in range(0, len(x_e), bs):
                preds.append(mod(x_e[i : i + bs], K=K_e)["pred"])
            return rel_l2_error(torch.cat(preds, dim=0), y_e)

        e16 = _eval_rel(model, va16_x, va16_y, K_e=6)
        e32 = _eval_rel(model, va32_x, va32_y, K_e=6)
        e64 = _eval_rel(model, va64_x, va64_y, K_e=6)

        # K-tick refinement curve on 16x16 & 64x64
        k_curve_16 = {}
        k_curve_64 = {}
        if is_looped:
            for kt in (2, 4, 6, 8, 12, 16):
                k_curve_16[f"K{kt}"] = round(_eval_rel(model, va16_x, va16_y, K_e=kt), 5)
                k_curve_64[f"K{kt}"] = round(_eval_rel(model, va64_x, va64_y, K_e=kt), 5)

        # Zero-calibration Q1.15 / W8A8 / W4A4 at 16x16 and 64x64
        e16_q15 = _eval_rel(quantize_weights_copy(model, bits=16), va16_x, va16_y, K_e=6)
        e16_w8 = evaluate_quantized_wXaX(model, lambda m: _eval_rel(m, va16_x, va16_y, K_e=6), w_bits=8, a_bits=8)
        e16_w4 = evaluate_quantized_wXaX(model, lambda m: _eval_rel(m, va16_x, va16_y, K_e=6), w_bits=4, a_bits=4)
        e64_w4 = evaluate_quantized_wXaX(model, lambda m: _eval_rel(m, va64_x, va64_y, K_e=6), w_bits=4, a_bits=4)

        pa = audit_2d_physics(model, va16_x[:16], K_base=6, K_extra=4)

        ckpt_abs = os.path.join(out_dir, f"poisson_{mname}_s{seed}.pt")
        torch.save({"task": "poisson_2d", "model": mname, "seed": seed, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, ckpt_abs)

        metrics = {
            "rel_l2_16x16": round(e16, 5),
            "rel_l2_32x32": round(e32, 5),
            "rel_l2_64x64": round(e64, 5),
            "rel_l2_16_q15": round(e16_q15, 5),
            "rel_l2_16_w8a8": round(e16_w8, 5),
            "rel_l2_16_w4a4": round(e16_w4, 5),
            "rel_l2_64_w4a4": round(e64_w4, 5),
            "buried_readout_pct": round(buried_pct, 2),
        }
        rec = make_receipt_v2(
            sprint="sprint2",
            experiment="track2a_poisson_2d",
            env="local_rtx4060" if device.type == "cuda" else "cpu",
            model=mname,
            seed=seed,
            params_neural=n_p,
            train_seq_len=256,
            K_train=6,
            steps=steps,
            wall_clock_s=wall_s,
            tokens_per_sec_train=(steps * batch_size * 256) / max(1e-6, wall_s),
            peak_vram_mb=peak_vram,
            metrics=metrics,
            physics_audit=pa,
            checkpoint_path=os.path.relpath(ckpt_abs, _REPO_ROOT).replace("\\", "/"),
            extra={"k_curve_16x16": k_curve_16, "k_curve_64x64": k_curve_64},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"poisson_{mname}_s{seed}.result_v2.json"))
        recs.append(rec)
        ir_f = pa.get("svd_2d", {}).get("micro", {}).get("ir_energy_frac", None)
        k16_str = f"K16={k_curve_64.get('K16', 0):.4f}" if k_curve_64 else "non-loop"
        print(
            f"  [POISSON | {mname:15s} | {n_p:6,d}p ({buried_pct:4.1f}% rd) | {wall_s:5.1f}s] "
            f"16={e16:.4f} 32={e32:.4f} 64={e64:.4f} ({k16_str}) | "
            f"W8A8={e16_w8:.4f} W4A4(16/64)={e16_w4:.4f}/{e64_w4:.4f} | S_act={pa['s_act']:.2f} lyap={pa['lyap_lambda']} IR={ir_f}",
            flush=True,
        )
    return recs


# =============================================================================
# 5. Run Task 2A-2: 2D Nonlinear Shallow-Water Gravity Wave PDE
# =============================================================================

def run_wave2d_shootout(steps: int, seed: int, out_dir: str, device: torch.device) -> List[dict]:
    print("\n================ TRACK 2A-2: 2D SHALLOW-WATER WAVE PDE (Rollout 1..32 + 16x16->32x32) ================", flush=True)
    dt_phys = 0.04
    tr_traj = generate_wave2d_trajectories(384, 16, n_steps=16, dt=dt_phys, seed=300 + seed, device=device)  # [384, 17, 16, 16, 2]
    va16_traj = generate_wave2d_trajectories(64, 16, n_steps=32, dt=dt_phys, seed=4001, device=device)
    va32_traj = generate_wave2d_trajectories(32, 32, n_steps=16, dt=dt_phys, seed=4002, device=device)

    # Flatten 1-step & 2-step rollout training pairs from tr_traj
    tr_s0 = tr_traj[:, :-2].reshape(-1, 16, 16, 2)
    tr_s1 = tr_traj[:, 1:-1].reshape(-1, 16, 16, 2)
    tr_s2 = tr_traj[:, 2:].reshape(-1, 16, 16, 2)

    models = ["su2_overdamped", "su2_sympllg", "su2_unburied", "d4cnn_unburied", "fno_2d"]
    recs = []
    batch_size = 32
    lr = 2.5e-3

    for mname in models:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats()
        rng = np.random.default_rng(seed)

        model = build_pde_model(mname, in_dim=2, out_dim=2, bc="periodic").to(device)
        n_p, _ = count_params(model)
        is_looped = bool(getattr(model, "looped", False))
        lam_fp = 0.02 if is_looped else 0.0
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        warmup = max(50, steps // 15)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            idx = torch.from_numpy(rng.integers(0, len(tr_s0), size=batch_size)).to(device)
            s0, s1, s2 = tr_s0[idx], tr_s1[idx], tr_s2[idx]

            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
                1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
            )
            for g in opt.param_groups:
                g["lr"] = lr * lr_s

            opt.zero_grad(set_to_none=True)
            # Residual delta-prediction: s_{t+1} = s_t + model(s_t) with 2-step rollout pushforward!
            o1 = model(s0, K=6)
            p1 = s0 + o1["pred"]
            loss = F.mse_loss(p1, s1) + lam_fp * o1["rho_term"]
            if step > steps // 3:
                o2 = model(p1, K=6)
                p2 = p1 + o2["pred"]
                loss = loss + 0.5 * F.mse_loss(p2, s2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if device.type == "cuda":
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        peak_vram = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if device.type == "cuda" else 0.0

        @torch.no_grad()
        def _eval_rollout(mod, traj, horizons=(1, 4, 16, 32)):
            mod.eval()
            cur = traj[:, 0].clone()
            e0 = wave2d_energy(cur)
            res = {}
            max_h = max(horizons)
            for t in range(1, max_h + 1):
                cur = cur + mod(cur, K=6)["pred"]
                if t in horizons:
                    gt = traj[:, t]
                    mse = F.mse_loss(cur, gt).item()
                    et = wave2d_energy(cur)
                    edrift = float(((et - e0).abs() / e0.clamp_min(1e-8)).mean().item() * 100.0)
                    # Waveform cosine on eta
                    c_f = cur[..., 0].reshape(len(cur), -1)
                    g_f = gt[..., 0].reshape(len(gt), -1)
                    cos = float(F.cosine_similarity(c_f, g_f, dim=-1).mean().item())
                    res[f"mse_t{t}"] = round(mse, 5)
                    res[f"edrift_pct_t{t}"] = round(edrift, 2)
                    res[f"cos_t{t}"] = round(cos, 4)
            return res

        r16 = _eval_rollout(model, va16_traj, (1, 4, 16, 32))
        r32 = _eval_rollout(model, va32_traj, (1, 4, 16))
        r16_w8 = evaluate_quantized_wXaX(model, lambda m: _eval_rollout(m, va16_traj, (16,))["mse_t16"], w_bits=8, a_bits=8)
        r16_w4 = evaluate_quantized_wXaX(model, lambda m: _eval_rollout(m, va16_traj, (16,))["mse_t16"], w_bits=4, a_bits=4)
        pa = audit_2d_physics(model, va16_traj[:16, 0], K_base=6, K_extra=4)

        ckpt_abs = os.path.join(out_dir, f"wave2d_{mname}_s{seed}.pt")
        torch.save({"task": "wave_2d", "model": mname, "seed": seed, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, ckpt_abs)

        metrics = {
            **r16,
            "ood32_mse_t1": r32["mse_t1"],
            "ood32_mse_t16": r32["mse_t16"],
            "ood32_cos_t16": r32["cos_t16"],
            "mse_t16_w8a8": round(r16_w8, 5),
            "mse_t16_w4a4": round(r16_w4, 5),
        }
        rec = make_receipt_v2(
            sprint="sprint2",
            experiment="track2a_wave_2d",
            env="local_rtx4060" if device.type == "cuda" else "cpu",
            model=mname,
            seed=seed,
            params_neural=n_p,
            train_seq_len=256,
            K_train=6,
            steps=steps,
            wall_clock_s=wall_s,
            tokens_per_sec_train=(steps * batch_size * 256) / max(1e-6, wall_s),
            peak_vram_mb=peak_vram,
            metrics=metrics,
            physics_audit=pa,
            checkpoint_path=os.path.relpath(ckpt_abs, _REPO_ROOT).replace("\\", "/"),
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"wave2d_{mname}_s{seed}.result_v2.json"))
        recs.append(rec)
        print(
            f"  [WAVE2D  | {mname:15s} | {n_p:6,d}p | {wall_s:5.1f}s] "
            f"t1={r16['mse_t1']:.5f} t16={r16['mse_t16']:.4f} t32={r16['mse_t32']:.4f} "
            f"(dE32={r16['edrift_pct_t32']:6.1f}%, cos32={r16['cos_t32']:.3f}) | "
            f"32x32_t16={r32['mse_t16']:.4f} | W8/W4_t16={r16_w8:.4f}/{r16_w4:.4f} | S_act={pa['s_act']:.2f}",
            flush=True,
        )
    return recs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--poisson_steps", type=int, default=1500)
    p.add_argument("--wave_steps", type=int, default=1500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "track2a"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.perf_counter()
    p_recs = run_poisson_shootout(args.poisson_steps, args.seed, args.out_dir, device)
    w_recs = run_wave2d_shootout(args.wave_steps, args.seed, args.out_dir, device)

    sum_fp = os.path.join(args.out_dir, f"track2a_summary_s{args.seed}.json")
    with open(sum_fp, "w", encoding="utf-8") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t0, 1), "poisson": p_recs, "wave2d": w_recs}, f, indent=2)
    print(f"\nSaved Track 2A summary -> {sum_fp} (total {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
