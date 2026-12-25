"""
Round 4 Cloud Theory (Exp 13) — Track 4C Bounded-Gate 2D Gravitational Poisson Pre-Verification.

Directly tests our Track 4C Elliptic Gradient-Flow Contraction Prediction BEFORE Local PC's
full 1500-step GPU Track 4C run, using identical 24K `SpinorLLG2D` and fair bounded-gate
`D4LoopedCNN2D` models (zero edits to `gpu_lab/`):

  1. `su2_unburied_silu` : Sprint 2 baseline (`use_precession=True, torque_gated=True, bounded_gate=False, lam_fp=0.05`)
  2. `su2_overdamped_bg` : Track 4C elliptic prediction (`use_precession=False, torque_gated=False, bounded_gate=True, lam_fp=0.10`)
  3. `d4cnn_unburied_bg` : Fair bounded-gate flat rival (`D4LoopedCNN2D` with `tanh(g)*tanh(u)`, `lam_fp=0.10`)

Evaluates:
  - 16x16 (ID), 32x32 (2x OOD), 64x64 (4x OOD) Rel-L2 error
  - Multi-tick K=6 -> K=16 refinement stability
  - Empirical 2D Lyapunov exponent lambda_L (proving strict contraction lambda_L < -0.05!)
  - Zero-cal PT-W4A4 & PC/PTk-W4A4 at 32x32 OOD + peak S_act & excess kurtosis kappa_4!
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, normalize_s2  # noqa: E402
from gpu_lab.models_2d import D4LoopedCNN2D, SpinorLLG2D, dst1_2d  # noqa: E402
from cloud_lab.receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    save_receipt_v2,
)
from cloud_lab.audit_round4_smoothquant import eval_quant_mode  # noqa: E402


class D4LoopedCNN2DBoundedGate(D4LoopedCNN2D):
    """Fair Track 4C flat control: identical D4LoopedCNN2D with Upgrade A `tanh(g)*tanh(u)`."""
    def step_tick(self, h: torch.Tensor, h_ext: torch.Tensor) -> torch.Tensor:
        hn = self.norm1(h)
        a = self.spatial(hn)
        cat = torch.cat([hn, a], dim=-1)
        u, g = self.in_fuse(cat).chunk(2, dim=-1)
        dh = self.out_field(torch.tanh(g) * torch.tanh(u)) + self.linear_ex(cat)
        return h + self.step_scale * dh + self.ext_scale * h_ext


@torch.no_grad()
def generate_poisson_batch(n_samples: int, N: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    coords = torch.linspace(1.0 / (N + 1), N / (N + 1), N, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rhos = torch.zeros((n_samples, N, N), dtype=torch.float32)
    n_clumps = 5
    cx = 0.15 + 0.70 * torch.rand((n_samples, n_clumps), generator=gen)
    cy = 0.15 + 0.70 * torch.rand((n_samples, n_clumps), generator=gen)
    amp = 0.5 + 1.5 * torch.rand((n_samples, n_clumps), generator=gen)
    sign = torch.where(torch.rand((n_samples, n_clumps), generator=gen) > 0.25, 1.0, -1.0)
    sig = 0.06 + 0.08 * torch.rand((n_samples, n_clumps), generator=gen)
    for c in range(n_clumps):
        r2 = (xx[None] - cx[:, c, None, None]) ** 2 + (yy[None] - cy[:, c, None, None]) ** 2
        rhos = rhos + (sign[:, c] * amp[:, c])[:, None, None] * torch.exp(-r2 / (2.0 * sig[:, c, None, None] ** 2))
    m = torch.arange(1, N + 1, dtype=torch.float32)
    lam1d = 4.0 * ((N + 1) ** 2) * (torch.sin(math.pi * m / (2.0 * (N + 1))) ** 2)
    eig = lam1d[:, None] + lam1d[None, :]
    phi = -20.0 * dst1_2d(dst1_2d(rhos) / eig[None])
    return rhos.unsqueeze(-1), phi.unsqueeze(-1)


def rel_l2(pred: torch.Tensor, target: torch.Tensor) -> float:
    num = (pred - target).float().pow(2).sum(dim=(1, 2, 3)).sqrt()
    den = target.float().pow(2).sum(dim=(1, 2, 3)).sqrt().clamp_min(1e-8)
    return float((num / den).mean().item())


@torch.no_grad()
def measure_2d_lyapunov_and_sact(model: nn.Module, x: torch.Tensor, is_spinor: bool) -> Dict[str, float]:
    model.eval()
    s_acts = []
    kurts = []
    hooks = []

    def _pre(_m, inputs):
        if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
            t = inputs[0].detach().float()
            rms = float(t.pow(2).mean().sqrt().clamp_min(1e-8).item())
            s_acts.append(float(t.abs().amax().item() / rms))
            tc = t - t.mean()
            var = float(tc.pow(2).mean().clamp_min(1e-8).item())
            kurts.append(float((tc.pow(4).mean().item() / (var * var)) - 3.0))

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_pre_hook(_pre))
    try:
        out = model(x, K=6, return_state=True)
    finally:
        for h in hooks:
            h.remove()

    state = out["state"].clone()
    h_ext = out["h_ext"].clone()
    gen = torch.Generator().manual_seed(42)
    noise = torch.randn(state.shape, generator=gen)
    if is_spinor:
        noise = noise - (noise * state).sum(dim=-1, keepdim=True) * state
        noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        s_b = normalize_s2(state + 1e-3 * noise)
        d0 = float(torch.acos((s_b * state).sum(dim=-1).clamp(-1.0, 1.0)).mean().item())
        s_a = state.clone()
        for _ in range(8):
            s_a, _ = model.step_tick(s_a, h_ext)
            s_b, _ = model.step_tick(s_b, h_ext)
        d8 = max(1e-9, float(torch.acos((s_b * s_a).sum(dim=-1).clamp(-1.0, 1.0)).mean().item()))
    else:
        rms = state.pow(2).mean().sqrt().clamp_min(1e-6)
        s_b = state + 1e-3 * rms * (noise / noise.pow(2).mean().sqrt().clamp_min(1e-8))
        d0 = float((s_b - state).pow(2).mean().sqrt().item())
        s_a = state.clone()
        for _ in range(8):
            s_a = model.step_tick(s_a, h_ext)
            s_b = model.step_tick(s_b, h_ext)
        d8 = max(1e-9, float((s_b - s_a).pow(2).mean().sqrt().item()))

    lyap = math.log(d8 / max(d0, 1e-9)) / 8.0
    return {
        "lyap_lambda": round(lyap, 4),
        "peak_s_act": round(max(s_acts), 2) if s_acts else 0.0,
        "peak_excess_kurtosis": round(max(kurts), 2) if kurts else 0.0,
    }


def main():
    steps = 360
    seed = 42
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round4")
    os.makedirs(out_dir, exist_ok=True)

    tr_x, tr_y = generate_poisson_batch(512, 16, seed=101)
    va16_x, va16_y = generate_poisson_batch(48, 16, seed=2001)
    va32_x, va32_y = generate_poisson_batch(24, 32, seed=2002)
    va64_x, va64_y = generate_poisson_batch(8, 64, seed=2003)

    configs = [
        ("su2_unburied_silu", True, 0.05, lambda: SpinorLLG2D(
            1, 1, n_heads=16, d_ff=68, K=6, use_precession=True, torque_gated=True,
            spatial_mode="pde", bc="dirichlet", k_micro=5, buried_mlp=False, bounded_gate=False,
        )),
        ("su2_overdamped_bg", True, 0.10, lambda: SpinorLLG2D(
            1, 1, n_heads=16, d_ff=68, K=6, use_precession=False, torque_gated=False,
            spatial_mode="pde", bc="dirichlet", k_micro=5, buried_mlp=False, bounded_gate=True,
        )),
        ("d4cnn_unburied_bg", False, 0.10, lambda: D4LoopedCNN2DBoundedGate(
            1, 1, d_model=48, n_groups=16, d_ff=68, K=6,
            spatial_mode="pde", bc="dirichlet", k_micro=5, buried_mlp=False,
        )),
    ]

    print("=== Exp 13: Track 4C Bounded-Gate 2D Poisson Contraction Pre-Verification (Cloud CPU, 360 steps) ===", flush=True)
    summary: Dict[str, Any] = {}
    for mname, is_spinor, lam_fp, builder in configs:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = builder()
        n_p, _ = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        warmup = 30
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            idx = torch.from_numpy(rng.integers(0, len(tr_x), size=16))
            xb, yb = tr_x[idx], tr_y[idx]
            K_step = int(rng.integers(4, 9))
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
                1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
            )
            for g in opt.param_groups:
                g["lr"] = 3.5e-3 * lr_s
            out = model(xb, K=K_step)
            loss = F.mse_loss(out["pred"], yb) + lam_fp * out["rho_term"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)

        def _ev(m: nn.Module, x: torch.Tensor, y: torch.Tensor, K: int = 6) -> float:
            m.eval()
            with torch.no_grad():
                return rel_l2(m(x, K=K)["pred"], y)

        e16 = round(_ev(model, va16_x, va16_y, 6), 4)
        e32 = round(_ev(model, va32_x, va32_y, 6), 4)
        e64 = round(_ev(model, va64_x, va64_y, 6), 4)
        e16_k16 = round(_ev(model, va16_x, va16_y, 16), 4)
        e32_k16 = round(_ev(model, va32_x, va32_y, 16), 4)
        pt_w4_32 = round(evaluate_quantized_wXaX(model, lambda m: _ev(m, va32_x, va32_y, 6), 4, 4), 4)
        pc_w4_32 = eval_quant_mode(model, lambda m: _ev(m, va32_x, va32_y, 6), mode="per_ch_w4_per_tok_a4")["bpb"]
        q15_32 = round(_ev(quantize_weights_copy(model, 16), va32_x, va32_y, 6), 4)
        phys = measure_2d_lyapunov_and_sact(model, va16_x[:16], is_spinor=is_spinor)

        rec = make_receipt_v2(
            sprint="round4_theory",
            experiment="exp13_pde2d_poisson_precheck",
            env="cloud_cpu",
            model=mname,
            seed=seed,
            params_neural=n_p,
            train_seq_len=256,
            K_train=6,
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 16 * 256) / max(0.1, wall),
            metrics={
                "val_metric_name": "rel_l2",
                "val_1x": e16, "val_2x": e32, "val_4x": e64, "val_8x": None,
                "ood_drop_4x": round(e64 - e16, 4),
                "q15_metric": q15_32, "w8a8_metric": None, "w4a4_metric": pt_w4_32,
                "rel_l2_16_K16": e16_k16, "rel_l2_32_K16": e32_k16,
                "pc_ptk_w4a4_32": pc_w4_32,
            },
            physics_audit={
                "lyap_lambda": phys["lyap_lambda"],
                "s_act": phys["peak_s_act"],
                "peak_excess_kurtosis": phys["peak_excess_kurtosis"],
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp13_poisson2d_{mname}_s{seed}.json"))
        summary[mname] = {
            "params": n_p, "wall_s": wall,
            "e16_k6": e16, "e32_k6": e32, "e64_k6": e64,
            "e16_k16": e16_k16, "e32_k16": e32_k16,
            "pt_w4_32": pt_w4_32, "pc_ptk_w4_32": pc_w4_32,
            **phys,
        }
        print(
            f"  [{mname:18s} | {n_p:5d}p | {wall:4.1f}s] 16={e16:.4f} | 32={e32:.4f} | 64={e64:.4f} | "
            f"K16(32)={e32_k16:.4f} | PT-W4(32)={pt_w4_32:.4f} | PC/PTk(32)={pc_w4_32:.4f} | "
            f"lam_L={phys['lyap_lambda']:+.4f} | S_act={phys['peak_s_act']:.2f} | kappa4={phys['peak_excess_kurtosis']:.2f}",
            flush=True,
        )

    out_path = os.path.join(out_dir, "exp13_poisson2d_precheck.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[SAVED] Exp 13 2D Poisson pre-check -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
