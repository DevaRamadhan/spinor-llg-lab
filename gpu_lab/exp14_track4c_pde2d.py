"""
Round 4 — Track 4C: Bounded-Gate 2D Astrophysical PDE Shootout (RTX 4060).

Implements the exact locked matrix from `reports/ROUND4_PLAN.md` §4.1-4.2:
  Task 4C-1 — 2D Dirichlet Gravitational Poisson (`16² -> 32² -> 64²`, steps=1500, K_train in {4..8}, lam_fp=0.10):
    1. `su2_overdamped_bg` : SpinorLLG2D (use_precession=False, torque_gated=False, bounded_gate=True)
    2. `su2_unburied_bg`   : SpinorLLG2D (use_precession=True,  torque_gated=True,  bounded_gate=True)
    3. `d4cnn_unburied_bg` : D4LoopedCNN2D (bounded_gate=True — fair Upgrade A flat control!)

  Task 4C-2 — 2D Nonlinear Shallow-Water Gravity Wave (`16² -> 32²`, periodic, steps=1200, 32-step rollout):
    1. `su2_sympllg_bg`    : SpinorLLG2D (use_precession=True,  torque_gated=False, bounded_gate=True)
    2. `su2_overdamped_bg` : SpinorLLG2D (use_precession=False, torque_gated=False, bounded_gate=True)
    3. `d4cnn_unburied_bg` : D4LoopedCNN2D (bounded_gate=True — fair Upgrade A flat control!)

Evaluates FP32, Q1.15, W8A8, zero-cal PT-W4A4, and zero-cal PC/PTk-W4A4, K=2..16 refinement curves,
2D Lyapunov exponent lambda_L, peak S_act & excess kurtosis, and 32-step Wave2D W4A4 Rel-L2 & energy drift.
Emits Schema v2.0 validated receipts + checkpoints to `results/gpu/round4/track4c/`.
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import copy
from models import count_params  # noqa: E402
from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    eval_quant_mode,
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from cloud_lab.receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    save_receipt_v2,
)
from gpu_lab.audit_2d import audit_2d_physics  # noqa: E402
from gpu_lab.exp7a_pde_2d import (  # noqa: E402
    generate_poisson_batch,
    generate_wave2d_trajectories,
    rel_l2_error,
    wave2d_energy,
)
from gpu_lab.models_2d import D4LoopedCNN2D, SpinorLLG2D, readout_param_fraction  # noqa: E402


def build_track4c_model(name: str, in_dim: int, out_dim: int, bc: str) -> nn.Module:
    if name == "su2_overdamped_bg":
        return SpinorLLG2D(
            in_dim, out_dim, n_heads=16, d_ff=68, K=6,
            use_precession=False, torque_gated=False,
            spatial_mode="pde", bc=bc, k_micro=5, buried_mlp=False, bounded_gate=True,
        )
    elif name == "su2_unburied_bg":
        return SpinorLLG2D(
            in_dim, out_dim, n_heads=16, d_ff=68, K=6,
            use_precession=True, torque_gated=True,
            spatial_mode="pde", bc=bc, k_micro=5, buried_mlp=False, bounded_gate=True,
        )
    elif name == "su2_sympllg_bg":
        return SpinorLLG2D(
            in_dim, out_dim, n_heads=16, d_ff=68, K=6,
            use_precession=True, torque_gated=False,
            spatial_mode="pde", bc=bc, k_micro=5, buried_mlp=False, bounded_gate=True,
        )
    elif name == "d4cnn_unburied_bg":
        return D4LoopedCNN2D(
            in_dim, out_dim, d_model=48, n_groups=16, d_ff=68, K=6,
            spatial_mode="pde", bc=bc, k_micro=5, buried_mlp=False, bounded_gate=True,
        )
    raise ValueError(f"Unknown Track 4C model: {name}")


@torch.no_grad()
def eval_pc_ptk_w4a4_any(model: nn.Module, eval_fn):
    """Per-channel W4 + per-token A4 evaluator returning arbitrary dict/float from eval_fn."""
    m = copy.deepcopy(model)
    m.eval()
    hooks = []
    for _, mod in m.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=4))
            if mod.bias is not None:
                mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=8))

            def _pre(_m, inputs):
                if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
                    return (sym_quant_per_token(inputs[0], bits=4),) + tuple(inputs[1:])
                return inputs

            hooks.append(mod.register_forward_pre_hook(_pre))
    try:
        return eval_fn(m)
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def measure_peak_sact_kurt(model: nn.Module, x: torch.Tensor, K: int = 6) -> Dict[str, float]:
    model.eval()
    s_acts, kurts = [], []
    hooks = []

    def _pre(_m, inp):
        if inp and torch.is_tensor(inp[0]) and inp[0].is_floating_point():
            t = inp[0].detach().float()
            rms = float(t.pow(2).mean().sqrt().clamp_min(1e-8).item())
            s_acts.append(float(t.abs().amax().item() / rms))
            tc = t - t.mean()
            var = float(tc.pow(2).mean().clamp_min(1e-8).item())
            kurts.append(float((tc.pow(4).mean().item() / (var * var)) - 3.0))

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_pre_hook(_pre))
    try:
        _ = model(x, K=K)
    finally:
        for h in hooks:
            h.remove()
    return {
        "peak_linear_s_act": round(max(s_acts), 3) if s_acts else 0.0,
        "peak_linear_kurtosis": round(max(kurts), 2) if kurts else 0.0,
    }


def run_poisson_4c(steps: int, seed: int, out_dir: str, device: torch.device) -> List[dict]:
    print("\n================ TRACK 4C-1: BOUNDED-GATE 2D GRAVITATIONAL POISSON (16->32->64) ================", flush=True)
    tr_x, tr_y = generate_poisson_batch(4096, 16, seed=100 + seed, device=device)
    va16_x, va16_y = generate_poisson_batch(256, 16, seed=2001, device=device)
    va32_x, va32_y = generate_poisson_batch(128, 32, seed=2002, device=device)
    va64_x, va64_y = generate_poisson_batch(64, 64, seed=2003, device=device)

    models = ["su2_overdamped_bg", "su2_unburied_bg", "d4cnn_unburied_bg"]
    recs = []
    batch_size = 32
    lr = 2.5e-3
    lam_fp = 0.10  # Locked Track 4C spec (ROUND4_PLAN.md §4.1)

    for mname in models:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats()
        rng = np.random.default_rng(seed)

        model = build_track4c_model(mname, in_dim=1, out_dim=1, bc="dirichlet").to(device)
        n_p, _ = count_params(model)
        buried_pct = readout_param_fraction(model)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        warmup = max(50, steps // 15)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            idx = torch.from_numpy(rng.integers(0, len(tr_x), size=batch_size)).to(device)
            xb, yb = tr_x[idx], tr_y[idx]
            K_step = int(rng.integers(4, 9))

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

        e16 = _eval_rel(model, va16_x, va16_y, 6)
        e32 = _eval_rel(model, va32_x, va32_y, 6)
        e64 = _eval_rel(model, va64_x, va64_y, 6)

        k_curve_16, k_curve_64 = {}, {}
        for kt in (2, 4, 6, 8, 12, 16):
            k_curve_16[f"K{kt}"] = round(_eval_rel(model, va16_x, va16_y, kt), 5)
            k_curve_64[f"K{kt}"] = round(_eval_rel(model, va64_x, va64_y, kt), 5)

        e16_q15 = _eval_rel(quantize_weights_copy(model, bits=16), va16_x, va16_y, 6)
        e16_w8 = evaluate_quantized_wXaX(model, lambda m: _eval_rel(m, va16_x, va16_y, 6), w_bits=8, a_bits=8)
        e16_pt4 = evaluate_quantized_wXaX(model, lambda m: _eval_rel(m, va16_x, va16_y, 6), w_bits=4, a_bits=4)
        e32_pt4 = evaluate_quantized_wXaX(model, lambda m: _eval_rel(m, va32_x, va32_y, 6), w_bits=4, a_bits=4)
        e64_pt4 = evaluate_quantized_wXaX(model, lambda m: _eval_rel(m, va64_x, va64_y, 6), w_bits=4, a_bits=4)
        e16_pc4 = eval_quant_mode(model, lambda m: _eval_rel(m, va16_x, va16_y, 6), mode="per_ch_per_tok_w4a4")["bpb"]
        e32_pc4 = eval_quant_mode(model, lambda m: _eval_rel(m, va32_x, va32_y, 6), mode="per_ch_per_tok_w4a4")["bpb"]
        e64_pc4 = eval_quant_mode(model, lambda m: _eval_rel(m, va64_x, va64_y, 6), mode="per_ch_per_tok_w4a4")["bpb"]

        pa = audit_2d_physics(model, va16_x[:16], K_base=6, K_extra=4)
        sk = measure_peak_sact_kurt(model, va16_x[:16], K=6)

        ckpt_abs = os.path.join(out_dir, f"poisson4c_{mname}_s{seed}.pt")
        torch.save(
            {"task": "poisson_2d_4c", "model": mname, "seed": seed, "bounded_gate": True,
             "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
            ckpt_abs,
        )

        metrics = {
            "rel_l2_16x16": round(e16, 5),
            "rel_l2_32x32": round(e32, 5),
            "rel_l2_64x64": round(e64, 5),
            "rel_l2_64x64_K16": k_curve_64["K16"],
            "k16_to_k6_ratio_64x64": round(k_curve_64["K16"] / max(1e-6, e64), 4),
            "rel_l2_16_q15": round(e16_q15, 5),
            "rel_l2_16_w8a8": round(e16_w8, 5),
            "rel_l2_16_pt_w4a4": round(e16_pt4, 5),
            "rel_l2_32_pt_w4a4": round(e32_pt4, 5),
            "rel_l2_64_pt_w4a4": round(e64_pt4, 5),
            "rel_l2_16_pc_w4a4": round(e16_pc4, 5),
            "rel_l2_32_pc_w4a4": round(e32_pc4, 5),
            "rel_l2_64_pc_w4a4": round(e64_pc4, 5),
            "buried_readout_pct": round(buried_pct, 2),
            **sk,
        }
        rec = make_receipt_v2(
            sprint="round4",
            experiment="track4c_poisson_2d_bg",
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
            extra={"k_curve_16x16": k_curve_16, "k_curve_64x64": k_curve_64, "lam_fp": lam_fp},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"poisson4c_{mname}_s{seed}.result_v2.json"))
        recs.append(rec)
        print(
            f"  [POISSON-4C | {mname:18s} | {n_p:6,d}p | {wall_s:5.1f}s] "
            f"16={e16:.4f} 32={e32:.4f} 64={e64:.4f} (K16={k_curve_64['K16']:.4f}, {metrics['k16_to_k6_ratio_64x64']:.2f}x) | "
            f"PT-W4(16/64)={e16_pt4:.4f}/{e64_pt4:.4f} PC-W4(64)={e64_pc4:.4f} | "
            f"lyap={pa['lyap_lambda']} S_act={sk['peak_linear_s_act']} kurt={sk['peak_linear_kurtosis']}",
            flush=True,
        )
    return recs


def run_wave2d_4c(steps: int, seed: int, out_dir: str, device: torch.device) -> List[dict]:
    print("\n================ TRACK 4C-2: BOUNDED-GATE 2D SHALLOW-WATER WAVE (32-STEP ROLLOUT) ================", flush=True)
    dt_phys = 0.04
    tr_traj = generate_wave2d_trajectories(384, 16, n_steps=16, dt=dt_phys, seed=300 + seed, device=device)
    va16_traj = generate_wave2d_trajectories(64, 16, n_steps=32, dt=dt_phys, seed=4001, device=device)
    va32_traj = generate_wave2d_trajectories(32, 32, n_steps=16, dt=dt_phys, seed=4002, device=device)

    tr_s0 = tr_traj[:, :-2].reshape(-1, 16, 16, 2)
    tr_s1 = tr_traj[:, 1:-1].reshape(-1, 16, 16, 2)
    tr_s2 = tr_traj[:, 2:].reshape(-1, 16, 16, 2)

    models = ["su2_sympllg_bg", "su2_overdamped_bg", "d4cnn_unburied_bg"]
    recs = []
    batch_size = 32
    lr = 2.5e-3
    lam_fp = 0.02

    for mname in models:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats()
        rng = np.random.default_rng(seed)

        model = build_track4c_model(mname, in_dim=2, out_dim=2, bc="periodic").to(device)
        n_p, _ = count_params(model)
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
                    rl2 = rel_l2_error(cur, gt)
                    et = wave2d_energy(cur)
                    edrift = float(((et - e0).abs() / e0.clamp_min(1e-8)).mean().item() * 100.0)
                    c_f = cur[..., 0].reshape(len(cur), -1)
                    g_f = gt[..., 0].reshape(len(gt), -1)
                    cos = float(F.cosine_similarity(c_f, g_f, dim=-1).mean().item())
                    res[f"mse_t{t}"] = round(mse, 5)
                    res[f"rel_l2_t{t}"] = round(rl2, 5)
                    res[f"edrift_pct_t{t}"] = round(edrift, 2)
                    res[f"cos_t{t}"] = round(cos, 4)
            return res

        r16 = _eval_rollout(model, va16_traj, (1, 4, 16, 32))
        r32 = _eval_rollout(model, va32_traj, (1, 4, 16))

        # Full 32-step closed-loop quantized rollouts (W8A8, PT-W4A4, PC/PTk-W4A4)
        q_w8 = evaluate_quantized_wXaX(model, lambda m: _eval_rollout(m, va16_traj, (32,)), w_bits=8, a_bits=8)
        q_pt4 = evaluate_quantized_wXaX(model, lambda m: _eval_rollout(m, va16_traj, (16, 32)), w_bits=4, a_bits=4)
        q_pc4 = eval_pc_ptk_w4a4_any(model, lambda m: _eval_rollout(m, va16_traj, (16, 32)))

        pa = audit_2d_physics(model, va16_traj[:16, 0], K_base=6, K_extra=4)
        sk = measure_peak_sact_kurt(model, va16_traj[:16, 0], K=6)

        ckpt_abs = os.path.join(out_dir, f"wave2d4c_{mname}_s{seed}.pt")
        torch.save(
            {"task": "wave_2d_4c", "model": mname, "seed": seed, "bounded_gate": True,
             "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}},
            ckpt_abs,
        )

        metrics = {
            **r16,
            "ood32_mse_t1": r32["mse_t1"],
            "ood32_mse_t16": r32["mse_t16"],
            "ood32_rel_l2_t16": r32["rel_l2_t16"],
            "ood32_cos_t16": r32["cos_t16"],
            "rel_l2_t32_w8a8": q_w8["rel_l2_t32"],
            "edrift_t32_w8a8": q_w8["edrift_pct_t32"],
            "mse_t16_pt_w4a4": q_pt4["mse_t16"],
            "rel_l2_t32_pt_w4a4": q_pt4["rel_l2_t32"],
            "edrift_t32_pt_w4a4": q_pt4["edrift_pct_t32"],
            "mse_t16_pc_w4a4": q_pc4["mse_t16"],
            "rel_l2_t32_pc_w4a4": q_pc4["rel_l2_t32"],
            "edrift_t32_pc_w4a4": q_pc4["edrift_pct_t32"],
            **sk,
        }
        rec = make_receipt_v2(
            sprint="round4",
            experiment="track4c_wave_2d_bg",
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
            extra={"lam_fp": lam_fp},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"wave2d4c_{mname}_s{seed}.result_v2.json"))
        recs.append(rec)
        print(
            f"  [WAVE2D-4C  | {mname:18s} | {n_p:6,d}p | {wall_s:5.1f}s] "
            f"t32 FP32 relL2={r16['rel_l2_t32']:.4f} dE={r16['edrift_pct_t32']:.1f}% | "
            f"t32 PT-W4 relL2={q_pt4['rel_l2_t32']:.4f} dE={q_pt4['edrift_pct_t32']:.1f}% | "
            f"t32 PC-W4 relL2={q_pc4['rel_l2_t32']:.4f} dE={q_pc4['edrift_pct_t32']:.1f}% | "
            f"S_act={sk['peak_linear_s_act']} lyap={pa['lyap_lambda']}",
            flush=True,
        )
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poisson_steps", type=int, default=1500)
    ap.add_argument("--wave_steps", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round4", "track4c")
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.perf_counter()
    p_recs = run_poisson_4c(args.poisson_steps, args.seed, out_dir, device)
    w_recs = run_wave2d_4c(args.wave_steps, args.seed, out_dir, device)
    total_s = time.perf_counter() - t0

    summary = {
        "seed": args.seed,
        "total_wall_clock_s": round(total_s, 1),
        "poisson": {r["model"]: r["metrics"] | {"lyap_lambda": r["physics_audit"]["lyap_lambda"], "k_curve_64": r["extra"]["k_curve_64x64"]} for r in p_recs},
        "wave2d": {r["model"]: r["metrics"] | {"lyap_lambda": r["physics_audit"]["lyap_lambda"]} for r in w_recs},
    }
    sum_path = os.path.join(out_dir, f"track4c_summary_s{args.seed}.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nTrack 4C finished in {total_s:.1f}s -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
