"""
Round 4 Cloud Theory & Pre-Flight Filter (Exp 11) — Curing the "Ewald Exponential Shortcut"
in `CarbonBrain v3-Fast` (`fast_50_25_25`: 50% Ewald / 25% Delta / 25% Gauge).

Exp 10B revealed a critical optimization pathology: whenever `n_ewald > 0` with slow decay modes
(`lam` down to `1e-3`, `tau` up to `1000` tokens), AdamW exploits Ewald's dense exponential kernel
during fixed short-gap training (`L=24`), scoring 78-94% at 1x then collapsing to 13-18% at 4x
(`L=96`), whereas `full_hybrid_v2` (`n_ewald = 0`) held 77.5% at 4x (66.9% W4A4).

Exp 11 tests four principled physics remedies on `fast_50_25_25` at strict parameter parity:
  1. `ewald_drop_25`         : Stochastic Ewald branch dropout (p=0.25 during training, 0 at eval)
  2. `scale_sep_ewald`       : Renormalization-Group Timescale Separation (`lam_min = 0.20`,
                               `tau <= 5` tok — restricts Ewald strictly to UV/mesoscopic syntax
                               so IR long-range memory belongs cleanly to Delta-Rule + SU(2) Gauge!)
  3. `scale_sep_plus_drop20` : Combined `lam_min = 0.20` + `p_drop = 0.20`
  4. `var_gap_plus_scale_sep`: Randomized distractor-gap training (`L_train in [20, 44]`) + `lam_min = 0.20`
                               (testing whether scale separation + variable gap cures 4x MQAR completely!)

Benchmarks:
  - `--mode mqar`   (46K, 4-Query MQAR L=24 -> 2x=48 -> 4x=96 + W4A4)
  - `--mode s3`     (46K, Non-Abelian S_3 L=16 -> 2x=32 -> 4x=64 + W4A4 — verify zero regression!)
  - `--mode bytelm` (160K, TinyShakespeare Byte-LM T=128 -> 2x=256 -> 4x=512 + W4A4 — verify winning
                     remedy keeps `fast_50_25_25`'s 3.028 4x BPB intact!)

Outputs:
  Validated Schema v2.0 receipts in `cloud_lab/results/round4/` + `exp11_summary.json`.
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _CODE_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, normalize_s2  # noqa: E402
from exp8_sprint3_upgrades import generate_s3_batch  # noqa: E402
from exp10_fast_hybrid_filter import (  # noqa: E402
    SpinorLLGFastHybridModel,
    build_matched_schedule_model,
    generate_mqar_4q_batch,
    project_rtx4060_tok_s,
)
from receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    save_receipt_v2,
)
from audit_round4_smoothquant import eval_quant_mode  # noqa: E402


REMEDIES: Dict[str, Dict[str, Any]] = {
    "ewald_drop_25": {
        "lam_min": 1e-3,
        "ewald_drop_p": 0.25,
        "var_gap": False,
        "desc": "Stochastic Ewald dropout p=0.25 during training",
    },
    "scale_sep_ewald": {
        "lam_min": 0.20,
        "ewald_drop_p": 0.0,
        "var_gap": False,
        "desc": "RG Timescale-Separated Ewald (lam >= 0.20, tau <= 5 tok)",
    },
    "scale_sep_plus_drop20": {
        "lam_min": 0.20,
        "ewald_drop_p": 0.20,
        "var_gap": False,
        "desc": "RG Timescale-Separated Ewald (lam >= 0.20) + 20% Ewald dropout",
    },
    "var_gap_plus_scale_sep": {
        "lam_min": 0.20,
        "ewald_drop_p": 0.15,
        "var_gap": True,
        "desc": "Variable-gap train (L in [20,44]) + RG Scale-Sep Ewald + 15% drop",
    },
}


def patch_model_with_remedy(model: SpinorLLGFastHybridModel, lam_min: float, ewald_drop_p: float) -> SpinorLLGFastHybridModel:
    """Cleanly configure `FastHybridGlialField` for RG timescale separation and/or stochastic Ewald dropout."""
    glial = model.glial
    glial.lam_min = float(lam_min)
    glial.ewald_drop_p = float(ewald_drop_p)

    # Re-initialize raw_lambda_fwd cleanly into the target timescale band [lam_min, 2.5]
    if glial.raw_lambda_fwd is not None and lam_min > 0.05:
        with torch.no_grad():
            init_lam = torch.logspace(math.log10(lam_min * 1.25), math.log10(2.5), glial.n_ewald)
            glial.raw_lambda_fwd.copy_(torch.log(torch.expm1(init_lam).clamp_min(1e-4)))

    orig_forward = glial.forward

    def _patched_forward(s: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_m = s * mask[:, :, None, None] if mask is not None else s
        s_flat = s_m.reshape(B, T, 3 * H)

        x_c = F.pad(s_flat.transpose(1, 2), (glial.k_short - 1, 0))
        short_flat = glial.short_conv(x_c).transpose(1, 2)
        short = short_flat.reshape(B, T, H, 3)
        dip_flat = s_flat + short_flat

        # 1. Ewald slice with RG timescale lower bound + optional stochastic branch dropout
        a_ewald = None
        if glial.n_ewald > 0:
            drop_now = glial.training and (glial.ewald_drop_p > 0.0) and (torch.rand(1).item() < glial.ewald_drop_p)
            if drop_now:
                a_ewald = torch.zeros(B, T, glial.n_ewald, 3, device=s.device, dtype=s.dtype)
            else:
                gate = torch.sigmoid(glial.ewald_emit_gate(s_flat)).unsqueeze(-1)
                j_e = glial.ewald_j_proj(s_flat).reshape(B, T, glial.n_ewald, 3) * gate
                lam = F.softplus(glial.raw_lambda_fwd).clamp(glial.lam_min, 5.0)
                a_ewald = glial.alpha_ewald * glial._causal_ewald_conv(j_e, lam)

        # 2. Delta slice
        a_delta = None
        if glial.n_delta > 0:
            Hd = glial.n_delta
            q = F.normalize(glial.q_proj(s_flat).reshape(B, T, Hd, glial.d_k), dim=-1, eps=1e-6)
            k = F.normalize(glial.k_proj(dip_flat).reshape(B, T, Hd, glial.d_k), dim=-1, eps=1e-6)
            v = normalize_s2(glial.v_proj(dip_flat).reshape(B, T, Hd, 3))
            gates = glial.gate_proj(dip_flat)
            beta = torch.sigmoid(gates[..., :Hd])
            gamma = torch.sigmoid(gates[..., Hd:])
            mem = glial._delta_scan(q, k, v, beta, gamma)
            a_delta = glial.alpha_delta * mem

        # 3. Gauge slice
        a_gauge = None
        if glial.n_gauge > 0:
            Hg = glial.n_gauge
            p = glial.gauge_proj(s_flat)
            omega = 3.0 * torch.tanh(p[..., : 3 * Hg].reshape(B, T, Hg, 3))
            emit = torch.sigmoid(p[..., 3 * Hg : 4 * Hg]).unsqueeze(-1)
            decay = torch.sigmoid(p[..., 4 * Hg : 5 * Hg]).unsqueeze(-1)
            j_g = normalize_s2(glial.gauge_j_proj(s_flat).reshape(B, T, Hg, 3)) * emit
            a_gauge = glial.alpha_gauge * glial._su2_gauge_scan(j_g, omega, decay, glial.a_init)

        parts = [p for p in (a_ewald, a_delta, a_gauge) if p is not None]
        long_range = torch.cat(parts, dim=2)
        out = glial.alpha_short * short + long_range
        if mask is not None:
            out = out * mask[:, :, None, None]
        return out

    glial.forward = _patched_forward  # type: ignore[method-assign]
    return model


def run_mqar_remedies(steps: int, seed: int, out_dir: str, rnames: List[str]) -> Dict[str, Any]:
    print("\n================ EXP 11A: EWALD-SHORTCUT REMEDIES ON 4-QUERY MQAR (`fast_50_25_25`, 46K) ================", flush=True)
    eval_rng = np.random.default_rng(888)
    va24 = generate_mqar_4q_batch(256, 24, eval_rng)
    va48 = generate_mqar_4q_batch(256, 48, eval_rng)
    va96 = generate_mqar_4q_batch(192, 96, eval_rng)

    def _eval_acc(m: nn.Module, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> float:
        x, y, qm = batch
        m.eval()
        with torch.no_grad():
            logits = m(x, K=4)["logits"]
            pred = logits[qm].argmax(dim=-1)
            return float((pred == y[qm]).float().mean().item())

    summary: Dict[str, Any] = {}
    for rname in rnames:
        cfg = REMEDIES[rname]
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = build_matched_schedule_model("fast_50_25_25", vocab_size=34, num_classes=16, n_heads=16, target_params=46000, K=4)
        patch_model_with_remedy(model, lam_min=cfg["lam_min"], ewald_drop_p=cfg["ewald_drop_p"])
        n_p, _ = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
        warmup = max(25, steps // 12)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            L_step = int(rng.integers(20, 45)) if cfg["var_gap"] else 24
            xb, yb, _ = generate_mqar_4q_batch(48, L_step, rng)
            K_step = int(rng.integers(3, 7))
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
                1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
            )
            for g in opt.param_groups:
                g["lr"] = 4e-3 * lr_s
            out = model(xb, K=K_step)
            loss = F.cross_entropy(out["logits"].reshape(-1, 16), yb.reshape(-1), ignore_index=-100) + 0.03 * out["rho_term"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        a1 = round(_eval_acc(model, va24), 4)
        a2 = round(_eval_acc(model, va48), 4)
        a4 = round(_eval_acc(model, va96), 4)
        w4_4x = round(evaluate_quantized_wXaX(model, lambda m: _eval_acc(m, va96), 4, 4), 4)
        q15 = round(_eval_acc(quantize_weights_copy(model, 16), va96), 4)
        lam_eff = F.softplus(model.glial.raw_lambda_fwd).clamp(cfg["lam_min"], 5.0)
        lam_min_learned = round(float(lam_eff.min().item()), 4)
        lam_max_learned = round(float(lam_eff.max().item()), 4)

        rec = make_receipt_v2(
            sprint="round4_theory",
            experiment="exp11_mqar_remedy",
            env="cloud_cpu",
            model=f"fast_50_25_25_{rname}",
            seed=seed,
            params_neural=n_p,
            train_seq_len=24,
            K_train=4,
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 48 * 24) / max(0.1, wall),
            metrics={
                "val_metric_name": "accuracy",
                "val_1x": a1, "val_2x": a2, "val_4x": a4, "val_8x": None,
                "ood_drop_4x": round(a4 - a1, 4),
                "q15_metric": q15, "w8a8_metric": None, "w4a4_metric": w4_4x,
            },
            physics_audit={
                "remedy": rname,
                "lam_min_floor": cfg["lam_min"],
                "ewald_drop_p": cfg["ewald_drop_p"],
                "var_gap": cfg["var_gap"],
                "learned_lam_range": [lam_min_learned, lam_max_learned],
            },
            extra={"sm89_projection": project_rtx4060_tok_s("fast_50_25_25")},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp11_mqar_{rname}_s{seed}.json"))
        summary[rname] = {
            "params": n_p, "acc_1x": a1, "acc_2x": a2, "acc_4x": a4, "w4a4_4x": w4_4x,
            "learned_lam_range": [lam_min_learned, lam_max_learned], "wall_s": wall,
        }
        print(
            f"  [{rname:22s} | {wall:5.1f}s] 1x={a1*100:5.1f}% | 2x={a2*100:5.1f}% | "
            f"4x={a4*100:5.1f}% | W4A4(4x)={w4_4x*100:5.1f}% | lam=[{lam_min_learned:.2f},{lam_max_learned:.2f}]",
            flush=True,
        )
    return summary


def run_bytelm_remedy(steps: int, seed: int, out_dir: str, rnames: List[str]) -> Dict[str, Any]:
    print("\n================ EXP 11B: VERIFYING REMEDIES ON 160K BYTE-LM (`fast_50_25_25`) ================", flush=True)
    data_path = "/home/antigravity/spinor-lab/data/tinyshakespeare.txt"
    with open(data_path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    split = int(0.9 * len(raw))
    tr_data, va_data = raw[:split], raw[split:]

    def _sample_chunks(arr: np.ndarray, n: int, L: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        starts = rng.integers(0, len(arr) - L - 1, size=n)
        x = np.stack([arr[s : s + L] for s in starts], axis=0)
        y = np.stack([arr[s + 1 : s + L + 1] for s in starts], axis=0)
        return torch.from_numpy(x), torch.from_numpy(y)

    eval_rng = np.random.default_rng(999)
    va1_x, va1_y = _sample_chunks(va_data, 24, 128, eval_rng)
    va2_x, va2_y = _sample_chunks(va_data, 16, 256, eval_rng)
    va4_x, va4_y = _sample_chunks(va_data, 8, 512, eval_rng)

    def _eval_bpb(m: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
        m.eval()
        with torch.no_grad():
            logits = m(x, K=4)["logits"]
            return float(F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)).item() / math.log(2.0))

    summary: Dict[str, Any] = {}
    for rname in rnames:
        cfg = REMEDIES[rname]
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = build_matched_schedule_model("fast_50_25_25", vocab_size=256, num_classes=256, n_heads=32, target_params=160000, K=4)
        patch_model_with_remedy(model, lam_min=cfg["lam_min"], ewald_drop_p=cfg["ewald_drop_p"])
        n_p, _ = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        warmup = max(25, steps // 12)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            xb, yb = _sample_chunks(tr_data, 16, 128, rng)
            K_step = int(rng.integers(3, 7))
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
                1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
            )
            for g in opt.param_groups:
                g["lr"] = 3.5e-3 * lr_s
            out = model(xb, K=K_step)
            loss = F.cross_entropy(out["logits"].reshape(-1, 256), yb.reshape(-1)) + 0.03 * out["rho_term"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        b1 = round(_eval_bpb(model, va1_x, va1_y), 4)
        b2 = round(_eval_bpb(model, va2_x, va2_y), 4)
        b4 = round(_eval_bpb(model, va4_x, va4_y), 4)
        pt_w4 = round(evaluate_quantized_wXaX(model, lambda m: _eval_bpb(m, va1_x, va1_y), 4, 4), 4)
        pc_w4 = eval_quant_mode(model, lambda m: _eval_bpb(m, va1_x, va1_y), mode="per_ch_w4_per_tok_a4")["bpb"]
        q15 = round(_eval_bpb(quantize_weights_copy(model, 16), va1_x, va1_y), 4)

        rec = make_receipt_v2(
            sprint="round4_theory",
            experiment="exp11_bytelm_remedy",
            env="cloud_cpu",
            model=f"fast_50_25_25_{rname}",
            seed=seed,
            params_neural=n_p,
            train_seq_len=128,
            K_train=4,
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 16 * 128) / max(0.1, wall),
            metrics={
                "val_metric_name": "bpb",
                "val_1x": b1, "val_2x": b2, "val_4x": b4, "val_8x": None,
                "ood_drop_4x": round(b4 - b1, 4),
                "q15_metric": q15, "w8a8_metric": None, "w4a4_metric": pt_w4,
            },
            physics_audit={
                "remedy": rname,
                "lam_min_floor": cfg["lam_min"],
                "ewald_drop_p": cfg["ewald_drop_p"],
                "per_ch_per_tok_w4a4": pc_w4,
            },
            extra={"sm89_projection": project_rtx4060_tok_s("fast_50_25_25")},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp11_bytelm_{rname}_s{seed}.json"))
        summary[rname] = {
            "params": n_p, "bpb_1x": b1, "bpb_2x": b2, "bpb_4x": b4,
            "pt_w4a4_1x": pt_w4, "pc_ptk_w4a4_1x": pc_w4, "wall_s": wall,
        }
        print(
            f"  [{rname:22s} | {wall:5.1f}s] 1x={b1:.3f} | 2x={b2:.3f} | 4x={b4:.3f} | "
            f"PT-W4={pt_w4:.3f}({pt_w4-b1:+.3f}) | PC/PTk={pc_w4:.3f}({pc_w4-b1:+.3f})",
            flush=True,
        )
    return summary


def run_s3_remedy(steps: int, seed: int, out_dir: str, rnames: List[str]) -> Dict[str, Any]:
    print("\n================ EXP 11C: VERIFYING REMEDIES ON NON-ABELIAN S_3 (`fast_50_25_25`, 46K) ================", flush=True)
    eval_rng = np.random.default_rng(777)
    va16_x, va16_y = generate_s3_batch(256, 16, eval_rng)
    va32_x, va32_y = generate_s3_batch(256, 32, eval_rng)
    va64_x, va64_y = generate_s3_batch(192, 64, eval_rng)

    def _eval_acc(m: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
        m.eval()
        with torch.no_grad():
            return float((m(x, K=4)["logits"].argmax(dim=-1) == y).float().mean().item())

    summary: Dict[str, Any] = {}
    for rname in rnames:
        cfg = REMEDIES[rname]
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = build_matched_schedule_model("fast_50_25_25", vocab_size=6, num_classes=6, n_heads=16, target_params=46000, K=4)
        patch_model_with_remedy(model, lam_min=cfg["lam_min"], ewald_drop_p=cfg["ewald_drop_p"])
        n_p, _ = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
        warmup = max(25, steps // 12)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            xb, yb = generate_s3_batch(48, 16, rng)
            K_step = int(rng.integers(3, 7))
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
                1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
            )
            for g in opt.param_groups:
                g["lr"] = 4e-3 * lr_s
            out = model(xb, K=K_step)
            loss = F.cross_entropy(out["logits"].reshape(-1, 6), yb.reshape(-1)) + 0.03 * out["rho_term"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        a1 = round(_eval_acc(model, va16_x, va16_y), 4)
        a2 = round(_eval_acc(model, va32_x, va32_y), 4)
        a4 = round(_eval_acc(model, va64_x, va64_y), 4)
        w4_4x = round(evaluate_quantized_wXaX(model, lambda m: _eval_acc(m, va64_x, va64_y), 4, 4), 4)
        q15 = round(_eval_acc(quantize_weights_copy(model, 16), va64_x, va64_y), 4)

        rec = make_receipt_v2(
            sprint="round4_theory",
            experiment="exp11_s3_remedy",
            env="cloud_cpu",
            model=f"fast_50_25_25_{rname}",
            seed=seed,
            params_neural=n_p,
            train_seq_len=16,
            K_train=4,
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 48 * 16) / max(0.1, wall),
            metrics={
                "val_metric_name": "accuracy",
                "val_1x": a1, "val_2x": a2, "val_4x": a4, "val_8x": None,
                "ood_drop_4x": round(a4 - a1, 4),
                "q15_metric": q15, "w8a8_metric": None, "w4a4_metric": w4_4x,
            },
            physics_audit={"remedy": rname, "lam_min_floor": cfg["lam_min"], "ewald_drop_p": cfg["ewald_drop_p"]},
            extra={"sm89_projection": project_rtx4060_tok_s("fast_50_25_25")},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp11_s3_{rname}_s{seed}.json"))
        summary[rname] = {"params": n_p, "acc_1x": a1, "acc_2x": a2, "acc_4x": a4, "w4a4_4x": w4_4x, "wall_s": wall}
        print(
            f"  [{rname:22s} | {wall:5.1f}s] 1x={a1*100:5.1f}% | 2x={a2*100:5.1f}% | "
            f"4x={a4*100:5.1f}% | W4A4(4x)={w4_4x*100:5.1f}%",
            flush=True,
        )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mqar", "bytelm", "s3"], required=True)
    parser.add_argument("--remedies", type=str, default="ewald_drop_25,scale_sep_ewald,scale_sep_plus_drop20,var_gap_plus_scale_sep")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rnames = [r.strip() for r in args.remedies.split(",") if r.strip()]
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round4")
    os.makedirs(out_dir, exist_ok=True)
    spath = os.path.join(out_dir, "exp11_summary.json")
    full = json.load(open(spath)) if os.path.exists(spath) else {}

    if args.mode == "mqar":
        full.setdefault("mqar_4q", {}).update(run_mqar_remedies(args.steps or 380, args.seed, out_dir, rnames))
    elif args.mode == "bytelm":
        full.setdefault("bytelm_160k", {}).update(run_bytelm_remedy(args.steps or 200, args.seed, out_dir, rnames))
    elif args.mode == "s3":
        full.setdefault("s3_group", {}).update(run_s3_remedy(args.steps or 450, args.seed, out_dir, rnames))

    with open(spath, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)
    print(f"\n[SAVED] Exp 11 summary -> {spath}", flush=True)


if __name__ == "__main__":
    main()
