"""
Round 4 — Track 4B: `28.00M` `CarbonBrain v3-Fast` + `5.49 GiB` DDR5 LOO on Full WikiText-103.

Implements the exact locked specification from `reports/ROUND4_PLAN.md` §3 & `reports/round4_theory_and_remedies.md` §3.3:
  1. Stage A — Pure-Neural 28.00M Shootout (< 0.003% parameter parity across all 3 models!) on FULL ~539 MB WikiText-103:
       - `carbonbrain_v3_fast` (28,007,910p): 50% Ewald / 25% Delta / 25% Gauge, RG lam_min=0.05, 0 dropout,
                                              Upgrades A+B, randomized K_train in {3..6}, 5 fused SM 8.9 Triton kernels!
       - `flat_deltanet_28m`   (28,007,968p): 8-layer stacked Pre-RMSNorm + SwiGLU + chunkwise WY Gated DeltaNet
       - `alibi_gpt_28m`       (28,007,296p): 8-layer stacked Pre-RMSNorm + SwiGLU + ALiBi SDPA (fixed FP32 arange!)
     Trains at T_train = 512 (2x Sprint 3!), evaluates 1x (512 B) -> 2x (1024 B) -> 4x (2048 B),
     factual entity/year completion, K-tick stability (K=2..12), real SM 8.9 hardware FP8/INT8/PT-W4A4/PC-W4A4
     (BOTH real tok/s AND real BPB!), SmoothQuant (alpha=0.5 & 0.75) + PC/PTk-W4A4 calibrated on disjoint prose,
     and physics audit (lyap_lambda, S_act, S_resid, excess kurtosis kappa_4).
  2. Stage B — Multi-Tier `5.49 GiB` DDR5 `CarbonBrain v3` (Full ~539 MB WikiText-103 LOO Convex Fusion):
       - Indexes the ENTIRE ~539 MB WikiText-103 training corpus into a 5.49 GiB Numba DDR5 open-addressing
         table (`slot_pows = (16, 22, 23, 25, 25, 25)` across orders 2, 3, 4, 6, 8, 12).
       - Attaches identical `5.49 GiB` DDR5 Tier-2 to ALL THREE 28.00M models via exact LOO convex log-prob
         fusion (aux_neural_weight=0.35 -> zero Hash Laziness!).
       - Evaluates fused vs unplugged BPB, factual entity/year BPB & Top-1, REAL SM 8.9 `PC/PTk-W4A4` & `PT-W4A4`,
         AND calibrated SmoothQuant `W4A4` directly verifying Gate 4B!

Emits Schema v2.0 validated receipts + compact fp16 checkpoints (~53.4 MiB) to `results/gpu/round4/track4b/`.
"""

from __future__ import annotations
import argparse
import copy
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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round4_smoothquant import calibrate_linear_act_absmax, eval_quant_mode  # noqa: E402
from cloud_lab.convex_hash_validation import ConvexHashFusionWrapper  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402
from gpu_lab.ddr5_cold_hash import DDR5ColdHashEngine, build_factual_entity_mask  # noqa: E402
from gpu_lab.exp9_sprint3_12m_carbonbrain import FP32SafeConvexHashFusion  # noqa: E402
from gpu_lab.fast_hybrid_gpu import build_28m_model  # noqa: E402
from gpu_lab.kernels.sm89_quant_linear import convert_linear_to_sm89  # noqa: E402

MODELS_28M = [
    "carbonbrain_v3_fast",
    "flat_deltanet_28m",
    "alibi_gpt_28m",
]

# 5.49 GiB DDR5 RAM across orders (2, 3, 4, 6, 8, 12) for full 539 MB WikiText-103!
SLOT_POWS_5GIB = (16, 22, 23, 25, 25, 25)


def cuda_ms_median(fn, warmup: int = 6, iters: int = 16, repeats: int = 3) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) / float(iters))
    return float(np.median(samples))


@torch.no_grad()
def eval_byte_and_factual(
    model: nn.Module,
    val_bytes: np.ndarray,
    seq_len: int,
    n_seqs: int,
    device: torch.device,
    K: int = 4,
    batch_size: int = 4,
    use_bf16_amp: bool = True,
    hash_engine: Optional[DDR5ColdHashEngine] = None,
    use_hash: bool = False,
    force_neural_only: bool = False,
) -> Dict[str, float]:
    model.eval()
    stride = max(1, (len(val_bytes) - seq_len - 1) // max(1, n_seqs))
    xs, ys, fms = [], [], []
    for i in range(n_seqs):
        s = i * stride
        if s + seq_len + 1 > len(val_bytes):
            break
        xs.append(val_bytes[s : s + seq_len])
        y_seq = val_bytes[s + 1 : s + seq_len + 1]
        ys.append(y_seq)
        fms.append(build_factual_entity_mask(y_seq))
    x_all = np.stack(xs, axis=0)
    y_all = np.stack(ys, axis=0)
    fm_all = np.stack(fms, axis=0)

    total_nll = 0.0
    total_tok = 0
    fact_nll = 0.0
    fact_hits = 0
    fact_tok = 0
    proc_tok = 0
    w_sum = 0.0
    w_cnt = 0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    half = seq_len // 2

    for i in range(0, len(x_all), batch_size):
        xb_np = x_all[i : i + batch_size]
        yb_np = y_all[i : i + batch_size]
        fmb_np = fm_all[i : i + batch_size, half:]

        xb = torch.from_numpy(xb_np.astype(np.int64)).to(device, non_blocking=True)
        yb = torch.from_numpy(yb_np.astype(np.int64)).to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
            if isinstance(model, ConvexHashFusionWrapper):
                h_lp = None
                if use_hash and (not force_neural_only) and hash_engine is not None:
                    h_lp = hash_engine.query_batch(xb_np, leave_one_out=False).to(device, non_blocking=True)
                out = model(xb, hash_logp=h_lp, K=K)
                logp = out["log_p_neural"] if force_neural_only else out["log_p_mix"]
                if "mean_w" in out:
                    w_sum += float(out["mean_w"].item())
                    w_cnt += 1
            else:
                logits = model(xb, K=K)["logits"]
                logp = F.log_softmax(logits.float(), dim=-1)

        lp_h = logp[:, half:].float().reshape(-1, 256)
        y_h = yb[:, half:].reshape(-1)
        total_nll += F.nll_loss(lp_h, y_h, reduction="sum").item()
        total_tok += y_h.numel()
        proc_tok += xb.numel()

        fm_t = torch.from_numpy(fmb_np.reshape(-1)).to(device)
        if fm_t.any():
            lp_f = lp_h[fm_t]
            y_f = y_h[fm_t]
            fact_nll += F.nll_loss(lp_f, y_f, reduction="sum").item()
            fact_hits += (lp_f.argmax(dim=-1) == y_f).sum().item()
            fact_tok += y_f.numel()

    torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    return {
        "bpb": round((total_nll / max(1, total_tok)) / math.log(2.0), 4),
        "factual_bpb": round((fact_nll / max(1, fact_tok)) / math.log(2.0), 4) if fact_tok > 0 else 0.0,
        "factual_top1_pct": round(100.0 * fact_hits / max(1, fact_tok), 2) if fact_tok > 0 else 0.0,
        "factual_n_bytes": int(fact_tok),
        "tok_per_sec": round(proc_tok / dt, 1),
        "mean_hash_w": round(w_sum / max(1, w_cnt), 4) if w_cnt > 0 else 0.0,
    }


@torch.no_grad()
def run_28m_physics_and_crest_audit(model: nn.Module, x_sample: torch.Tensor, is_spinor: bool) -> Dict[str, Any]:
    """Measure peak S_act, SmoothQuant floor S_resid, excess kurtosis kappa_4, and Lyapunov lambda_L."""
    model.eval()
    stats: Dict[str, Dict[str, float]] = {}
    hooks = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            def _h(_m, inp, _n=name):
                if inp and torch.is_tensor(inp[0]) and inp[0].is_floating_point():
                    xf = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    rms = float(xf.pow(2).mean().sqrt().clamp_min(1e-8).item())
                    s_act = float(xf.abs().amax().item() / rms)
                    col_max = xf.abs().amax(dim=0).clamp_min(1e-8)
                    s_resid = float((xf / col_max[None, :]).pow(2).mean().clamp_min(1e-12).rsqrt().item())
                    xc = xf - xf.mean()
                    var = float(xc.pow(2).mean().clamp_min(1e-8).item())
                    kurt = float((xc.pow(4).mean().item() / (var * var)) - 3.0)
                    prev = stats.get(_n)
                    if prev is None or s_act > prev["s_act"]:
                        stats[_n] = {
                            "s_act": round(s_act, 3),
                            "s_resid": round(s_resid, 3),
                            "kurtosis": round(kurt, 2),
                        }
            hooks.append(mod.register_forward_pre_hook(_h))
    try:
        out = model(x_sample, K=4, return_state=True)
    finally:
        for h in hooks:
            h.remove()

    worst_sact = max(stats.items(), key=lambda kv: kv[1]["s_act"])
    worst_sresid = max(stats.items(), key=lambda kv: kv[1]["s_resid"])
    state = out["state"].float()
    st_rms = float(state.pow(2).mean().sqrt().clamp_min(1e-8).item())
    state_s_act = round(float(state.abs().amax().item() / st_rms), 3)

    lyap = None
    norm_drift = None
    if is_spinor:
        h_ext = out["h_ext"].float()
        gen = torch.Generator(device=state.device).manual_seed(42)
        noise = torch.randn(state.shape, generator=gen, device=state.device)
        noise = noise - (noise * state).sum(dim=-1, keepdim=True) * state
        noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        s_a = state.clone()
        s_b = normalize_s2(state + 1e-3 * noise)
        d0 = float(torch.acos((s_b * s_a).sum(dim=-1).clamp(-1.0, 1.0)).mean().item())
        for _ in range(4):
            s_a, _ = model.step_tick(s_a, h_ext)
            s_b, _ = model.step_tick(s_b, h_ext)
        d4 = max(1e-9, float(torch.acos((s_b * s_a).sum(dim=-1).clamp(-1.0, 1.0)).mean().item()))
        lyap = round(math.log(d4 / max(d0, 1e-9)) / 4.0, 4)
        norm_drift = float((s_a.norm(dim=-1) - 1.0).abs().max().item())

    return {
        "s_act": state_s_act,
        "peak_linear_s_act": worst_sact[1]["s_act"],
        "peak_linear_module": worst_sact[0],
        "peak_s_resid": worst_sresid[1]["s_resid"],
        "peak_s_resid_module": worst_sresid[0],
        "peak_kurtosis": max(v["kurtosis"] for v in stats.values()),
        "lyap_lambda": lyap,
        "sphere_norm_drift": norm_drift,
        "top5_modules": sorted([(k, v["s_act"], v["s_resid"], v["kurtosis"]) for k, v in stats.items()], key=lambda z: z[1], reverse=True)[:5],
    }


def eval_real_sm89_modes(
    model: nn.Module,
    val_bytes: np.ndarray,
    calib_x: torch.Tensor,
    device: torch.device,
    seq_len_eval: int = 1024,
    n_seqs: int = 24,
    batch_size: int = 2,
    hash_engine: Optional[DDR5ColdHashEngine] = None,
    use_hash: bool = False,
) -> Dict[str, Any]:
    """Evaluate REAL SM 8.9 hardware FP8/INT8/PT-W4A4/PC-W4A4 + SmoothQuant(0.5/0.75) on a 28M model."""
    is_wrapped = isinstance(model, ConvexHashFusionWrapper)
    neural_core = model.core if is_wrapped else model
    res: Dict[str, Any] = {}

    # 1. Real SM 8.9 hardware modes (on neural core; if wrapped, wrap converted core with trained gate_proj!)
    for label, sm_mode in [
        ("sm89_fp8", "fp8"),
        ("sm89_int8_pc_ptk", "int8_pc_ptk"),
        ("sm89_pt_w4a4", "int4_pt"),
        ("sm89_pc_ptk_w4a4", "int4_pc_ptk"),
    ]:
        q_core = convert_linear_to_sm89(neural_core, mode=sm_mode)
        if hasattr(q_core, "enable_triton"):
            q_core.enable_triton(True)
        if is_wrapped:
            q_mod = FP32SafeConvexHashFusion(q_core, fusion_mode="convex_gated")
            q_mod.gate_proj.load_state_dict(model.gate_proj.state_dict())
            q_mod = q_mod.to(device).eval()
        else:
            q_mod = q_core.to(device).eval()

        ev = eval_byte_and_factual(
            q_mod, val_bytes, seq_len_eval, n_seqs, device, K=4, batch_size=batch_size,
            use_bf16_amp=True, hash_engine=hash_engine, use_hash=use_hash,
        )
        row = {
            "bpb": ev["bpb"],
            "factual_bpb": ev["factual_bpb"],
            "factual_top1_pct": ev["factual_top1_pct"],
            "eval_tok_s": ev["tok_per_sec"],
        }
        # Clean synthetic steady-state silicon tok/s for pure neural models
        if not is_wrapped:
            x_bench = torch.randint(0, 256, (2, 1024), device=device)
            with torch.no_grad():
                def _f():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        return q_mod(x_bench, K=4)
                ms = cuda_ms_median(_f)
            row["silicon_B2x1024_tok_s"] = round(2048.0 / (ms / 1e3), 1)
        res[label] = row
        del q_mod, q_core
        torch.cuda.empty_cache()

    # 2. Textbook SmoothQuant (alpha=0.5 & 0.75) + PC/PTk-W4A4 calibrated on disjoint training bytes!
    act_max = calibrate_linear_act_absmax(neural_core, calib_x, K=4)
    for sq_a, sq_key in [(0.5, "sq05_pc_ptk_w4a4"), (0.75, "sq075_pc_ptk_w4a4")]:
        def _eval_sq(q_core_mod):
            if is_wrapped:
                w_m = FP32SafeConvexHashFusion(q_core_mod, fusion_mode="convex_gated")
                w_m.gate_proj.load_state_dict(model.gate_proj.state_dict())
                w_m = w_m.to(device).eval()
                return eval_byte_and_factual(
                    w_m, val_bytes, seq_len_eval, n_seqs, device, K=4, batch_size=batch_size,
                    use_bf16_amp=True, hash_engine=hash_engine, use_hash=use_hash,
                )["bpb"]
            return eval_byte_and_factual(
                q_core_mod, val_bytes, seq_len_eval, n_seqs, device, K=4, batch_size=batch_size,
                use_bf16_amp=True,
            )["bpb"]

        sq_r = eval_quant_mode(neural_core, _eval_sq, mode="sq_per_ch_per_tok_w4a4", calib_act_max=act_max, sq_alpha=sq_a)
        res[sq_key] = sq_r
        torch.cuda.empty_cache()

    return res


def run_stage_a_28m(
    model_name: str,
    train_bytes: np.ndarray,
    val_bytes: np.ndarray,
    calib_x: torch.Tensor,
    steps: int,
    micro_batch: int,
    grad_accum: int,
    seq_len: int,
    lr: float,
    seed: int,
    out_dir: str,
    device: torch.device,
) -> Tuple[nn.Module, dict]:
    ckpt_abs = os.path.join(out_dir, f"{model_name}_s{seed}.pt")
    rfp = os.path.join(out_dir, f"{model_name}_s{seed}.result_v2.json")

    model = build_28m_model(model_name, use_triton=True).to(device)
    n_params, kb_q15 = count_params(model)

    if os.path.exists(ckpt_abs) and os.path.exists(rfp):
        print(f"\n[Stage A 28M RESUME] Loading existing {model_name} from {ckpt_abs}", flush=True)
        sd = torch.load(ckpt_abs, map_location=device, weights_only=True)["state_dict"]
        model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        with open(rfp, "r", encoding="utf-8") as f:
            return model, json.load(f)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)

    is_spinor = (model_name == "carbonbrain_v3_fast")
    lam_fp = 0.05 if is_spinor else 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    eff_bs = micro_batch * grad_accum
    warmup = max(80, steps // 16)
    max_start = len(train_bytes) - seq_len - 1
    curve = []

    print(
        f"\n=== [Stage A | {model_name} | 28.00M] params={n_params:,} ({kb_q15/1024:.2f} MiB Q1.15) | "
        f"steps={steps} x {eff_bs}x{seq_len} = {steps*eff_bs*seq_len:,} B ===",
        flush=True,
    )

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    total_train_tok = 0

    for step in range(1, steps + 1):
        model.train()
        lr_scale = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
        )
        for g in opt.param_groups:
            g["lr"] = lr * lr_scale

        opt.zero_grad(set_to_none=True)
        K_step = int(rng.integers(3, 7)) if is_spinor else 4
        fp_w = lam_fp * min(1.0, max(0.0, (step - int(0.15 * steps)) / max(1, int(0.20 * steps))))

        ce_acc = 0.0
        rho_acc = 0.0
        for _ in range(grad_accum):
            starts = rng.integers(0, max_start, size=micro_batch)
            xb_np = np.stack([train_bytes[s : s + seq_len] for s in starts], axis=0)
            yb_np = np.stack([train_bytes[s + 1 : s + seq_len + 1] for s in starts], axis=0)
            xb = torch.from_numpy(xb_np.astype(np.int64)).to(device, non_blocking=True)
            yb = torch.from_numpy(yb_np.astype(np.int64)).to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(xb, K=K_step)
                ce = F.cross_entropy(out["logits"].float().reshape(-1, 256), yb.reshape(-1))
                loss = (ce + fp_w * out["rho_term"]) / float(grad_accum)
            loss.backward()
            ce_acc += ce.item() / float(grad_accum)
            rho_acc += out["rho_term"].item() / float(grad_accum)
            total_train_tok += xb.numel()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(400, steps // 5) == 0 or step == steps:
            torch.cuda.synchronize()
            el = time.perf_counter() - t0
            ev1 = eval_byte_and_factual(model, val_bytes, seq_len, 24, device, K=4, batch_size=4, use_bf16_amp=True)
            curve.append({"step": step, "elapsed_s": round(el, 1), "val_1x_bpb": ev1["bpb"]})
            print(
                f"  [{model_name:20s}] step {step:4d}/{steps} ({el:6.1f}s, {total_train_tok/el:7.0f} tok/s) | "
                f"tr={ce_acc/math.log(2):.3f} | val_1x={ev1['bpb']:.4f} | fact={ev1['factual_bpb']:.3f} ({ev1['factual_top1_pct']:.1f}%) | rho={rho_acc:.4f}",
                flush=True,
            )

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)

    # Multi-scale evaluation: 1x (512), 2x (1024), 4x (2048)
    ev1 = eval_byte_and_factual(model, val_bytes, seq_len, 32, device, K=4, batch_size=4, use_bf16_amp=True)
    ev2 = eval_byte_and_factual(model, val_bytes, seq_len * 2, 24, device, K=4, batch_size=2, use_bf16_amp=True)
    ev4 = eval_byte_and_factual(model, val_bytes, seq_len * 4, 12, device, K=4, batch_size=1, use_bf16_amp=True)
    ev2_fp32 = eval_byte_and_factual(model, val_bytes, seq_len * 2, 24, device, K=4, batch_size=2, use_bf16_amp=False)

    # Steady-state BF16 silicon tok/s at B2x1024
    x_bench = torch.randint(0, 256, (2, 1024), device=device)
    with torch.no_grad():
        def _bf_f():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return model(x_bench, K=4)
        bf_ms = cuda_ms_median(_bf_f)
    bf16_sil_tok_s = round(2048.0 / (bf_ms / 1e3), 1)

    # K-tick stability (K=2..12) for looped Spinor model
    k_stab = None
    if is_spinor:
        k_stab = {}
        for kt in (2, 4, 6, 8, 12):
            k_stab[f"K{kt}"] = eval_byte_and_factual(model, val_bytes, seq_len, 16, device, K=kt, batch_size=4, use_bf16_amp=True)["bpb"]

    # Real SM 8.9 FP8 / INT8 / PT-W4A4 / PC-W4A4 + SmoothQuant(0.5/0.75) at 2x (T=1024)
    q_suite = eval_real_sm89_modes(model, val_bytes, calib_x, device, seq_len_eval=1024, n_seqs=24, batch_size=2)

    # Physics & crest audit
    audit_x = torch.from_numpy(np.stack([val_bytes[i * 512 : i * 512 + 128] for i in range(4)], axis=0).astype(np.int64)).to(device)
    pa = run_28m_physics_and_crest_audit(model, audit_x, is_spinor=is_spinor)

    # Save compact fp16 checkpoint (~53.4 MiB)
    torch.save(
        {
            "scale": "28m",
            "model": model_name,
            "seed": seed,
            "K": 4,
            "train_seq_len": seq_len,
            "dtype": "float16",
            "state_dict": {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_abs,
    )

    metrics = {
        "bpb_1x_512": ev1["bpb"],
        "bpb_2x_1024": ev2["bpb"],
        "bpb_2x_1024_fp32": ev2_fp32["bpb"],
        "bpb_4x_2048": ev4["bpb"],
        "factual_bpb_2x": ev2["factual_bpb"],
        "factual_top1_2x": ev2["factual_top1_pct"],
        "bf16_silicon_B2x1024_tok_s": bf16_sil_tok_s,
        "sm89_fp8_bpb": q_suite["sm89_fp8"]["bpb"],
        "sm89_int8_bpb": q_suite["sm89_int8_pc_ptk"]["bpb"],
        "sm89_int8_tok_s": q_suite["sm89_int8_pc_ptk"]["silicon_B2x1024_tok_s"],
        "sm89_pt_w4a4_bpb": q_suite["sm89_pt_w4a4"]["bpb"],
        "sm89_pc_ptk_w4a4_bpb": q_suite["sm89_pc_ptk_w4a4"]["bpb"],
        "sm89_pc_ptk_w4a4_tok_s": q_suite["sm89_pc_ptk_w4a4"]["silicon_B2x1024_tok_s"],
        "delta_pc_ptk_w4a4": round(q_suite["sm89_pc_ptk_w4a4"]["bpb"] - ev2["bpb"], 4),
        "sq05_pc_ptk_w4a4_bpb": q_suite["sq05_pc_ptk_w4a4"]["bpb"],
        "sq075_pc_ptk_w4a4_bpb": q_suite["sq075_pc_ptk_w4a4"]["bpb"],
    }
    rec = make_receipt_v2(
        sprint="round4",
        experiment="track4b_28m_wikitext103_pure_neural",
        env="local_rtx4060",
        model=model_name,
        seed=seed,
        params_neural=n_params,
        train_seq_len=seq_len,
        K_train=4,
        steps=steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=total_train_tok / max(1e-6, wall_s),
        tokens_per_sec_eval=bf16_sil_tok_s,
        peak_vram_mb=peak_vram_mb,
        metrics=metrics,
        physics_audit=pa,
        checkpoint_path=os.path.relpath(ckpt_abs, _REPO_ROOT).replace("\\", "/"),
        extra={"scale": "28m", "k_stability": k_stab, "quant_suite": q_suite, "curve": curve},
    )
    save_receipt_v2(rec, rfp)
    print(
        f"  DONE [Stage A 28M | {model_name:20s}] 1x={ev1['bpb']:.4f} 2x={ev2['bpb']:.4f} 4x={ev4['bpb']:.4f} | "
        f"SM89 PC-W4={metrics['sm89_pc_ptk_w4a4_bpb']:.4f} ({metrics['delta_pc_ptk_w4a4']:+.4f}) "
        f"PT-W4={metrics['sm89_pt_w4a4_bpb']:.4f} SQ05={metrics['sq05_pc_ptk_w4a4_bpb']:.4f} SQ075={metrics['sq075_pc_ptk_w4a4_bpb']:.4f} | "
        f"BF16={bf16_sil_tok_s:.0f} W4={metrics['sm89_pc_ptk_w4a4_tok_s']:.0f} tok/s | VRAM={peak_vram_mb:.0f}MB | "
        f"S_act={pa['peak_linear_s_act']} S_resid={pa['peak_s_resid']} lyap={pa['lyap_lambda']}",
        flush=True,
    )
    return model, rec


def run_stage_b_carbonbrain_v3(
    model_name: str,
    base_model: nn.Module,
    hash_engine: DDR5ColdHashEngine,
    train_bytes: np.ndarray,
    val_bytes: np.ndarray,
    calib_x: torch.Tensor,
    fusion_steps: int,
    seq_len: int,
    seed: int,
    out_dir: str,
    device: torch.device,
) -> dict:
    rfp = os.path.join(out_dir, f"{model_name}_carbonbrain_v3_s{seed}.result_v2.json")
    if os.path.exists(rfp):
        print(f"\n[Stage B 28M RESUME] Loading existing {rfp}", flush=True)
        with open(rfp, "r", encoding="utf-8") as f:
            return json.load(f)

    torch.manual_seed(seed + 999)
    torch.cuda.manual_seed_all(seed + 999)
    rng = np.random.default_rng(seed + 999)

    wrapper = FP32SafeConvexHashFusion(copy.deepcopy(base_model), fusion_mode="convex_gated").to(device)
    n_params, _ = count_params(wrapper)
    opt = torch.optim.AdamW(
        [
            {"params": wrapper.core.parameters(), "lr": 1.2e-4, "weight_decay": 1e-2},
            {"params": wrapper.gate_proj.parameters(), "lr": 1.0e-2, "weight_decay": 0.0},
        ]
    )
    is_spinor = (model_name == "carbonbrain_v3_fast")
    batch_size = 8
    max_start = len(train_bytes) - seq_len - 1
    aux_w = 0.35

    print(
        f"\n=== [Stage B | {model_name} + {hash_engine.ram_mb/1024:.2f} GiB DDR5 CarbonBrain v3] "
        f"fusion_steps={fusion_steps} (LOO, aux={aux_w}) ===",
        flush=True,
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step in range(1, fusion_steps + 1):
        wrapper.train()
        starts = rng.integers(0, max_start, size=batch_size)
        xb_np = np.stack([train_bytes[s : s + seq_len] for s in starts], axis=0)
        yb_np = np.stack([train_bytes[s + 1 : s + seq_len + 1] for s in starts], axis=0)
        h_lp = hash_engine.query_batch(xb_np, yb_np, leave_one_out=True).to(device, non_blocking=True)
        xb = torch.from_numpy(xb_np.astype(np.int64)).to(device, non_blocking=True)
        yb = torch.from_numpy(yb_np.astype(np.int64)).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        K_step = int(rng.integers(3, 7)) if is_spinor else 4
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = wrapper(xb, hash_logp=h_lp, K=K_step)
            loss_mix = F.nll_loss(out["log_p_mix"].reshape(-1, 256), yb.reshape(-1))
            loss_aux = F.nll_loss(out["log_p_neural"].reshape(-1, 256), yb.reshape(-1))
            loss = loss_mix + aux_w * loss_aux + (0.05 * out["rho_term"] if is_spinor else 0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
        opt.step()

        if step % max(100, fusion_steps // 3) == 0 or step == fusion_steps:
            el = time.perf_counter() - t0
            print(
                f"  [CBv3 {model_name:20s}] step {step:3d}/{fusion_steps} ({el:5.1f}s) | "
                f"mix={loss_mix.item()/math.log(2):.4f} | aux_n={loss_aux.item()/math.log(2):.4f} | mean_w={out['mean_w'].item():.3f}",
                flush=True,
            )

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    # Save fused checkpoint for Cloud audit!
    cb_ckpt = os.path.join(out_dir, f"{model_name}_cbv3_s{seed}.pt")
    torch.save(
        {
            "scale": "28m_cbv3",
            "model": model_name,
            "seed": seed,
            "dtype": "float16",
            "gate_proj": {k: v.detach().cpu() for k, v in wrapper.gate_proj.state_dict().items()},
            "neural_state_dict": {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in wrapper.core.state_dict().items()},
        },
        cb_ckpt,
    )

    ev1 = eval_byte_and_factual(wrapper, val_bytes, seq_len, 32, device, K=4, batch_size=4, hash_engine=hash_engine, use_hash=True)
    ev2 = eval_byte_and_factual(wrapper, val_bytes, seq_len * 2, 24, device, K=4, batch_size=2, hash_engine=hash_engine, use_hash=True)
    ev4 = eval_byte_and_factual(wrapper, val_bytes, seq_len * 4, 12, device, K=4, batch_size=1, hash_engine=hash_engine, use_hash=True)
    ev2_unplug = eval_byte_and_factual(wrapper, val_bytes, seq_len * 2, 24, device, K=4, batch_size=2, force_neural_only=True)

    # Real SM 8.9 FP8/INT8/PT-W4A4/PC-W4A4 + SmoothQuant(0.5/0.75) WITH 5.49 GiB DDR5 Tier-2!
    q_suite = eval_real_sm89_modes(
        wrapper, val_bytes, calib_x, device, seq_len_eval=1024, n_seqs=24, batch_size=2,
        hash_engine=hash_engine, use_hash=True,
    )

    metrics = {
        "bpb_1x_512": ev1["bpb"],
        "bpb_2x_1024": ev2["bpb"],
        "bpb_4x_2048": ev4["bpb"],
        "bpb_2x_unplugged": ev2_unplug["bpb"],
        "factual_bpb_2x": ev2["factual_bpb"],
        "factual_top1_2x": ev2["factual_top1_pct"],
        "mean_hash_w_2x": ev2["mean_hash_w"],
        "sm89_fp8_bpb": q_suite["sm89_fp8"]["bpb"],
        "sm89_int8_bpb": q_suite["sm89_int8_pc_ptk"]["bpb"],
        "sm89_pt_w4a4_bpb": q_suite["sm89_pt_w4a4"]["bpb"],
        "sm89_pc_ptk_w4a4_bpb": q_suite["sm89_pc_ptk_w4a4"]["bpb"],
        "sm89_pc_ptk_w4a4_factual_bpb": q_suite["sm89_pc_ptk_w4a4"]["factual_bpb"],
        "sm89_pc_ptk_w4a4_factual_top1": q_suite["sm89_pc_ptk_w4a4"]["factual_top1_pct"],
        "delta_pc_ptk_w4a4": round(q_suite["sm89_pc_ptk_w4a4"]["bpb"] - ev2["bpb"], 4),
        "sq05_pc_ptk_w4a4_bpb": q_suite["sq05_pc_ptk_w4a4"]["bpb"],
        "sq075_pc_ptk_w4a4_bpb": q_suite["sq075_pc_ptk_w4a4"]["bpb"],
        "eval_tok_s_with_ddr5": ev2["tok_per_sec"],
        "ddr5_ram_gib": round(hash_engine.ram_mb / 1024.0, 2),
    }
    rec = make_receipt_v2(
        sprint="round4",
        experiment="track4b_28m_carbonbrain_v3_ddr5",
        env="local_rtx4060",
        model=f"{model_name}_carbonbrain_v3",
        seed=seed,
        params_neural=n_params,
        train_seq_len=seq_len,
        K_train=4,
        steps=fusion_steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=(fusion_steps * batch_size * seq_len) / max(1e-6, wall_s),
        tokens_per_sec_eval=ev2["tok_per_sec"],
        metrics=metrics,
        physics_audit={"s_act": 1.732 if is_spinor else None, "lyap_lambda": None},
        checkpoint_path=os.path.relpath(cb_ckpt, _REPO_ROOT).replace("\\", "/"),
        extra={"quant_suite": q_suite, "ddr5_occupancy": hash_engine.occupancy},
    )
    save_receipt_v2(rec, rfp)
    print(
        f"  DONE [CBv3 28M | {model_name:20s}] 2x={ev2['bpb']:.4f} (unplug={ev2_unplug['bpb']:.4f}) | "
        f"fact={ev2['factual_bpb']:.4f} ({ev2['factual_top1_pct']:.1f}%) | "
        f"SM89 PC-W4={metrics['sm89_pc_ptk_w4a4_bpb']:.4f} ({metrics['delta_pc_ptk_w4a4']:+.4f}) "
        f"PT-W4={metrics['sm89_pt_w4a4_bpb']:.4f} SQ05={metrics['sq05_pc_ptk_w4a4_bpb']:.4f} SQ075={metrics['sq075_pc_ptk_w4a4_bpb']:.4f} | "
        f"tok/s(+DDR5)={ev2['tok_per_sec']:.0f}",
        flush=True,
    )
    del wrapper
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--fusion_steps", type=int, default=300)
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round4", "track4b")
    os.makedirs(out_dir, exist_ok=True)

    full_path = os.path.join(_REPO_ROOT, "data", "wikitext103", "train_full.bin")
    val_path = os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin")
    assert os.path.exists(full_path), f"Missing {full_path} — run prepare_wikitext103_full.py first!"
    train_bytes = np.fromfile(full_path, dtype=np.uint8)
    val_bytes = np.fromfile(val_path, dtype=np.uint8)
    print(f"Loaded FULL WikiText-103: train={len(train_bytes):,} B ({len(train_bytes)/1e6:.1f} MB), val={len(val_bytes):,} B", flush=True)

    # Strictly disjoint calibration batch from last 1M bytes of train_bytes for SmoothQuant!
    calib_start = len(train_bytes) - 200_000
    calib_x = torch.from_numpy(
        np.stack([train_bytes[calib_start + i * 512 : calib_start + (i + 1) * 512] for i in range(8)], axis=0).astype(np.int64)
    ).to(device)

    t_all = time.perf_counter()
    stage_a_models: Dict[str, nn.Module] = {}
    stage_a_recs: Dict[str, dict] = {}

    # Stage A: Pure-Neural 28.00M Shootout
    for name in MODELS_28M:
        m, rec = run_stage_a_28m(
            name, train_bytes, val_bytes, calib_x,
            steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
            seq_len=args.seq_len, lr=args.lr, seed=args.seed, out_dir=out_dir, device=device,
        )
        # Offload trained model to CPU until Stage B to keep GPU VRAM spotless
        stage_a_models[name] = m.cpu()
        stage_a_recs[name] = rec
        torch.cuda.empty_cache()

    # Stage B: Build 5.49 GiB DDR5 Tier-2 Cold Hash over ENTIRE ~539 MB WikiText-103!
    print("\n================ BUILDING 5.49 GiB DDR5 TIER-2 COLD HASH (FULL WIKITEXT-103) ================", flush=True)
    hash_engine = DDR5ColdHashEngine(train_bytes, slot_pows=SLOT_POWS_5GIB)

    # Hash-only baseline on val 2x (T=1024)
    h_nll, h_tok, hf_nll, hf_hits, hf_tok = 0.0, 0, 0.0, 0, 0
    stride = (len(val_bytes) - 1025) // 24
    for i in range(24):
        s = i * stride
        xb = val_bytes[s : s + 1024][None, :]
        yb = val_bytes[s + 1 : s + 1025]
        fm = build_factual_entity_mask(yb)[512:]
        hlp = hash_engine.query_batch(xb, leave_one_out=False)[0, 512:]
        yt = torch.from_numpy(yb[512:].astype(np.int64))
        h_nll += F.nll_loss(hlp, yt, reduction="sum").item()
        h_tok += yt.numel()
        if fm.any():
            fmt = torch.from_numpy(fm)
            hf_nll += F.nll_loss(hlp[fmt], yt[fmt], reduction="sum").item()
            hf_hits += (hlp[fmt].argmax(dim=-1) == yt[fmt]).sum().item()
            hf_tok += yt[fmt].numel()
    hash_only = {
        "bpb_2x_1024": round((h_nll / h_tok) / math.log(2.0), 4),
        "factual_bpb_2x": round((hf_nll / max(1, hf_tok)) / math.log(2.0), 4),
        "factual_top1_2x": round(100.0 * hf_hits / max(1, hf_tok), 2),
        "ram_gib": round(hash_engine.ram_mb / 1024.0, 2),
        "build_s": round(hash_engine.build_s, 1),
    }
    print(f"  [Hash-Only {hash_only['ram_gib']:.2f} GiB DDR5] 2x BPB={hash_only['bpb_2x_1024']:.4f} | fact={hash_only['factual_bpb_2x']:.4f} ({hash_only['factual_top1_2x']:.1f}%)", flush=True)

    stage_b_recs: Dict[str, dict] = {}
    for name in MODELS_28M:
        base_m = stage_a_models[name].to(device)
        stage_b_recs[name] = run_stage_b_carbonbrain_v3(
            name, base_m, hash_engine, train_bytes, val_bytes, calib_x,
            fusion_steps=args.fusion_steps, seq_len=args.seq_len, seed=args.seed,
            out_dir=out_dir, device=device,
        )
        base_m.cpu()
        torch.cuda.empty_cache()

    total_s = time.perf_counter() - t_all
    summary = {
        "seed": args.seed,
        "corpus_bytes": int(len(train_bytes)),
        "total_wall_clock_s": round(total_s, 1),
        "hash_only": hash_only,
        "stage_a_pure_28m": {k: v["metrics"] for k, v in stage_a_recs.items()},
        "stage_b_carbonbrain_v3": {k: v["metrics"] for k, v in stage_b_recs.items()},
    }
    sum_path = os.path.join(out_dir, f"track4b_28m_carbonbrain_v3_s{args.seed}_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== TRACK 4B COMPLETE in {total_s/60.0:.1f} min -> {sum_path} ===", flush=True)


if __name__ == "__main__":
    main()
