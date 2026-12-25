"""
Sprint 3 (Local PC) — 12.00M Raw Byte-LM Scaling Shootout + Multi-Tier DDR5 CarbonBrain v2.

Implements the complete Sprint 3 handoff from Cloud (`21da52d`):
  1. Stage A — Pure-Neural 12.00M Shootout (`< 0.12%` parameter parity) on 100M WikiText-103 raw bytes:
       - alibi_gpt_stacked     (12.01M, 4-layer Pre-RMSNorm + SwiGLU + ALiBi SDPA)
       - flat_deltanet_stacked (12.01M, 4-layer Pre-RMSNorm + SwiGLU + chunkwise WY Gated DeltaNet)
       - su2_ewald_v2          (12.00M, 3D (S^2)^H + Upgrade A tanh*tanh + Upgrade B f0_stripped)
       - su2_hybrid_v2         (12.00M, 3D (S^2)^H SU(2)+Hybrid + Upgrade A + Upgrade B, Torque-Gated)
     Uses randomized K_train in {3, 4, 5, 6} for looped SU(2) models (preventing K-tick drift!),
     exact FP32 1x->8x (256..2048 B) evaluation, K-tick stability (K=2,4,6,8), factual entity/year
     completion benchmark, per-module S_act crest profiling, and causal W4A16 / W16A4 / W4A4 audit.
  2. Stage B — Multi-Tier DDR5 CarbonBrain v2 (1.53 GiB Numba DDR5 Cold Hash + Cloud LOO Convex Fusion):
       - Attaches our 1.53 GiB DDR5 Tier-2 Cold Hash (orders 2,3,4,6,8,12 indexed on train_100m.bin)
         via Cloud's Sprint 0 confidence-gated convex log-prob mixture with exact LOO training queries
         and unburied auxiliary loss (eta=0.35) to guarantee zero Hash Laziness.
       - Measures held-out 1x->8x BPB (fused vs unplugged), factual named-entity & year completion
         BPB/Top-1 (hash-only vs neural-only vs CarbonBrain v2), zero-calibration 4-bit W4A4
         CarbonBrain v2, and real end-to-end tok/s including DDR5 hash lookup latency!

Emits Schema v2.0 validated receipts + compact fp16 checkpoints (~23 MiB each) to `results/gpu/sprint3/`.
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

from models import count_params  # noqa: E402
from cloud_lab.convex_hash_validation import ConvexHashFusionWrapper  # noqa: E402
from cloud_lab.receipt_v2 import (  # noqa: E402
    _sym_fake_quant,
    make_receipt_v2,
    quantize_weights_copy,
    run_physics_audit,
    save_receipt_v2,
)
from gpu_lab.ddr5_cold_hash import DDR5ColdHashEngine, build_factual_entity_mask  # noqa: E402
from gpu_lab.factory import build_gpu_fair_model, to_cloud_reference_copy  # noqa: E402


MODELS_12M = [
    "alibi_gpt_stacked",
    "flat_deltanet_stacked",
    "su2_ewald_v2",
    "su2_hybrid_v2",
]


# =============================================================================
# 1. Causal 4-Bit Quantization Evaluator (W4A16, W16A4, W8A8, W4A4) & Module S_act
# =============================================================================

@torch.no_grad()
def evaluate_causal_quant(
    model: nn.Module,
    eval_fn,
    w_bits: Optional[int],
    a_bits: Optional[int],
) -> float:
    """Exact causal zero-calibration per-tensor symmetric quantization matching Cloud's audit_gpu_sprint1.py.

    - w_bits=4, a_bits=None -> W4A16 (weights-only 4-bit)
    - w_bits=None, a_bits=4 -> W16A4 (activations-only 4-bit)
    - w_bits=8, a_bits=8    -> W8A8
    - w_bits=4, a_bits=4    -> W4A4
    """
    m = copy.deepcopy(model)
    m.eval()
    hooks = []
    for _, mod in m.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            if w_bits is not None:
                mod.weight.data.copy_(_sym_fake_quant(mod.weight.data.float(), bits=w_bits).to(mod.weight.dtype))
                if mod.bias is not None:
                    mod.bias.data.copy_(_sym_fake_quant(mod.bias.data.float(), bits=max(8, w_bits)).to(mod.bias.dtype))
            if a_bits is not None:
                def _pre_hook(_mod, inp, _ab=a_bits):
                    x = inp[0]
                    if torch.is_tensor(x) and x.is_floating_point():
                        return (_sym_fake_quant(x.float(), bits=_ab).to(x.dtype),) + inp[1:]
                    return inp
                hooks.append(mod.register_forward_pre_hook(_pre_hook))
    try:
        return float(eval_fn(m))
    finally:
        for h in hooks:
            h.remove()
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@torch.no_grad()
def profile_module_crest_factors(model: nn.Module, x_sample: torch.Tensor, K: int = 4) -> Dict[str, Any]:
    """Measure per-module input activation crest factor S_act = max(|x|) / RMS(x) across all Linear/Conv1d."""
    model.eval()
    crests: Dict[str, float] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            def _hook(_mod, inp, _name=name):
                x = inp[0]
                if torch.is_tensor(x) and x.is_floating_point():
                    xf = x.detach().float()
                    s = float((xf.abs().amax() / xf.pow(2).mean().sqrt().clamp_min(1e-8)).item())
                    if _name not in crests or s > crests[_name]:
                        crests[_name] = s
            hooks.append(mod.register_forward_pre_hook(_hook))
    try:
        _ = model(x_sample, K=K)
    finally:
        for h in hooks:
            h.remove()
    sorted_items = sorted(crests.items(), key=lambda kv: kv[1], reverse=True)
    top5 = [{"module": k, "s_act": round(v, 3)} for k, v in sorted_items[:5]]
    out_field_s = next((round(v, 3) for k, v in sorted_items if "out_field" in k or "ff_out" in k), None)
    return {
        "worst_module": sorted_items[0][0] if sorted_items else None,
        "max_module_s_act": round(sorted_items[0][1], 3) if sorted_items else None,
        "median_module_s_act": round(float(np.median(list(crests.values()))), 3) if crests else None,
        "out_field_or_ff_out_s_act": out_field_s,
        "top5_modules": top5,
    }


# =============================================================================
# 2. Held-Out Evaluation (Overall 1x..8x BPB + Factual Named-Entity / Year Metric)
# =============================================================================

@torch.no_grad()
def eval_byte_and_factual(
    model: nn.Module,
    val_bytes: np.ndarray,
    seq_len: int,
    n_seqs: int,
    device: torch.device,
    K: int = 4,
    batch_size: int = 8,
    hash_engine: Optional[DDR5ColdHashEngine] = None,
    use_hash: bool = False,
    force_neural_only: bool = False,
) -> Dict[str, float]:
    """Strict FP32 held-out evaluation returning overall BPB, factual-entity BPB/Top-1, and tok/s."""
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

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    half = seq_len // 2
    for i in range(0, len(x_all), batch_size):
        xb_np = x_all[i : i + batch_size]
        yb_np = y_all[i : i + batch_size]
        fmb_np = fm_all[i : i + batch_size, half:]

        xb = torch.from_numpy(xb_np.astype(np.int64)).to(device, non_blocking=True)
        yb = torch.from_numpy(yb_np.astype(np.int64)).to(device, non_blocking=True)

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

    if device.type == "cuda":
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


# =============================================================================
# 3. Stage A — Train & Audit Pure-Neural 12.00M Model
# =============================================================================

def run_stage_a_model(
    model_name: str,
    train_bytes: np.ndarray,
    val_bytes: np.ndarray,
    steps: int,
    micro_batch: int,
    grad_accum: int,
    seq_len: int,
    lr: float,
    seed: int,
    out_dir: str,
    device: torch.device,
) -> Tuple[nn.Module, dict]:
    ckpt_abs = os.path.join(out_dir, f"{model_name}_12m_s{seed}.pt")
    rfp = os.path.join(out_dir, f"{model_name}_12m_s{seed}.result_v2.json")

    model = build_gpu_fair_model("12m", model_name, vocab_size=256, num_classes=256, causal=True, pool_mode="seq", chunk_size=32).to(device)
    n_params, kb_q15 = count_params(model)

    if os.path.exists(ckpt_abs) and os.path.exists(rfp):
        print(f"\n[Stage A RESUME] Loading existing {model_name} from {ckpt_abs}", flush=True)
        sd = torch.load(ckpt_abs, map_location=device, weights_only=True)["state_dict"]
        model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        with open(rfp, "r", encoding="utf-8") as f:
            return model, json.load(f)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)

    is_su2 = model_name.startswith("su2_")
    lam_fp = 0.05 if is_su2 else 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    eff_bs = micro_batch * grad_accum
    warmup = max(100, steps // 18)
    max_start = len(train_bytes) - seq_len - 1
    curve = []

    print(
        f"\n=== [Stage A | {model_name} | 12M] params={n_params:,} ({kb_q15/1024:.2f} MiB Q1.15) | "
        f"steps={steps} x {eff_bs}x{seq_len} = {steps*eff_bs*seq_len:,} B ===",
        flush=True,
    )

    if device.type == "cuda":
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
        # Randomize K_train in {3, 4, 5, 6} for looped SU(2) models (Cloud Sprint 1/2 fix!)
        K_step = int(rng.integers(3, 7)) if is_su2 else 4
        fp_w = lam_fp * min(1.0, max(0.0, (step - int(0.15 * steps)) / max(1, int(0.20 * steps))))

        ce_acc = 0.0
        rho_acc = 0.0
        for _ in range(grad_accum):
            starts = rng.integers(0, max_start, size=micro_batch)
            xb_np = np.stack([train_bytes[s : s + seq_len] for s in starts], axis=0)
            yb_np = np.stack([train_bytes[s + 1 : s + seq_len + 1] for s in starts], axis=0)
            xb = torch.from_numpy(xb_np.astype(np.int64)).to(device, non_blocking=True)
            yb = torch.from_numpy(yb_np.astype(np.int64)).to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(xb, K=K_step)
                ce = F.cross_entropy(out["logits"].float().reshape(-1, 256), yb.reshape(-1))
                loss = (ce + fp_w * out["rho_term"]) / float(grad_accum)
            loss.backward()
            ce_acc += ce.item() / float(grad_accum)
            rho_acc += out["rho_term"].item() / float(grad_accum)
            total_train_tok += xb.numel()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(500, steps // 7) == 0 or step == steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            el = time.perf_counter() - t0
            ev1 = eval_byte_and_factual(model, val_bytes, seq_len, 24, device, K=4, batch_size=8)
            curve.append({"step": step, "elapsed_s": round(el, 1), "val_1x_bpb": ev1["bpb"]})
            print(
                f"  [{model_name:22s}] step {step:4d}/{steps} ({el:6.1f}s, {total_train_tok/el:7.0f} tok/s) | "
                f"tr={ce_acc/math.log(2):.3f} | val_1x={ev1['bpb']:.4f} | fact={ev1['factual_bpb']:.3f} ({ev1['factual_top1_pct']:.1f}%) | rho={rho_acc:.4f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if device.type == "cuda" else 0.0

    # Strict FP32 held-out multi-scale extrapolation 1x -> 2x -> 4x -> 8x (2048 B)
    ev1 = eval_byte_and_factual(model, val_bytes, seq_len, 48, device, K=4, batch_size=8)
    ev2 = eval_byte_and_factual(model, val_bytes, seq_len * 2, 32, device, K=4, batch_size=4)
    ev4 = eval_byte_and_factual(model, val_bytes, seq_len * 4, 24, device, K=4, batch_size=2)
    ev8 = eval_byte_and_factual(model, val_bytes, seq_len * 8, 12, device, K=4, batch_size=1)

    # K-tick test-time stability (verifying randomized K in {3..6} fixed K=8 drift!)
    k_stab = None
    if is_su2:
        k_stab = {}
        for kt in (2, 4, 6, 8):
            k_stab[f"K{kt}"] = eval_byte_and_factual(model, val_bytes, seq_len, 24, device, K=kt, batch_size=8)["bpb"]

    # Causal 4-bit quantization audit at 4x (1024 B): Q1.15, W8A8, W4A16, W16A4, W4A4
    eval4_fn = lambda m: eval_byte_and_factual(m, val_bytes, seq_len * 4, 24, device, K=4, batch_size=2)["bpb"]
    b4_q15 = eval4_fn(quantize_weights_copy(model, bits=16))
    b4_w8a8 = evaluate_causal_quant(model, eval4_fn, w_bits=8, a_bits=8)
    b4_w4a16 = evaluate_causal_quant(model, eval4_fn, w_bits=4, a_bits=None)
    b4_w16a4 = evaluate_causal_quant(model, eval4_fn, w_bits=None, a_bits=4)
    b4_w4a4 = evaluate_causal_quant(model, eval4_fn, w_bits=4, a_bits=4)

    # Per-module S_act crest profiling + strict Cloud reference handoff + physics audit
    audit_x = torch.from_numpy(
        np.stack([val_bytes[i * 256 : i * 256 + 64] for i in range(4)], axis=0).astype(np.int64)
    ).to(device)
    crest_prof = profile_module_crest_factors(model, audit_x, K=4)
    ref_m = to_cloud_reference_copy(model, "12m", model_name, vocab_size=256, num_classes=256, causal=True, pool_mode="seq", device=device)
    # AnalyticF0Conv1d stores .kernel (not .weight); expose .weight on temporary audit copy for Cloud receipt_v2
    if hasattr(ref_m, "glial") and ref_m.glial is not None and hasattr(ref_m.glial, "short_conv"):
        sc = ref_m.glial.short_conv
        if not hasattr(sc, "weight") and hasattr(sc, "kernel"):
            sc.weight = (sc.scale * sc.kernel).detach()
    pa = run_physics_audit(ref_m, audit_x, K_base=4, K_extra=4)
    del ref_m
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Save compact fp16 checkpoint (~23 MiB) for Cloud Gemini final hostile-referee synthesis
    torch.save(
        {
            "scale": "12m",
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
        "bpb_1x": ev1["bpb"],
        "bpb_2x": ev2["bpb"],
        "bpb_4x": ev4["bpb"],
        "bpb_8x": ev8["bpb"],
        "factual_bpb_1x": ev1["factual_bpb"],
        "factual_top1_1x": ev1["factual_top1_pct"],
        "factual_bpb_4x": ev4["factual_bpb"],
        "factual_top1_4x": ev4["factual_top1_pct"],
        "bpb_4x_q15": round(b4_q15, 4),
        "bpb_4x_w8a8": round(b4_w8a8, 4),
        "bpb_4x_w4a16": round(b4_w4a16, 4),
        "bpb_4x_w16a4": round(b4_w16a4, 4),
        "bpb_4x_w4a4": round(b4_w4a4, 4),
        "delta_4x_w4a16": round(b4_w4a16 - ev4["bpb"], 4),
        "delta_4x_w16a4": round(b4_w16a4 - ev4["bpb"], 4),
        "delta_4x_w4a4": round(b4_w4a4 - ev4["bpb"], 4),
        "eval_tok_s_8x": ev8["tok_per_sec"],
    }
    rec = make_receipt_v2(
        sprint="sprint3",
        experiment="exp9_12m_wikitext103_pure_neural",
        env="local_rtx4060" if device.type == "cuda" else "cpu",
        model=model_name,
        seed=seed,
        params_neural=n_params,
        train_seq_len=seq_len,
        K_train=4,
        steps=steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=total_train_tok / max(1e-6, wall_s),
        tokens_per_sec_eval=ev1["tok_per_sec"],
        peak_vram_mb=peak_vram_mb,
        metrics=metrics,
        physics_audit=pa,
        checkpoint_path=os.path.relpath(ckpt_abs, _REPO_ROOT).replace("\\", "/"),
        extra={"scale": "12m", "k_stability": k_stab, "module_crest_profile": crest_prof, "curve": curve},
    )
    save_receipt_v2(rec, rfp)
    print(
        f"  DONE [Stage A | {model_name:22s}] 1x={ev1['bpb']:.4f} 4x={ev4['bpb']:.4f} 8x={ev8['bpb']:.4f} | "
        f"dW4A16={metrics['delta_4x_w4a16']:+.4f} dW16A4={metrics['delta_4x_w16a4']:+.4f} W4A4={b4_w4a4:.4f} ({metrics['delta_4x_w4a4']:+.4f}) | "
        f"S_act={pa['s_act']:.2f} (peak={crest_prof['max_module_s_act']} {crest_prof['worst_module']}) | lyap={pa['lyap_lambda']} | K={k_stab}",
        flush=True,
    )
    return model, rec


class FP32SafeConvexHashFusion(ConvexHashFusionWrapper):
    """ConvexHashFusionWrapper keeping log-softmax, gate_proj, and log(1-w) strictly in fp32 under bf16 AMP."""

    def forward(
        self,
        x: torch.Tensor,
        hash_logp: Optional[torch.Tensor] = None,
        K: Optional[int] = None,
        return_state: bool = False,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        need_state = return_state or (self.fusion_mode == "convex_gated" and hash_logp is not None)
        out = self.core(x, K=K, return_state=need_state, **kwargs)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            logits_neural = out["logits"].float()
            log_p_neural = F.log_softmax(logits_neural, dim=-1)
            out["log_p_neural"] = log_p_neural
            if self.fusion_mode == "none" or hash_logp is None:
                out["log_p_mix"] = log_p_neural
                out["mean_w"] = torch.tensor(0.0, device=x.device)
                return out
            h_lp = hash_logp.float()
            st = out["state"].float()
            if st.ndim == 4:
                st = st.reshape(st.size(0), st.size(1), -1)
            p_h = h_lp.exp()
            h_ent = -(p_h * h_lp).sum(dim=-1, keepdim=True) / math.log(256.0)
            w = torch.sigmoid(self.gate_proj(torch.cat([st, h_ent], dim=-1)))
            w_c = w.clamp(1e-4, 1.0 - 1e-4)
            log_p_mix = torch.logaddexp(
                torch.log(1.0 - w_c) + log_p_neural,
                torch.log(w_c) + h_lp,
            )
            out["log_p_mix"] = log_p_mix
            out["logits"] = log_p_mix
            out["mean_w"] = w_c.mean().detach()
        return out


# =============================================================================
# 4. Stage B — Multi-Tier DDR5 CarbonBrain v2 (LOO Confidence-Gated Convex Fusion)
# =============================================================================

def run_stage_b_carbonbrain(
    model_name: str,
    base_core: nn.Module,
    hash_engine: DDR5ColdHashEngine,
    train_bytes: np.ndarray,
    val_bytes: np.ndarray,
    fusion_steps: int,
    micro_batch: int,
    grad_accum: int,
    seq_len: int,
    seed: int,
    out_dir: str,
    device: torch.device,
) -> dict:
    """Attach 1.53 GiB DDR5 Cold Hash via Cloud's exact LOO Confidence-Gated Convex Mixture."""
    torch.manual_seed(seed + 1000)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed + 1000)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed + 1000)

    core = copy.deepcopy(base_core).to(device)
    wrapper = FP32SafeConvexHashFusion(core, fusion_mode="convex_gated").to(device)
    n_params, _ = count_params(wrapper)
    is_su2 = model_name.startswith("su2_")
    lam_fp = 0.05 if is_su2 else 0.0
    eta = 0.35  # Cloud Sprint 0 unburied auxiliary loss weight (eliminates Hash Laziness!)

    # Separate LR: fast convergence for lightweight confidence gate, gentle adaptation for 12M core
    opt = torch.optim.AdamW([
        {"params": wrapper.gate_proj.parameters(), "lr": 1e-2, "weight_decay": 0.0},
        {"params": wrapper.core.parameters(), "lr": 1.5e-4, "weight_decay": 1e-2},
    ])

    max_start = len(train_bytes) - seq_len - 1
    eff_bs = micro_batch * grad_accum
    print(f"\n=== [Stage B CarbonBrain v2 | {model_name} + {hash_engine.ram_mb:.0f} MiB DDR5 Hash] ({fusion_steps} LOO steps) ===", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    total_tok = 0

    for step in range(1, fusion_steps + 1):
        wrapper.train()
        opt.zero_grad(set_to_none=True)
        K_step = int(rng.integers(3, 7)) if is_su2 else 4
        for _ in range(grad_accum):
            starts = rng.integers(0, max_start, size=micro_batch)
            xb_np = np.stack([train_bytes[s : s + seq_len] for s in starts], axis=0)
            yb_np = np.stack([train_bytes[s + 1 : s + seq_len + 1] for s in starts], axis=0)
            # Exact Leave-One-Out (LOO) DDR5 Cold Hash lookup during training!
            h_lp = hash_engine.query_batch(xb_np, yb_np, leave_one_out=True).to(device, non_blocking=True)
            xb = torch.from_numpy(xb_np.astype(np.int64)).to(device, non_blocking=True)
            yb = torch.from_numpy(yb_np.astype(np.int64)).to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = wrapper(xb, hash_logp=h_lp, K=K_step)
                nll_mix = F.nll_loss(out["log_p_mix"].float().reshape(-1, 256), yb.reshape(-1))
                nll_neu = F.nll_loss(out["log_p_neural"].float().reshape(-1, 256), yb.reshape(-1))
                loss = ((1.0 - eta) * nll_mix + eta * nll_neu + lam_fp * out["rho_term"]) / float(grad_accum)
            loss.backward()
            total_tok += xb.numel()

        torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
        opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if device.type == "cuda" else 0.0

    # Evaluate CarbonBrain v2 (DDR5 Hash ON) across 1x, 2x, 4x, 8x + Unplugged Neural-Only (Hash Laziness check!)
    ev1 = eval_byte_and_factual(wrapper, val_bytes, seq_len, 48, device, K=4, batch_size=8, hash_engine=hash_engine, use_hash=True)
    ev2 = eval_byte_and_factual(wrapper, val_bytes, seq_len * 2, 32, device, K=4, batch_size=4, hash_engine=hash_engine, use_hash=True)
    ev4 = eval_byte_and_factual(wrapper, val_bytes, seq_len * 4, 24, device, K=4, batch_size=2, hash_engine=hash_engine, use_hash=True)
    ev8 = eval_byte_and_factual(wrapper, val_bytes, seq_len * 8, 12, device, K=4, batch_size=1, hash_engine=hash_engine, use_hash=True)

    unplug1 = eval_byte_and_factual(wrapper, val_bytes, seq_len, 48, device, K=4, batch_size=8, force_neural_only=True)
    unplug4 = eval_byte_and_factual(wrapper, val_bytes, seq_len * 4, 24, device, K=4, batch_size=2, force_neural_only=True)

    # Zero-calibration 4-bit W4A4 CarbonBrain v2 (4-bit 12M neural core + 1.53 GiB DDR5 Cold Hash!)
    ev4_w8 = evaluate_causal_quant(
        wrapper,
        lambda m: eval_byte_and_factual(m, val_bytes, seq_len * 4, 24, device, K=4, batch_size=2, hash_engine=hash_engine, use_hash=True)["bpb"],
        w_bits=8, a_bits=8,
    )
    ev4_w4_dict = {}
    def _eval_w4_full(m):
        d = eval_byte_and_factual(m, val_bytes, seq_len * 4, 24, device, K=4, batch_size=2, hash_engine=hash_engine, use_hash=True)
        ev4_w4_dict.update(d)
        return d["bpb"]
    ev4_w4 = evaluate_causal_quant(wrapper, _eval_w4_full, w_bits=4, a_bits=4)

    audit_x = torch.from_numpy(
        np.stack([val_bytes[i * 256 : i * 256 + 64] for i in range(4)], axis=0).astype(np.int64)
    ).to(device)
    ref_core = to_cloud_reference_copy(wrapper.core, "12m", model_name, vocab_size=256, num_classes=256, causal=True, pool_mode="seq", device=device)
    if hasattr(ref_core, "glial") and ref_core.glial is not None and hasattr(ref_core.glial, "short_conv"):
        sc = ref_core.glial.short_conv
        if not hasattr(sc, "weight") and hasattr(sc, "kernel"):
            sc.weight = (sc.scale * sc.kernel).detach()
    pa = run_physics_audit(ref_core, audit_x, K_base=4, K_extra=4)
    del ref_core, wrapper, core
    if device.type == "cuda":
        torch.cuda.empty_cache()

    metrics = {
        "bpb_1x": ev1["bpb"],
        "bpb_2x": ev2["bpb"],
        "bpb_4x": ev4["bpb"],
        "bpb_8x": ev8["bpb"],
        "unplugged_neural_bpb_1x": unplug1["bpb"],
        "unplugged_neural_bpb_4x": unplug4["bpb"],
        "factual_bpb_4x": ev4["factual_bpb"],
        "factual_top1_4x": ev4["factual_top1_pct"],
        "unplugged_factual_top1_4x": unplug4["factual_top1_pct"],
        "bpb_4x_w8a8": round(ev4_w8, 4),
        "bpb_4x_w4a4": round(ev4_w4, 4),
        "factual_top1_4x_w4a4": ev4_w4_dict.get("factual_top1_pct", 0.0),
        "delta_4x_w4a4": round(ev4_w4 - ev4["bpb"], 4),
        "mean_hash_gate_w": ev4["mean_hash_w"],
        "eval_tok_s_4x_with_ddr5": ev4["tok_per_sec"],
    }
    rec = make_receipt_v2(
        sprint="sprint3",
        experiment="exp9_carbonbrain_v2_ddr5_loo",
        env="local_rtx4060" if device.type == "cuda" else "cpu",
        model=f"{model_name}_carbonbrain_v2",
        seed=seed,
        params_neural=n_params,
        external_ram_mb=hash_engine.ram_mb,
        train_seq_len=seq_len,
        K_train=4,
        steps=fusion_steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=total_tok / max(1e-6, wall_s),
        tokens_per_sec_eval=ev1["tok_per_sec"],
        peak_vram_mb=peak_vram_mb,
        metrics=metrics,
        physics_audit=pa,
        checkpoint_path=os.path.relpath(os.path.join(out_dir, f"{model_name}_12m_s{seed}.pt"), _REPO_ROOT).replace("\\", "/"),
    )
    rfp = os.path.join(out_dir, f"{model_name}_carbonbrain_v2_12m_s{seed}.result_v2.json")
    save_receipt_v2(rec, rfp)
    print(
        f"  DONE [CarbonBrain v2 | {model_name:22s}] 1x={ev1['bpb']:.4f} 4x={ev4['bpb']:.4f} 8x={ev8['bpb']:.4f} | "
        f"unplugged_4x={unplug4['bpb']:.4f} | fact_4x={ev4['factual_bpb']:.3f} ({ev4['factual_top1_pct']:.1f}% vs unplug {unplug4['factual_top1_pct']:.1f}%) | "
        f"W4A4={ev4_w4:.4f} (dW4={metrics['delta_4x_w4a4']:+.4f}, factW4={ev4_w4_dict.get('factual_top1_pct', 0):.1f}%) | w={ev4['mean_hash_w']:.3f}",
        flush=True,
    )
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=MODELS_12M)
    p.add_argument("--train_bin", type=str, default=os.path.join(_REPO_ROOT, "data", "wikitext103", "train_100m.bin"))
    p.add_argument("--val_bin", type=str, default=os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin"))
    p.add_argument("--steps", type=int, default=3500)
    p.add_argument("--fusion_steps", type=int, default=400)
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "sprint3"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.perf_counter()

    train_bytes = np.fromfile(args.train_bin, dtype=np.uint8)
    val_bytes = np.fromfile(args.val_bin, dtype=np.uint8)
    print(
        f"=== Sprint 3 (12.00M Scaling + DDR5 CarbonBrain v2) on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) ===\n"
        f"    train={len(train_bytes):,} B | val={len(val_bytes):,} B | Stage A: {args.steps} steps x {args.micro_batch*args.grad_accum}x{args.seq_len}",
        flush=True,
    )

    # Stage A: Train & audit all pure 12.00M neural cores
    trained_cores: Dict[str, nn.Module] = {}
    stage_a_recs: List[dict] = []
    for mname in args.models:
        core, rec = run_stage_a_model(
            mname, train_bytes, val_bytes, args.steps, args.micro_batch, args.grad_accum,
            args.seq_len, args.lr, args.seed, args.out_dir, device,
        )
        # Keep on CPU between stages to keep RTX 4060 VRAM clean
        trained_cores[mname] = core.cpu()
        stage_a_recs.append(rec)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Stage B: Build 1.53 GiB Numba DDR5 Cold Hash once, evaluate standalone hash, then fuse every 12M core!
    print("\n================ STAGE B: BUILDING 1.53 GiB DDR5 TIER-2 COLD HASH ENGINE ================", flush=True)
    hash_engine = DDR5ColdHashEngine(train_bytes)

    # Standalone DDR5 Hash baseline on exact same 4x val split
    stride4 = max(1, (len(val_bytes) - args.seq_len * 4 - 1) // 24)
    x4 = np.stack([val_bytes[i * stride4 : i * stride4 + args.seq_len * 4] for i in range(24)], axis=0)
    y4 = np.stack([val_bytes[i * stride4 + 1 : i * stride4 + args.seq_len * 4 + 1] for i in range(24)], axis=0)
    fm4 = np.stack([build_factual_entity_mask(y4[i]) for i in range(24)], axis=0)
    h_lp4 = hash_engine.query_batch(x4, leave_one_out=False)
    half4 = args.seq_len * 2
    lp_h4 = h_lp4[:, half4:].reshape(-1, 256)
    y_h4 = torch.from_numpy(y4[:, half4:].astype(np.int64)).reshape(-1)
    fm_h4 = torch.from_numpy(fm4[:, half4:].reshape(-1))
    hash_only_stats = {
        "ram_mb": round(hash_engine.ram_mb, 1),
        "build_s": round(hash_engine.build_s, 1),
        "bpb_4x": round(F.nll_loss(lp_h4, y_h4).item() / math.log(2.0), 4),
        "factual_bpb_4x": round(F.nll_loss(lp_h4[fm_h4], y_h4[fm_h4]).item() / math.log(2.0), 4),
        "factual_top1_4x": round((lp_h4[fm_h4].argmax(dim=-1) == y_h4[fm_h4]).float().mean().item() * 100.0, 2),
        "occupancy": hash_engine.occupancy,
    }
    print(f"  Standalone DDR5 Cold Hash (4x=1024 B): bpb={hash_only_stats['bpb_4x']:.4f} | factual_bpb={hash_only_stats['factual_bpb_4x']:.4f} | factual_top1={hash_only_stats['factual_top1_4x']:.1f}%", flush=True)

    stage_b_recs: List[dict] = []
    for mname in args.models:
        rec_b = run_stage_b_carbonbrain(
            mname, trained_cores[mname], hash_engine, train_bytes, val_bytes,
            args.fusion_steps, args.micro_batch, args.grad_accum, args.seq_len,
            args.seed, args.out_dir, device,
        )
        stage_b_recs.append(rec_b)

    sum_fp = os.path.join(args.out_dir, f"sprint3_12m_carbonbrain_s{args.seed}_summary.json")
    with open(sum_fp, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_s": round(time.perf_counter() - t_all, 1),
                "hash_only_4x": hash_only_stats,
                "stage_a_pure_neural": stage_a_recs,
                "stage_b_carbonbrain_v2": stage_b_recs,
            },
            f,
            indent=2,
        )
    print(f"\nSaved Sprint 3 summary -> {sum_fp} (total {time.perf_counter()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
