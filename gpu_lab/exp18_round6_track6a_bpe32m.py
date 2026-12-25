"""
Round 6 Track 6A — Subword BPE (`V = 8,192`) `32.00M` Real SM 8.9 Shootout
+ Track 5E Boundary Precision (`embed`/`readout` BF16/INT8, 100% Bulk W4A4) Audit.

Trains & benchmarks FOUR exact parameter-matched (`32.00M`, < 0.05% spread) & ~1.0x FLOP-matched
tied-embedding Subword BPE models on full 539.3 MB WikiText-103 (`data/wikitext103/bpe_8192/`):
  1. `trotter_6x1_bpe_32m`   : Stacked 6x1 TrotterSpinor (H=240, d=720, zero LN, O(1) state, 0 KV cache)
  2. `trotter_4x1_bpe_32m`   : Stacked 4x1 TrotterSpinor (H=288, d=864, zero LN, O(1) state, 0 KV cache)
  3. `flat_deltanet_bpe_32m` : Stacked 6L Flat-Gated-DeltaNet (d=768, H=12, RMSNorm + SwiGLU, O(1) state)
  4. `alibi_gpt_bpe_32m`     : Stacked 6L ALiBi-GPT (d=768, H=12, RMSNorm + SwiGLU, full O(T) KV cache)

Evaluates EVERY model on:
  - Both Subword PPL and exact Byte-Equivalent BPB (`NLL / (ln 2 * val_bytes_per_tok)`) at 1x (512), 2x (1024), 4x (2048) OOD
  - Real SM 8.9 Tensor Core (`torch._int_mm` / `torch._scaled_mm`) BPB, PPL, tok/s & effective bytes/s across:
      * Full-Model: `sm89_fp8`, `sm89_int8_pc_ptk`, `sm89_full_pt_w4a4`, `sm89_full_pc_ptk_w4a4`
      * Track 5E Boundary-Protected: `sm89_t5e_bf16_pt_w4a4`, `sm89_t5e_bf16_pc_ptk_w4a4`, `sm89_t5e_int8_pc_ptk_w4a4`
      * Hostile-referee calibrated SmoothQuant (`alpha=0.5, 0.75`) `PC/PTk-W4A4` (both Full & Track 5E Boundary-BF16)
  - Activation geometry (`peak_s_act`, `peak_s_resid`, `peak_kappa4`), per-layer `SO(3)` kick contraction (`lambda/layer`, `max |‖s‖-1|`),
    exact FLOPs/tok, VRAM, and `O(1)` vs `O(T)` KV state memory footprint.

Emits Schema v2.0 receipts + fp16 checkpoints to `results/gpu/round6/track6a/`.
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
from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    calibrate_linear_act_absmax,
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from cloud_lab.exp14_stacked_loop_flop_parity import profile_flops_per_token  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402
from gpu_lab.bpe_models_r6 import (  # noqa: E402
    BPE_32M_MODELS,
    BPE_VOCAB_SIZE,
    build_bpe_32m_model,
    convert_bpe_to_sm89,
)
from gpu_lab.exp15_track4b_28m_carbonbrain import cuda_ms_median  # noqa: E402


# =============================================================================
# 1. Subword PPL + Exact Byte-Equivalent BPB Evaluator
# =============================================================================

@torch.no_grad()
def eval_bpe_nll(
    model: nn.Module,
    val_ids: np.ndarray,
    val_bpt: float,
    seq_len: int,
    n_seqs: int,
    device: torch.device,
    batch_size: int = 4,
    use_bf16_amp: bool = True,
) -> Dict[str, Any]:
    """Evaluate second-half window NLL, Subword PPL, exact Byte-Equivalent BPB, and eval throughput."""
    model.eval()
    max_start = len(val_ids) - seq_len - 1
    assert max_start > 0, f"val_ids too short ({len(val_ids)}) for seq_len={seq_len}"
    starts = np.linspace(0, max_start, n_seqs, dtype=np.int64)
    half = seq_len // 2

    total_nll = 0.0
    total_tok = 0
    proc_tok = 0
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for i in range(0, n_seqs, batch_size):
        b_starts = starts[i : i + batch_size]
        x_np = np.stack([val_ids[s : s + seq_len] for s in b_starts], axis=0).astype(np.int64)
        y_np = np.stack([val_ids[s + 1 : s + seq_len + 1] for s in b_starts], axis=0).astype(np.int64)
        xb = torch.from_numpy(x_np).to(device, non_blocking=True)
        yb = torch.from_numpy(y_np).to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
            logits = model(xb)["logits"]
        lg_h = logits[:, half:].float().reshape(-1, BPE_VOCAB_SIZE)
        y_h = yb[:, half:].reshape(-1)
        total_nll += F.cross_entropy(lg_h, y_h, reduction="sum").item()
        total_tok += y_h.numel()
        proc_tok += xb.numel()

    torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    mean_nll = total_nll / max(1, total_tok)
    bpb = mean_nll / (math.log(2.0) * val_bpt)
    ppl = math.exp(min(mean_nll, 20.0))
    tok_s = proc_tok / dt
    return {
        "nll": round(mean_nll, 5),
        "ppl": round(ppl, 2),
        "bpb": round(bpb, 4),
        "eval_tok_s": round(tok_s, 1),
        "eval_bytes_s": round(tok_s * val_bpt, 1),
    }


@torch.no_grad()
def bench_silicon_speed(
    model: nn.Module,
    val_bpt: float,
    device: torch.device,
    use_bf16_amp: bool = True,
) -> Dict[str, float]:
    """Median-of-5 real RTX 4060 SM 8.9 throughput in BOTH tok/s and effective bytes/s."""
    model.eval()
    out: Dict[str, float] = {}
    for tag, B, T in [("B2x1024", 2, 1024), ("B1x2048", 1, 2048)]:
        xb = torch.randint(16, BPE_VOCAB_SIZE, (B, T), device=device)

        def _f():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                return model(xb)

        ms = cuda_ms_median(_f, warmup=8, iters=20, repeats=5)
        tok_s = (B * T) / (ms / 1e3)
        out[f"silicon_{tag}_tok_s"] = round(tok_s, 1)
        out[f"silicon_{tag}_bytes_s"] = round(tok_s * val_bpt, 1)
    return out


# =============================================================================
# 2. Physics, Activation Geometry & Per-Layer SO(3) Contraction Audit
# =============================================================================

@torch.no_grad()
def run_bpe_physics_audit(model: nn.Module, x_sample: torch.Tensor, is_spinor: bool) -> Dict[str, Any]:
    """Measure peak S_act, SmoothQuant floor S_resid, excess kurtosis kappa_4, and per-layer SO(3) contraction."""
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
                        stats[_n] = {"s_act": round(s_act, 3), "s_resid": round(s_resid, 3), "kurtosis": round(kurt, 2)}
            hooks.append(mod.register_forward_pre_hook(_h))
    try:
        out = model(x_sample, return_state=True)
    finally:
        for h in hooks:
            h.remove()

    worst_sact = max(stats.items(), key=lambda kv: kv[1]["s_act"])
    worst_sresid = max(stats.items(), key=lambda kv: kv[1]["s_resid"])
    worst_kurt = max(stats.items(), key=lambda kv: kv[1]["kurtosis"])

    # Also report interior-bulk-only peaks (excluding readout) for Track 5E diagnostics!
    bulk_items = [(k, v) for k, v in stats.items() if k != "readout"]
    worst_bulk_sact = max(bulk_items, key=lambda kv: kv[1]["s_act"])
    worst_bulk_kurt = max(bulk_items, key=lambda kv: kv[1]["kurtosis"])

    state = out["state"].float()
    st_rms = float(state.pow(2).mean().sqrt().clamp_min(1e-8).item())
    state_s_act = round(float(state.abs().amax().item() / st_rms), 3)

    lyap_per_layer = None
    kick_ratios = None
    norm_drift = None
    if is_spinor and hasattr(model, "blocks"):
        # Exact Cloud audit_round5_trotter28m.py SO(3) tangent kick (eps=0.05) through all L layers!
        B, T = x_sample.shape
        h_emb = model.embed(x_sample).reshape(B, T, model.n_heads, 3).float()
        s_a = normalize_s2(h_emb)
        gen = torch.Generator(device=s_a.device).manual_seed(42)
        noise = torch.randn(s_a.shape, generator=gen, device=s_a.device)
        noise = noise - (noise * s_a).sum(dim=-1, keepdim=True) * s_a
        noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        s_b = normalize_s2(s_a + 0.05 * noise)
        d0 = max(1e-9, float(torch.acos((s_b * s_a).sum(dim=-1).clamp(-1.0, 1.0)).mean().item()))
        kick_ratios = []
        for idx, blk in enumerate(model.blocks):
            h_anc_a = h_emb if idx == 0 else s_a
            h_anc_b = h_emb if idx == 0 else s_b
            s_a, _ = blk.step_tick(s_a, h_anc_a)
            s_b, _ = blk.step_tick(s_b, h_anc_b)
            dl = max(1e-9, float(torch.acos((s_b * s_a).sum(dim=-1).clamp(-1.0, 1.0)).mean().item()))
            kick_ratios.append(round(dl / d0, 4))
        lyap_per_layer = round(math.log(max(1e-9, kick_ratios[-1])) / float(len(model.blocks)), 4)
        norm_drift = float((s_a.norm(dim=-1) - 1.0).abs().max().item())

    return {
        "state_s_act": state_s_act,
        "peak_linear_s_act": worst_sact[1]["s_act"],
        "peak_linear_s_act_layer": worst_sact[0],
        "peak_bulk_s_act": worst_bulk_sact[1]["s_act"],
        "peak_bulk_s_act_layer": worst_bulk_sact[0],
        "peak_s_resid": worst_sresid[1]["s_resid"],
        "peak_s_resid_layer": worst_sresid[0],
        "peak_kappa4": worst_kurt[1]["kurtosis"],
        "peak_kappa4_layer": worst_kurt[0],
        "peak_bulk_kappa4": worst_bulk_kurt[1]["kurtosis"],
        "lyap_per_layer": lyap_per_layer,
        "kick_ratios_by_layer": kick_ratios,
        "sphere_norm_drift": norm_drift,
    }


# =============================================================================
# 3. Real SM 8.9 Full + Track 5E Boundary + SmoothQuant Evaluation Suite
# =============================================================================

@torch.no_grad()
def _eval_sq_bpe(
    model: nn.Module,
    val_ids: np.ndarray,
    val_bpt: float,
    calib_act_max: Dict[str, torch.Tensor],
    sq_alpha: float,
    skip_readout: bool,
    device: torch.device,
    seq_len_eval: int = 1024,
    n_seqs: int = 24,
    batch_size: int = 2,
) -> Dict[str, float]:
    """SmoothQuant PC/PTk-W4A4 safe for weight-tied BPE models (clones readout.weight so embed is NEVER mutated!)."""
    qm = copy.deepcopy(model).to(device).eval()
    # Critical tied-weight safeguard: detach readout.weight from embed.weight before in-place scaling/quant!
    qm.readout.weight = nn.Parameter(qm.readout.weight.detach().clone())
    hooks = []
    post_sq_crests: List[float] = []

    for name, mod in qm.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if skip_readout and (name == "readout" or name.endswith(".readout")):
            continue
        sq_scale = None
        if name in calib_act_max:
            a_j = calib_act_max[name].to(mod.weight.device, dtype=torch.float32).clamp_min(1e-5)
            w_j = mod.weight.detach().float().abs().amax(dim=0).clamp_min(1e-5)
            sq_scale = (a_j.pow(sq_alpha) / w_j.pow(1.0 - sq_alpha)).clamp(1e-3, 1e3)
            mod.weight.data.mul_(sq_scale.to(mod.weight.dtype)[None, :])
        mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=4))
        if mod.bias is not None:
            mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=8))

        def _make_pre(_s=sq_scale):
            def _pre(_m, inputs):
                if not inputs or not torch.is_tensor(inputs[0]) or not inputs[0].is_floating_point():
                    return inputs
                x = inputs[0]
                if _s is not None:
                    x = (x.float() / _s.to(x.device)).to(x.dtype)
                    if len(post_sq_crests) < 256:
                        xf = x.detach().float()
                        rms = float(xf.pow(2).mean().sqrt().clamp_min(1e-8).item())
                        post_sq_crests.append(float(xf.abs().amax().item() / rms))
                q = sym_quant_per_token(x, bits=4)
                return (q,) + tuple(inputs[1:])
            return _pre

        hooks.append(mod.register_forward_pre_hook(_make_pre()))

    try:
        ev = eval_bpe_nll(qm, val_ids, val_bpt, seq_len_eval, n_seqs, device, batch_size=batch_size, use_bf16_amp=True)
    finally:
        for h in hooks:
            h.remove()
    del qm
    return {
        "bpb": ev["bpb"],
        "ppl": ev["ppl"],
        "peak_post_sq_s_act": round(max(post_sq_crests), 3) if post_sq_crests else 0.0,
    }


def eval_sm89_full_and_t5e(
    model: nn.Module,
    val_ids: np.ndarray,
    val_bpt: float,
    calib_x: torch.Tensor,
    device: torch.device,
    seq_len_eval: int = 1024,
    n_seqs: int = 24,
    batch_size: int = 2,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    modes = [
        ("sm89_fp8",                   "fp8",         "same"),
        ("sm89_int8_pc_ptk",           "int8_pc_ptk", "same"),
        ("sm89_full_pt_w4a4",          "int4_pt",     "same"),
        ("sm89_full_pc_ptk_w4a4",      "int4_pc_ptk", "same"),
        ("sm89_t5e_bf16_pt_w4a4",      "int4_pt",     "bf16"),
        ("sm89_t5e_bf16_pc_ptk_w4a4",  "int4_pc_ptk", "bf16"),
        ("sm89_t5e_int8_pc_ptk_w4a4",  "int4_pc_ptk", "int8_pc_ptk"),
    ]
    for label, bulk_mode, bnd_mode in modes:
        qm = convert_bpe_to_sm89(model, bulk_mode=bulk_mode, boundary_mode=bnd_mode).to(device).eval()
        ev = eval_bpe_nll(qm, val_ids, val_bpt, seq_len_eval, n_seqs, device, batch_size=batch_size, use_bf16_amp=True)
        spd = bench_silicon_speed(qm, val_bpt, device, use_bf16_amp=True)
        res[label] = {**ev, **spd}
        del qm
        torch.cuda.empty_cache()

    # Hostile-referee calibrated SmoothQuant (alpha=0.5 & 0.75) in BOTH Full and Track 5E Boundary-BF16!
    act_max = calibrate_linear_act_absmax(model, calib_x, K=1)
    for sq_a, tag in [(0.5, "sq05"), (0.75, "sq075")]:
        res[f"{tag}_full_pc_ptk_w4a4"] = _eval_sq_bpe(
            model, val_ids, val_bpt, act_max, sq_a, False, device, seq_len_eval, n_seqs, batch_size
        )
        res[f"{tag}_t5e_bf16_pc_ptk_w4a4"] = _eval_sq_bpe(
            model, val_ids, val_bpt, act_max, sq_a, True, device, seq_len_eval, n_seqs, batch_size
        )
        torch.cuda.empty_cache()

    return res


# =============================================================================
# 4. Main Training & Benchmark Runner
# =============================================================================

def train_and_eval_one(
    model_name: str,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    val_bpt: float,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr_base: float,
    seed: int,
    out_dir: str,
    device: torch.device,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    is_spinor = model_name.startswith("trotter_")
    model = build_bpe_32m_model(model_name, vocab_size=BPE_VOCAB_SIZE, target_params=32_000_000, use_triton=True).to(device)
    n_params, _ = count_params(model)
    n_emb = model.embed.weight.numel()
    n_body = n_params - n_emb

    # Hook-verified exact FLOPs/tok (run on CPU/CUDA short sample)
    x_prof = torch.randint(16, BPE_VOCAB_SIZE, (1, 128), device=device)
    flops_info = profile_flops_per_token(model, x_prof, K=1 if is_spinor else None)

    opt = torch.optim.AdamW(model.parameters(), lr=lr_base, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(20, min(100, steps // 10))
    max_start = len(train_ids) - seq_len - 1

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    step0_ce = None
    last_ce = None

    print(
        f"\n>>> [Track 6A | {model_name}] params={n_params:,} (body={n_body:,}, tied_emb={n_emb:,}) | "
        f"FLOPs={flops_info['flops_per_tok_k']/1000.0:.2f}M/tok ({flops_info['effective_reuse']:.2f}x) | "
        f"steps={steps} x {batch_size}x{seq_len} ({steps*batch_size*seq_len/1e6:.2f}M tok ~= {steps*batch_size*seq_len*val_bpt/1e6:.1f}M B)",
        flush=True,
    )

    model.train()
    for step in range(1, steps + 1):
        lr_s = (
            step / float(warmup)
            if step < warmup
            else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        )
        for g in opt.param_groups:
            g["lr"] = lr_base * lr_s

        starts = rng.integers(0, max_start, size=batch_size)
        x_np = np.stack([train_ids[s : s + seq_len] for s in starts], axis=0).astype(np.int64)
        y_np = np.stack([train_ids[s + 1 : s + seq_len + 1] for s in starts], axis=0).astype(np.int64)
        xb = torch.from_numpy(x_np).to(device, non_blocking=True)
        yb = torch.from_numpy(y_np).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(xb)
            ce = F.cross_entropy(out["logits"].reshape(-1, BPE_VOCAB_SIZE), yb.reshape(-1))
            loss = ce + (0.02 * out["rho_term"] if is_spinor else 0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        ce_val = float(ce.detach().item())
        if step == 1:
            step0_ce = round(ce_val, 4)
        last_ce = ce_val
        if step in (1, 20, 250, 500, 1000, 1500, steps) or (steps <= 50 and step == steps):
            torch.cuda.synchronize()
            el = time.perf_counter() - t0
            tok_s = (step * batch_size * seq_len) / max(1e-3, el)
            print(
                f"  step {step:4d}/{steps} | ce={ce_val:.4f} (bpb~={ce_val/(math.log(2)*val_bpt):.4f}) | "
                f"lr={lr_base*lr_s:.2e} | {tok_s/1e3:5.1f}k tok/s ({tok_s*val_bpt/1e3:6.1f}k B/s) | {el:5.1f}s",
                flush=True,
            )

    torch.cuda.synchronize()
    train_wall_s = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
    train_tok_s = round((steps * batch_size * seq_len) / max(0.1, train_wall_s), 1)
    model.eval()

    # Save compact fp16 checkpoint (for Track 6B + Cloud independent strict=True audit!)
    ckpt_path = os.path.join(out_dir, f"{model_name}_s{seed}.pt")
    torch.save(
        {
            "model_name": model_name,
            "vocab_size": BPE_VOCAB_SIZE,
            "seed": seed,
            "params": n_params,
            "val_bytes_per_tok": val_bpt,
            "state_dict": {k: v.detach().half().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    # Full 1x / 2x / 4x OOD evaluation in BF16 (plus 2x FP32 reference check!)
    ev_1x = eval_bpe_nll(model, val_ids, val_bpt, 512, 32, device, batch_size=4, use_bf16_amp=True)
    ev_2x = eval_bpe_nll(model, val_ids, val_bpt, 1024, 24, device, batch_size=2, use_bf16_amp=True)
    ev_4x = eval_bpe_nll(model, val_ids, val_bpt, 2048, 12, device, batch_size=1, use_bf16_amp=True)
    ev_2x_fp32 = eval_bpe_nll(model, val_ids, val_bpt, 1024, 24, device, batch_size=2, use_bf16_amp=False)
    bf16_spd = bench_silicon_speed(model, val_bpt, device, use_bf16_amp=True)

    # Disjoint calibration batch from far end of train_ids for SmoothQuant + physics audit
    c_rng = np.random.default_rng(6000 + seed)
    c_starts = c_rng.integers(max(0, len(train_ids) - 2_000_000), max_start, size=4)
    calib_x = torch.from_numpy(
        np.stack([train_ids[s : s + 512] for s in c_starts], axis=0).astype(np.int64)
    ).to(device)
    phys = run_bpe_physics_audit(model, calib_x[:2], is_spinor=is_spinor)

    # Full Real SM 8.9 (Full + Track 5E Boundary + SmoothQuant) sweep at 2x OOD (1024 BPE tok ~= 4.2 KB!)
    quant = eval_sm89_full_and_t5e(model, val_ids, val_bpt, calib_x, device, seq_len_eval=1024, n_seqs=24, batch_size=2)

    # Compute exact working-memory footprint at T=2048 (O(1) state vs O(T) KV cache!)
    if is_spinor:
        state_bytes_bf16 = int(model.delta_state_floats * 4 + model.n_heads * 3 * 4)  # FP32 register/state O(1)!
        kv_cache_2048_mb = 0.0
    elif model_name.startswith("flat_deltanet"):
        # 6 layers * 12 heads * 64 * 64 FP32 state
        state_bytes_bf16 = int(6 * 12 * 64 * 64 * 4)
        kv_cache_2048_mb = 0.0
    else:
        # 6 layers * 2 (K,V) * 2048 * 768 * 2 bytes (BF16)
        state_bytes_bf16 = int(6 * 2 * 2048 * 768 * 2)
        kv_cache_2048_mb = round(state_bytes_bf16 / (1024.0 ** 2), 2)

    row: Dict[str, Any] = {
        "model": model_name,
        "params": n_params,
        "params_body": n_body,
        "params_tied_emb": n_emb,
        "flops_per_tok_M": round(flops_info["flops_per_tok_k"] / 1000.0, 2),
        "effective_reuse": round(flops_info["effective_reuse"], 3),
        "steps": steps,
        "train_wall_s": train_wall_s,
        "train_tok_s": train_tok_s,
        "train_bytes_s": round(train_tok_s * val_bpt, 1),
        "peak_vram_mb": peak_vram_mb,
        "step0_ce": step0_ce,
        "val_bytes_per_tok": val_bpt,
        "bf16_1x_512": ev_1x,
        "bf16_2x_1024": ev_2x,
        "bf16_4x_2048": ev_4x,
        "fp32_2x_1024": ev_2x_fp32,
        "bf16_silicon_speed": bf16_spd,
        "sm89_and_sq_2x_1024": quant,
        "physics_audit": phys,
        "working_mem_bytes_at_2048": state_bytes_bf16,
        "kv_cache_mb_at_2048": kv_cache_2048_mb,
        "ckpt_path": os.path.relpath(ckpt_path, _REPO_ROOT).replace("\\", "/"),
    }

    # Emit Schema v2.0 validated receipt!
    rec = make_receipt_v2(
        sprint="round6_track6a_bpe32m",
        experiment="exp18_track6a_subword_bpe_32m",
        env="rtx4060_wsl2_sm89",
        model=model_name,
        seed=seed,
        params_neural=n_params,
        train_seq_len=seq_len,
        K_train=1 if is_spinor else 6,
        steps=steps,
        wall_clock_s=train_wall_s,
        tokens_per_sec_train=train_tok_s,
        metrics={
            "val_metric_name": "byte_equiv_bpb",
            "val_1x": ev_1x["bpb"],
            "val_2x": ev_2x["bpb"],
            "val_4x": ev_4x["bpb"],
            "val_8x": None,
            "ood_drop_4x": round(ev_4x["bpb"] - ev_1x["bpb"], 4),
            "q15_metric": None,
            "w8a8_metric": quant["sm89_int8_pc_ptk"]["bpb"],
            "w4a4_metric": quant["sm89_t5e_bf16_pc_ptk_w4a4"]["bpb"],
            "full_pt_w4a4_2x": quant["sm89_full_pt_w4a4"]["bpb"],
            "full_pc_ptk_w4a4_2x": quant["sm89_full_pc_ptk_w4a4"]["bpb"],
            "t5e_bf16_pt_w4a4_2x": quant["sm89_t5e_bf16_pt_w4a4"]["bpb"],
            "t5e_bf16_pc_ptk_w4a4_2x": quant["sm89_t5e_bf16_pc_ptk_w4a4"]["bpb"],
            "t5e_int8_pc_ptk_w4a4_2x": quant["sm89_t5e_int8_pc_ptk_w4a4"]["bpb"],
            "sq05_t5e_pc_ptk_w4a4_2x": quant["sq05_t5e_bf16_pc_ptk_w4a4"]["bpb"],
            "bf16_ppl_1x": ev_1x["ppl"],
            "bf16_ppl_2x": ev_2x["ppl"],
            "bf16_ppl_4x": ev_4x["ppl"],
            "silicon_bf16_B2x1024_tok_s": bf16_spd["silicon_B2x1024_tok_s"],
            "silicon_t5e_w4_B2x1024_tok_s": quant["sm89_t5e_bf16_pc_ptk_w4a4"]["silicon_B2x1024_tok_s"],
            "silicon_t5e_w4_B1x2048_tok_s": quant["sm89_t5e_bf16_pc_ptk_w4a4"]["silicon_B1x2048_tok_s"],
        },
        physics_audit={
            "s_act": phys["peak_linear_s_act"],
            "peak_bulk_s_act": phys["peak_bulk_s_act"],
            "s_resid_lower_bound": phys["peak_s_resid"],
            "peak_excess_kurtosis": phys["peak_kappa4"],
            "lyapunov_per_layer": phys["lyap_per_layer"],
            "sphere_norm_drift": phys["sphere_norm_drift"],
            "flops_per_tok_M": row["flops_per_tok_M"],
            "effective_reuse": row["effective_reuse"],
            "peak_vram_mb": peak_vram_mb,
            "kv_cache_mb_at_2048": kv_cache_2048_mb,
            "bpe_val_bytes_per_tok": val_bpt,
        },
    )
    save_receipt_v2(rec, os.path.join(out_dir, f"{model_name}_s{seed}.result_v2.json"))

    print(
        f"  [DONE {model_name:22s}] BF16 BPB(1x/2x/4x)={ev_1x['bpb']:.4f}/{ev_2x['bpb']:.4f}/{ev_4x['bpb']:.4f} "
        f"(PPL={ev_2x['ppl']:.1f}) | VRAM={peak_vram_mb:.0f}MB | S_act={phys['peak_linear_s_act']:.2f}, k4={phys['peak_kappa4']:+.1f}\n"
        f"    Full-W4(PT/PC)={quant['sm89_full_pt_w4a4']['bpb']:.4f}/{quant['sm89_full_pc_ptk_w4a4']['bpb']:.4f} | "
        f"T5E-BF16(PT/PC)={quant['sm89_t5e_bf16_pt_w4a4']['bpb']:.4f}/{quant['sm89_t5e_bf16_pc_ptk_w4a4']['bpb']:.4f} | "
        f"T5E-INT8(PC)={quant['sm89_t5e_int8_pc_ptk_w4a4']['bpb']:.4f} | SQ05-T5E={quant['sq05_t5e_bf16_pc_ptk_w4a4']['bpb']:.4f}\n"
        f"    SM89 Speed (B2x1024): BF16={bf16_spd['silicon_B2x1024_tok_s']/1e3:.1f}k ({bf16_spd['silicon_B2x1024_bytes_s']/1e3:.0f}k B/s) | "
        f"T5E-W4={quant['sm89_t5e_bf16_pc_ptk_w4a4']['silicon_B2x1024_tok_s']/1e3:.1f}k ({quant['sm89_t5e_bf16_pc_ptk_w4a4']['silicon_B2x1024_bytes_s']/1e3:.0f}k B/s)",
        flush=True,
    )

    del model, opt
    torch.cuda.empty_cache()
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="all", help="Comma-separated model names or 'all'")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preflight", action="store_true", help="Run 15s param/FLOP/VRAM/step-0 smoke check across all 4 models!")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bpe_dir = os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192")
    meta = json.load(open(os.path.join(bpe_dir, "meta.json")))
    val_bpt = float(meta["val_bytes_per_tok"])
    train_ids = np.memmap(os.path.join(bpe_dir, "train_full_ids.bin"), dtype=np.uint16, mode="r")
    val_ids = np.fromfile(os.path.join(bpe_dir, "val_ids.bin"), dtype=np.uint16)

    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "track6a")
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "track6a_bpe32m_summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {"bpe_meta": meta, "models": {}}

    chosen = BPE_32M_MODELS if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]

    if args.preflight:
        print("=== Track 6A Pre-Flight Parity, FLOP, VRAM & Step-0 Loss Check ===", flush=True)
        for mname in chosen:
            is_sp = mname.startswith("trotter_")
            m = build_bpe_32m_model(mname, vocab_size=BPE_VOCAB_SIZE, target_params=32_000_000, use_triton=True).to(device)
            n_p, _ = count_params(m)
            fl = profile_flops_per_token(m, torch.randint(16, BPE_VOCAB_SIZE, (1, 128), device=device), K=1 if is_sp else None)
            torch.cuda.reset_peak_memory_stats(device)
            opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
            xb = torch.from_numpy(train_ids[: args.batch_size * args.seq_len].reshape(args.batch_size, args.seq_len).astype(np.int64)).to(device)
            yb = torch.from_numpy(train_ids[1 : args.batch_size * args.seq_len + 1].reshape(args.batch_size, args.seq_len).astype(np.int64)).to(device)
            t0 = time.perf_counter()
            for st in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = m(xb)
                    ce = F.cross_entropy(out["logits"].reshape(-1, BPE_VOCAB_SIZE), yb.reshape(-1))
                    loss = ce + (0.02 * out["rho_term"] if is_sp else 0.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                if st == 0:
                    ce0 = float(ce.item())
                ce_end = float(ce.item())
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            vram = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            # Test Track 5E SM89 conversion too!
            qm = convert_bpe_to_sm89(m, bulk_mode="int4_pc_ptk", boundary_mode="bf16").to(device).eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_out = qm(xb[:2])["logits"]
            assert torch.isfinite(q_out).all(), f"Non-finite SM89 output on {mname}!"
            print(
                f"  [OK {mname:22s}] params={n_p:,} (d_ff={getattr(m, 'd_ff', m.layers[0].ff_in.out_features//2 if hasattr(m, 'layers') else -1)}) | "
                f"FLOPs={fl['flops_per_tok_k']/1e3:.2f}M ({fl['effective_reuse']:.2f}x) | "
                f"CE(0->2)={ce0:.3f}->{ce_end:.3f} | VRAM={vram:.0f}MB | 3-step={dt:.2f}s",
                flush=True,
            )
            del m, qm, opt
            torch.cuda.empty_cache()
        print("PREFLIGHT PASSED 100%!", flush=True)
        return

    for mname in chosen:
        row = train_and_eval_one(
            model_name=mname,
            train_ids=train_ids,
            val_ids=val_ids,
            val_bpt=val_bpt,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr_base=args.lr,
            seed=args.seed,
            out_dir=out_dir,
            device=device,
        )
        summary["models"][mname] = row
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(f"\nSaved Track 6A summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
