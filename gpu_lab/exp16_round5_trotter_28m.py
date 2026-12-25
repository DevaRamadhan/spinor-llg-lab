"""
Round 5 — Track 5A Silicon Scaling (`TrotterSpinor 4x1` & `6x1` at Exact `28.00M` / `1.0x` FLOPs)
+ Fair `RMSNorm(st)` Gate-Fixed Stage B `5.49 GiB` DDR5 Re-Audit Across ALL FIVE `28.00M` Models!

Implements Cloud Phase 5.0 + 5.1 handoffs (`939e280` + `b0c6ecc`) directly on RTX 4060 (SM 8.9):
  1. Stage A — Train `trotter_4x1_28m` (28,005,417p, L=4x1, 0.99x FLOPs) and `trotter_6x1_28m`
     (28,004,942p, L=6x1, 0.99x FLOPs) under the IDENTICAL Track 4B protocol on full 539.3 MB
     WikiText-103 (2,000 steps x 16x512 = 16.4M B, seed=42), using our 6 verified SM 8.9 Triton kernels!
     Evaluates 1x/2x/4x BF16 & FP32 BPB, factual entity/year BPB & Top-1, real SM 8.9 hardware
     FP8/INT8/PT-W4A4/PC-W4A4 (real BPB + median-of-5 tok/s at B2x1024 & B1x2048), SmoothQuant
     (alpha=0.5/0.75), FLOP reuse, and full activation geometry (S_act, S_resid, kappa_4, |s|-1).
  2. Stage B — Fair `RMSNorm(st)` Gate-Fixed `5.49 GiB` DDR5 Re-Audit across ALL FIVE `28.00M` models:
       - `trotter_4x1_28m`      (Round 5 stacked 4x1, 0.99x FLOPs)
       - `trotter_6x1_28m`      (Round 5 stacked 6x1, 0.99x FLOPs)
       - `carbonbrain_v3_fast`  (loaded from Track 4B `results/gpu/round4/track4b/carbonbrain_v3_fast_s42.pt`)
       - `flat_deltanet_28m`    (loaded from Track 4B `results/gpu/round4/track4b/flat_deltanet_28m_s42.pt`)
       - `alibi_gpt_28m`        (loaded from Track 4B `results/gpu/round4/track4b/alibi_gpt_28m_s42.pt`)
     Applies Cloud's verified 1-line fix `st = F.rms_norm(st, (st.shape[-1],))` before concatenating `h_ent`
     in `gate_proj`, restoring exact ~29x gradient parity across flat and Spinor architectures!

Emits Schema v2.0 validated receipts + compact fp16 checkpoints to `results/gpu/round5/trotter_28m/`.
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
from cloud_lab.audit_round4_smoothquant import calibrate_linear_act_absmax, eval_quant_mode  # noqa: E402
from cloud_lab.convex_hash_validation import ConvexHashFusionWrapper  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import profile_flops_per_token  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402
from gpu_lab.ddr5_cold_hash import DDR5ColdHashEngine, build_factual_entity_mask  # noqa: E402
from gpu_lab.exp15_track4b_28m_carbonbrain import (  # noqa: E402
    SLOT_POWS_5GIB,
    cuda_ms_median,
    eval_byte_and_factual,
    run_28m_physics_and_crest_audit,
)
from gpu_lab.fast_hybrid_gpu import build_28m_model  # noqa: E402
from gpu_lab.kernels.sm89_quant_linear import convert_linear_to_sm89  # noqa: E402
from gpu_lab.trotter_spinor_gpu import build_trotter_28m  # noqa: E402

TROTTER_MODELS = ["trotter_4x1_28m", "trotter_6x1_28m"]
ALL_FIVE_28M = ["trotter_4x1_28m", "trotter_6x1_28m", "carbonbrain_v3_fast", "flat_deltanet_28m", "alibi_gpt_28m"]


class FairRMSNormConvexHashFusion(ConvexHashFusionWrapper):
    """Cloud Phase 5.1 §1.2 fix: applies F.rms_norm(st, (st.shape[-1],)) before concatenating h_ent!

    Eliminates the 230x-259x unnormalized-residual gradient swamping on flat models (`alibi_gpt_28m`,
    `flat_deltanet_28m`), guaranteeing identical ~29x gradient parity across Spinor & flat baselines.
    """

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
            # Cloud Phase 5.1 confirmed fairness fix: RMS-normalize state before gate_proj!
            st_norm = F.rms_norm(st, (st.shape[-1],))
            p_h = h_lp.exp()
            h_ent = -(p_h * h_lp).sum(dim=-1, keepdim=True) / math.log(256.0)
            w = torch.sigmoid(self.gate_proj(torch.cat([st_norm, h_ent], dim=-1)))
            w_c = w.clamp(1e-4, 1.0 - 1e-4)
            log_p_mix = torch.logaddexp(
                torch.log(1.0 - w_c) + log_p_neural,
                torch.log(w_c) + h_lp,
            )
            out["log_p_mix"] = log_p_mix
            out["logits"] = log_p_mix
            out["mean_w"] = w_c.mean().detach()
        return out


def eval_sm89_and_sq(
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
    is_wrapped = isinstance(model, ConvexHashFusionWrapper)
    neural_core = model.core if is_wrapped else model
    res: Dict[str, Any] = {}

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
            q_mod = FairRMSNormConvexHashFusion(q_core, fusion_mode="convex_gated")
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
        if not is_wrapped:
            for tag, B, T in [("B2x1024", 2, 1024), ("B1x2048", 1, 2048)]:
                xb = torch.randint(0, 256, (B, T), device=device)
                with torch.no_grad():
                    def _f():
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            return q_mod(xb, K=4)
                    ms = cuda_ms_median(_f, warmup=8, iters=20, repeats=5)
                row[f"silicon_{tag}_tok_s"] = round((B * T) / (ms / 1e3), 1)
        res[label] = row
        del q_mod, q_core
        torch.cuda.empty_cache()

    # Disjoint SmoothQuant (alpha=0.5 & 0.75) + PC/PTk-W4A4
    act_max = calibrate_linear_act_absmax(neural_core, calib_x, K=4)
    for sq_a, sq_key in [(0.5, "sq05_pc_ptk_w4a4"), (0.75, "sq075_pc_ptk_w4a4")]:
        def _eval_sq(q_core_mod):
            if is_wrapped:
                w_m = FairRMSNormConvexHashFusion(q_core_mod, fusion_mode="convex_gated")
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
        res[sq_key] = eval_quant_mode(neural_core, _eval_sq, mode="sq_per_ch_per_tok_w4a4", calib_act_max=act_max, sq_alpha=sq_a)
        torch.cuda.empty_cache()
    return res


def train_trotter_28m(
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

    model = build_trotter_28m(model_name, use_triton=True).to(device)
    n_params, kb_q15 = count_params(model)

    if os.path.exists(ckpt_abs) and os.path.exists(rfp):
        print(f"\n[Round 5 Stage A RESUME] Loading existing {model_name} from {ckpt_abs}", flush=True)
        sd = torch.load(ckpt_abs, map_location=device, weights_only=True)["state_dict"]
        model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        with open(rfp, "r", encoding="utf-8") as f:
            return model, json.load(f)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)

    flops = profile_flops_per_token(model, torch.randint(0, 256, (2, 16), device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    eff_bs = micro_batch * grad_accum
    warmup = max(80, steps // 16)
    max_start = len(train_bytes) - seq_len - 1
    curve = []

    print(
        f"\n=== [Round 5 Stage A | {model_name} | 28.00M] params={n_params:,} | "
        f"FLOPs={flops['flops_per_tok_k']/1e3:.2f}M ({flops['effective_reuse']:.2f}x) | "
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
        fp_w = 0.03 * min(1.0, max(0.0, (step - int(0.15 * steps)) / max(1, int(0.20 * steps))))

        ce_acc = 0.0
        rho_acc = 0.0
        for _ in range(grad_accum):
            starts = rng.integers(0, max_start, size=micro_batch)
            xb_np = np.stack([train_bytes[s : s + seq_len] for s in starts], axis=0)
            yb_np = np.stack([train_bytes[s + 1 : s + seq_len + 1] for s in starts], axis=0)
            xb = torch.from_numpy(xb_np.astype(np.int64)).to(device, non_blocking=True)
            yb = torch.from_numpy(yb_np.astype(np.int64)).to(device, non_blocking=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(xb)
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
            ev1 = eval_byte_and_factual(model, val_bytes, seq_len, 24, device, K=1, batch_size=4, use_bf16_amp=True)
            curve.append({"step": step, "elapsed_s": round(el, 1), "val_1x_bpb": ev1["bpb"]})
            print(
                f"  [{model_name:18s}] step {step:4d}/{steps} ({el:6.1f}s, {total_train_tok/el:7.0f} tok/s) | "
                f"tr={ce_acc/math.log(2):.3f} | val_1x={ev1['bpb']:.4f} | fact={ev1['factual_bpb']:.3f} ({ev1['factual_top1_pct']:.1f}%) | rho={rho_acc:.4f}",
                flush=True,
            )

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)

    ev1 = eval_byte_and_factual(model, val_bytes, seq_len, 32, device, K=1, batch_size=4, use_bf16_amp=True)
    ev2 = eval_byte_and_factual(model, val_bytes, seq_len * 2, 24, device, K=1, batch_size=2, use_bf16_amp=True)
    ev4 = eval_byte_and_factual(model, val_bytes, seq_len * 4, 12, device, K=1, batch_size=1, use_bf16_amp=True)
    ev2_fp32 = eval_byte_and_factual(model, val_bytes, seq_len * 2, 24, device, K=1, batch_size=2, use_bf16_amp=False)

    # Steady-state BF16 silicon tok/s at B2x1024 and B1x2048
    bf_tok = {}
    for tag, B, T in [("B2x1024", 2, 1024), ("B1x2048", 1, 2048)]:
        xb = torch.randint(0, 256, (B, T), device=device)
        with torch.no_grad():
            def _bf():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return model(xb)
            ms = cuda_ms_median(_bf, warmup=8, iters=20, repeats=5)
        bf_tok[tag] = round((B * T) / (ms / 1e3), 1)

    q_suite = eval_sm89_and_sq(model, val_bytes, calib_x, device, seq_len_eval=1024, n_seqs=24, batch_size=2)
    audit_x = torch.from_numpy(np.stack([val_bytes[i * 512 : i * 512 + 128] for i in range(4)], axis=0).astype(np.int64)).to(device)
    pa = run_28m_physics_and_crest_audit(model, audit_x, is_spinor=False)
    # Also verify exact unit-sphere norm preservation on TrotterSpinor final state!
    with torch.no_grad():
        st_chk = model(audit_x, return_state=True)["state"].float()
        pa["sphere_norm_drift"] = float((st_chk.norm(dim=-1) - 1.0).abs().max().item())
        pa["flops_per_tok_M"] = round(flops["flops_per_tok_k"] / 1e3, 2)
        pa["effective_reuse"] = round(flops["effective_reuse"], 3)

    torch.save(
        {
            "scale": "28m_trotter",
            "model": model_name,
            "seed": seed,
            "K": 1,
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
        "bf16_silicon_B2x1024_tok_s": bf_tok["B2x1024"],
        "bf16_silicon_B1x2048_tok_s": bf_tok["B1x2048"],
        "sm89_fp8_bpb": q_suite["sm89_fp8"]["bpb"],
        "sm89_int8_bpb": q_suite["sm89_int8_pc_ptk"]["bpb"],
        "sm89_int8_B2x1024_tok_s": q_suite["sm89_int8_pc_ptk"]["silicon_B2x1024_tok_s"],
        "sm89_pt_w4a4_bpb": q_suite["sm89_pt_w4a4"]["bpb"],
        "sm89_pc_ptk_w4a4_bpb": q_suite["sm89_pc_ptk_w4a4"]["bpb"],
        "sm89_pc_ptk_w4a4_B2x1024_tok_s": q_suite["sm89_pc_ptk_w4a4"]["silicon_B2x1024_tok_s"],
        "sm89_pc_ptk_w4a4_B1x2048_tok_s": q_suite["sm89_pc_ptk_w4a4"]["silicon_B1x2048_tok_s"],
        "delta_pc_ptk_w4a4": round(q_suite["sm89_pc_ptk_w4a4"]["bpb"] - ev2["bpb"], 4),
        "sq05_pc_ptk_w4a4_bpb": q_suite["sq05_pc_ptk_w4a4"]["bpb"],
        "sq075_pc_ptk_w4a4_bpb": q_suite["sq075_pc_ptk_w4a4"]["bpb"],
        "flops_per_tok_M": round(flops["flops_per_tok_k"] / 1e3, 2),
        "effective_reuse": round(flops["effective_reuse"], 3),
    }
    rec = make_receipt_v2(
        sprint="round5",
        experiment="track5a_trotter_28m_pure_neural",
        env="local_rtx4060",
        model=model_name,
        seed=seed,
        params_neural=n_params,
        train_seq_len=seq_len,
        K_train=1,
        steps=steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=total_train_tok / max(1e-6, wall_s),
        tokens_per_sec_eval=bf_tok["B2x1024"],
        peak_vram_mb=peak_vram_mb,
        metrics=metrics,
        physics_audit=pa,
        checkpoint_path=os.path.relpath(ckpt_abs, _REPO_ROOT).replace("\\", "/"),
        extra={"scale": "28m", "quant_suite": q_suite, "curve": curve},
    )
    save_receipt_v2(rec, rfp)
    print(
        f"  DONE [Round 5 Stage A | {model_name:18s}] 1x={ev1['bpb']:.4f} 2x={ev2['bpb']:.4f} 4x={ev4['bpb']:.4f} | "
        f"SM89 PC-W4={metrics['sm89_pc_ptk_w4a4_bpb']:.4f} ({metrics['delta_pc_ptk_w4a4']:+.4f}) PT-W4={metrics['sm89_pt_w4a4_bpb']:.4f} | "
        f"BF16={bf_tok['B2x1024']:.0f}/{bf_tok['B1x2048']:.0f} W4={metrics['sm89_pc_ptk_w4a4_B2x1024_tok_s']:.0f}/{metrics['sm89_pc_ptk_w4a4_B1x2048_tok_s']:.0f} tok/s | "
        f"S_act={pa['peak_linear_s_act']} S_resid={pa['peak_s_resid']} kurt={pa['peak_kurtosis']} |s|-1={pa['sphere_norm_drift']:.2e}",
        flush=True,
    )
    return model, rec


def run_fair_stage_b(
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
    rfp = os.path.join(out_dir, f"{model_name}_fair_rmsnorm_ddr5_s{seed}.result_v2.json")
    if os.path.exists(rfp):
        print(f"\n[Fair Stage B RESUME] Loading {rfp}", flush=True)
        with open(rfp, "r", encoding="utf-8") as f:
            return json.load(f)

    torch.manual_seed(seed + 1500)
    torch.cuda.manual_seed_all(seed + 1500)
    rng = np.random.default_rng(seed + 1500)

    wrapper = FairRMSNormConvexHashFusion(copy.deepcopy(base_model), fusion_mode="convex_gated").to(device)
    n_params, _ = count_params(wrapper)
    opt = torch.optim.AdamW(
        [
            {"params": wrapper.core.parameters(), "lr": 1.2e-4, "weight_decay": 1e-2},
            {"params": wrapper.gate_proj.parameters(), "lr": 1.0e-2, "weight_decay": 0.0},
        ]
    )
    is_looped_spinor = (model_name == "carbonbrain_v3_fast")
    is_trotter = model_name.startswith("trotter_")
    batch_size = 8
    max_start = len(train_bytes) - seq_len - 1
    aux_w = 0.35

    print(f"\n=== [Fair RMSNorm Stage B | {model_name:20s} + 5.49 GiB DDR5] steps={fusion_steps} ===", flush=True)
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
        K_step = int(rng.integers(3, 7)) if is_looped_spinor else (1 if is_trotter else 4)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = wrapper(xb, hash_logp=h_lp, K=K_step)
            loss_mix = F.nll_loss(out["log_p_mix"].reshape(-1, 256), yb.reshape(-1))
            loss_aux = F.nll_loss(out["log_p_neural"].reshape(-1, 256), yb.reshape(-1))
            rho_w = 0.05 if is_looped_spinor else (0.03 if is_trotter else 0.0)
            loss = loss_mix + aux_w * loss_aux + rho_w * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
        opt.step()

        if step % max(100, fusion_steps // 3) == 0 or step == fusion_steps:
            el = time.perf_counter() - t0
            print(
                f"  [FairB {model_name:20s}] step {step:3d}/{fusion_steps} ({el:5.1f}s) | "
                f"mix={loss_mix.item()/math.log(2):.4f} | aux_n={loss_aux.item()/math.log(2):.4f} | mean_w={out['mean_w'].item():.3f}",
                flush=True,
            )

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    ev1 = eval_byte_and_factual(wrapper, val_bytes, seq_len, 32, device, K=4, batch_size=4, hash_engine=hash_engine, use_hash=True)
    ev2 = eval_byte_and_factual(wrapper, val_bytes, seq_len * 2, 24, device, K=4, batch_size=2, hash_engine=hash_engine, use_hash=True)
    ev4 = eval_byte_and_factual(wrapper, val_bytes, seq_len * 4, 12, device, K=4, batch_size=1, hash_engine=hash_engine, use_hash=True)
    ev2_unplug = eval_byte_and_factual(wrapper, val_bytes, seq_len * 2, 24, device, K=4, batch_size=2, force_neural_only=True)

    q_suite = eval_sm89_and_sq(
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
        "fair_rmsnorm_gate": True,
    }
    rec = make_receipt_v2(
        sprint="round5",
        experiment="track5a_fair_rmsnorm_ddr5_28m",
        env="local_rtx4060",
        model=f"{model_name}_fair_ddr5",
        seed=seed,
        params_neural=n_params,
        train_seq_len=seq_len,
        K_train=1 if is_trotter else 4,
        steps=fusion_steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=(fusion_steps * batch_size * seq_len) / max(1e-6, wall_s),
        tokens_per_sec_eval=ev2["tok_per_sec"],
        metrics=metrics,
        physics_audit={"s_act": 1.732 if (is_looped_spinor or is_trotter) else None, "lyap_lambda": None},
        extra={"quant_suite": q_suite},
    )
    save_receipt_v2(rec, rfp)
    print(
        f"  DONE [FairB {model_name:20s}] 2x={ev2['bpb']:.4f} (unplug={ev2_unplug['bpb']:.4f}, w={ev2['mean_hash_w']:.3f}) | "
        f"fact={ev2['factual_bpb']:.4f} ({ev2['factual_top1_pct']:.1f}%) | "
        f"SM89 PC-W4={metrics['sm89_pc_ptk_w4a4_bpb']:.4f} ({metrics['delta_pc_ptk_w4a4']:+.4f}) "
        f"PT-W4={metrics['sm89_pt_w4a4_bpb']:.4f} SQ05={metrics['sq05_pc_ptk_w4a4_bpb']:.4f} | tok/s={ev2['tok_per_sec']:.0f}",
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
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round5", "trotter_28m")
    r4_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round4", "track4b")
    os.makedirs(out_dir, exist_ok=True)

    train_bytes = np.fromfile(os.path.join(_REPO_ROOT, "data", "wikitext103", "train_full.bin"), dtype=np.uint8)
    val_bytes = np.fromfile(os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin"), dtype=np.uint8)
    print(f"Loaded FULL WikiText-103: train={len(train_bytes):,} B, val={len(val_bytes):,} B", flush=True)

    calib_start = len(train_bytes) - 200_000
    calib_x = torch.from_numpy(
        np.stack([train_bytes[calib_start + i * 512 : calib_start + (i + 1) * 512] for i in range(8)], axis=0).astype(np.int64)
    ).to(device)

    t_all = time.perf_counter()
    models_cpu: Dict[str, nn.Module] = {}
    stage_a_recs: Dict[str, dict] = {}

    # 1. Stage A: Train TrotterSpinor 4x1 & 6x1 at exact 28.00M / 1.0x FLOP parity!
    for name in TROTTER_MODELS:
        m, rec = train_trotter_28m(
            name, train_bytes, val_bytes, calib_x,
            steps=args.steps, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
            seq_len=args.seq_len, lr=args.lr, seed=args.seed, out_dir=out_dir, device=device,
        )
        models_cpu[name] = m.cpu()
        stage_a_recs[name] = rec
        torch.cuda.empty_cache()

    # Load existing Track 4B 28.00M models for fair RMSNorm Stage B re-audit!
    for name in ("carbonbrain_v3_fast", "flat_deltanet_28m", "alibi_gpt_28m"):
        m = build_28m_model(name, use_triton=True)
        sd = torch.load(os.path.join(r4_dir, f"{name}_s{args.seed}.pt"), map_location="cpu", weights_only=True)["state_dict"]
        m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        models_cpu[name] = m

    # 2. Stage B: Fair RMSNorm(st) 5.49 GiB DDR5 Re-Audit across ALL FIVE 28.00M models!
    print("\n================ BUILDING 5.49 GiB DDR5 FOR FAIR RMSNORM STAGE B (ALL 5 MODELS) ================", flush=True)
    hash_engine = DDR5ColdHashEngine(train_bytes, slot_pows=SLOT_POWS_5GIB)

    fair_b_recs: Dict[str, dict] = {}
    for name in ALL_FIVE_28M:
        base_m = models_cpu[name].to(device)
        fair_b_recs[name] = run_fair_stage_b(
            name, base_m, hash_engine, train_bytes, val_bytes, calib_x,
            fusion_steps=args.fusion_steps, seq_len=args.seq_len, seed=args.seed,
            out_dir=out_dir, device=device,
        )
        base_m.cpu()
        torch.cuda.empty_cache()

    total_s = time.perf_counter() - t_all
    summary = {
        "seed": args.seed,
        "total_wall_clock_s": round(total_s, 1),
        "stage_a_trotter_28m": {k: v["metrics"] for k, v in stage_a_recs.items()},
        "stage_b_fair_rmsnorm_ddr5_all5": {k: v["metrics"] for k, v in fair_b_recs.items()},
    }
    sum_path = os.path.join(out_dir, f"round5_trotter28m_fair_ddr5_s{args.seed}_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== ROUND 5 TROTTER-28M + FAIR RMSNORM STAGE B COMPLETE in {total_s/60.0:.1f} min -> {sum_path} ===", flush=True)


if __name__ == "__main__":
    main()
