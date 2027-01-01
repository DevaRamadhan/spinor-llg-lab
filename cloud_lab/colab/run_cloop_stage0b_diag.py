"""
C-Loop Stage 0b — Forensic Diagnostic & Fix Verification Runner (Blackwell G4 / L4 / RTX 4060)
==============================================================================================

Surgically resolves all 3 findings surfaced by Blackwell G4 Stage 0 (`5bd53b1`) in ~8 min on G4:

  Diag 1 (Check 1 Proof & Fix):
    - Reproduces `chunk_tok=32 + TF32` (`~2.1e-3`) vs `chunk_tok=16 + TF32` vs `chunk_tok=16 + IEEE`
      (`~3e-6 <= 1e-3`), and re-runs `run_check1_dp2_kernel(device)` to confirm Check 1 is GREEN.

  Diag 2 (Check 3 Full Cap-Swap Audit on Archived `C_FlatGDN_8M_s43_90pct_bf16.pt`):
    - Verifies unpatched `BandedSinkSharedKVWindow` matches `legacy_3vec_2` (`spatial_bound = 2.0`),
    - Evaluates ALL 4 caps on the exact frozen checkpoint:
        (a) `legacy_3vec_2`   : `bound_field_so3(x, 2.0)` (true legacy C training cap)
        (b) `elem_tanh_2`     : `2.0 * tanh(x / 2.0)`     (same bound `2.0`, removes `d % 3`)
        (c) `elem_tanh_24`    : `24.0 * tanh(x / 24.0)`   (Opus v1.1 spec — removes `2.0` cap!)
        (d) `uncapped`        : `x`                       (measures exact saturation impact)
    - Logs exact pre-cap activation quantiles (`p50..p99.9, max`, `share(|x|>2, >4)`, `share(||x||_2>2, >4)`).

  Diag 3 (Check 4 `S_3` 9-Arm Causal Isolation Matrix + Loop-Twin Preview):
    - Uses BIT-EXACT Suite 4B 50%-distractor `S_3` data stream (`rng(78000)`, `rng(79000+L)`, `B=32, L_tr=32`)
      and evaluates BOTH in-distribution `L=32` and OOD `L=128..2048` plus `L0..L3` `beta/gamma` op vs dist stats:
        A0_stage0_exact_800       : Exact Stage 0 HardenedC (`800` steps, `o_proj=0.02`, `bet_b=-0.7..-2.0`, `silu(v)`, `conv=True`)
        A1_c_init_0007_800        : Revert `o_proj/w_down` redraw `0.02 -> 0.00707` (`800` steps)
        A2_horizon_2400           : Exact Stage 0 HardenedC extended `800 -> 2,400` steps
        A3_beta0_init_800         : `gate_proj.bias` beta init `0.0` (`beta=1.0`), `800` steps
        A4_beta0_init_2400        : `gate_proj.bias` beta init `0.0` (`beta=1.0`), `2,400` steps
        A5_linear_v_2400          : Remove `F.silu` on `v1, v2` (matching `ReferenceDP2`), `2,400` steps
        A6_dp1_decayfirst_2400    : `dp_steps=1` iso-param (`353K`, `d_ff=128`), `2,400` steps
        A7_clean_deltaproduct_2400: `bet_b=0.0` + linear `v` + NO `qkv_conv(4)` (pure DeltaProduct-2 upper bound), `2,400` steps
        A8_high_gate_lr_2400      : Exact Stage 0 HardenedC (zero arch changes!) with `base_lr=0.012` (3x gate/embed LR), `2,400` steps
    - Automatically expands the best C-compatible `2400`-step arm to full `8` seeds (`42..49`) AND runs a `4`-seed
      `loop` twin (`R=4, R=8`, `r_pre ~ U{0..5}`) comparison as an early G4 `S_3` preview!

Crash-safe per-arm JSON persistence + Drive mirroring. Zero `.pt` committed.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CLOUD_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_CLOUD_DIR, ".."))
_CLOOP_KIT_DIR = os.path.join(_CLOUD_DIR, "cloop_kit")
for _p in (_REPO_ROOT, _CLOOP_KIT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloop import config as C  # noqa: E402
from cloop.depth import DepthSampler, depth_seed  # noqa: E402
from cloop.losses import lm_loss  # noqa: E402
from cloop.models import RefSpec, build_tiny_twins, non_embedding_params  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, validate_receipt_v2  # noqa: E402
from cloud_lab.colab.hardened_c_cloop import (  # noqa: E402
    HARDENED_C_S3_SPEC,
    HardenedCNameRoutedOptimizer,
    HardenedFlatGDNDP2Mixer,
    make_hardened_c_stack_factory,
    set_model_track_stats,
    set_model_wy_mode,
)
from cloud_lab.colab.triton_wy_gated_deltanet import (  # noqa: E402
    _HAS_TRITON,
    compute_gdn_dp2,
    eager_gdn_dp2_scan,
    stream_gdn_dp2_with_state,
)
from cloud_lab.colab.run_cloop_stage0 import (  # noqa: E402
    _find_archived_c_ckpt,
    _ieee_fp32_matmul,
    run_check1_dp2_kernel,
)
from cloud_lab.colab.run_round11_48m_v3_colab import wsd_lr_factor  # noqa: E402
from cloud_lab.colab.run_round15_1d_exp37c_fix_and_37d_colab import get_amp_ctx_and_scaler  # noqa: E402
from cloud_lab.colab.run_step1_5b_8m_factorial import (  # noqa: E402
    _FastTokWrapper,
    _atomic_write_json,
    _clip_grad_norm,
    _mirror_file,
    _sanitize_json_obj,
    configure_vm_max_power,
)
from cloud_lab.colab.run_step1_5c_crucible import (  # noqa: E402
    BandedSinkSharedKVWindow,
    sample_distractor_s3_batch,
)


# =============================================================================
# Diag 1: Check 1 TF32 vs IEEE & chunk_tok=32 vs 16 Proof
# =============================================================================

def run_diag1_check1_proof(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Stage 0b — Diag 1/3] Check 1 TF32 vs IEEE & chunk_tok=32 vs 16 Proof ===", flush=True)
    torch.manual_seed(42)
    B, T, Nc, dk, dv = 1, 530, 4, 32, 32
    q = F.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1)
    k1 = F.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1)
    k2 = F.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1)
    v1 = torch.randn(B, T, Nc, dv, device=device)
    v2 = torch.randn(B, T, Nc, dv, device=device)
    b1 = 2.0 * torch.sigmoid(torch.randn(B, T, Nc, device=device) * 2.0)
    b2 = 2.0 * torch.sigmoid(torch.randn(B, T, Nc, device=device) * 2.0)
    gam = torch.sigmoid(torch.randn(B, T, Nc, device=device) * 2.0)

    def _run_stream(chunk_tok: int, ieee: bool) -> Dict[str, float]:
        ctx = _ieee_fp32_matmul() if ieee else torch.no_grad()
        with torch.no_grad(), ctx:
            out_e, M_e = eager_gdn_dp2_scan(q, k1, v1, b1, k2, v2, b2, gam, dp_steps=2)
            out_w = compute_gdn_dp2(q, k1, v1, b1, k2, v2, b2, gam, dp_steps=2, wy_mode="wy_ieee", chunk_size=32)
            M_st = torch.zeros((B, Nc, dk, dv), device=device, dtype=torch.float32)
            p1, M_st = stream_gdn_dp2_with_state(
                q[:, :510], k1[:, :510], v1[:, :510], b1[:, :510],
                k2[:, :510], v2[:, :510], b2[:, :510], gam[:, :510],
                M_st, dp_steps=2, chunk_tok=chunk_tok,
            )
            outs = [p1]
            for t in range(510, T):
                ot, M_st = stream_gdn_dp2_with_state(
                    q[:, t : t + 1], k1[:, t : t + 1], v1[:, t : t + 1], b1[:, t : t + 1],
                    k2[:, t : t + 1], v2[:, t : t + 1], b2[:, t : t + 1], gam[:, t : t + 1],
                    M_st, dp_steps=2, chunk_tok=chunk_tok,
                )
                outs.append(ot)
            out_s = torch.cat(outs, dim=1)
        return {
            "wy_vs_eager": float((out_w - out_e).abs().max().item()),
            "stream_vs_eager": float((out_s - out_e).abs().max().item()),
            "m_end_err": float((M_st - M_e).abs().max().item()),
        }

    matrix = {
        "tf32_chunk32": _run_stream(32, ieee=False),
        "tf32_chunk16": _run_stream(16, ieee=False),
        "ieee_chunk32": _run_stream(32, ieee=True),
        "ieee_chunk16": _run_stream(16, ieee=True),
    }
    check1_fixed = run_check1_dp2_kernel(device)
    print(
        f"  [Diag 1] tf32_c32={matrix['tf32_chunk32']['stream_vs_eager']:.2e} | "
        f"tf32_c16={matrix['tf32_chunk16']['stream_vs_eager']:.2e} | "
        f"ieee_c16={matrix['ieee_chunk16']['stream_vs_eager']:.2e} | "
        f"check1_fixed_PASS={check1_fixed['pass']}",
        flush=True,
    )
    return {"matrix": matrix, "check1_fixed": check1_fixed, "pass": bool(check1_fixed["pass"])}


# =============================================================================
# Diag 2: Check 3 Full 4-Cap Sweep & Pre-Cap Activation Quantiles
# =============================================================================

def run_diag2_cap_audit(device: torch.device, ckpt_path: str, search_dirs: List[str], smoke_test: bool) -> Dict[str, Any]:
    print("\n=== [Stage 0b — Diag 2/3] Check 3 Full 4-Cap Sweep & Activation Quantiles ===", flush=True)
    found_ckpt, tmp_dir = _find_archived_c_ckpt(ckpt_path, search_dirs)
    try:
        if found_ckpt is None:
            torch.manual_seed(0)
            x = torch.randn(4, 256, 128, 3, device=device) * 1.5
            r = x.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            return {
                "archived_ckpt_used": False,
                "note": "No archived C checkpoint found (expected in CPU smoke test).",
                "synthetic_diff_2vec_vs_2elem": float((x * (2.0 * torch.tanh(r / 2.0) / r) - 2.0 * torch.tanh(x / 2.0)).abs().max().item()),
                "synthetic_diff_2vec_vs_24elem": float((x * (2.0 * torch.tanh(r / 2.0) / r) - 24.0 * torch.tanh(x / 24.0)).abs().max().item()),
                "pass": bool(smoke_test),
            }

        from cloud_lab.colab import run_step1_5c_r_rescue_vs_hybrid as _r22
        from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6
        from cloud_lab.audit_round8_track8c_48m import PYTHON_CODE_BLOCKS

        specs = _r22.build_r22_8m_specs(smoke_test=False)
        ck = torch.load(found_ckpt, map_location="cpu", weights_only=False)
        sd = ck["swa90_sd"] if ck.get("swa90_sd") is not None else ck["raw90_sd"]
        mdl = _r22.build_r22_model(specs["C_FlatGDN"], 8192).eval()
        _r22.attach_inplace_ste(mdl)
        _r22.set_inplace_ste_active(mdl, False)
        mdl.load_state_dict(sd, strict=True)
        mdl.readout.weight = mdl.embed.weight
        mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
        mdl.to(device)

        win_bounds = [float(blk.mixer.spatial_bound) for blk in mdl.blocks if isinstance(blk.mixer, BandedSinkSharedKVWindow)]
        assert len(win_bounds) >= 1

        tok = _FastTokWrapper(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
        val_texts = list(WIKI_BLOCKS_R6[-4:]) + list(PYTHON_CODE_BLOCKS[-4:])
        raw_bytes = sum(len(t.encode("utf-8")) for t in val_texts)
        ids = []
        for t in val_texts:
            ids.extend(tok.encode_ids(t) + [tok.eos_id])
        ids_t = torch.tensor(ids, dtype=torch.long, device=device)
        T_eval = 512 if smoke_test else 1024
        n_win = max(1, (len(ids) - 1) // T_eval)
        bpt = float(raw_bytes) / max(1.0, float(len(ids)))

        def _eval_native() -> float:
            tot_loss, tot_tok = 0.0, 0
            with torch.no_grad():
                for wi in range(n_win):
                    s0 = wi * T_eval
                    xb = ids_t[s0 : s0 + T_eval].unsqueeze(0)
                    yb = ids_t[s0 + 1 : s0 + T_eval + 1].unsqueeze(0)
                    lg = mdl(xb)["logits"].float()
                    tot_loss += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="sum").item())
                    tot_tok += int(yb.numel())
            return (tot_loss / max(1, tot_tok)) / (math.log(2.0) * bpt)

        bpb_native = _eval_native()

        precap_abs_list: List[torch.Tensor] = []
        precap_r_list: List[torch.Tensor] = []

        def _eval_cap_mode(mode: str, record_stats: bool = False) -> float:
            orig_fwds = {}
            for blk in mdl.blocks:
                if isinstance(blk.mixer, BandedSinkSharedKVWindow):
                    wmod = blk.mixer
                    orig_fwds[wmod] = wmod.forward

                    def _make_fwd(wm, m_cap, rec):
                        def _patched(s_dir, m_obs, wy_mode="wy_train"):
                            B_, T_, H_, _ = s_dir.shape
                            m_flat = m_obs.reshape(B_, T_, 3 * H_)
                            short = wm.short_conv(F.pad(m_flat.transpose(1, 2), (2, 0))).transpose(1, 2).reshape(B_, T_, H_, 3)
                            qkv_c = wm.qkv_conv(F.pad(wm.qkv_proj(m_flat).transpose(1, 2), (3, 0))).transpose(1, 2)
                            q_r, k_r, v_r = torch.split(qkv_c, [wm.d_q, wm.d_kv, wm.d_kv], dim=-1)
                            og = torch.sigmoid(wm.o_gate(m_flat).float())
                            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                                q_ = F.normalize(q_r.float().reshape(B_, T_, wm.n_qh, wm.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
                                k_ = F.normalize(k_r.float().reshape(B_, T_, wm.n_kvh, wm.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
                                v_ = v_r.float().reshape(B_, T_, wm.n_kvh, wm.d_hd).transpose(1, 2)
                                ctx_h = wm._banded_attn(q_, k_, v_, L_pre=0)
                                ctx = ctx_h.transpose(1, 2).reshape(B_, T_, wm.d_q) * og
                            out_w = wm.spatial_out(ctx.to(short.dtype)).reshape(B_, T_, H_, 3)
                            a_h3 = wm.alpha_short.to(short.dtype) * short + wm.alpha_win.to(short.dtype) * out_w
                            af = a_h3.float()
                            r = af.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                            if rec:
                                precap_abs_list.append(af.abs().reshape(-1).detach().cpu())
                                precap_r_list.append(r.reshape(-1).detach().cpu())
                            if m_cap == "legacy_3vec_2":
                                return (af * (2.0 * torch.tanh(r / 2.0) / r)).to(short.dtype)
                            if m_cap == "elem_tanh_2":
                                return (2.0 * torch.tanh(af / 2.0)).to(short.dtype)
                            if m_cap == "elem_tanh_24":
                                return (24.0 * torch.tanh(af / 24.0)).to(short.dtype)
                            if m_cap == "uncapped":
                                return af.to(short.dtype)
                            raise ValueError(m_cap)
                        return _patched
                    wmod.forward = _make_fwd(wmod, mode, record_stats)
            assert len(orig_fwds) >= 1
            tot_loss, tot_tok = 0.0, 0
            with torch.no_grad():
                for wi in range(n_win):
                    s0 = wi * T_eval
                    xb = ids_t[s0 : s0 + T_eval].unsqueeze(0)
                    yb = ids_t[s0 + 1 : s0 + T_eval + 1].unsqueeze(0)
                    lg = mdl(xb)["logits"].float()
                    tot_loss += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="sum").item())
                    tot_tok += int(yb.numel())
            for wm, of in orig_fwds.items():
                wm.forward = of
            return (tot_loss / max(1, tot_tok)) / (math.log(2.0) * bpt)

        bpb_legacy_2 = _eval_cap_mode("legacy_3vec_2", record_stats=True)
        bpb_elem_2 = _eval_cap_mode("elem_tanh_2")
        bpb_elem_24 = _eval_cap_mode("elem_tanh_24")
        bpb_uncapped = _eval_cap_mode("uncapped")

        abs_all = torch.cat(precap_abs_list)
        r_all = torch.cat(precap_r_list)
        qs = [0.50, 0.90, 0.95, 0.99, 0.999]
        abs_q = {f"p{int(q*1000)/10:g}": round(float(torch.quantile(abs_all, q).item()), 4) for q in qs}
        abs_q["max"] = round(float(abs_all.max().item()), 4)
        r_q = {f"p{int(q*1000)/10:g}": round(float(torch.quantile(r_all, q).item()), 4) for q in qs}
        r_q["max"] = round(float(r_all.max().item()), 4)

        res = {
            "archived_ckpt_used": True,
            "ckpt_basename": os.path.basename(found_ckpt),
            "true_legacy_spatial_bounds": win_bounds,
            "native_vs_patched_legacy_diff": round(abs(bpb_native - bpb_legacy_2), 6),
            "bpb": {
                "native_unpatched": round(bpb_native, 6),
                "legacy_3vec_2": round(bpb_legacy_2, 6),
                "elem_tanh_2": round(bpb_elem_2, 6),
                "elem_tanh_24": round(bpb_elem_24, 6),
                "uncapped": round(bpb_uncapped, 6),
            },
            "delta_vs_legacy_3vec_2": {
                "elem_tanh_2": round(bpb_elem_2 - bpb_legacy_2, 6),
                "elem_tanh_24": round(bpb_elem_24 - bpb_legacy_2, 6),
                "uncapped": round(bpb_uncapped - bpb_legacy_2, 6),
            },
            "precap_abs_x_quantiles": abs_q,
            "precap_norm_r_quantiles": r_q,
            "shares": {
                "abs_x_gt_2": round(float((abs_all > 2.0).float().mean().item()), 6),
                "abs_x_gt_4": round(float((abs_all > 4.0).float().mean().item()), 6),
                "norm_r_gt_2": round(float((r_all > 2.0).float().mean().item()), 6),
                "norm_r_gt_4": round(float((r_all > 4.0).float().mean().item()), 6),
            },
            "pass": bool(abs(bpb_native - bpb_legacy_2) < 1e-4),
        }
        print(
            f"  [Diag 2] true_bound={win_bounds} | legacy_3vec_2={bpb_legacy_2:.4f} | "
            f"elem_2={bpb_elem_2:.4f} (Δ={bpb_elem_2-bpb_legacy_2:+.4f}) | "
            f"elem_24={bpb_elem_24:.4f} (Δ={bpb_elem_24-bpb_legacy_2:+.4f}) | "
            f"uncap={bpb_uncapped:.4f} (Δ={bpb_uncapped-bpb_legacy_2:+.4f}) | "
            f"||x||_2>2: {res['shares']['norm_r_gt_2']:.2%}, |x|>4: {res['shares']['abs_x_gt_4']:.2%}",
            flush=True,
        )
        del mdl
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return res
    finally:
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


# =============================================================================
# Diag 3: Check 4 S_3 9-Arm Causal Isolation Matrix + Loop-Twin Preview
# =============================================================================

def _apply_mixer_overrides(
    mdl: nn.Module,
    beta_init_zero: bool = False,
    linear_v: bool = False,
    disable_qkv_conv: bool = False,
    revert_out_std: Optional[float] = None,
    seed: int = 42,
) -> None:
    """Apply clean surgical ablations on HardenedFlatGDNDP2Mixer blocks."""
    g_rng = torch.Generator().manual_seed(seed + 777)
    for blk in mdl.modules():
        if isinstance(blk, HardenedFlatGDNDP2Mixer):
            if beta_init_zero:
                with torch.no_grad():
                    if blk.dp_steps == 2:
                        blk.gate_proj.bias[: 2 * blk.n_heads].zero_()
                    else:
                        blk.gate_proj.bias[: blk.n_heads].zero_()
            if revert_out_std is not None:
                with torch.no_grad():
                    blk.o_proj.weight.normal_(mean=0.0, std=revert_out_std, generator=g_rng)
            if linear_v or disable_qkv_conv:
                _lin_v = bool(linear_v)
                _no_conv = bool(disable_qkv_conv)

                def _make_fwd(m_ref: HardenedFlatGDNDP2Mixer):
                    def _fwd(h: torch.Tensor, state: Any = None):
                        assert state is None, "Diag 3 surgical mixer override only runs stateless S_3 forward"
                        B, T, _ = h.shape
                        Nc, dk, dv = m_ref.n_heads, m_ref.d_k, m_ref.d_v
                        wd = torch.promote_types(h.dtype, torch.float32)
                        qkv_p = m_ref.qkv_proj(h)
                        if _no_conv:
                            qkv_c = qkv_p
                        else:
                            qkv_c = m_ref.qkv_conv(F.pad(qkv_p.transpose(1, 2), (3, 0))).transpose(1, 2)
                        gates = m_ref.gate_proj(h).to(wd)
                        og = torch.sigmoid(m_ref.o_gate(h).to(wd))
                        with torch.amp.autocast(device_type=h.device.type, enabled=False):
                            if m_ref.dp_steps == 2:
                                q_r, k1_r, k2_r, v1_r, v2_r = torch.split(
                                    qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1
                                )
                                q = F.normalize(F.silu(q_r.to(wd)).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                                k1 = F.normalize(F.silu(k1_r.to(wd)).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                                k2 = F.normalize(F.silu(k2_r.to(wd)).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                                v1 = (v1_r.to(wd) if _lin_v else F.silu(v1_r.to(wd))).reshape(B, T, Nc, dv)
                                v2 = (v2_r.to(wd) if _lin_v else F.silu(v2_r.to(wd))).reshape(B, T, Nc, dv)
                                b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
                                b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
                                gam = torch.sigmoid(gates[..., 2 * Nc :])
                                mem = compute_gdn_dp2(
                                    q, k1, v1, b1, k2, v2, b2, gam, dp_steps=2,
                                    wy_mode=m_ref.wy_mode, chunk_size=m_ref.chunk_size,
                                )
                                if m_ref.track_stats:
                                    exp_cnt = int(((gam * (1.0 - b1)) <= -1.0).sum().item() + ((gam * (1.0 - b2)) <= -1.0).sum().item())
                                    m_ref.last_stats = {"expansive_eig_count": float(exp_cnt)}
                            else:
                                q_r, k1_r, v1_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
                                q = F.normalize(F.silu(q_r.to(wd)).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                                k1 = F.normalize(F.silu(k1_r.to(wd)).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                                v1 = (v1_r.to(wd) if _lin_v else F.silu(v1_r.to(wd))).reshape(B, T, Nc, dv)
                                b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
                                gam = torch.sigmoid(gates[..., Nc:])
                                mem = compute_gdn_dp2(
                                    q, k1, v1, b1, None, None, None, gam, dp_steps=1,
                                    wy_mode=m_ref.wy_mode, chunk_size=m_ref.chunk_size,
                                )
                                if m_ref.track_stats:
                                    exp_cnt = int(((gam * (1.0 - b1)) <= -1.0).sum().item())
                                    m_ref.last_stats = {"expansive_eig_count": float(exp_cnt)}
                        return m_ref.o_proj((mem.reshape(B, T, m_ref.dm_v) * og).to(h.dtype)), None
                    return _fwd

                blk.forward = _make_fwd(blk)
                if _no_conv:
                    blk.qkv_conv.weight.requires_grad_(False)
        elif revert_out_std is not None and hasattr(blk, "w_down") and isinstance(blk.w_down, nn.Linear):
            with torch.no_grad():
                blk.w_down.weight.normal_(mean=0.0, std=revert_out_std, generator=g_rng)


@torch.no_grad()
def _inspect_l0_gates(mdl: nn.Module, ex32: torch.Tensor) -> Dict[str, float]:
    """Measure L0 beta/gamma separation on group-op vs distractor tokens."""
    is_op = (ex32 < 6)
    is_dist = (ex32 >= 6)
    x = mdl.embed(ex32)
    blk0 = mdl.blocks[0] if hasattr(mdl, "blocks") else mdl.core.blocks[0]
    h = blk0.norm1(x)
    g = blk0.mixer.gate_proj(h).float()
    Nc = blk0.mixer.n_heads
    b1 = 2.0 * torch.sigmoid(g[..., :Nc])
    if blk0.mixer.dp_steps == 2:
        b2 = 2.0 * torch.sigmoid(g[..., Nc : 2 * Nc])
        gm = torch.sigmoid(g[..., 2 * Nc :])
        return {
            "L0_b1_op_mean": round(float(b1[is_op].mean().item()), 3),
            "L0_b1_op_max": round(float(b1[is_op].max().item()), 3),
            "L0_b1_dist_mean": round(float(b1[is_dist].mean().item()), 3),
            "L0_b2_op_mean": round(float(b2[is_op].mean().item()), 3),
            "L0_b2_dist_mean": round(float(b2[is_dist].mean().item()), 3),
            "L0_gam_op_mean": round(float(gm[is_op].mean().item()), 4),
            "L0_gam_dist_mean": round(float(gm[is_dist].mean().item()), 4),
        }
    gm = torch.sigmoid(g[..., Nc:])
    return {
        "L0_b1_op_mean": round(float(b1[is_op].mean().item()), 3),
        "L0_b1_op_max": round(float(b1[is_op].max().item()), 3),
        "L0_b1_dist_mean": round(float(b1[is_dist].mean().item()), 3),
        "L0_gam_op_mean": round(float(gm[is_op].mean().item()), 4),
        "L0_gam_dist_mean": round(float(gm[is_dist].mean().item()), 4),
    }


def _train_and_eval_s3_arm(
    arm_cfg: Dict[str, Any],
    seeds: List[int],
    tr_x_all: torch.Tensor,
    tr_y_all: torch.Tensor,
    ev_sets: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_ctx,
    scaler,
    smoke_test: bool,
) -> Dict[str, Any]:
    steps = int(arm_cfg["steps_smoke"] if smoke_test else arm_cfg["steps"])
    dp_steps = int(arm_cfg.get("dp_steps", 2))
    is_loop = bool(arm_cfg.get("is_loop", False))
    base_lr = float(arm_cfg.get("base_lr", 0.004))
    muon_lr = float(arm_cfg.get("muon_lr", 0.028))
    lr_mult = float(arm_cfg.get("lr_mult", 1.4142))
    L_tr = int(tr_x_all.shape[2])
    eval_Ls = sorted(ev_sets.keys())

    runs: List[Dict[str, Any]] = []
    tot_exp = 0
    t0 = time.time()

    for sd in seeds:
        cfg = dict(HARDENED_C_S3_SPEC)
        cfg["dp_steps"] = dp_steps
        if dp_steps == 1:
            cfg["d_ff_d"] = 128
            cfg["d_ff_w"] = 128
        if smoke_test:
            cfg.update(d_model=64, base_d_model=64, n_heads=2, d_ff_d=64, d_ff_w=64)
        spec = RefSpec(vocab=16, d=int(cfg["d_model"]), n_blocks=int(cfg["n_layers"]), pattern="DDDD")
        s_fac = make_hardened_c_stack_factory(cfg)
        base, loop = build_tiny_twins(
            spec, seed=sd, stack_factory=s_fac, readout_scale=1.0,
            core_out_suffixes=C.C_CORE_OUT_SUFFIXES,
        )
        mdl = loop if is_loop else base
        mdl.c24_n_layers = int(cfg["n_layers"])
        mdl.width_mult = 1.0
        mdl.depth_scale = 1.0
        _apply_mixer_overrides(
            mdl,
            beta_init_zero=bool(arm_cfg.get("beta_init_zero", False)),
            linear_v=bool(arm_cfg.get("linear_v", False)),
            disable_qkv_conv=bool(arm_cfg.get("disable_qkv_conv", False)),
            revert_out_std=arm_cfg.get("revert_out_std", None),
            seed=sd,
        )
        mdl = mdl.to(device)
        set_model_wy_mode(mdl, "wy_train" if (device.type == "cuda" and L_tr >= 32) else "seq")
        set_model_track_stats(mdl, False)
        opt = HardenedCNameRoutedOptimizer(
            mdl, c24_n_layers=4, base_lr=base_lr, muon_lr=muon_lr, lr_mult=lr_mult, wd=0.05,
        )
        sampler = DepthSampler(depth_seed(sd)) if is_loop else None

        mdl.train()
        last_ce = 0.0
        for step in range(steps):
            opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                if is_loop:
                    r_pre = sampler.draw()
                    logits = mdl(tr_x_all[step], r_pre=r_pre)[:, :, :6]
                else:
                    logits = mdl(tr_x_all[step])[:, :, :6]
                loss, ce, _ = lm_loss(logits, tr_y_all[step], z_coef=C.Z_LOSS)
            last_ce = float(ce.detach().item())
            scaler.scale(loss).backward()
            _clip_grad_norm(mdl.parameters(), 1.0, device)
            opt.step(scaler)

        mdl.eval()
        set_model_wy_mode(mdl, "wy_ieee" if device.type == "cuda" else "seq")
        set_model_track_stats(mdl, True)
        row: Dict[str, Any] = {
            "seed": sd,
            "non_embed_params": non_embedding_params(mdl),
            "final_ce": round(last_ce, 4),
        }
        with torch.no_grad():
            if is_loop:
                for R_ev in (4, 8):
                    r_acc = {}
                    for L_ev in eval_Ls:
                        xe, ye = ev_sets[L_ev]
                        with amp_ctx():
                            pr = mdl(xe, R=R_ev)[:, :, :6].argmax(-1)
                        r_acc[f"L{L_ev}"] = round(100.0 * float((pr == ye).float().mean().item()), 2)
                    row[f"R{R_ev}"] = r_acc
                # Mirror R8 into top-level L* keys for uniform summary stats
                for L_ev in eval_Ls:
                    row[f"L{L_ev}"] = row["R8"][f"L{L_ev}"]
            else:
                for L_ev in eval_Ls:
                    xe, ye = ev_sets[L_ev]
                    with amp_ctx():
                        pr = mdl(xe)[:, :, :6].argmax(-1)
                    row[f"L{L_ev}"] = round(100.0 * float((pr == ye).float().mean().item()), 2)
                    for m in mdl.modules():
                        st = getattr(m, "last_stats", None)
                        if st and "expansive_eig_count" in st:
                            tot_exp += int(st["expansive_eig_count"])
            row["l0_gates"] = _inspect_l0_gates(mdl, ev_sets[eval_Ls[0]][0])
        runs.append(row)
        del mdl, base, loop, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _agg(k: str) -> Tuple[float, float, float]:
        vs = [r[k] for r in runs]
        se = float(np.std(vs, ddof=1) / math.sqrt(len(vs))) if len(vs) >= 2 else 0.0
        return round(float(np.mean(vs)), 2), round(se, 2), round(float(np.median(vs)), 2)

    m32, se32, med32 = _agg(f"L{eval_Ls[0]}")
    m128, se128, med128 = _agg("L128")
    mmax, semax, medmax = _agg(f"L{eval_Ls[-1]}")
    ge90_128 = sum(1 for r in runs if r["L128"] >= 90.0)
    out = {
        "arm_id": arm_cfg["arm_id"],
        "desc": arm_cfg["desc"],
        "steps": steps,
        "seeds": list(seeds),
        "is_loop": is_loop,
        "wall_s": round(time.time() - t0, 2),
        "L_id_mean": m32,
        "L_id_med": med32,
        "L128_mean": m128,
        "L128_se": se128,
        "L128_med": med128,
        "L128_ge90": ge90_128,
        "Lmax_mean": mmax,
        "Lmax_se": semax,
        "total_expansive_eigs": tot_exp,
        "runs": runs,
    }
    if is_loop:
        r4_128 = [r["R4"]["L128"] for r in runs]
        r4_max = [r["R4"][f"L{eval_Ls[-1]}"] for r in runs]
        out["R4_L128_mean"] = round(float(np.mean(r4_128)), 2)
        out["R4_Lmax_mean"] = round(float(np.mean(r4_max)), 2)
    print(
        f"  [{arm_cfg['arm_id']:28s}] ({out['wall_s']:5.1f}s) | "
        f"L{eval_Ls[0]}={m32:5.1f}% | L128={m128:5.1f}±{se128:4.1f}% (med={med128:5.1f}%, >=90:{ge90_128}/{len(runs)}) | "
        f"L{eval_Ls[-1]}={mmax:5.1f}% | exp={tot_exp}",
        flush=True,
    )
    return out


def run_diag3_s3_matrix(
    device: torch.device,
    amp_ctx,
    scaler,
    out_dir: str,
    mirror_dir: str,
    smoke_test: bool,
) -> Dict[str, Any]:
    print("\n=== [Stage 0b — Diag 3/3] S_3 9-Arm Causal Isolation Matrix + Loop-Twin Preview ===", flush=True)
    max_steps = 12 if smoke_test else 2400
    B_s3 = 16 if smoke_test else 32
    L_tr = 16 if smoke_test else 32
    eval_Ls = (16, 64, 128) if smoke_test else (32, 128, 256, 512, 1024, 2048)
    seeds4 = [42, 43] if smoke_test else [42, 43, 44, 45]
    seeds8 = [42, 43] if smoke_test else list(range(42, 50))

    rng_fx = np.random.default_rng(78000)
    tr_x_all, tr_y_all = sample_distractor_s3_batch(max_steps * B_s3, L_tr, rng_fx, 0.5)
    tr_x_all = tr_x_all.view(max_steps, B_s3, L_tr).to(device)
    tr_y_all = tr_y_all.view(max_steps, B_s3, L_tr).to(device)
    ev_sets = {
        L: tuple(t.to(device) for t in sample_distractor_s3_batch(16 if smoke_test else 64, L, np.random.default_rng(79000 + L), 0.5))
        for L in eval_Ls
    }

    arms: List[Dict[str, Any]] = [
        dict(arm_id="A0_stage0_exact_800", desc="Exact Stage 0 HardenedC (800 steps, std=0.02, bet_b=-0.7..-2.0, silu_v, conv)", steps=800, steps_smoke=6),
        dict(arm_id="A1_c_init_0007_800", desc="Revert o_proj/w_down redraw 0.02 -> 0.00707 (800 steps)", steps=800, steps_smoke=6, revert_out_std=0.02 / math.sqrt(8.0)),
        dict(arm_id="A2_horizon_2400", desc="Exact Stage 0 HardenedC at 2,400 steps (pure horizon test)", steps=2400, steps_smoke=10),
        dict(arm_id="A3_beta0_init_800", desc="gate_proj beta bias = 0.0 (beta=1.0 init), 800 steps", steps=800, steps_smoke=6, beta_init_zero=True),
        dict(arm_id="A4_beta0_init_2400", desc="gate_proj beta bias = 0.0 (beta=1.0 init), 2,400 steps", steps=2400, steps_smoke=10, beta_init_zero=True),
        dict(arm_id="A5_linear_v_2400", desc="Linear v1/v2 (drop F.silu on v, matching ReferenceDP2), 2,400 steps", steps=2400, steps_smoke=10, linear_v=True),
        dict(arm_id="A6_dp1_decayfirst_2400", desc="dp_steps=1 iso-param (353K, d_ff=128) decay-first, 2,400 steps", steps=2400, steps_smoke=10, dp_steps=1),
        dict(arm_id="A7_clean_deltaproduct_2400", desc="Pure DeltaProduct-2 upper bound (beta0 + linear_v + NO qkv_conv), 2,400 steps", steps=2400, steps_smoke=10, beta_init_zero=True, linear_v=True, disable_qkv_conv=True),
        dict(arm_id="A8_high_gate_lr_2400", desc="Exact Stage 0 HardenedC (zero arch changes) with base_lr=0.012 (3x gate/embed LR), 2,400 steps", steps=2400, steps_smoke=10, base_lr=0.012),
    ]

    prog_path = os.path.join(out_dir, "stage0b_s3_progress.json")
    results: Dict[str, Any] = {}
    if os.path.isfile(prog_path) and not smoke_test:
        try:
            results = json.load(open(prog_path))
        except Exception:
            results = {}

    for a in arms:
        aid = a["arm_id"]
        if aid in results and not smoke_test:
            print(f"  [{aid:28s}] RESUMED from cache (L128={results[aid]['L128_mean']}%)", flush=True)
            continue
        results[aid] = _train_and_eval_s3_arm(a, seeds4, tr_x_all, tr_y_all, ev_sets, device, amp_ctx, scaler, smoke_test)
        _atomic_write_json(prog_path, _sanitize_json_obj(results))
        if mirror_dir:
            _mirror_file(prog_path, mirror_dir)

    # Identify best C-architecture-compatible 2,400-step DP2 arm (A2, A4, A5, A8) and expand to 8 seeds + loop twin!
    c_compat_ids = ["A2_horizon_2400", "A4_beta0_init_2400", "A5_linear_v_2400", "A8_high_gate_lr_2400"]
    best_id = max(c_compat_ids, key=lambda k: (results[k]["L128_mean"], results[k]["L_id_mean"]))
    best_cfg = next(dict(a) for a in arms if a["arm_id"] == best_id)
    print(f"\n  >>> Best C-compatible DP2 arm on 4 seeds: {best_id} (L128={results[best_id]['L128_mean']}%) — expanding to 8 seeds & loop twin!", flush=True)

    if not smoke_test and "best_8seed" not in results:
        extra_seeds = [s for s in seeds8 if s not in seeds4]
        extra_res = _train_and_eval_s3_arm(
            dict(best_cfg, arm_id=f"{best_id}_ext46_49"), extra_seeds, tr_x_all, tr_y_all, ev_sets, device, amp_ctx, scaler, smoke_test
        )
        all8_runs = results[best_id]["runs"] + extra_res["runs"]
        v128 = [r["L128"] for r in all8_runs]
        v2048 = [r["L2048"] for r in all8_runs]
        results["best_8seed"] = {
            "source_arm": best_id,
            "seeds": seeds8,
            "L128_mean": round(float(np.mean(v128)), 2),
            "L128_se": round(float(np.std(v128, ddof=1) / math.sqrt(len(v128))), 2),
            "L128_med": round(float(np.median(v128)), 2),
            "L128_ge90": sum(1 for x in v128 if x >= 90.0),
            "L2048_mean": round(float(np.mean(v2048)), 2),
            "total_expansive_eigs": int(results[best_id]["total_expansive_eigs"] + extra_res["total_expansive_eigs"]),
            "runs": all8_runs,
        }
        print(
            f"  [BEST 8-SEED {best_id}] L128={results['best_8seed']['L128_mean']:.2f}±{results['best_8seed']['L128_se']:.2f}% "
            f"(med={results['best_8seed']['L128_med']:.1f}%, >=90:{results['best_8seed']['L128_ge90']}/8) | L2048={results['best_8seed']['L2048_mean']:.2f}%",
            flush=True,
        )
        _atomic_write_json(prog_path, _sanitize_json_obj(results))
        if mirror_dir:
            _mirror_file(prog_path, mirror_dir)

    if "A9_loop_twin_preview" not in results or smoke_test:
        loop_cfg = dict(best_cfg, arm_id="A9_loop_twin_preview", desc=f"Looped twin (R=4,8) of {best_id}", is_loop=True)
        results["A9_loop_twin_preview"] = _train_and_eval_s3_arm(
            loop_cfg, seeds4, tr_x_all, tr_y_all, ev_sets, device, amp_ctx, scaler, smoke_test
        )
        _atomic_write_json(prog_path, _sanitize_json_obj(results))
        if mirror_dir:
            _mirror_file(prog_path, mirror_dir)

    best_l128 = results["best_8seed"]["L128_mean"] if "best_8seed" in results else results[best_id]["L128_mean"]
    return {
        "eval_Ls": list(eval_Ls),
        "best_c_compat_arm": best_id,
        "best_c_compat_l128": best_l128,
        "arms": results,
        "pass": bool(smoke_test or best_l128 >= 75.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="C-Loop Stage 0b — Forensic Diagnostic & Fix Verification")
    ap.add_argument("--out-dir", default=os.path.join(_CLOUD_DIR, "results", "cloop_stage0b_diag"))
    ap.add_argument("--mirror-dir", default="")
    ap.add_argument("--ckpt-path", default="")
    ap.add_argument("--ckpt-search-dir", default="")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.mirror_dir:
        os.makedirs(args.mirror_dir, exist_ok=True)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_vm_max_power()
    amp_ctx, scaler, use_fp16, is_sm80_plus = get_amp_ctx_and_scaler(device)
    amp_name = "bf16" if is_sm80_plus else ("fp16" if use_fp16 else "fp32")
    print(f"=== C-Loop Stage 0b Forensic Diagnostics on {device} (amp={amp_name}, triton={_HAS_TRITON}, smoke={args.smoke_test}) ===", flush=True)

    search_dirs = [d for d in (args.ckpt_search_dir, args.mirror_dir, os.path.dirname(args.mirror_dir) if args.mirror_dir else "") if d]
    d1 = run_diag1_check1_proof(device)
    d2 = run_diag2_cap_audit(device, args.ckpt_path, search_dirs, args.smoke_test)
    d3 = run_diag3_s3_matrix(device, amp_ctx, scaler, args.out_dir, args.mirror_dir, args.smoke_test)

    wall_s = round(time.time() - t_start, 2)
    report = _sanitize_json_obj({
        "experiment": "cloop_stage0b_forensic_diag",
        "smoke_test": bool(args.smoke_test),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "amp_mode": amp_name,
        "wall_s": wall_s,
        "diag1_check1_tf32_proof": d1,
        "diag2_check3_cap_audit": d2,
        "diag3_check4_s3_matrix": d3,
    })
    out_json = os.path.join(args.out_dir, "cloop_stage0b_diag_report.json")
    _atomic_write_json(out_json, report)

    receipt = make_receipt_v2(
        sprint="step1_5d_cloop_stage0b",
        experiment="cloop_stage0b_forensic_diag",
        env="colab_gpu" if device.type == "cuda" else "cloud_cpu_smoke",
        model="HardenedC_FlatGDN_DP2_S3_353K_and_8M_CapAudit",
        seed=42,
        params_neural=353040,
        train_seq_len=32,
        K_train=4,
        steps=int(10 if args.smoke_test else 2400),
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        peak_vram_mb=float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if device.type == "cuda" else 0.0,
        metrics={
            "check1_fixed_pass": bool(d1["pass"]),
            "check1_ieee_c16_stream_err": d1["matrix"]["ieee_chunk16"]["stream_vs_eager"],
            "check1_tf32_c32_stream_err": d1["matrix"]["tf32_chunk32"]["stream_vs_eager"],
            "best_s3_c_compat_arm": d3["best_c_compat_arm"],
            "best_s3_c_compat_l128": d3["best_c_compat_l128"],
            "clean_deltaproduct_l128": d3["arms"]["A7_clean_deltaproduct_2400"]["L128_mean"],
            "loop_twin_r8_l128": d3["arms"]["A9_loop_twin_preview"]["L128_mean"],
        },
        extra={
            "diag2_cap_deltas": d2.get("delta_vs_legacy_3vec_2"),
            "diag2_true_legacy_bounds": d2.get("true_legacy_spatial_bounds"),
            "report_path": out_json,
        },
    )
    ok_v2, errs_v2 = validate_receipt_v2(receipt)
    assert ok_v2, f"Schema v2.0 validation failed: {errs_v2}"
    out_v2 = os.path.join(args.out_dir, "cloop_stage0b_diag_report.result_v2.json")
    _atomic_write_json(out_v2, receipt)

    if args.mirror_dir:
        _mirror_file(out_json, args.mirror_dir)
        _mirror_file(out_v2, args.mirror_dir)

    print(f"\n=== STAGE 0b COMPLETE ({wall_s:.1f}s) | Check1_fixed={d1['pass']} | Best_S3={d3['best_c_compat_arm']} ({d3['best_c_compat_l128']}%) | Receipt v2 VALID={ok_v2} ===", flush=True)


if __name__ == "__main__":
    main()
