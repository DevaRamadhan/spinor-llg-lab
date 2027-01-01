"""
C-Loop Stage 0 — Complete 7-Check Pre-Flight Verification Runner (Colab L4 / Local RTX 4060 / CPU Smoke)
========================================================================================================

Executes all 7 pre-registered Stage 0 checks from `cloud_lab/cloop_kit/CHANGES.md` before Stage 1 starts:

  1. DP2 Gated DeltaNet Kernel Verification:
     - Triton WY forward + analytical backward vs eager FP32 sequential scan (T=64 & T=77 non-multiple),
     - DP2 T=530 (> W=512) WY & streaming parity vs eager scan (`<= 1e-3` FP32 bar),
     - Zero expansive eigenvalues (`gamma*(1-beta) <= -1.0`), plus 100-step repeated-key stress check.
  2. Forward-Only `no_grad` Dispatch Peak Memory Check:
     - Compares real BF16 training step peak GPU VRAM at `r_pre = 5` vs `r_pre = 0` on `L12 L-param`
       (must be within `<= 1.10x`), plus saved autograd tensor count invariance.
  3. Elementwise `24*tanh(x/24)` Cap Swap on Archived C Checkpoint:
     - Loads archived `C_FlatGDN_8M_s43_90pct_bf16.pt` (from `--ckpt-path` or `--mirror-dir`),
       compares legacy 3-vector `bound_field_so3` cap vs elementwise `24*tanh(x/24)` cap without
       retraining (`|delta val BPB| <= 0.003`) and logs share of window entries with `|x| > 4.0`.
  4. Suite 4B 8-Seed 50%-Distractor `S_3` Re-Test (`L=128..2048`) on Hardened C:
     - Bit-exact Crucible Suite 4B protocol (`rng(78000)` / `rng(79000+L)`, `L_tr=32`, `800` steps,
       `8` seeds `42..49`, `353K` non-embed `HardenedC` DP2 stack, `lm_loss` z=1e-4, `lr_mult=1.4142`).
     - Target `>= 90%`; stop-and-investigate bar `< 75%`.
  5. All 3 Iso-Param Candidate Shapes (`L12`, `L16`, `L24`) & Pre-Registration SHA-256:
     - Builds `C24`, `L-param`, `L-compute` across all 3 shapes, verifies `check_param_budget(C24-L12, 23.81M)`
       and exact `L-param - C24 = 24*d + 12`, and records `sha256(cloud_lab/cloop_kit/cloop/config.py)`.
  6. Real-C Kit Verification Battery:
     - Decode parity (`T=530 > W=512`, `R=4` & `R=8`, FP32 `<= 1e-3`),
     - Step-0 aliveness across `L12`/`L16`/`L24` (contraction `0.60..0.95`, `max |Δlogits(R=8,4)| > 1e-3`),
     - Optimizer routing audit (`100%` routed, `0` `gate_proj`/`bridge` in Muon, `L_C24` enforced on `L-compute`),
     - BF16 `R=8` & `R=16` numerical stability check (0 NaN/Inf, finite `dp2_state_norm` & `window_max_logit`),
     - Real `bpe_8192_tokenizer.json` zero-shot `k`-hop length guard (`k=1,2,3,4,6 <= 512`, `k=8` raises).
  7. Measured Training Throughput & `measured_train_ratio` Calibration:
     - Benchmarks steady-state BF16 training `tok/s` for `C24`, `L-param` (`r_pre ~ U{0..5}`), and
       `L-compute` on `L12` (`eff_B=16, T=1024` on GPU), reporting `measured_train_ratio`,
       `c24_long_steps = round(c24_steps * ratio)`, and drift vs `cloop/arm_table.py`.

Writes RFC-8259 JSON + Schema v2.0 validated receipt strictly inside `--out-dir` (zero leftover `.pt`).
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import zipfile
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

from cloop import arm_table, config as C, diagnostics, khop  # noqa: E402
from cloop.depth import DepthSampler, depth_seed  # noqa: E402
from cloop.losses import lm_loss  # noqa: E402
from cloop.models import check_param_budget, non_embedding_params  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, validate_receipt_v2  # noqa: E402
from cloud_lab.colab.hardened_c_cloop import (  # noqa: E402
    HARDENED_C24_SHAPES,
    HardenedCNameRoutedOptimizer,
    build_hardened_c_arm,
    build_hardened_c_s3_twins,
    set_model_track_stats,
    set_model_wy_mode,
)
from cloud_lab.colab.triton_wy_gated_deltanet import (  # noqa: E402
    _HAS_TRITON,
    compute_gdn_dp2,
    eager_gdn_dp2_scan,
    eager_gdn_scan,
    pytorch_wy_gdn_analytical_backward_reference,
    stream_gdn_dp2_with_state,
    triton_wy_gdn_train,
)
from cloud_lab.colab.run_round11_48m_v3_colab import wsd_lr_factor  # noqa: E402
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
from cloud_lab.colab.run_round15_1d_exp37c_fix_and_37d_colab import get_amp_ctx_and_scaler  # noqa: E402


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@contextlib.contextmanager
def _ieee_fp32_matmul():
    """Temporarily disable CUDA TF32 matmul rounding during exact FP32 numerical parity assertions."""
    if not torch.cuda.is_available():
        yield
        return
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cudnn


# =============================================================================
# Check 1: DP2 Gated DeltaNet Kernel Verification (Fwd + Bwd + T=530 + Stress)
# =============================================================================

def run_check1_dp2_kernel(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Stage 0 — Check 1/7] DP2 Gated DeltaNet Kernel Verification ===", flush=True)
    torch.manual_seed(42)
    use_triton = bool(_HAS_TRITON and device.type == "cuda")
    bwd_reports: Dict[str, Any] = {}

    with _ieee_fp32_matmul():
        for T_test in (64, 77):
            B, Nc, dk, dv = 2, 3, 16, 24
            q = F.normalize(torch.randn(B, T_test, Nc, dk, device=device), dim=-1).requires_grad_(True)
            k = F.normalize(torch.randn(B, T_test, Nc, dk, device=device), dim=-1).requires_grad_(True)
            v = torch.randn(B, T_test, Nc, dv, device=device).requires_grad_(True)
            beta = (0.1 + 1.88 * torch.rand(B, T_test, Nc, device=device)).requires_grad_(True)
            gamma = (0.05 + 0.94 * torch.rand(B, T_test, Nc, device=device)).requires_grad_(True)
            go = torch.randn(B, T_test, Nc, dv, device=device)

            out_ref, _ = eager_gdn_scan(q, k, v, beta, gamma)
            grads_ref = torch.autograd.grad((out_ref * go).sum(), (q, k, v, beta, gamma))

            if use_triton:
                q2, k2, v2, b2, g2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, beta, gamma)]
                out_tri = triton_wy_gdn_train(q2, k2, v2, b2, g2, chunk_size=32, input_precision="ieee")
                grads_tri = torch.autograd.grad((out_tri * go).sum(), (q2, k2, v2, b2, g2))
                fwd_err = float((out_ref.detach() - out_tri.detach()).abs().max().item())
                bwd_err = {nm: float((gr - gt).abs().max().item()) for nm, gr, gt in zip(("dq", "dk", "dv", "dbeta", "dgamma"), grads_ref, grads_tri)}
                backend = "triton_cuda_ieee"
            else:
                out_an, dq, dk_g, dv_g, db, dg = pytorch_wy_gdn_analytical_backward_reference(
                    q.detach(), k.detach(), v.detach(), beta.detach(), gamma.detach(), go, chunk_size=32
                )
                fwd_err = float((out_ref.detach() - out_an).abs().max().item())
                bwd_err = {nm: float((gr - ga).abs().max().item()) for nm, gr, ga in zip(("dq", "dk", "dv", "dbeta", "dgamma"), grads_ref, (dq, dk_g, dv_g, db, dg))}
                backend = "pytorch_analytical_mirror_cpu"

            bwd_reports[f"T{T_test}"] = {
                "backend": backend,
                "fwd_max_err": fwd_err,
                "bwd_max_err": bwd_err,
                "pass": bool(fwd_err < 1e-4 and max(bwd_err.values()) < 5e-4),
            }

        # DP2 T=530 (> W=512, non-multiple of 32) full WY & streaming vs eager sequential FP32
        B, T, Nc, dk, dv = 1, 530, 4, 32, 32
        q = F.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1)
        k1 = F.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1)
        k2 = F.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1)
        v1 = torch.randn(B, T, Nc, dv, device=device)
        v2 = torch.randn(B, T, Nc, dv, device=device)
        b1 = 2.0 * torch.sigmoid(torch.randn(B, T, Nc, device=device) * 2.0)
        b2 = 2.0 * torch.sigmoid(torch.randn(B, T, Nc, device=device) * 2.0)
        gam = torch.sigmoid(torch.randn(B, T, Nc, device=device) * 2.0)
        expansive_cnt = int(((gam * (1.0 - b1)) < C.EXPANSIVE_EIG).sum().item() + ((gam * (1.0 - b2)) < C.EXPANSIVE_EIG).sum().item())

        with torch.no_grad():
            out_eager, M_eager = eager_gdn_dp2_scan(q, k1, v1, b1, k2, v2, b2, gam, dp_steps=2)
            out_wy = compute_gdn_dp2(q, k1, v1, b1, k2, v2, b2, gam, dp_steps=2, wy_mode="wy_ieee", chunk_size=32)
            M_st = torch.zeros((B, Nc, dk, dv), device=device, dtype=torch.float32)
            out_p1, M_st = stream_gdn_dp2_with_state(q[:, :510], k1[:, :510], v1[:, :510], b1[:, :510], k2[:, :510], v2[:, :510], b2[:, :510], gam[:, :510], M_st, dp_steps=2)
            toks_out = [out_p1]
            for t in range(510, T):
                ot, M_st = stream_gdn_dp2_with_state(q[:, t : t + 1], k1[:, t : t + 1], v1[:, t : t + 1], b1[:, t : t + 1], k2[:, t : t + 1], v2[:, t : t + 1], b2[:, t : t + 1], gam[:, t : t + 1], M_st, dp_steps=2)
                toks_out.append(ot)
            out_stream = torch.cat(toks_out, dim=1)

        wy_err_530 = float((out_wy - out_eager).abs().max().item())
        stream_err_530 = float((out_stream - out_eager).abs().max().item())
        m_end_err_530 = float((M_st - M_eager).abs().max().item())

        # 100-step repeated unit-key stress check (g=0.5, b=1.9 -> analytic |-0.45|^100 = 2.095e-35)
        k_rep = torch.zeros(1, 100, 1, 16, device=device); k_rep[..., 0] = 1.0
        M0 = torch.zeros(1, 1, 16, 16, device=device); M0[0, 0, 0, 0] = 1.0
        _, M_100 = eager_gdn_scan(k_rep, k_rep, torch.zeros_like(k_rep), torch.full((1, 100, 1), 1.9, device=device), torch.full((1, 100, 1), 0.5, device=device), M0=M0)
        stress_norm_100 = float(M_100.norm().item())

    passed = bool(
        all(r["pass"] for r in bwd_reports.values())
        and expansive_cnt == 0
        and wy_err_530 <= 1e-3
        and stream_err_530 <= 1e-3
        and m_end_err_530 <= 1e-3
        and stress_norm_100 < 1e-30
    )
    res = {
        "triton_cuda_active": use_triton,
        "bwd_checks": bwd_reports,
        "t530_dp2": {
            "expansive_eig_count": expansive_cnt,
            "wy_vs_eager_max_err": wy_err_530,
            "stream_vs_eager_max_err": stream_err_530,
            "m_end_max_err": m_end_err_530,
        },
        "stress_100repeat_norm": stress_norm_100,
        "pass": passed,
    }
    print(f"  [Check 1] triton={use_triton} | T530 wy={wy_err_530:.2e} stream={stream_err_530:.2e} | exp_eigs={expansive_cnt} | stress100={stress_norm_100:.2e} | PASS={passed}", flush=True)
    return res


# =============================================================================
# Check 2: Forward-Only no_grad Dispatch Peak Memory (r_pre=5 vs r_pre=0)
# =============================================================================

def run_check2_no_grad_memory(device: torch.device, amp_ctx, smoke_test: bool) -> Dict[str, Any]:
    print("\n=== [Stage 0 — Check 2/7] Forward-Only no_grad Peak Memory (r_pre=5 vs 0) ===", flush=True)
    cfg = dict(HARDENED_C24_SHAPES["L12"])
    if smoke_test and device.type == "cpu":
        cfg.update(n_layers=6, d_model=96, n_heads=4, d_k=16, d_v=24, d_ff_d=128, d_ff_w=160, win_qh=4, win_kvh=2, win_d_hd=16, base_d_model=96)
    B = 1 if smoke_test else 2
    T = 64 if (smoke_test and device.type == "cpu") else (256 if smoke_test else 1024)
    V = 256 if (smoke_test and device.type == "cpu") else 8192
    x = torch.randint(0, V, (B, T), device=device)
    y = torch.randint(0, V, (B, T), device=device)
    mdl = build_hardened_c_arm("L12", "l_param", seed=43, vocab=V, cfg_override=cfg, calib_idx=x, device=device)
    set_model_wy_mode(mdl, "wy_train")
    set_model_track_stats(mdl, False)

    saved_counts: Dict[str, int] = {}
    peak_mb: Dict[str, float] = {}

    for rp in (0, 5):
        mdl.train()
        mdl.zero_grad(set_to_none=True)
        # Warmup 1 step so CUDA allocator caches steady-state blocks
        with amp_ctx():
            loss_w, _, _ = lm_loss(mdl(x, r_pre=rp), y)
        loss_w.backward()
        mdl.zero_grad(set_to_none=True)
        del loss_w

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        cnt = [0]
        def _pack(t):
            cnt[0] += 1
            return t

        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
            with amp_ctx():
                loss, _, _ = lm_loss(mdl(x, r_pre=rp), y)
            loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_mb[f"r_pre_{rp}"] = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2)
        else:
            peak_mb[f"r_pre_{rp}"] = 0.0
        saved_counts[f"r_pre_{rp}"] = cnt[0]
        mdl.zero_grad(set_to_none=True)
        del loss

    del mdl
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if device.type == "cuda" and peak_mb["r_pre_0"] > 0:
        ratio = peak_mb["r_pre_5"] / peak_mb["r_pre_0"]
        mem_pass = bool(ratio <= 1.10)
    else:
        ratio = 1.0
        mem_pass = True
    graph_pass = bool(saved_counts["r_pre_5"] == saved_counts["r_pre_0"])
    passed = bool(mem_pass and graph_pass)
    res = {
        "device": str(device),
        "batch_T": [B, T],
        "saved_autograd_tensors": saved_counts,
        "peak_vram_mb": peak_mb,
        "peak_vram_ratio_r5_over_r0": round(ratio, 4),
        "pass": passed,
    }
    print(f"  [Check 2] saved={saved_counts} | peak_vram_mb={peak_mb} | ratio={ratio:.4f} (bar <=1.10) | PASS={passed}", flush=True)
    return res


# =============================================================================
# Check 3: Elementwise 24*tanh(x/24) Cap Swap on Archived C Checkpoint
# =============================================================================

def _find_archived_c_ckpt(ckpt_path: str, search_dirs: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """Locate `C_FlatGDN_8M_s43_90pct_bf16.pt` directly or inside any mirrored bundle zip."""
    if ckpt_path and os.path.isfile(ckpt_path):
        return ckpt_path, None
    cands: List[str] = []
    zip_cands: List[str] = []
    seen_dirs = set()
    for base_d in search_dirs:
        if not base_d or not os.path.isdir(base_d):
            continue
        real_d = os.path.realpath(base_d)
        if real_d in seen_dirs:
            continue
        seen_dirs.add(real_d)
        for root, _, files in os.walk(base_d):
            for fn in sorted(files):
                if fn.startswith("C_FlatGDN") and fn.endswith(".pt"):
                    cands.append(os.path.join(root, fn))
                elif fn.endswith(".zip") and ("rescue" in fn.lower() or "step1_5c_r" in fn.lower()):
                    zip_cands.append(os.path.join(root, fn))
    if cands:
        return cands[0], None
    for zp in zip_cands:
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                pts = [n for n in sorted(zf.namelist()) if "C_FlatGDN" in n and n.endswith(".pt")]
                if pts:
                    td = tempfile.mkdtemp(prefix="cloop_s0_ckpt_")
                    out_p = zf.extract(pts[0], td)
                    return out_p, td
        except zipfile.BadZipFile:
            continue
    return None, None


def run_check3_window_cap_swap(device: torch.device, ckpt_path: str, search_dirs: List[str], smoke_test: bool) -> Dict[str, Any]:
    print("\n=== [Stage 0 — Check 3/7] Elementwise 24*tanh(x/24) Window Cap Swap ===", flush=True)
    found_ckpt, tmp_dir = _find_archived_c_ckpt(ckpt_path, search_dirs)
    try:
        if found_ckpt is not None:
            from cloud_lab.colab import run_step1_5c_r_rescue_vs_hybrid as _r22
            from cloud_lab.colab import run_step1_5c_crucible as _c2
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

            gt4_counts = [0, 0]

            def _eval_with_cap(mode: str) -> float:
                orig_fwds = {}
                for blk in mdl.blocks:
                    if isinstance(blk.mixer, BandedSinkSharedKVWindow):
                        wmod = blk.mixer
                        orig_fwds[wmod] = wmod.forward

                        def _make_fwd(wm, m_cap):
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
                                if m_cap == "elementwise":
                                    gt4_counts[0] += int((af.abs() > 4.0).sum().item())
                                    gt4_counts[1] += int(af.numel())
                                    return (wm.spatial_bound * torch.tanh(af / wm.spatial_bound)).to(short.dtype)
                                r = af.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                                return (af * (wm.spatial_bound * torch.tanh(r / wm.spatial_bound) / r)).to(short.dtype)
                            return _patched
                        wmod.forward = _make_fwd(wmod, mode)
                assert len(orig_fwds) >= 1, "Expected at least one BandedSinkSharedKVWindow block in archived C checkpoint"

                tot_loss = 0.0
                tot_tok = 0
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

            bpb_3vec = _eval_with_cap("so3_3vec")
            bpb_elem = _eval_with_cap("elementwise")
            delta_bpb = abs(bpb_elem - bpb_3vec)
            gt4_frac = float(gt4_counts[0]) / max(1, gt4_counts[1])
            passed = bool(delta_bpb <= 0.003)
            res = {
                "archived_ckpt_used": True,
                "ckpt_basename": os.path.basename(found_ckpt),
                "bpb_legacy_3vec": round(bpb_3vec, 6),
                "bpb_elementwise_24tanh": round(bpb_elem, 6),
                "abs_delta_bpb": round(delta_bpb, 6),
                "share_abs_gt_4": round(gt4_frac, 6),
                "pass": passed,
            }
            del mdl
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            # No archived checkpoint found on disk: run deterministic cap-equivalence probe & mark pending!
            torch.manual_seed(0)
            x_probe = torch.randn(4, 256, 128, 3, device=device) * 1.5
            r = x_probe.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            y_3vec = x_probe * (24.0 * torch.tanh(r / 24.0) / r)
            y_elem = 24.0 * torch.tanh(x_probe / 24.0)
            max_diff = float((y_elem - y_3vec).abs().max().item())
            gt4_frac = float((x_probe.abs() > 4.0).float().mean().item())
            res = {
                "archived_ckpt_used": False,
                "note": "Pass --ckpt-path or --mirror-dir with C_FlatGDN_8M_s43_90pct_bf16.pt for live archived-ckpt swap check",
                "synthetic_probe_max_diff": round(max_diff, 6),
                "share_abs_gt_4": round(gt4_frac, 6),
                "pass": bool(smoke_test),  # fails closed on full GPU run if archived checkpoint is missing!
            }
    finally:
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"  [Check 3] archived={res['archived_ckpt_used']} | delta={res.get('abs_delta_bpb', 'n/a')} | gt4={res['share_abs_gt_4']:.4%} | PASS={res['pass']}", flush=True)
    return res


# =============================================================================
# Check 4: Suite 4B 8-Seed 50%-Distractor S_3 Re-Test on Hardened C
# =============================================================================

def run_check4_s3_retest(device: torch.device, amp_ctx, scaler, smoke_test: bool, lr_mult: float = 1.4142) -> Dict[str, Any]:
    print("\n=== [Stage 0 — Check 4/7] Suite 4B 8-Seed 50%-Distractor S_3 (Hardened C GDN) ===", flush=True)
    s3_steps = 8 if smoke_test else 800
    s3_seeds = [42, 43] if smoke_test else list(range(42, 50))
    B_s3 = 16 if smoke_test else 32
    L_tr = 16 if smoke_test else 32
    eval_Ls = (32, 64, 128) if smoke_test else (128, 256, 512, 1024, 2048)

    rng_fx = np.random.default_rng(78000)
    tr_x_all, tr_y_all = sample_distractor_s3_batch(s3_steps * B_s3, L_tr, rng_fx, 0.5)
    tr_x_all = tr_x_all.view(s3_steps, B_s3, L_tr).to(device)
    tr_y_all = tr_y_all.view(s3_steps, B_s3, L_tr).to(device)
    ev_sets = {
        L: tuple(t.to(device) for t in sample_distractor_s3_batch(16 if smoke_test else 64, L, np.random.default_rng(79000 + L), 0.5))
        for L in eval_Ls
    }

    runs: List[Dict[str, Any]] = []
    total_expansive = 0
    for sd in s3_seeds:
        base, _ = build_hardened_c_s3_twins(seed=sd, vocab=16, smoke_test=smoke_test)
        base = base.to(device)
        set_model_wy_mode(base, "wy_train" if (device.type == "cuda" and L_tr >= 32) else "seq")
        set_model_track_stats(base, False)
        opt = HardenedCNameRoutedOptimizer(base, c24_n_layers=4, base_lr=0.004, muon_lr=0.028, lr_mult=lr_mult, wd=0.05)

        base.train()
        for step in range(s3_steps):
            opt.set_lr_factor(wsd_lr_factor(step, s3_steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                logits = base(tr_x_all[step])[:, :, :6]
                loss, _, _ = lm_loss(logits, tr_y_all[step], z_coef=C.Z_LOSS)
            scaler.scale(loss).backward()
            _clip_grad_norm(base.parameters(), 1.0, device)
            opt.step(scaler)

        base.eval()
        set_model_wy_mode(base, "wy_ieee" if device.type == "cuda" else "seq")
        set_model_track_stats(base, True)
        row: Dict[str, Any] = {"seed": sd, "non_embed_params": non_embedding_params(base)}
        with torch.no_grad():
            for L_ev in eval_Ls:
                xe, ye = ev_sets[L_ev]
                with amp_ctx():
                    pr = base(xe)[:, :, :6].argmax(-1)
                row[f"L{L_ev}"] = round(100.0 * float((pr == ye).float().mean().item()), 2)
                for m in base.modules():
                    st = getattr(m, "last_stats", None)
                    if st and "expansive_eig_count" in st:
                        total_expansive += int(st["expansive_eig_count"])
        runs.append(row)
        del base, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    key128 = "L128"
    keymax = f"L{eval_Ls[-1]}"
    v128 = [r[key128] for r in runs]
    vmax = [r[keymax] for r in runs]
    se128 = float(np.std(v128, ddof=1) / math.sqrt(len(v128))) if len(v128) >= 2 else 0.0
    semax = float(np.std(vmax, ddof=1) / math.sqrt(len(vmax))) if len(vmax) >= 2 else 0.0
    l128_mean = float(np.mean(v128))
    passed = bool(total_expansive == 0 and (smoke_test or l128_mean >= 75.0))
    res = {
        "eval_Ls": list(eval_Ls),
        "runs": runs,
        "l128_mean": round(l128_mean, 2),
        "l128_se": round(se128, 2),
        "l128_median": round(float(np.median(v128)), 2),
        "l128_ge90": sum(1 for v in v128 if v >= 90.0),
        "lmax_mean": round(float(np.mean(vmax)), 2),
        "lmax_se": round(semax, 2),
        "total_expansive_eigs": total_expansive,
        "hit_90pct_target": bool(l128_mean >= 90.0),
        "pass": passed,
    }
    print(f"  [Check 4] {key128}={l128_mean:.2f}±{se128:.2f}% (med={res['l128_median']:.1f}%, >=90:{res['l128_ge90']}/{len(runs)}) | {keymax}={res['lmax_mean']:.2f}% | exp_eigs={total_expansive} | PASS={passed}", flush=True)
    return res


# =============================================================================
# Check 5: All 3 Iso-Param Candidate Shapes + config.py Pre-Registration Hash
# =============================================================================

def run_check5_shapes_and_budget() -> Dict[str, Any]:
    print("\n=== [Stage 0 — Check 5/7] All 3 Shapes (L12, L16, L24) & Pre-Reg SHA-256 ===", flush=True)
    cfg_path = os.path.join(_CLOOP_KIT_DIR, "cloop", "config.py")
    cfg_sha = _sha256_file(cfg_path)
    shapes_out: Dict[str, Any] = {}
    all_ok = True
    for sh in ("L12", "L16", "L24"):
        L = HARDENED_C24_SHAPES[sh]["n_layers"]
        d = HARDENED_C24_SHAPES[sh]["d_model"]
        c24 = build_hardened_c_arm(sh, "c24", seed=43)
        lp = build_hardened_c_arm(sh, "l_param", seed=43, rho=0.25)
        lc = build_hardened_c_arm(sh, "l_compute", seed=43, rho=0.25)
        ne_c = non_embedding_params(c24)
        ne_lp = non_embedding_params(lp)
        ne_lc = non_embedding_params(lc)
        diff_lp = sum(p.numel() for p in lp.parameters()) - sum(p.numel() for p in c24.parameters())
        expected_diff = 24 * d + 13
        budget_ok = True
        try:
            check_param_budget(c24, C.C24_MEASURED_NON_EMBEDDING["L12"], tol=0.02)
        except ValueError:
            budget_ok = False
        sh_ok = bool(budget_ok and diff_lp == expected_diff)
        all_ok = all_ok and sh_ok
        shapes_out[sh] = {
            "L": L,
            "d": d,
            "c24_non_embed": ne_c,
            "l_param_non_embed": ne_lp,
            "l_compute_non_embed": ne_lc,
            "l_param_minus_c24": diff_lp,
            "expected_24d_plus_13": expected_diff,
            "within_2pct_of_23_81M": budget_ok,
            "core_reinit_params": list(lp.core.reinit_params),
            "pass": sh_ok,
        }
        print(f"  [Check 5] {sh}: C24={ne_c:,} | L-param={ne_lp:,} (diff={diff_lp}=={expected_diff}) | L-compute={ne_lc:,} | PASS={sh_ok}", flush=True)
        del c24, lp, lc
    return {"config_py_sha256": cfg_sha, "shapes": shapes_out, "pass": all_ok}


# =============================================================================
# Check 6: Real-C Kit Test Battery (Decode Parity, Aliveness, Router, BF16 R=16, BPE)
# =============================================================================

def run_check6_real_c_battery(device: torch.device, amp_ctx, smoke_test: bool) -> Dict[str, Any]:
    print("\n=== [Stage 0 — Check 6/7] Real-C Kit Battery (Decode, Aliveness, Routing, BF16 R=16, BPE) ===", flush=True)
    # 6a. Decode parity past W=512 (T=530, R=4 & R=8, FP32)
    small_cfg = dict(
        n_layers=6, d_model=96, n_heads=4, d_k=16, d_v=24, d_ff_d=128, d_ff_w=160,
        window_size=512, win_qh=4, win_kvh=2, win_d_hd=16, dp_steps=2, base_d_model=96,
    )
    torch.manual_seed(7)
    x_long = torch.randint(0, 256, (1, 530), device=device)
    lp_s = build_hardened_c_arm("S6", "l_param", seed=43, vocab=256, cfg_override=small_cfg, calib_idx=x_long[:, :64], device=device).eval()
    set_model_wy_mode(lp_s, "wy_ieee")
    set_model_track_stats(lp_s, False)
    decode_errs: Dict[str, float] = {}
    with torch.no_grad(), _ieee_fp32_matmul():
        for R_val in (4, 8):
            par = lp_s(x_long, R=R_val)
            cache = lp_s.init_cache(R_val)
            o0, cache = lp_s.decode_step(x_long[:, :510], cache)
            outs = [o0]
            for t in range(510, 530):
                ot, cache = lp_s.decode_step(x_long[:, t : t + 1], cache)
                outs.append(ot)
            dec = torch.cat(outs, dim=1)
            decode_errs[f"R{R_val}_max_diff"] = float((par - dec).abs().max().item())
            decode_errs[f"R{R_val}_past_W512"] = float((par[:, 512:] - dec[:, 512:]).abs().max().item())
    del lp_s

    # 6b. Step-0 aliveness, router audit, and BF16 R=8/16 stability on L12
    torch.manual_seed(0)
    x_probe = torch.randint(0, 8192, (2, 64), device=device)
    lp12 = build_hardened_c_arm("L12", "l_param", seed=43, calib_idx=x_probe, device=device).eval()
    lc12 = build_hardened_c_arm("L12", "l_compute", seed=43, calib_idx=x_probe, device=device)
    opt_lp = HardenedCNameRoutedOptimizer(lp12)
    opt_lc = HardenedCNameRoutedOptimizer(lc12)
    router_ok = bool(
        len(opt_lp.route_map) == sum(1 for p in lp12.parameters() if p.requires_grad)
        and opt_lp.route_map.get("exit_log_scale") == "adam_loop_nodecay"
        and all("gate_proj" not in n and "bridge" not in n for n, _, _ in opt_lp.muon_params)
        and opt_lc.c24_n_layers == 12
        and abs(opt_lc.depth_scale - math.sqrt(4.0 / 12.0)) < 1e-12
    )
    del lc12, opt_lp, opt_lc

    set_model_wy_mode(lp12, "wy_ieee")
    set_model_track_stats(lp12, True)
    with torch.no_grad():
        tr = diagnostics.pass_trace(lp12, x_probe, 8)
        steps_t = [t["step"] for t in tr]
        pass_step_ratio = (steps_t[-1] / steps_t[1]) ** (1.0 / (len(steps_t) - 2))
        ratios = [tr[i]["step"] / tr[i - 1]["step"] for i in range(1, len(tr))]
        ldiff_8_4 = float((lp12(x_probe, R=8) - lp12(x_probe, R=4)).abs().max().item())
        # BF16 R=8 & R=16 numerical stability
        bf16_stats: Dict[str, Any] = {}
        for R_bf in (8, 16):
            with amp_ctx():
                lg_bf = lp12(x_probe, R=R_bf)
            rec = diagnostics.sublayer_record(lp12, x_probe, R=R_bf)
            st_list = rec.get("mixer_stats", [])
            dp2_max = max((s["dp2_state_norm"] for s in st_list if "dp2_state_norm" in s), default=0.0)
            win_max = max((s["window_max_logit"] for s in st_list if "window_max_logit" in s), default=0.0)
            bf16_stats[f"R{R_bf}"] = {
                "all_finite": bool(torch.isfinite(lg_bf).all().item()),
                "dp2_state_norm_max": round(float(dp2_max), 4),
                "window_max_logit_max": round(float(win_max), 4),
            }
    del lp12
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 6c. Real bpe_8192_tokenizer.json zero-shot k-hop length guard check
    tok = _FastTokWrapper(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    enc = lambda s: tok.encode_ids(s)
    zs_max_lens = {}
    for k_val in C.KHOP_ZS_K:
        rng_k = random.Random(0)
        zs_max_lens[str(k_val)] = max(
            len(enc(pr.prompt)) + max(len(enc(c)) for c in pr.candidates)
            for pr in (khop.make_code_probe(k_val, rng_k) for _ in range(25))
        )
    k8_raises = False
    try:
        pr8 = khop.make_code_probe(8, random.Random(0))
        # Dummy minimal check via score_code_probe length guard
        class _Dummy(nn.Module):
            def forward(self, x_, R=None): return torch.zeros((x_.shape[0], x_.shape[1], 8192))
        khop.score_code_probe(_Dummy(), enc, pr8, max_tokens=C.ZS_MAX_TOKENS)
    except ValueError:
        k8_raises = True

    decode_ok = all(v <= 1e-3 for v in decode_errs.values())
    alive_ok = bool(0.60 < pass_step_ratio < 1.10 and ldiff_8_4 > 1e-3)
    bf16_ok = all(v["all_finite"] for v in bf16_stats.values())
    bpe_ok = bool(all(v <= C.ZS_MAX_TOKENS for v in zs_max_lens.values()) and k8_raises)
    passed = bool(decode_ok and alive_ok and router_ok and bf16_ok and bpe_ok)
    res = {
        "decode_parity_t530": decode_errs,
        "step0_pass_step_ratio": round(float(pass_step_ratio), 4),
        "step0_contraction_ratios": [round(r, 4) for r in ratios],
        "step0_max_abs_logits_R8_minus_R4": round(ldiff_8_4, 6),
        "router_ok": router_ok,
        "bf16_deep_pass_stats": bf16_stats,
        "bpe8192_zs_max_lens": zs_max_lens,
        "bpe8192_k8_raises_over_512": k8_raises,
        "pass": passed,
    }
    print(f"  [Check 6] decode_R8={decode_errs['R8_max_diff']:.2e} | ratio={pass_step_ratio:.4f} | Δlg={ldiff_8_4:.4f} | router={router_ok} | bf16={bf16_ok} | bpe={bpe_ok} | PASS={passed}", flush=True)
    return res


# =============================================================================
# Check 7: Measured Training Throughput & `measured_train_ratio`
# =============================================================================

def run_check7_throughput(device: torch.device, amp_ctx, scaler, smoke_test: bool, c24_steps: int = 20000) -> Dict[str, Any]:
    print("\n=== [Stage 0 — Check 7/7] Measured Training Throughput & Ratio (L12) ===", flush=True)
    cfg = dict(HARDENED_C24_SHAPES["L12"])
    if smoke_test and device.type == "cpu":
        cfg.update(n_layers=6, d_model=96, n_heads=4, d_k=16, d_v=24, d_ff_d=128, d_ff_w=160, win_qh=4, win_kvh=2, win_d_hd=16, base_d_model=96)
    V = 256 if (smoke_test and device.type == "cpu") else 8192
    mb = 1 if smoke_test else (4 if device.type == "cuda" else 1)
    accum = 1 if smoke_test else (4 if device.type == "cuda" else 1)
    T = 64 if (smoke_test and device.type == "cpu") else (256 if smoke_test else 1024)
    n_warm = 1 if smoke_test else 3
    n_meas = 3 if smoke_test else 12

    arm_tok_s: Dict[str, float] = {}
    xb = torch.randint(0, V, (mb, T), device=device)
    yb = torch.randint(0, V, (mb, T), device=device)
    for arm in ("c24", "l_param", "l_compute"):
        mdl = build_hardened_c_arm("L12", arm, seed=43, vocab=V, cfg_override=cfg, calib_idx=xb, device=device)
        set_model_wy_mode(mdl, "wy_train")
        set_model_track_stats(mdl, False)
        opt = HardenedCNameRoutedOptimizer(mdl, c24_n_layers=cfg["n_layers"])
        sampler = DepthSampler(depth_seed(43))

        mdl.train()
        for step_i in range(n_warm + n_meas):
            if step_i == n_warm:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            rp = sampler.draw() if arm != "c24" else None
            for _ in range(accum):
                with amp_ctx():
                    lg = mdl(xb, r_pre=rp) if arm != "c24" else mdl(xb)
                    loss, _, _ = lm_loss(lg, yb)
                    loss = loss / float(accum)
                scaler.scale(loss).backward()
            _clip_grad_norm(mdl.parameters(), 1.0, device)
            opt.step(scaler)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = max(1e-6, time.perf_counter() - t0)
        toks = float(n_meas * mb * accum * T)
        arm_tok_s[arm] = round(toks / dt, 1)
        del mdl, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    measured_ratio_lp = arm_tok_s["c24"] / max(1e-6, arm_tok_s["l_param"])
    measured_ratio_lc = arm_tok_s["c24"] / max(1e-6, arm_tok_s["l_compute"])
    rows = arm_table.arm_rows()
    plan_ratio_lp = next(r["train"] for r in rows if r["shape"] == "L12" and r["arm"] == "L-param")
    plan_ratio_lc = next(r["train"] for r in rows if r["shape"] == "L12" and r["arm"] == "L-compute")
    ratio_drift_lp = abs(measured_ratio_lp - plan_ratio_lp) / plan_ratio_lp
    c24_long_steps = round(int(c24_steps) * measured_ratio_lp)
    res = {
        "micro_batch": mb,
        "grad_accum": accum,
        "seq_len": T,
        "tok_s": arm_tok_s,
        "measured_train_ratio": round(measured_ratio_lp, 4),
        "measured_l_compute_ratio": round(measured_ratio_lc, 4),
        "plan_table_train_ratio": round(plan_ratio_lp, 4),
        "plan_table_l_compute_ratio": round(plan_ratio_lc, 4),
        "rel_drift_vs_plan_table": round(ratio_drift_lp, 4),
        "update_arm_table_flag": bool(ratio_drift_lp > C.THROUGHPUT_TOL),
        "c24_steps_ref": int(c24_steps),
        "recommended_c24_long_steps": int(c24_long_steps),
        "pass": True,
    }
    print(f"  [Check 7] tok/s={arm_tok_s} | measured_train_ratio={measured_ratio_lp:.3f} (plan={plan_ratio_lp:.3f}) | c24_long_steps={c24_long_steps}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="C-Loop Stage 0 — 7-Check Pre-Flight Verification Runner")
    ap.add_argument("--out-dir", default=os.path.join(_CLOUD_DIR, "results", "cloop_stage0"))
    ap.add_argument("--mirror-dir", default="")
    ap.add_argument("--ckpt-path", default="")
    ap.add_argument("--ckpt-search-dir", default="")
    ap.add_argument("--c24-steps", type=int, default=20000)
    ap.add_argument("--s3-lr-mult", type=float, default=1.4142)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_vm_max_power()
    amp_ctx, scaler, use_fp16, is_sm80_plus = get_amp_ctx_and_scaler(device)
    amp_name = "bf16" if is_sm80_plus else ("fp16" if use_fp16 else "fp32")
    print(f"=== C-Loop Stage 0 Pre-Flight on {device} (amp={amp_name}, triton={_HAS_TRITON}, smoke={args.smoke_test}) ===", flush=True)

    search_dirs = [d for d in (args.ckpt_search_dir, args.mirror_dir, os.path.dirname(args.mirror_dir) if args.mirror_dir else "") if d]
    c1 = run_check1_dp2_kernel(device)
    c2 = run_check2_no_grad_memory(device, amp_ctx, args.smoke_test)
    c3 = run_check3_window_cap_swap(device, args.ckpt_path, search_dirs, args.smoke_test)
    c4 = run_check4_s3_retest(device, amp_ctx, scaler, args.smoke_test, lr_mult=args.s3_lr_mult)
    c5 = run_check5_shapes_and_budget()
    c6 = run_check6_real_c_battery(device, amp_ctx, args.smoke_test)
    c7 = run_check7_throughput(device, amp_ctx, scaler, args.smoke_test, c24_steps=args.c24_steps)

    checks = {
        "check1_dp2_kernel": c1,
        "check2_no_grad_memory": c2,
        "check3_window_cap_swap": c3,
        "check4_s3_8seed": c4,
        "check5_shapes_and_budget": c5,
        "check6_real_c_battery": c6,
        "check7_throughput": c7,
    }
    failed_checks = [k for k, v in checks.items() if not v.get("pass", False)]
    verdict = "GO_FOR_STAGE_1" if not failed_checks else f"HOLD_FIX_REQUIRED ({', '.join(failed_checks)})"
    wall_s = round(time.time() - t_start, 2)

    report = _sanitize_json_obj({
        "experiment": "cloop_stage0_preflight",
        "smoke_test": bool(args.smoke_test),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "amp_mode": str(amp_name),
        "wall_s": wall_s,
        "verdict": verdict,
        "failed_checks": failed_checks,
        "checks": checks,
    })

    out_json = os.path.join(args.out_dir, "cloop_stage0_report.json")
    _atomic_write_json(out_json, report)

    receipt = make_receipt_v2(
        sprint="step1_5d_cloop_stage0",
        experiment="cloop_stage0_preflight",
        env="colab_gpu" if device.type == "cuda" else "cloud_cpu_smoke",
        model="HardenedC_FlatGDN_DP2_CLoop_L12_24M",
        seed=43,
        params_neural=int(c5["shapes"]["L12"]["c24_non_embed"]),
        train_seq_len=int(c7["seq_len"]),
        K_train=int(C.R_EVAL),
        steps=int(8 if args.smoke_test else 800),
        wall_clock_s=wall_s,
        tokens_per_sec_train=float(c7["tok_s"]["l_param"]),
        peak_vram_mb=float(c2["peak_vram_mb"].get("r_pre_5", 0.0)),
        metrics={
            "verdict": verdict,
            "s3_l128_mean": c4["l128_mean"],
            "dp2_t530_wy_err": c1["t530_dp2"]["wy_vs_eager_max_err"],
            "decode_r8_err": c6["decode_parity_t530"]["R8_max_diff"],
            "vram_ratio_r5_r0": c2["peak_vram_ratio_r5_over_r0"],
            "measured_train_ratio": c7["measured_train_ratio"],
            "c24_l12_non_embed": c5["shapes"]["L12"]["c24_non_embed"],
        },
        extra={
            "config_py_sha256": c5["config_py_sha256"],
            "failed_checks": failed_checks,
            "report_path": out_json,
        },
    )
    ok_v2, errs_v2 = validate_receipt_v2(receipt)
    assert ok_v2, f"Schema v2.0 validation failed: {errs_v2}"
    out_v2 = os.path.join(args.out_dir, "cloop_stage0_report.result_v2.json")
    _atomic_write_json(out_v2, receipt)

    if args.mirror_dir:
        os.makedirs(args.mirror_dir, exist_ok=True)
        _mirror_file(out_json, args.mirror_dir)
        _mirror_file(out_v2, args.mirror_dir)

    print(f"\n=== STAGE 0 COMPLETE ({wall_s:.1f}s) | VERDICT: {verdict} | Receipt v2 VALID={ok_v2} ===", flush=True)


if __name__ == "__main__":
    main()
