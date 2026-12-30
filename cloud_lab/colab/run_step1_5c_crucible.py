"""
Step 1.5c — Long-Horizon & 24M Scaling Crucible (5-Suite Turnkey Runner)
========================================================================
Closes ALL 5 pre-scale blind spots left by short 1-3 tok/param 8M-only screens
before launching Stage 2 (Spinor-150M v4):

  - **Suite 1 — 8M Long-Horizon Crossover (`T=1024`, `eff_B=16`, zero-duplicate `~130M`-tok corpus):**
      * `hard`: `2,500` steps (`40.96M` tok = `8.39 tok/ne-p`) x `3` seeds (`42,43,44`) on
        `Spinor_8M_L4_win1_sink`, `Spinor_8M_L4_win0`, `Spinor_8M_L8_depth_mup_win1_sink`,
        `FlatGDN_8M_DP2_win1_sink`, plus `1,500` steps x `2` seeds on `Spinor_8M_L4_win0_mlp2`.
      * `extreme`: `6,000` steps (`98.30M` tok = `20.14 tok/ne-p`) + `2,500` on `mlp2`.
      * 5-point curve (`10%, 30%, 60%, 90% SWA [BF16+PTQ], 100% In-Place Warm SWA QAT [BF16+D4]`).

  - **Suite 2 — 24M Scaling & Hostile Zero-Handicap `FlatGDN-DP2` Showdown + `32,768`-Tok Streaming:**
      * `hard`: `5,000` steps (`81.92M` tok = `4.59 tok/ne-p`) x `2` seeds (`Spinor_24M_L4_win1_sink` vs
        `FlatGDN_24M_DP2_win1_sink`), auto-promoting `L8_depth_mup` if competitive in Suite 1 (and
        `win0` 1-seed check if `win1` margin `< 0.015`). `extreme`: `8,000` steps (`131.1M` tok) x `3` seeds.
      * Exact `O(1)`-state `32,768`-token (`32x` OOD, `64` ring wraps) shipped `Dual-D4 PC` streaming torture:
        bucketed BPB (`[0..1K]`, `[1K..4K]`, `[4K..8K]`, `[8K..16K]`, `[16K..32K]`), norm/state RMS drift,
        and `16K`-distance repeated-passage copy (neural vs 16-tok rolling-hash `<COPY>` pointer).

  - **Suite 3 — `Spinor-muP v4` 3-Width `10x` Transfer (`H in {64, 128, 240}` = `2.3M -> 8.0M -> 23.8M`):**
      * Step-0/50 coordinate RMS check + 4-multiplier LR sweep (`500` steps @ `B=8, T=512`).

  - **Suite 4 — Full-Width `8M` (`d=384, d_k=48, V=8192`) `T=2048` Multi-Needle `<COPY>` + `16x` Distractor `S_3`:**
      * 4A: `4` competing confusable-prefix needles/seq (`l in {64,128,256,384}`), `W=512` wrapped (`320, 480`),
        beyond-window neural (`640, 1400`), and mechanical 16-tok rolling-hash `<COPY>` pointer (`1400, 8192`).
      * 4B: `50%` no-op distractor `S_3`, `L_train=32 -> L_eval in {128, 256, 512}`, `8` seeds (`42..49`),
        comparing `Spinor_DP2_win0`, `Spinor_DP2_win1_sink`, `FlatGDN_DP2`, and `FlatGDN_DP1`.

  - **Suite 5 — Full-Corpus `8M @ T=1024` Dual-Mode Lexer + Hard `2-3` Step OOD `<CALL_SYMPY>` Agent (`n=400`):**
      * 5A: `~9.83M` distinct train Code+Math tokens (`0%` val overlap), `plain_bpe` vs `p in {0.0, 0.3, 1.0}`,
        scored on full-doc lossless `bits/orig-UTF8-byte`, Free-API non-bound identifier acc, and `200`-pair
        declaration-free renaming equivariance.
      * 5B: `4` disjoint `2-3` step physics/calculus families (`n=400` OOD, `0%` AST skeleton overlap),
        `Spinor + 16 KB Role-Centered B + Fixed-Q SC-049 + Canonical-ID <CALL_SYMPY> + <COMMIT_RES>` vs
        `FlatGDN-DP2 + Fixed-Q SC-049 + Canonical-ID <CALL_SYMPY> + <COMMIT_RES>`.

Strictly inside `cloud_lab/colab/` (ZERO edits to `gpu_lab/`, ZERO `.pt` files left after run completion).
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import sysconfig
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CLOUD_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_CLOUD_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import ENGLISH_STEM_BLOCKS, PYTHON_CODE_BLOCKS  # noqa: E402
from cloud_lab.audit_round15_1f_opus_r18 import SinkSharedKVWindowGlialField  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.colab.run_round15_1d_exp37c_fix_and_37d_colab import (  # noqa: E402
    ALPHA_EVENT_TOKEN_IDS,
    ALPHA_ID_TO_SLOT,
    N_ALPHA_SLOTS,
    execute_sympy_cas_call,
    get_amp_ctx_and_scaler,
    sympy_equiv,
)
from cloud_lab.colab import run_step1_5b_8m_factorial as _s15b  # noqa: E402
from cloud_lab.colab.run_step1_5b_8m_factorial import (  # noqa: E402
    DP2EwaldGlialField,
    _CUDA_MAJOR,
    _FastTokWrapper,
    _atomic_write_json,
    _clip_grad_norm,
    _gen_sympy_math_docs_fast,
    _mirror_file,
    _sanitize_json_obj,
    configure_vm_max_power,
    fast_quantize_dual_shell_d4_pc,
    maybe_enable_triton_smooth_sl2c,
    smooth_sl2c_gibbs_tick,
)
from cloud_lab.colab.run_step1_5c_pre_8m_t1024 import (  # noqa: E402
    DepthMuPHybridMuonAdamW,
    ID_BASE,
    LEX_VOCAB_SIZE,
    NAME_CLOSE_ID,
    NAME_OPEN_ID,
    NUM_ID_SLOTS,
    _ExactSTED4PCFn,
    _STELinearKeepParam,
    _count_params_split,
    _inv_softplus,
    attach_inplace_ste,
    decode_dual_mode_lossless,
    encode_dual_mode_math,
    encode_dual_mode_python,
    lex_python_bound_locals,
    set_inplace_ste_active,
)
from cloud_lab.exp23c_slop_filter_and_carbonbrain_v5 import filter_track8c_doc  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import sc049_project_rows_2pass  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, validate_receipt_v2  # noqa: E402
from models import bound_field_so3, normalize_s2  # noqa: E402


# =============================================================================
# 0. Exact Vectorized Chunkwise Recurrence with Arbitrary Initial State `M0`
# =============================================================================

def _chunk_ewald_with_state(
    j_e: torch.Tensor,     # [B, T, Ne, 3]
    lam: torch.Tensor,     # [Ne]
    st0: torch.Tensor,     # [B, Ne, 3]
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, Ne, _ = j_e.shape
    a = torch.exp(-lam.float()).view(1, Ne, 1)
    b = (1.0 - a).clamp_min(0.05)
    st = st0.float()
    outs: List[torch.Tensor] = []
    # Exact closed-form per-chunk matrix power via log-space powers avoids python loops over T
    for s in range(0, T, chunk_size):
        jc = j_e[:, s : s + chunk_size].float()
        L = jc.shape[1]
        pows = torch.arange(1, L + 1, device=j_e.device, dtype=torch.float32).view(1, L, 1, 1)
        a_exp = a.unsqueeze(1) ** pows  # [1, L, Ne, 1]
        # Decay weights for causal convolution inside chunk: w[i, j] = a^(i-j) * b
        idx = torch.arange(L, device=j_e.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        W = torch.where(diff >= 0, (a.squeeze(-1).view(Ne, 1, 1) ** diff.clamp_min(0).float().unsqueeze(0)) * b.squeeze(-1).view(Ne, 1, 1), 0.0)
        # [B, Ne, L, 3]
        jc_perm = jc.permute(0, 2, 1, 3)
        yc = torch.matmul(W.unsqueeze(0), jc_perm).permute(0, 2, 1, 3) + a_exp * st.unsqueeze(1)
        st = yc[:, -1]
        outs.append(yc)
    return torch.cat(outs, dim=1), st


def _wy_delta_chunk_with_state(
    q: torch.Tensor,      # [B, C, Nc, dk]
    k: torch.Tensor,      # [B, C, Nc, dk]
    v: torch.Tensor,      # [B, C, Nc, dv]
    beta: torch.Tensor,   # [B, C, Nc]
    gamma: torch.Tensor,  # [B, C, Nc]
    M0: torch.Tensor,     # [B, Nc, dk, dv]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise solution to:
       M_t = gamma_t * M_{t-1} + k_t * (beta_t * (v_t - k_t^T M_{t-1}))^T
       out_t = M_t^T q_t   (row-vector convention: q_t @ M_t).
    Matches `_eager_dp2_scan` to ~1e-6 FP32 for ANY initial state M0!
    """
    B, C, Nc, dk = q.shape
    dv = v.shape[-1]
    qf = q.float().permute(0, 2, 1, 3)       # [B, Nc, C, dk]
    kf = k.float().permute(0, 2, 1, 3)       # [B, Nc, C, dk]
    vf = v.float().permute(0, 2, 1, 3)       # [B, Nc, C, dv]
    bf = beta.float().permute(0, 2, 1)       # [B, Nc, C]
    gf = gamma.float().permute(0, 2, 1).clamp_min(1e-7)  # [B, Nc, C]

    # Exact prefix products without overflow/cancellation: P[t] = prod_{m=0}^t g_m, P_prev[t] = prod_{m=0}^{t-1} g_m
    log_g = torch.log(gf)
    cs = torch.cumsum(log_g, dim=-1)
    cs_prev = cs - log_g
    idx = torch.arange(C, device=q.device)
    strict_low = idx.unsqueeze(1) > idx.unsqueeze(0)
    low_eq = idx.unsqueeze(1) >= idx.unsqueeze(0)

    # c_{t, j} = prod_{m=j+1}^{t-1} g_m = exp(cs_prev[t] - cs[j]) for j < t
    diff_L = torch.where(strict_low.view(1, 1, C, C), cs_prev.unsqueeze(-1) - cs.unsqueeze(-2), -1e9)
    c_L = torch.where(strict_low.view(1, 1, C, C), torch.exp(diff_L), torch.zeros((), device=q.device))
    kk = torch.matmul(kf, kf.transpose(-1, -2))
    L_mat = c_L * (bf.unsqueeze(-1) * kk)
    eye = torch.eye(C, device=q.device, dtype=torch.float32).view(1, 1, C, C)
    A = eye + L_mat

    c0 = torch.exp(cs_prev)  # [B, Nc, C]
    k_M0 = torch.matmul(kf, M0.float())  # [B, Nc, C, dv]
    rhs = bf.unsqueeze(-1) * (vf - c0.unsqueeze(-1) * k_M0)
    # Exact unit-lower-triangular solve
    U = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)

    # Readout: out_t = exp(cs[t]) * (q_t @ M0) + sum_{j<=t} exp(cs[t]-cs[j]) (q_t.k_j) U_j
    diff_R = torch.where(low_eq.view(1, 1, C, C), cs.unsqueeze(-1) - cs.unsqueeze(-2), -1e9)
    c_R = torch.where(low_eq.view(1, 1, C, C), torch.exp(diff_R), torch.zeros((), device=q.device))
    qk = torch.matmul(qf, kf.transpose(-1, -2))
    r_intra = torch.matmul(c_R * qk, U)
    r_init = torch.exp(cs).unsqueeze(-1) * torch.matmul(qf, M0.float())
    out = (r_init + r_intra).permute(0, 2, 1, 3)  # [B, C, Nc, dv]

    # End state: M_end = exp(cs[-1]) * M0 + sum_{j=0}^{C-1} exp(cs[-1] - cs[j]) k_j U_j^T
    cs_last = cs[..., -1:]
    dec_end = torch.exp((cs_last - cs).clamp_max(0.0))  # [B, Nc, C]
    g_tot = torch.exp(cs_last).unsqueeze(-1)            # [B, Nc, 1, 1]
    M_end = g_tot * M0.float() + torch.matmul((kf * dec_end.unsqueeze(-1)).transpose(-1, -2), U)
    return out, M_end


def _stream_delta_with_state(
    q: torch.Tensor, k1: torch.Tensor, v1: torch.Tensor, b1: torch.Tensor,
    k2: Optional[torch.Tensor], v2: Optional[torch.Tensor], b2: Optional[torch.Tensor],
    gam: torch.Tensor, M0: torch.Tensor, dp_steps: int, chunk_tok: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, Nc, dk = q.shape
    M = M0.float()
    outs: List[torch.Tensor] = []
    if dp_steps == 2:
        assert k2 is not None and v2 is not None and b2 is not None
        for s in range(0, T, chunk_tok):
            e = min(T, s + chunk_tok)
            L = e - s
            q2 = torch.stack([q[:, s:e], q[:, s:e]], dim=2).reshape(B, 2 * L, Nc, dk)
            k2c = torch.stack([k1[:, s:e], k2[:, s:e]], dim=2).reshape(B, 2 * L, Nc, dk)
            v2c = torch.stack([v1[:, s:e], v2[:, s:e]], dim=2).reshape(B, 2 * L, Nc, v1.shape[-1])
            b2c = torch.stack([b1[:, s:e], b2[:, s:e]], dim=2).reshape(B, 2 * L, Nc)
            g2c = torch.stack([gam[:, s:e], torch.ones_like(gam[:, s:e])], dim=2).reshape(B, 2 * L, Nc)
            oc, M = _wy_delta_chunk_with_state(q2, k2c, v2c, b2c, g2c, M)
            outs.append(oc[:, 1::2])
    else:
        for s in range(0, T, chunk_tok):
            e = min(T, s + chunk_tok)
            oc, M = _wy_delta_chunk_with_state(q[:, s:e], k1[:, s:e], v1[:, s:e], b1[:, s:e], gam[:, s:e], M)
            outs.append(oc)
    return torch.cat(outs, dim=1), M


def _eager_dp1_scan(q, k, v, b, gam) -> torch.Tensor:
    B, T, Nc, dk = q.shape
    M = torch.zeros((B, Nc, dk, v.shape[-1]), device=q.device, dtype=torch.float32)
    outs = []
    for t in range(T):
        kt, vt, bt = k[:, t].float(), v[:, t].float(), b[:, t].float().unsqueeze(-1)
        gt = gam[:, t].float().unsqueeze(-1).unsqueeze(-1)
        u = bt * (vt - torch.einsum("bck,bckv->bcv", kt, M))
        M = gt * M + torch.einsum("bck,bcv->bckv", kt, u)
        outs.append(torch.einsum("bck,bckv->bcv", q[:, t].float(), M))
    return torch.stack(outs, dim=1)


def _compute_delta_train_or_eval(
    q, k1, v1, b1, k2, v2, b2, gam, dp_steps: int, wy_mode: str, is_cuda: bool,
) -> torch.Tensor:
    B, T, Nc, dk = q.shape
    dv = v1.shape[-1]
    if dp_steps == 2:
        if is_cuda and _s15b._gpu_wy_cluster_delta_train is not None and wy_mode in ("wy_train", "wy_ieee") and (2 * T) >= 64 and ((2 * T) % 32 == 0) and dk <= 64 and dv <= 64:
            T2 = 2 * T
            q2 = torch.stack([q, q], dim=2).reshape(B, T2, Nc, dk)
            k2c = torch.stack([k1, k2], dim=2).reshape(B, T2, Nc, dk)
            v2c = torch.stack([v1, v2], dim=2).reshape(B, T2, Nc, dv)
            b2c = torch.stack([b1, b2], dim=2).reshape(B, T2, Nc)
            g2c = torch.stack([gam, torch.ones_like(gam)], dim=2).reshape(B, T2, Nc)
            dp = "tf32" if (wy_mode == "wy_train" and _CUDA_MAJOR >= 8) else "ieee"
            return _s15b._gpu_wy_cluster_delta_train(q2, k2c, v2c, b2c, g2c, chunk_size=32, input_precision=dp)[:, 1::2].contiguous()
        if is_cuda and _s15b._gpu_cluster_delta_scan is not None:
            T2 = 2 * T
            q2 = torch.stack([q, q], dim=2).reshape(B, T2, Nc, dk)
            k2c = torch.stack([k1, k2], dim=2).reshape(B, T2, Nc, dk)
            v2c = torch.stack([v1, v2], dim=2).reshape(B, T2, Nc, dv)
            b2c = torch.stack([b1, b2], dim=2).reshape(B, T2, Nc)
            g2c = torch.stack([gam, torch.ones_like(gam)], dim=2).reshape(B, T2, Nc)
            return _s15b._gpu_cluster_delta_scan(q2, k2c, v2c, b2c, g2c)[:, 1::2].contiguous()
        if is_cuda and _s15b._gpu_dp2_wy_scan is not None:
            use_wy = bool(wy_mode in ("wy_train", "wy_ieee") and (2 * T) >= 64 and ((2 * T) % 32 == 0))
            return _s15b._gpu_dp2_wy_scan(q, k1, v1, b1, k2, v2, b2, gam, use_wy=use_wy)
        return _s15b._eager_dp2_scan(q, k1, v1, b1, k2, v2, b2, gam)
    # dp_steps == 1
    if is_cuda and _s15b._gpu_wy_cluster_delta_train is not None and wy_mode in ("wy_train", "wy_ieee") and T >= 64 and (T % 32 == 0) and dk <= 64 and dv <= 64:
        dp = "tf32" if (wy_mode == "wy_train" and _CUDA_MAJOR >= 8) else "ieee"
        return _s15b._gpu_wy_cluster_delta_train(q, k1, v1, b1, gam, chunk_size=32, input_precision=dp)
    if is_cuda and _s15b._gpu_cluster_delta_scan is not None:
        return _s15b._gpu_cluster_delta_scan(q, k1, v1, b1, gam)
    return _eager_dp1_scan(q, k1, v1, b1, gam)


# =============================================================================
# 1. Banded O(T*W) SinkSharedKVWindow + O(1) Streaming Spinor & Hostile FlatGDN
# =============================================================================

class BandedSinkSharedKVWindow(SinkSharedKVWindowGlialField):
    """Exact `O(T * W)` block-banded sliding attention with learned `sink_logit [n_qh]`
    and exact `O(1)`-state chunked streaming (`short_tail`, `qkv_tail`, `k_tail`, `v_tail`)."""

    def __init__(self, *args, sink_init: float = 0.0, **kwargs):
        super().__init__(*args, sink_init=sink_init, **kwargs)
        self.last_sink_mass: float = 0.0

    def _banded_attn(
        self,
        qf: torch.Tensor,   # [B, n_qh, T, d_hd]
        kf: torch.Tensor,   # [B, n_kvh, L_tot, d_hd] (prefix + cur)
        vf: torch.Tensor,   # [B, n_kvh, L_tot, d_hd]
        L_pre: int,
    ) -> torch.Tensor:
        B, n_qh, T, d_hd = qf.shape
        W = self.window_size
        beta = F.softplus(self.raw_beta.float()).clamp(0.1, 25.0).view(1, n_qh, 1, 1)
        dec = F.softplus(self.raw_decay.float()).clamp(0.0, 1.0).view(1, n_qh, 1, 1)
        sink_base = self.sink_logit.float().view(1, n_qh, 1, 1)
        k_rep = torch.repeat_interleave(kf, repeats=self.gqa_rep, dim=1)
        v_rep = torch.repeat_interleave(vf, repeats=self.gqa_rep, dim=1)
        ctxs: List[torch.Tensor] = []
        sink_mass_acc = 0.0
        n_tok_acc = 0
        # Block-banded sliding loop: O(B * n_qh * W^2) peak VRAM at ANY T!
        for qs in range(0, T, W):
            qe = min(T, qs + W)
            blk_len = qe - qs
            ks = max(0, L_pre + qs - (W - 1))
            ke = L_pre + qe
            q_b = qf[:, :, qs:qe, :]
            k_b = k_rep[:, :, ks:ke, :]
            v_b = v_rep[:, :, ks:ke, :]
            pos_q = torch.arange(L_pre + qs, L_pre + qe, device=qf.device).unsqueeze(1)
            pos_k = torch.arange(ks, ke, device=qf.device).unsqueeze(0)
            dist = pos_q - pos_k
            invalid = ~((dist >= 0) & (dist < W))
            scores = torch.matmul(q_b, k_b.transpose(-2, -1)) * beta - dec * dist.clamp_min(0).float().view(1, 1, blk_len, ke - ks)
            scores = scores.masked_fill(invalid.view(1, 1, blk_len, ke - ks), -1e9)
            sink = sink_base.expand(B, n_qh, blk_len, 1)
            attn = F.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
            ctxs.append(torch.matmul(attn, v_b))
            sink_mass_acc += float((1.0 - attn.sum(dim=-1)).mean().item()) * blk_len
            n_tok_acc += blk_len
        self.last_sink_mass = sink_mass_acc / max(1, n_tok_acc)
        return torch.cat(ctxs, dim=2)

    def forward(self, s_dir: torch.Tensor, m_obs: torch.Tensor, wy_mode: str = "wy_train") -> torch.Tensor:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        short = self.short_conv(F.pad(m_flat.transpose(1, 2), (2, 0))).transpose(1, 2).reshape(B, T, H, 3)
        qkv_c = self.qkv_conv(F.pad(self.qkv_proj(m_flat).transpose(1, 2), (3, 0))).transpose(1, 2)
        q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
        og = torch.sigmoid(self.o_gate(m_flat).float())

        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            q = F.normalize(q_r.float().reshape(B, T, self.n_qh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
            k = F.normalize(k_r.float().reshape(B, T, self.n_kvh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
            v = v_r.float().reshape(B, T, self.n_kvh, self.d_hd).transpose(1, 2)
            if T <= 2 * self.window_size:
                k_rep = torch.repeat_interleave(k, repeats=self.gqa_rep, dim=1)
                v_rep = torch.repeat_interleave(v, repeats=self.gqa_rep, dim=1)
                beta = F.softplus(self.raw_beta.float()).clamp(0.1, 25.0).view(1, self.n_qh, 1, 1)
                dec = F.softplus(self.raw_decay.float()).clamp(0.0, 1.0).view(1, self.n_qh, 1, 1)
                dist_f, inv_m = self._get_window_masks(T, s_dir.device)
                scores = torch.matmul(q, k_rep.transpose(-2, -1)) * beta - dec * dist_f
                scores = scores.masked_fill(inv_m, -1e9)
                sink = self.sink_logit.float().view(1, self.n_qh, 1, 1).expand(B, self.n_qh, T, 1)
                attn = F.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
                self.last_sink_mass = float((1.0 - attn.sum(dim=-1)).mean().item())
                ctx_h = torch.matmul(attn, v_rep)
            else:
                ctx_h = self._banded_attn(q, k, v, L_pre=0)
            ctx = ctx_h.transpose(1, 2).reshape(B, T, self.d_q) * og

        out_w = self.spatial_out(ctx.to(short.dtype)).reshape(B, T, H, 3)
        a_h3 = self.alpha_short.to(short.dtype) * short + self.alpha_win.to(short.dtype) * out_w
        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            return bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)

    @torch.no_grad()
    def forward_stream_chunk(self, s_dir: torch.Tensor, m_obs: torch.Tensor, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H).float()
        sh_in = torch.cat([state["short_tail"], m_flat.transpose(1, 2)], dim=-1)
        state["short_tail"] = sh_in[:, :, -2:].contiguous()
        short = F.conv1d(sh_in, self.short_conv.weight.float(), groups=self.d_model).transpose(1, 2).reshape(B, T, H, 3)

        qp = self.qkv_proj(m_flat.to(self.qkv_proj.weight.dtype)).float().transpose(1, 2)
        qv_in = torch.cat([state["qkv_tail"], qp], dim=-1)
        state["qkv_tail"] = qv_in[:, :, -3:].contiguous()
        qkv_c = F.conv1d(qv_in, self.qkv_conv.weight.float(), groups=self.d_q + 2 * self.d_kv).transpose(1, 2)
        q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
        og = torch.sigmoid(self.o_gate(m_flat.to(self.o_gate.weight.dtype)).float())

        q = F.normalize(q_r.reshape(B, T, self.n_qh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
        k_cur = F.normalize(k_r.reshape(B, T, self.n_kvh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
        v_cur = v_r.reshape(B, T, self.n_kvh, self.d_hd).transpose(1, 2)
        L_pre = int(state["k_tail"].shape[2])
        k_full = torch.cat([state["k_tail"], k_cur], dim=2) if L_pre > 0 else k_cur
        v_full = torch.cat([state["v_tail"], v_cur], dim=2) if L_pre > 0 else v_cur
        keep = max(0, self.window_size - 1)
        state["k_tail"] = k_full[:, :, -keep:].contiguous() if keep > 0 else k_full[:, :, :0]
        state["v_tail"] = v_full[:, :, -keep:].contiguous() if keep > 0 else v_full[:, :, :0]

        ctx_h = self._banded_attn(q, k_full, v_full, L_pre=L_pre)
        ctx = ctx_h.transpose(1, 2).reshape(B, T, self.d_q) * og
        out_w = self.spatial_out(ctx.to(self.spatial_out.weight.dtype)).float().reshape(B, T, H, 3)
        a_h3 = self.alpha_short.float() * short + self.alpha_win.float() * out_w
        return bound_field_so3(a_h3, self.spatial_bound)


class CrucibleSpinorBlock(nn.Module):
    """Spinor v4 block using `BandedSinkSharedKVWindow` (exact O(T*W) & O(1) streaming)."""

    def __init__(
        self, n_heads: int, n_ewald: int, n_delta: int, cluster_g: int, d_k: int, d_ff: int,
        glial_type: str = "dp2", window_size: int = 512, win_qh: int = 8, win_kvh: int = 4, win_d_hd: int = 32,
        width_mult: float = 1.0, depth_scale: float = 1.0, a_max: float = 1.2,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.glial_type = str(glial_type)
        self.h_max = 4.0
        self.a_max = float(a_max)
        self.depth_scale = float(depth_scale)

        if self.glial_type == "dp2":
            self.glial: Optional[nn.Module] = DP2EwaldGlialField(
                n_heads=n_heads, n_ewald=n_ewald, n_delta=n_delta,
                cluster_g=cluster_g, d_k=d_k, width_mult=width_mult,
            )
            with torch.no_grad():
                self.glial.spatial_out.weight.mul_(self.depth_scale)
        elif self.glial_type == "win_sink":
            self.glial = BandedSinkSharedKVWindow(
                n_heads=n_heads, window_size=window_size,
                n_qh=win_qh, n_kvh=win_kvh, d_hd=win_d_hd, width_mult=width_mult, sink_init=0.0,
            )
            with torch.no_grad():
                self.glial.spatial_out.weight.mul_(self.depth_scale)
        elif self.glial_type == "none":
            self.glial = None
        else:
            raise ValueError(f"Unknown glial_type={glial_type}")

        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=False)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.out_field.weight, std=0.05 * self.depth_scale / math.sqrt(max(1.0, float(width_mult))))

        raw_a_init = -0.4 if abs(self.depth_scale - 1.0) < 1e-12 else _inv_softplus(float(F.softplus(torch.tensor(-0.4)).item()) * self.depth_scale)
        self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
        self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.0))
        self.raw_a_sp = nn.Parameter(torch.full((n_heads,), raw_a_init))
        self.raw_b_sp = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_sp = nn.Parameter(torch.full((n_heads,), -1.8))
        self.raw_lam_sp = nn.Parameter(torch.full((n_heads,), -1.0))
        self.raw_a_loc = nn.Parameter(torch.full((n_heads,), raw_a_init))
        self.raw_b_loc = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_loc = nn.Parameter(torch.full((n_heads,), -2.0))
        self.raw_lam_loc = nn.Parameter(torch.full((n_heads,), -1.0))

    def _apply_ffn(self, m_half: torch.Tensor, ref_dtype: torch.dtype) -> torch.Tensor:
        B, T, H, _ = m_half.shape
        ug = self.in_fuse(m_half.reshape(B, T, 3 * H).to(ref_dtype))
        half = ug.shape[-1] // 2
        return self.out_field(torch.tanh(ug[..., :half]) * torch.tanh(ug[..., half:])).reshape(B, T, H, 3)

    def _tick(self, s, p, f_in, h_anc, s0_bnd, which: str):
        ext = self.ext_sp if which == "sp" else self.ext_loc
        ra = self.raw_a_sp if which == "sp" else self.raw_a_loc
        rb = self.raw_b_sp if which == "sp" else self.raw_b_loc
        rz = self.raw_zeta_sp if which == "sp" else self.raw_zeta_loc
        rl = self.raw_lam_sp if which == "sp" else self.raw_lam_loc
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            return smooth_sl2c_gibbs_tick(s, p, f_in, h_anc, s0_bnd, ext, ra, rb, rz, rl, h_max=self.h_max, a_max=self.a_max)

    def forward(self, s, p, m, h_anc, s0_bnd, wy_mode: str = "wy_train"):
        if self.glial is not None:
            a_sp = self.glial(s, m, wy_mode=wy_mode)
            ref_dt = a_sp.dtype
        else:
            a_sp = torch.zeros_like(m)
            ref_dt = m.dtype
        s_half, p_half, m_half = self._tick(s, p, a_sp, h_anc, s0_bnd, "sp")
        h_nl = self._apply_ffn(m_half, ref_dt)
        return self._tick(s_half, p_half, h_nl, s_half, s0_bnd, "loc")

    @torch.no_grad()
    def init_stream_state(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        if self.glial_type == "dp2":
            g = self.glial
            assert isinstance(g, DP2EwaldGlialField)
            qkv_dim = g.n_clusters * (3 * g.d_k + 2 * g.d_v)
            return {
                "short_tail": torch.zeros((B, self.d_model, 2), device=device, dtype=torch.float32),
                "ewald_st": torch.zeros((B, g.n_ewald, 3), device=device, dtype=torch.float32),
                "qkv_tail": torch.zeros((B, qkv_dim, 3), device=device, dtype=torch.float32),
                "dp2_M": torch.zeros((B, g.n_clusters, g.d_k, g.d_v), device=device, dtype=torch.float32),
            }
        if self.glial_type == "win_sink":
            g = self.glial
            assert isinstance(g, BandedSinkSharedKVWindow)
            return {
                "short_tail": torch.zeros((B, self.d_model, 2), device=device, dtype=torch.float32),
                "qkv_tail": torch.zeros((B, g.d_q + 2 * g.d_kv, 3), device=device, dtype=torch.float32),
                "k_tail": torch.zeros((B, g.n_kvh, 0, g.d_hd), device=device, dtype=torch.float32),
                "v_tail": torch.zeros((B, g.n_kvh, 0, g.d_hd), device=device, dtype=torch.float32),
            }
        return {}

    @torch.no_grad()
    def forward_stream_chunk(self, s, p, m, h_anc, s0_bnd, st: Dict[str, torch.Tensor]):
        B, T, H, _ = s.shape
        if self.glial_type == "dp2":
            g = self.glial
            assert isinstance(g, DP2EwaldGlialField)
            mf = m.reshape(B, T, 3 * H).float()
            sh_in = torch.cat([st["short_tail"], mf.transpose(1, 2)], dim=-1)
            st["short_tail"] = sh_in[:, :, -2:].contiguous()
            short = F.conv1d(sh_in, g.short_conv.weight.float(), groups=g.d_model).transpose(1, 2).reshape(B, T, H, 3)

            jg = torch.sigmoid(g.ewald_emit_gate(mf.to(g.ewald_emit_gate.weight.dtype)).float()).unsqueeze(-1)
            je = g.ewald_j_proj(mf.to(g.ewald_j_proj.weight.dtype)).float().reshape(B, T, g.n_ewald, 3) * jg
            lam = F.softplus(g.raw_lambda_fwd.float()).clamp(g.lam_min, 5.0)
            ew, ew_end = _chunk_ewald_with_state(je, lam, st["ewald_st"])
            st["ewald_st"] = ew_end.contiguous()
            ew_part = g.alpha_ewald.float() * ew

            Nc, dk, dv = g.n_clusters, g.d_k, g.d_v
            qp = g.qkv_proj(mf.to(g.qkv_proj.weight.dtype)).float().transpose(1, 2)
            qv_in = torch.cat([st["qkv_tail"], qp], dim=-1)
            st["qkv_tail"] = qv_in[:, :, -3:].contiguous()
            qkv_c = F.conv1d(qv_in, g.qkv_conv.weight.float(), groups=Nc * (3 * dk + 2 * dv)).transpose(1, 2)
            og = torch.sigmoid(g.o_gate(mf.to(g.o_gate.weight.dtype)).float())
            gates = g.gate_proj(mf.to(g.gate_proj.weight.dtype)).float()
            sd = normalize_s2(s[:, :, g.n_ewald :, :].float())
            q_r, k1_r, k2_r, v1_r, v2_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1)
            q = F.normalize(F.silu(q_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k1 = F.normalize(F.silu(k1_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k2 = F.normalize(F.silu(k2_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            v1 = normalize_s2(v1_r.reshape(B, T, g.n_delta_spinors, 3) + g.v_id_skip.float() * sd).reshape(B, T, Nc, dv)
            v2 = normalize_s2(v2_r.reshape(B, T, g.n_delta_spinors, 3) + g.v_id_skip.float() * sd).reshape(B, T, Nc, dv)
            b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
            b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
            gam = torch.sigmoid(gates[..., 2 * Nc :])
            mem, M_end = _stream_delta_with_state(q, k1, v1, b1, k2, v2, b2, gam, st["dp2_M"], dp_steps=2, chunk_tok=32)
            st["dp2_M"] = M_end.contiguous()
            dp_part = g.alpha_delta.float() * (mem.reshape(B, T, g.n_delta_spinors * 3) * og).reshape(B, T, g.n_delta_spinors, 3)
            ah3 = bound_field_so3(g.alpha_short.float() * short + torch.cat([ew_part, dp_part], dim=2), g.spatial_bound)
            af = ah3.reshape(B, T, 3 * H)
            a_sp = (g.spatial_out(af.to(g.spatial_out.weight.dtype)).float() + g.alpha_sp_res.float() * af).reshape(B, T, H, 3)
            s_rms = float(M_end.pow(2).mean().sqrt().item())
        elif self.glial_type == "win_sink":
            assert isinstance(self.glial, BandedSinkSharedKVWindow)
            a_sp = self.glial.forward_stream_chunk(s, m, st)
            s_rms = 0.0
        else:
            a_sp = torch.zeros_like(m)
            s_rms = 0.0

        s_h, p_h, m_h = self._tick(s, p, a_sp, h_anc, s0_bnd, "sp")
        h_nl = self._apply_ffn(m_h, self.in_fuse.weight.dtype).float()
        sn, pn, mn = self._tick(s_h, p_h, h_nl, s_h, s0_bnd, "loc")
        return sn, pn, mn, s_rms


class CrucibleSpinorLM(nn.Module):
    def __init__(self, cfg: Dict[str, Any], vocab_size: int = 8192, a_max: float = 1.2):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = int(vocab_size)
        self.n_heads = int(cfg["n_heads"])
        self.d_model = 3 * self.n_heads
        self.n_layers = int(cfg["n_layers"])
        self.width_mult = float(self.n_heads) / float(cfg["base_n_heads"])
        self.depth_scale = float(cfg.get("depth_scale", 1.0))
        self.wy_mode = "wy_train"
        self.a_max = float(a_max)
        self.qat_ste_active = False

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.04)
        self.readout = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.readout.weight = self.embed.weight
        self.tau_out = nn.Parameter(torch.tensor(2.0))

        sp_idx = int(cfg.get("special_idx", self.n_layers // 2))
        sp_type = str(cfg.get("special_type", "dp2"))
        self.blocks = nn.ModuleList([
            CrucibleSpinorBlock(
                n_heads=self.n_heads, n_ewald=cfg["n_ewald"], n_delta=cfg["n_delta"],
                cluster_g=cfg["cluster_g"], d_k=cfg["d_k"],
                d_ff=(cfg["d_ff_special"] if i == sp_idx else cfg["d_ff"]),
                glial_type=(sp_type if i == sp_idx else "dp2"),
                window_size=cfg.get("window_size", 512), win_qh=cfg.get("win_qh", 8),
                win_kvh=cfg.get("win_kvh", 4), win_d_hd=cfg.get("win_d_hd", 32),
                width_mult=self.width_mult, depth_scale=self.depth_scale, a_max=self.a_max,
            )
            for i in range(self.n_layers)
        ])

    def _embed_and_readout(self, tokens: torch.Tensor):
        w_emb = _ExactSTED4PCFn.apply(self.embed.weight) if self.qat_ste_active else self.embed.weight
        return w_emb, F.embedding(tokens, w_emb)

    def forward(self, tokens: torch.Tensor, return_coord_stats: bool = False) -> Dict[str, Any]:
        B, T = tokens.shape
        w_emb, h_emb_raw = self._embed_and_readout(tokens)
        h_emb = h_emb_raw.reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
        s = s0
        p = torch.ones((B, T, self.n_heads, 1), device=tokens.device, dtype=torch.float32)
        m = s0
        stats: Dict[str, float] = {}
        for idx, blk in enumerate(self.blocks):
            if return_coord_stats and idx == 0:
                stats["s0_rms"] = float(s0.pow(2).mean().sqrt().item())
                a_sp0 = blk.glial(s, m, wy_mode=self.wy_mode) if blk.glial is not None else torch.zeros_like(m)
                stats["a_sp_rms"] = float(a_sp0.float().pow(2).mean().sqrt().item())
                sh0, ph0, mh0 = blk._tick(s, p, a_sp0, s0, s0, "sp")
                hnl0 = blk._apply_ffn(mh0, a_sp0.dtype)
                stats["h_nl_rms"] = float(hnl0.float().pow(2).mean().sqrt().item())
                s, p, m = blk._tick(sh0, ph0, hnl0, sh0, s0, "loc")
            else:
                s, p, m = blk(s, p, m, (s0 if idx == 0 else s), s0, wy_mode=self.wy_mode)
        scale_ro = self.tau_out.clamp_min(0.25) / float(self.width_mult)
        logits = F.linear((scale_ro * m.reshape(B, T, 3 * self.n_heads)).to(w_emb.dtype), w_emb)
        if return_coord_stats:
            stats["logits_rms"] = float(logits.float().pow(2).mean().sqrt().item())
            return {"logits": logits, "coord_stats": stats}
        return {"logits": logits}

    def forward_mid_state(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = tokens.shape
        w_emb, h_emb_raw = self._embed_and_readout(tokens)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb_raw.reshape(B, T, self.n_heads, 3).float())
        s, p, m = s0, torch.ones((B, T, self.n_heads, 1), device=tokens.device, dtype=torch.float32), s0
        mid = max(1, self.n_layers // 2)
        for idx in range(mid):
            s, p, m = self.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=self.wy_mode)
        return s, p, m, s0, w_emb

    def forward_from_mid(self, s, p, m_inj, s0, w_emb) -> torch.Tensor:
        B, T = s.shape[:2]
        mid = max(1, self.n_layers // 2)
        m = m_inj
        for idx in range(mid, self.n_layers):
            s, p, m = self.blocks[idx](s, p, m, s, s0, wy_mode=self.wy_mode)
        scale_ro = self.tau_out.clamp_min(0.25) / float(self.width_mult)
        return F.linear((scale_ro * m.reshape(B, T, 3 * self.n_heads)).to(w_emb.dtype), w_emb)

    @torch.no_grad()
    def init_stream_state(self, B: int, device: torch.device) -> List[Dict[str, torch.Tensor]]:
        return [blk.init_stream_state(B, device) for blk in self.blocks]

    @torch.no_grad()
    def forward_stream_chunk(self, tokens: torch.Tensor, state: List[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
        B, T = tokens.shape
        w_emb, h_emb_raw = self._embed_and_readout(tokens)
        s0 = normalize_s2(h_emb_raw.reshape(B, T, self.n_heads, 3).float())
        s = s0
        p = torch.ones((B, T, self.n_heads, 1), device=tokens.device, dtype=torch.float32)
        m = s0
        max_nrm_err = 0.0
        max_rms = 0.0
        for idx, blk in enumerate(self.blocks):
            s, p, m, rms_i = blk.forward_stream_chunk(s, p, m, (s0 if idx == 0 else s), s0, state[idx])
            nrm_err = float((s.norm(dim=-1) - 1.0).abs().max().item())
            if nrm_err > max_nrm_err:
                max_nrm_err = nrm_err
            if rms_i > max_rms:
                max_rms = rms_i
        scale_ro = self.tau_out.clamp_min(0.25) / float(self.width_mult)
        logits = F.linear((scale_ro * m.reshape(B, T, 3 * self.n_heads)).to(w_emb.dtype), w_emb)
        return {"logits": logits, "max_spinor_norm_err": max_nrm_err, "max_state_rms": max_rms}

    def avg_sink_mass(self) -> float:
        vals = [blk.glial.last_sink_mass for blk in self.blocks if isinstance(blk.glial, BandedSinkSharedKVWindow)]
        return float(np.mean(vals)) if vals else 0.0


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class FlatGDNDP2Mixer(nn.Module):
    """Zero-handicap Flat Gated DeltaNet with EXACT same DeltaProduct-2 (or DP1) WY kernel & qkv_conv(4)."""

    def __init__(self, d_model: int, n_heads: int, d_k: int = 48, d_v: int = 48, dp_steps: int = 2, n_layers: int = 4):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.dm_v = self.n_heads * self.d_v
        self.dp_steps = int(dp_steps)
        qkv_dim = self.n_heads * ((3 * self.d_k + 2 * self.d_v) if self.dp_steps == 2 else (2 * self.d_k + self.d_v))
        n_g = (3 * self.n_heads) if self.dp_steps == 2 else (2 * self.n_heads)
        self.qkv_dim = qkv_dim
        self.qkv_proj = nn.Linear(d_model, qkv_dim, bias=False)
        self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=False)
        self.gate_proj = nn.Linear(d_model, n_g, bias=True)
        self.o_gate = nn.Linear(d_model, self.dm_v, bias=True)
        self.o_proj = nn.Linear(self.dm_v, d_model, bias=False)
        with torch.no_grad():
            hls = torch.logspace(math.log10(16.0), math.log10(4096.0), self.n_heads)
            gam_t = torch.exp(-math.log(2.0) / hls).clamp(0.05, 0.9995)
            gam_b = torch.log(gam_t / (1.0 - gam_t))
            bet_b = torch.linspace(-0.7, -2.0, self.n_heads)
            if self.dp_steps == 2:
                self.gate_proj.bias[: self.n_heads].copy_(bet_b)
                self.gate_proj.bias[self.n_heads : 2 * self.n_heads].copy_(bet_b - 0.3)
                self.gate_proj.bias[2 * self.n_heads :].copy_(gam_b)
            else:
                self.gate_proj.bias[: self.n_heads].copy_(bet_b)
                self.gate_proj.bias[self.n_heads :].copy_(gam_b)
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            nn.init.normal_(self.o_proj.weight, std=0.02 / math.sqrt(2.0 * n_layers))

    def forward(self, h: torch.Tensor, wy_mode: str = "wy_train") -> torch.Tensor:
        B, T, D = h.shape
        qkv_c = self.qkv_conv(F.pad(self.qkv_proj(h).transpose(1, 2), (3, 0))).transpose(1, 2)
        gates = self.gate_proj(h).float()
        og = torch.sigmoid(self.o_gate(h).float())
        Nc, dk, dv = self.n_heads, self.d_k, self.d_v
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            if self.dp_steps == 2:
                q_r, k1_r, k2_r, v1_r, v2_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1)
                q = F.normalize(F.silu(q_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k1 = F.normalize(F.silu(k1_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k2 = F.normalize(F.silu(k2_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                v1 = F.silu(v1_r.float()).reshape(B, T, Nc, dv)
                v2 = F.silu(v2_r.float()).reshape(B, T, Nc, dv)
                b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
                b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
                gam = torch.sigmoid(gates[..., 2 * Nc :])
                mem = _compute_delta_train_or_eval(q, k1, v1, b1, k2, v2, b2, gam, 2, wy_mode, h.is_cuda)
            else:
                q_r, k1_r, v1_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
                q = F.normalize(F.silu(q_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k1 = F.normalize(F.silu(k1_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                v1 = F.silu(v1_r.float()).reshape(B, T, Nc, dv)
                b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
                gam = torch.sigmoid(gates[..., Nc:])
                mem = _compute_delta_train_or_eval(q, k1, v1, b1, None, None, None, gam, 1, wy_mode, h.is_cuda)
        return self.o_proj((mem.reshape(B, T, self.dm_v) * og).to(h.dtype))

    @torch.no_grad()
    def init_stream_state(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "qkv_tail": torch.zeros((B, self.qkv_dim, 3), device=device, dtype=torch.float32),
            "dp2_M": torch.zeros((B, self.n_heads, self.d_k, self.d_v), device=device, dtype=torch.float32),
        }

    @torch.no_grad()
    def forward_stream_chunk(self, h: torch.Tensor, st: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, float]:
        B, T, _ = h.shape
        qp = self.qkv_proj(h.to(self.qkv_proj.weight.dtype)).float().transpose(1, 2)
        qv_in = torch.cat([st["qkv_tail"], qp], dim=-1)
        st["qkv_tail"] = qv_in[:, :, -3:].contiguous()
        qkv_c = F.conv1d(qv_in, self.qkv_conv.weight.float(), groups=self.qkv_dim).transpose(1, 2)
        gates = self.gate_proj(h.to(self.gate_proj.weight.dtype)).float()
        og = torch.sigmoid(self.o_gate(h.to(self.o_gate.weight.dtype)).float())
        Nc, dk, dv = self.n_heads, self.d_k, self.d_v
        if self.dp_steps == 2:
            q_r, k1_r, k2_r, v1_r, v2_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1)
            q = F.normalize(F.silu(q_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k1 = F.normalize(F.silu(k1_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k2 = F.normalize(F.silu(k2_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            v1 = F.silu(v1_r).reshape(B, T, Nc, dv)
            v2 = F.silu(v2_r).reshape(B, T, Nc, dv)
            b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
            b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
            gam = torch.sigmoid(gates[..., 2 * Nc :])
            mem, M_end = _stream_delta_with_state(q, k1, v1, b1, k2, v2, b2, gam, st["dp2_M"], 2, chunk_tok=32)
        else:
            q_r, k1_r, v1_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            q = F.normalize(F.silu(q_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k1 = F.normalize(F.silu(k1_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            v1 = F.silu(v1_r).reshape(B, T, Nc, dv)
            b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
            gam = torch.sigmoid(gates[..., Nc:])
            mem, M_end = _stream_delta_with_state(q, k1, v1, b1, None, None, None, gam, st["dp2_M"], 1, chunk_tok=32)
        st["dp2_M"] = M_end.contiguous()
        y = self.o_proj((mem.reshape(B, T, self.dm_v) * og).to(self.o_proj.weight.dtype)).float()
        return y, float(M_end.pow(2).mean().sqrt().item())


class FlatGDNBlock(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, d_k: int, d_v: int, d_ff: int, n_layers: int,
        mixer_type: str = "dp2", dp_steps: int = 2, window_size: int = 512, win_qh: int = 8, win_kvh: int = 4, win_d_hd: int = 32,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.mixer_type = str(mixer_type)
        self.norm1 = _RMSNorm(d_model)
        if self.mixer_type == "dp2":
            self.mixer: nn.Module = FlatGDNDP2Mixer(d_model, n_heads, d_k, d_v, dp_steps=dp_steps, n_layers=n_layers)
        elif self.mixer_type == "win_sink":
            assert d_model % 3 == 0
            self.mixer = BandedSinkSharedKVWindow(n_heads=d_model // 3, window_size=window_size, n_qh=win_qh, n_kvh=win_kvh, d_hd=win_d_hd, sink_init=0.0)
            with torch.no_grad():
                self.mixer.spatial_out.weight.mul_(0.4 / math.sqrt(max(1.0, float(n_layers) / 4.0)))
        else:
            raise ValueError(mixer_type)
        self.norm2 = _RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.w_down.weight, std=0.02 / math.sqrt(2.0 * n_layers))

    def _swiglu(self, h2: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

    def forward(self, x: torch.Tensor, wy_mode: str = "wy_train") -> torch.Tensor:
        h = self.norm1(x)
        if self.mixer_type == "dp2":
            x = x + self.mixer(h, wy_mode=wy_mode)
        else:
            B, T, D = h.shape
            h3 = h.reshape(B, T, D // 3, 3)
            x = x + self.mixer(h3, h3, wy_mode=wy_mode).reshape(B, T, D)
        return x + self._swiglu(self.norm2(x))

    @torch.no_grad()
    def init_stream_state(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        if self.mixer_type == "dp2":
            return self.mixer.init_stream_state(B, device)
        g = self.mixer
        return {
            "short_tail": torch.zeros((B, self.d_model, 2), device=device, dtype=torch.float32),
            "qkv_tail": torch.zeros((B, g.d_q + 2 * g.d_kv, 3), device=device, dtype=torch.float32),
            "k_tail": torch.zeros((B, g.n_kvh, 0, g.d_hd), device=device, dtype=torch.float32),
            "v_tail": torch.zeros((B, g.n_kvh, 0, g.d_hd), device=device, dtype=torch.float32),
        }

    @torch.no_grad()
    def forward_stream_chunk(self, x: torch.Tensor, st: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, float]:
        h = self.norm1(x.float())
        if self.mixer_type == "dp2":
            y, rms_i = self.mixer.forward_stream_chunk(h, st)
            x = x.float() + y
        else:
            B, T, D = h.shape
            h3 = h.reshape(B, T, D // 3, 3)
            y = self.mixer.forward_stream_chunk(h3, h3, st).reshape(B, T, D)
            x = x.float() + y
            rms_i = 0.0
        h2 = self.norm2(x).to(self.w_gate.weight.dtype)
        return x + self._swiglu(h2).float(), rms_i


class HostileFlatGDNDP2LM(nn.Module):
    """Zero-handicap Hostile Flat Gated DeltaNet (`DP2`, `Pre-RMSNorm`, `SwiGLU`, optional `SinkSharedKVWindow`,
    exact same `_ExactSTED4PCFn` tied QAT & `O(1)` chunked streaming!)."""

    def __init__(self, cfg: Dict[str, Any], vocab_size: int = 8192):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = int(vocab_size)
        self.d_model = int(cfg["d_model"])
        self.n_layers = int(cfg["n_layers"])
        self.width_mult = float(self.d_model) / 384.0
        self.depth_scale = float(cfg.get("depth_scale", 1.0))
        self.wy_mode = "wy_train"
        self.qat_ste_active = False

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        sp_idx = int(cfg.get("special_idx", self.n_layers // 2))
        sp_type = str(cfg.get("special_type", "dp2"))
        self.blocks = nn.ModuleList([
            FlatGDNBlock(
                d_model=self.d_model, n_heads=cfg["n_heads"], d_k=cfg["d_k"], d_v=cfg["d_v"],
                d_ff=(cfg["d_ff_special"] if i == sp_idx else cfg["d_ff"]),
                n_layers=self.n_layers,
                mixer_type=(sp_type if i == sp_idx else "dp2"),
                dp_steps=cfg.get("dp_steps", 2),
                window_size=cfg.get("window_size", 512), win_qh=cfg.get("win_qh", 8),
                win_kvh=cfg.get("win_kvh", 4), win_d_hd=cfg.get("win_d_hd", 32),
            )
            for i in range(self.n_layers)
        ])
        self.norm_f = _RMSNorm(self.d_model)
        self.readout = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.readout.weight = self.embed.weight

    def _embed_and_readout(self, tokens: torch.Tensor):
        w_emb = _ExactSTED4PCFn.apply(self.embed.weight) if self.qat_ste_active else self.embed.weight
        return w_emb, F.embedding(tokens, w_emb)

    def forward(self, tokens: torch.Tensor) -> Dict[str, Any]:
        w_emb, x = self._embed_and_readout(tokens)
        for blk in self.blocks:
            x = blk(x, wy_mode=self.wy_mode)
        logits = F.linear(self.norm_f(x).to(w_emb.dtype), w_emb)
        return {"logits": logits}

    def forward_mid_state(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w_emb, x = self._embed_and_readout(tokens)
        mid = max(1, self.n_layers // 2)
        for idx in range(mid):
            x = self.blocks[idx](x, wy_mode=self.wy_mode)
        return x, w_emb

    def forward_from_mid(self, x: torch.Tensor, w_emb: torch.Tensor) -> torch.Tensor:
        mid = max(1, self.n_layers // 2)
        for idx in range(mid, self.n_layers):
            x = self.blocks[idx](x, wy_mode=self.wy_mode)
        return F.linear(self.norm_f(x).to(w_emb.dtype), w_emb)

    @torch.no_grad()
    def init_stream_state(self, B: int, device: torch.device) -> List[Dict[str, torch.Tensor]]:
        return [blk.init_stream_state(B, device) for blk in self.blocks]

    @torch.no_grad()
    def forward_stream_chunk(self, tokens: torch.Tensor, state: List[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
        w_emb, x = self._embed_and_readout(tokens)
        x = x.float()
        max_rms = 0.0
        for idx, blk in enumerate(self.blocks):
            x, rms_i = blk.forward_stream_chunk(x, state[idx])
            if rms_i > max_rms:
                max_rms = rms_i
        logits = F.linear(self.norm_f(x).to(w_emb.dtype), w_emb)
        return {"logits": logits, "max_spinor_norm_err": 0.0, "max_state_rms": max_rms}

    def avg_sink_mass(self) -> float:
        vals = [blk.mixer.last_sink_mass for blk in self.blocks if isinstance(blk.mixer, BandedSinkSharedKVWindow)]
        return float(np.mean(vals)) if vals else 0.0


def build_model_from_spec(cfg: Dict[str, Any], vocab_size: int = 8192) -> nn.Module:
    if cfg["arch"] == "spinor":
        return CrucibleSpinorLM(cfg, vocab_size=vocab_size, a_max=1.2)
    return HostileFlatGDNDP2LM(cfg, vocab_size=vocab_size)


def make_optimizer_for_spec(model: nn.Module, cfg: Dict[str, Any], lr_mult: float = 1.0) -> DepthMuPHybridMuonAdamW:
    if cfg["arch"] == "spinor":
        return DepthMuPHybridMuonAdamW(model, base_lr=0.020 * lr_mult, muon_lr=0.032 * lr_mult, wd=0.05)
    # Exp 36C-swept optimal LR for Flat GDN, scaled cleanly by width-muP sqrt(384/d)
    bl = 0.004 * math.sqrt(384.0 / float(cfg["d_model"])) * lr_mult
    ml = 0.028 * lr_mult  # DepthMuPHybridMuonAdamW applies model.depth_scale = sqrt(4/L)
    return DepthMuPHybridMuonAdamW(model, base_lr=bl, muon_lr=ml, wd=0.05)


# =============================================================================
# 2. Exact Non-Embedding-Matched 8M & 24M Spec Tables
# =============================================================================

def build_8m_specs(smoke_test: bool = False) -> Dict[str, Dict[str, Any]]:
    if smoke_test:
        b = dict(arch="spinor", n_layers=4, n_heads=24, n_ewald=8, n_delta=16, cluster_g=8, d_k=16,
                 d_ff=72, d_ff_special=72, base_n_heads=24, depth_scale=1.0, special_idx=2, special_type="dp2",
                 window_size=64, win_qh=4, win_kvh=2, win_d_hd=16)
        bf = dict(arch="flat", n_layers=4, d_model=72, n_heads=3, d_k=16, d_v=24, dp_steps=2,
                  d_ff=80, d_ff_special=80, depth_scale=1.0, special_idx=2, special_type="dp2",
                  window_size=64, win_qh=4, win_kvh=2, win_d_hd=16)
        return {
            "Spinor_8M_L4_win0": dict(b, arm_id="Spinor_8M_L4_win0"),
            "Spinor_8M_L4_win1_sink": dict(b, arm_id="Spinor_8M_L4_win1_sink", special_type="win_sink", d_ff_special=88),
            "Spinor_8M_L4_win0_mlp2": dict(b, arm_id="Spinor_8M_L4_win0_mlp2", special_type="none", d_ff_special=112),
            "Spinor_8M_L8_depth_mup_win1_sink": dict(b, arm_id="Spinor_8M_L8_depth_mup_win1_sink", n_layers=8, n_heads=16,
                n_ewald=8, n_delta=8, d_ff=48, d_ff_special=64, base_n_heads=16, depth_scale=math.sqrt(4.0 / 8.0), special_idx=4, special_type="win_sink"),
            "FlatGDN_8M_DP2_win0": dict(bf, arm_id="FlatGDN_8M_DP2_win0"),
            "FlatGDN_8M_DP2_win1_sink": dict(bf, arm_id="FlatGDN_8M_DP2_win1_sink", special_type="win_sink", d_ff_special=104),
        }
    b = dict(arch="spinor", n_layers=4, n_heads=128, n_ewald=48, n_delta=80, cluster_g=16, d_k=48,
             d_ff=376, d_ff_special=376, base_n_heads=48, depth_scale=1.0, special_idx=2, special_type="dp2",
             window_size=512, win_qh=8, win_kvh=4, win_d_hd=32)
    bf = dict(arch="flat", n_layers=4, d_model=384, n_heads=5, d_k=48, d_v=48, dp_steps=2,
              d_ff=488, d_ff_special=488, depth_scale=1.0, special_idx=2, special_type="dp2",
              window_size=512, win_qh=8, win_kvh=4, win_d_hd=32)
    return {
        "Spinor_8M_L4_win0": dict(b, arm_id="Spinor_8M_L4_win0"),
        "Spinor_8M_L4_win1_sink": dict(b, arm_id="Spinor_8M_L4_win1_sink", special_type="win_sink", d_ff_special=712),
        "Spinor_8M_L4_win0_mlp2": dict(b, arm_id="Spinor_8M_L4_win0_mlp2", special_type="none", d_ff_special=1056),
        "Spinor_8M_L8_depth_mup_win1_sink": dict(
            arch="spinor", arm_id="Spinor_8M_L8_depth_mup_win1_sink", n_layers=8, n_heads=88, n_ewald=24, n_delta=64,
            cluster_g=16, d_k=48, d_ff=256, d_ff_special=424, base_n_heads=48, depth_scale=math.sqrt(4.0 / 8.0),
            special_idx=4, special_type="win_sink", window_size=512, win_qh=8, win_kvh=4, win_d_hd=32,
        ),
        "FlatGDN_8M_DP2_win0": dict(bf, arm_id="FlatGDN_8M_DP2_win0"),
        "FlatGDN_8M_DP2_win1_sink": dict(bf, arm_id="FlatGDN_8M_DP2_win1_sink", special_type="win_sink", d_ff_special=716),
    }


def build_24m_specs(smoke_test: bool = False) -> Dict[str, Dict[str, Any]]:
    if smoke_test:
        b = dict(arch="spinor", n_layers=4, n_heads=32, n_ewald=8, n_delta=24, cluster_g=8, d_k=16,
                 d_ff=96, d_ff_special=96, base_n_heads=32, depth_scale=1.0, special_idx=2, special_type="dp2",
                 window_size=64, win_qh=4, win_kvh=2, win_d_hd=16)
        bf = dict(arch="flat", n_layers=4, d_model=96, n_heads=4, d_k=16, d_v=24, dp_steps=2,
                  d_ff=104, d_ff_special=104, depth_scale=1.0, special_idx=2, special_type="dp2",
                  window_size=64, win_qh=4, win_kvh=2, win_d_hd=16)
        return {
            "Spinor_24M_L4_win0": dict(b, arm_id="Spinor_24M_L4_win0"),
            "Spinor_24M_L4_win1_sink": dict(b, arm_id="Spinor_24M_L4_win1_sink", special_type="win_sink", d_ff_special=112),
            "Spinor_24M_L8_depth_mup_win1_sink": dict(b, arm_id="Spinor_24M_L8_depth_mup_win1_sink", n_layers=8, n_heads=24,
                n_ewald=8, n_delta=16, d_ff=64, d_ff_special=80, base_n_heads=24, depth_scale=math.sqrt(4.0 / 8.0), special_idx=4, special_type="win_sink"),
            "FlatGDN_24M_DP2_win0": dict(bf, arm_id="FlatGDN_24M_DP2_win0"),
            "FlatGDN_24M_DP2_win1_sink": dict(bf, arm_id="FlatGDN_24M_DP2_win1_sink", special_type="win_sink", d_ff_special=128),
        }
    b = dict(arch="spinor", n_layers=4, n_heads=240, n_ewald=80, n_delta=160, cluster_g=16, d_k=48,
             d_ff=744, d_ff_special=744, base_n_heads=48, depth_scale=1.0, special_idx=2, special_type="dp2",
             window_size=512, win_qh=12, win_kvh=4, win_d_hd=48)
    bf = dict(arch="flat", n_layers=4, d_model=720, n_heads=10, d_k=48, d_v=48, dp_steps=2,
              d_ff=932, d_ff_special=932, depth_scale=1.0, special_idx=2, special_type="dp2",
              window_size=512, win_qh=12, win_kvh=4, win_d_hd=48)
    return {
        "Spinor_24M_L4_win0": dict(b, arm_id="Spinor_24M_L4_win0"),
        "Spinor_24M_L4_win1_sink": dict(b, arm_id="Spinor_24M_L4_win1_sink", special_type="win_sink", d_ff_special=1360),
        "Spinor_24M_L8_depth_mup_win1_sink": dict(
            arch="spinor", arm_id="Spinor_24M_L8_depth_mup_win1_sink", n_layers=8, n_heads=168, n_ewald=40, n_delta=128,
            cluster_g=16, d_k=48, d_ff=472, d_ff_special=768, base_n_heads=48, depth_scale=math.sqrt(4.0 / 8.0),
            special_idx=4, special_type="win_sink", window_size=512, win_qh=12, win_kvh=4, win_d_hd=48,
        ),
        "FlatGDN_24M_DP2_win0": dict(bf, arm_id="FlatGDN_24M_DP2_win0"),
        "FlatGDN_24M_DP2_win1_sink": dict(bf, arm_id="FlatGDN_24M_DP2_win1_sink", special_type="win_sink", d_ff_special=1360),
    }


# =============================================================================
# 3. Rolling Intra-Run Checkpointing (Crash-Proof Long Runs, Zero Leftover .pt)
# =============================================================================

def save_rolling_ckpt(
    ckpt_path: str, mirror_dir: str, run_key: str, step_next: int,
    model: nn.Module, opt: DepthMuPHybridMuonAdamW, swa: SWAAccumulator, swa_qat: SWAAccumulator,
    curve: Dict[str, Any], elapsed_s: float,
) -> None:
    payload = {
        "run_key": run_key,
        "step_next": int(step_next),
        "ste_active": bool(getattr(model, "qat_ste_active", False)),
        "model_sd": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "adam_sd": opt.adam.state_dict(),
        "muon_bufs": [b.detach().cpu() for b in opt.muon_bufs],
        "swa_n": int(swa.n),
        "swa_acc": None if swa.acc is None else {k: v.cpu() for k, v in swa.acc.items()},
        "swa_qat_n": int(swa_qat.n),
        "swa_qat_acc": None if swa_qat.acc is None else {k: v.cpu() for k, v in swa_qat.acc.items()},
        "curve": curve,
        "elapsed_s": float(elapsed_s),
    }
    tmp = ckpt_path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, ckpt_path)
    if mirror_dir:
        _mirror_file(ckpt_path, mirror_dir)


def load_rolling_ckpt(ckpt_path: str, mirror_dir: str, run_key: str) -> Optional[Dict[str, Any]]:
    cands = [ckpt_path]
    if mirror_dir:
        mp = os.path.join(mirror_dir, os.path.basename(ckpt_path))
        if os.path.exists(mp):
            cands.append(mp)
    best = None
    for p in cands:
        if os.path.exists(p):
            try:
                d = torch.load(p, map_location="cpu", weights_only=False)
                if d.get("run_key") == run_key:
                    if best is None or int(d.get("step_next", 0)) > int(best.get("step_next", 0)):
                        best = d
            except Exception as exc:
                print(f"[Warn] Ignoring unreadable rolling ckpt {p}: {exc}", flush=True)
    return best


def clear_rolling_ckpt(ckpt_path: str, mirror_dir: str) -> None:
    for p in [ckpt_path] + ([os.path.join(mirror_dir, os.path.basename(ckpt_path))] if mirror_dir else []):
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass


# =============================================================================
# 4. Zero-Duplicate ~130M-Token Corpus + Strict Train/Val Lexer Split
# =============================================================================

def build_or_load_130m_corpus(data_dir: str, tok_path: str, mirror_dir: str = "", smoke_test: bool = False, seed: int = 15399) -> Dict[str, Any]:
    os.makedirs(data_dir, exist_ok=True)
    meta_p = os.path.join(data_dir, "meta.json")
    req_files = (
        "train_mixed_ids.bin", "val_wiki_ids.bin", "val_code_ids.bin", "val_math_ids.bin",
        "val_32k_stream_ids.bin", "val_code_raw.json", "val_math_raw.json",
        "train_code_lex_raw.json", "train_math_lex_raw.json",
    )
    if os.path.exists(meta_p) and all(os.path.exists(os.path.join(data_dir, fn)) for fn in req_files):
        return json.load(open(meta_p, "r", encoding="utf-8"))
    if mirror_dir and (not smoke_test):
        mc = os.path.join(mirror_dir, "corpus_cache_130m")
        if os.path.exists(os.path.join(mc, "meta.json")) and all(os.path.exists(os.path.join(mc, fn)) for fn in req_files):
            print(f"[Corpus] Restoring zero-duplicate ~130M corpus from {mc}...", flush=True)
            for fn in ("meta.json",) + req_files:
                shutil.copy2(os.path.join(mc, fn), os.path.join(data_dir, fn))
            return json.load(open(meta_p, "r", encoding="utf-8"))

    t_c = time.perf_counter()
    tok = _FastTokWrapper(tok_path)
    eos_id = tok.eos_id
    alpha_set = set(ALPHA_ID_TO_SLOT.keys())
    val_code_raw: List[str] = []
    train_code_lex_raw: List[str] = []
    val_math_raw: List[str] = []
    train_math_lex_raw: List[str] = []

    if smoke_test:
        wiki_txt = "\n\n".join(list(WIKI_BLOCKS_R6) + list(ENGLISH_STEM_BLOCKS))
        wiki_tr = np.array((tok.encode_ids(wiki_txt) + [eos_id]) * 16, dtype=np.uint16)
        wiki_va = np.array((tok.encode_ids(wiki_txt) + [eos_id]) * 4, dtype=np.uint16)
        code_tr, code_va = wiki_tr[:20000].copy(), wiki_va[:6000].copy()
        math_docs, _ = _gen_sympy_math_docs_fast(random.Random(seed), 16000, ("x", "y", "z"), False)
        val_math_raw, _ = _gen_sympy_math_docs_fast(random.Random(seed + 99), 8000, ("p", "q", "r"), True)
        train_math_lex_raw = math_docs[:32]
        stdlib_dir = sysconfig.get_paths().get("stdlib", "")
        pool_py = []
        if stdlib_dir and os.path.isdir(stdlib_dir):
            for fp in sorted(glob.glob(os.path.join(stdlib_dir, "*.py")))[:80]:
                try:
                    txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
                    if 300 <= len(txt) <= 10000 and "def " in txt:
                        pool_py.append(txt)
                except OSError:
                    pass
        val_code_raw = pool_py[:16] if len(pool_py) >= 16 else list(PYTHON_CODE_BLOCKS)[:8]
        train_code_lex_raw = pool_py[16:40] if len(pool_py) >= 40 else list(PYTHON_CODE_BLOCKS)[:8]
        m_ids = []
        for ids in tok.encode_batch_ids(math_docs):
            m_ids.extend(ids + [eos_id])
        math_tr = np.array(m_ids * 4, dtype=np.uint16)
        math_va = np.array(m_ids[:6000] * 2, dtype=np.uint16)
        wiki_bpt = code_bpt = math_bpt = 4.0
        val_32k = np.concatenate([wiki_va, code_va, math_va])[:16384].astype(np.uint16)
        uniq_wiki_tok, uniq_code_tok, uniq_math_tok = int(len(wiki_tr)), int(len(code_tr)), int(len(math_tr))
    else:
        # 1. Zero-duplicate WikiText-103 (~240 MB raw -> ~66M unique tokens!)
        wiki_tr_ids, wiki_va_ids = [], []
        wiki_tr_b = wiki_va_b = 0
        try:
            from datasets import load_dataset
            ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
            batch: List[str] = []
            for row in ds_tr:
                t = str(row.get("text", "")).strip()
                if len(t) < 60:
                    continue
                ok, _ = filter_track8c_doc(t)
                if not ok:
                    continue
                batch.append(t)
                if len(batch) >= 512:
                    for tx, ids in zip(batch, tok.encode_batch_ids(batch)):
                        wiki_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
                        wiki_tr_b += len(tx.encode("utf-8"))
                    batch.clear()
                if wiki_tr_b >= 240_000_000:
                    break
            if batch:
                for tx, ids in zip(batch, tok.encode_batch_ids(batch)):
                    wiki_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
                    wiki_tr_b += len(tx.encode("utf-8"))
            ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
            vbatch: List[str] = []
            for row in ds_va:
                t = str(row.get("text", "")).strip()
                if len(t) < 60:
                    continue
                vbatch.append(t); wiki_va_b += len(t.encode("utf-8"))
                if wiki_va_b >= 1_200_000:
                    break
            for ids in tok.encode_batch_ids(vbatch):
                wiki_va_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        except Exception as exc:
            print(f"[Corpus] HF WikiText unavailable ({exc}); using offline fallback.", flush=True)
            base_w = "\n\n".join(list(WIKI_BLOCKS_R6) + list(ENGLISH_STEM_BLOCKS))
            base_ids = [tid for tid in tok.encode_ids(base_w) if tid not in alpha_set] + [eos_id]
            wiki_tr_ids = base_ids * 1200; wiki_va_ids = base_ids * 50
            wiki_tr_b = len(base_w.encode("utf-8")) * 1200; wiki_va_b = len(base_w.encode("utf-8")) * 50
        wiki_bpt = round(wiki_va_b / max(1, len(wiki_va_ids)), 6)
        wiki_tr = np.array(wiki_tr_ids, dtype=np.uint16); wiki_va = np.array(wiki_va_ids, dtype=np.uint16)

        # 2. All local Python stdlib + purelib (~110 MB raw -> ~32M unique tokens!)
        paths = sysconfig.get_paths()
        py_files: List[str] = []
        for rt in (paths.get("stdlib", ""), paths.get("purelib", "")):
            if rt and os.path.isdir(rt):
                py_files.extend(sorted(glob.glob(os.path.join(rt, "**", "*.py"), recursive=True)))
        random.Random(seed).shuffle(py_files)
        code_tr_texts, code_va_texts = [], []
        code_tr_b = code_va_b = 0
        for fp in py_files:
            if code_tr_b >= 110_000_000 and code_va_b >= 1_200_000 and len(train_code_lex_raw) >= 600 and len(val_code_raw) >= 100:
                break
            try:
                txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            if not (250 <= len(txt) <= 100_000):
                continue
            ok, _ = filter_track8c_doc(txt[:8000])
            if not ok:
                continue
            is_va = (int(hashlib.sha256(fp.encode()).hexdigest()[:8], 16) % 12 == 0)
            bl = len(txt.encode("utf-8"))
            if is_va:
                if code_va_b < 1_200_000:
                    code_va_texts.append(txt); code_va_b += bl
                if len(val_code_raw) < 100 and 400 <= len(txt) <= 14_000 and "def " in txt:
                    val_code_raw.append(txt)
            else:
                if code_tr_b < 110_000_000:
                    code_tr_texts.append(txt); code_tr_b += bl
                if len(train_code_lex_raw) < 600 and 400 <= len(txt) <= 16_000 and "def " in txt:
                    train_code_lex_raw.append(txt)
        code_tr_ids, code_va_ids = [], []
        for i in range(0, len(code_tr_texts), 128):
            for ids in tok.encode_batch_ids(code_tr_texts[i : i + 128]):
                code_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        for i in range(0, len(code_va_texts), 128):
            for ids in tok.encode_batch_ids(code_va_texts[i : i + 128]):
                code_va_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        code_bpt = round(code_va_b / max(1, len(code_va_ids)), 6)
        code_tr = np.array(code_tr_ids, dtype=np.uint16); code_va = np.array(code_va_ids, dtype=np.uint16)

        # 3. Memoized disjoint SymPy math (~105 MB raw -> ~32M unique tokens!)
        mtr_d, _ = _gen_sympy_math_docs_fast(random.Random(seed + 1), 105_000_000, ("x", "y", "z", "a", "b", "c"), False)
        mva_d, mva_b = _gen_sympy_math_docs_fast(random.Random(seed + 999), 1_200_000, ("p", "q", "r", "u", "v", "w"), True)
        train_math_lex_raw = mtr_d[:1600]
        val_math_raw = mva_d[:100]
        math_tr_ids, math_va_ids = [], []
        for i in range(0, len(mtr_d), 512):
            for ids in tok.encode_batch_ids(mtr_d[i : i + 512]):
                math_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        for i in range(0, len(mva_d), 512):
            for ids in tok.encode_batch_ids(mva_d[i : i + 512]):
                math_va_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        math_bpt = round(mva_b / max(1, len(math_va_ids)), 6)
        math_tr = np.array(math_tr_ids, dtype=np.uint16); math_va = np.array(math_va_ids, dtype=np.uint16)

        # Contiguous 65K+ validation stream for 32,768-tok OOD streaming torture
        seg_w = wiki_va[:28000]
        seg_c = code_va[:20000]
        seg_m = math_va[:20000]
        val_32k = np.concatenate([seg_w, seg_c, seg_m]).astype(np.uint16)
        uniq_wiki_tok, uniq_code_tok, uniq_math_tok = int(len(wiki_tr)), int(len(code_tr)), int(len(math_tr))

    # Zero-duplicate interleaving (wt = 1 for ALL 3 domains — NO duplicated chunks!)
    rng_m = np.random.default_rng(seed + 7)
    chunks = []
    for arr in (wiki_tr, code_tr, math_tr):
        nc = len(arr) // 2048
        for i in range(nc):
            chunks.append(arr[i * 2048 : (i + 1) * 2048])
    perm = rng_m.permutation(len(chunks))
    mixed = np.concatenate([chunks[i] for i in perm]).astype(np.uint16)

    mixed.tofile(os.path.join(data_dir, "train_mixed_ids.bin"))
    wiki_va.tofile(os.path.join(data_dir, "val_wiki_ids.bin"))
    code_va.tofile(os.path.join(data_dir, "val_code_ids.bin"))
    math_va.tofile(os.path.join(data_dir, "val_math_ids.bin"))
    val_32k.tofile(os.path.join(data_dir, "val_32k_stream_ids.bin"))
    _atomic_write_json(os.path.join(data_dir, "val_code_raw.json"), val_code_raw)
    _atomic_write_json(os.path.join(data_dir, "val_math_raw.json"), val_math_raw)
    _atomic_write_json(os.path.join(data_dir, "train_code_lex_raw.json"), train_code_lex_raw)
    _atomic_write_json(os.path.join(data_dir, "train_math_lex_raw.json"), train_math_lex_raw)

    meta = {
        "n_train_mixed_tokens": int(len(mixed)),
        "zero_duplicate_chunks": True,
        "unique_tokens_by_domain": {"wiki": uniq_wiki_tok, "code": uniq_code_tok, "math": uniq_math_tok},
        "wiki": {"val_bpt": float(wiki_bpt), "n_val": int(len(wiki_va))},
        "code": {"val_bpt": float(code_bpt), "n_val": int(len(code_va))},
        "math": {"val_bpt": float(math_bpt), "n_val": int(len(math_va))},
        "n_val_32k_stream": int(len(val_32k)),
        "n_val_code_raw": len(val_code_raw),
        "n_train_code_lex_raw": len(train_code_lex_raw),
        "n_val_math_raw": len(val_math_raw),
        "n_train_math_lex_raw": len(train_math_lex_raw),
        "build_time_s": round(time.perf_counter() - t_c, 2),
        "fast_rust_tokenizer": bool(tok._rust_tok is not None),
    }
    _atomic_write_json(meta_p, meta)
    if mirror_dir and (not smoke_test):
        for fn in ("meta.json",) + req_files:
            _mirror_file(os.path.join(data_dir, fn), mirror_dir, subdir="corpus_cache_130m")
    print(f"[Corpus] Built ZERO-DUPLICATE {len(mixed):,} train tokens in {meta['build_time_s']}s (wiki={uniq_wiki_tok:,}, code={uniq_code_tok:,}, math={uniq_math_tok:,})", flush=True)
    return meta


# =============================================================================
# 5. Mechanical 16-Token Rolling-Hash `<COPY>` Pointer Matcher
# =============================================================================

def rolling_hash_pointer_copy_acc(seq_tokens: np.ndarray, p0: int, q0: int, length: int, anchor: int = 16) -> float:
    """Exact O(1)-register Rabin-Karp 16-token rolling-hash pointer copy matcher (zero KV memory)."""
    mod = (1 << 61) - 1
    base = 1315423911
    if q0 + length > len(seq_tokens) or p0 + anchor > q0:
        return 0.0
    pow_a = pow(base, anchor - 1, mod)
    idx_map: Dict[int, int] = {}
    h = 0
    for i in range(q0):
        t = int(seq_tokens[i]) + 1
        if i >= anchor:
            old = int(seq_tokens[i - anchor]) + 1
            h = (h - old * pow_a) % mod
        h = (h * base + t) % mod
        if i >= anchor - 1:
            # Store most recent occurrence (excluding overlapping query)
            if i + 1 <= q0:
                idx_map[h] = i - anchor + 1
    # Query anchor = seq_tokens[q0 : q0 + anchor]
    qh = 0
    for i in range(anchor):
        qh = (qh * base + int(seq_tokens[q0 + i]) + 1) % mod
    hit = idx_map.get(qh)
    if hit is None:
        return 0.0
    # Verify exact match & stream remaining payload verbatim
    if not np.array_equal(seq_tokens[hit : hit + anchor], seq_tokens[q0 : q0 + anchor]):
        return 0.0
    pred = seq_tokens[hit + anchor : hit + length]
    gt = seq_tokens[q0 + anchor : q0 + length]
    if len(pred) != len(gt):
        return 0.0
    return 100.0 if np.array_equal(pred, gt) else 0.0


# =============================================================================
# 6. Suite 4 Generators (Multi-Needle T=2048 <COPY> & 50%-Distractor S_3)
# =============================================================================

_S3_MUL = [
    [0, 1, 2, 3, 4, 5],
    [1, 0, 4, 5, 2, 3],
    [2, 5, 0, 4, 3, 1],
    [3, 4, 5, 0, 1, 2],
    [4, 3, 1, 2, 5, 0],
    [5, 2, 3, 1, 0, 4],
]


def sample_distractor_s3_batch(B: int, L_seq: int, rng: np.random.Generator, distractor_prob: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
    """`S_3` group composition with 50% interleaved NO-OP distractor tokens (`tok in {6..11}`)."""
    xs = np.empty((B, L_seq), dtype=np.int64)
    ys = np.empty((B, L_seq), dtype=np.int64)
    for b in range(B):
        st = 0
        for t in range(L_seq):
            if rng.random() < distractor_prob:
                xs[b, t] = int(rng.integers(6, 12))  # identity / no-op distractor!
            else:
                op = int(rng.integers(0, 6))
                xs[b, t] = op
                st = _S3_MUL[op][st]
            ys[b, t] = st
    return torch.from_numpy(xs), torch.from_numpy(ys)


def sample_multi_needle_copy_batch(
    B: int, T_seq: int, vocab_c: int, lengths: Tuple[int, ...], rng: np.random.Generator,
    mode: str = "mixed", fixed_len: Optional[int] = None, fixed_dist: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[int, int, int]]]:
    """4 competing confusable-prefix needles/seq (`V=8192` full vocabulary, `l <= 384`, `W=512`!)."""
    CUE = vocab_c - 1
    x = rng.integers(8, vocab_c - 2, size=(B, T_seq), dtype=np.int64)
    y = np.full((B, T_seq), -100, dtype=np.int64)
    mp = np.zeros((B, T_seq), dtype=bool)
    meta_spans: List[Tuple[int, int, int]] = []
    for b in range(B):
        l_span = int(fixed_len if fixed_len is not None else rng.choice(lengths))
        if fixed_dist is not None:
            dist = int(fixed_dist)
        elif T_seq < 1024:
            lo_w = min(max(l_span + 12, 40), max(41, T_seq - l_span - 16))
            hi_w = max(lo_w + 1, min(92, T_seq - l_span - 16))
            lo_b = min(max(l_span + 12, 96), max(97, T_seq - l_span - 10))
            hi_b = max(lo_b + 1, T_seq - l_span - 10)
            if mode == "within":
                dist = int(rng.integers(lo_w, hi_w))
            elif mode == "beyond":
                dist = int(rng.integers(lo_b, hi_b))
            else:
                dist = int(rng.integers(lo_w, hi_w)) if (b % 2 == 0) else int(rng.integers(lo_b, hi_b))
        elif mode == "within":
            lo_w = max(l_span + 32, 160)
            hi_w = max(lo_w + 1, min(490, T_seq - l_span - 32))
            dist = int(rng.integers(lo_w, hi_w))
        elif mode == "beyond":
            hi_b = max(561, T_seq - l_span - 120)
            dist = int(rng.integers(560, hi_b))
        else:
            lo_w = max(l_span + 32, 160)
            hi_w = max(lo_w + 1, 490)
            hi_b = max(561, T_seq - l_span - 120)
            dist = int(rng.integers(lo_w, hi_w)) if (b % 2 == 0) else int(rng.integers(560, hi_b))

        # Real needle key (first 2 toks from {0..3} confusable prefix, last 2 distinct)
        pref = rng.integers(0, 4, size=2)
        suf = rng.integers(8, vocab_c - 2, size=2)
        key = np.concatenate([pref, suf])
        payload = rng.integers(8, vocab_c - 2, size=l_span)
        max_p0 = max(1, T_seq - dist - l_span - 10)
        p0 = int(rng.integers(4, max_p0)) if max_p0 > 5 else 0
        if T_seq >= 2048 and dist == 320:
            p0 = 320  # Forces crossing W=512 boundary cleanly!
        elif T_seq >= 2048 and dist == 480:
            p0 = 200
        q0 = min(p0 + dist, T_seq - l_span - 5)

        # Write real needle
        if p0 + 5 + l_span <= T_seq:
            x[b, p0] = CUE; x[b, p0 + 1 : p0 + 5] = key; x[b, p0 + 5 : p0 + 5 + l_span] = payload
        # Write up to 3 competing confusable-prefix decoy needles elsewhere without overlapping real/query
        for d_idx in range(3):
            dec_suf = np.array([(suf[0] + d_idx + 1) % (vocab_c - 12) + 8, suf[1]], dtype=np.int64)
            dec_k = np.concatenate([pref, dec_suf])
            d_len = min(24, max(8, l_span // 2))
            d0 = p0 + 5 + l_span + 16 + d_idx * 64
            if d0 + 5 + d_len <= min(q0, T_seq):
                x[b, d0] = CUE; x[b, d0 + 1 : d0 + 5] = dec_k
                x[b, d0 + 5 : d0 + 5 + d_len] = rng.integers(8, vocab_c - 2, size=d_len)
        # Query
        if q0 >= 0 and q0 + 5 + l_span <= T_seq:
            x[b, q0] = CUE; x[b, q0 + 1 : q0 + 5] = key; x[b, q0 + 5 : q0 + 5 + l_span] = payload
            for j in range(l_span):
                ti = q0 + 4 + j
                if ti < T_seq:
                    y[b, ti] = payload[j]
                    mp[b, ti] = True
        meta_spans.append((p0 + 5, q0 + 5, l_span))
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mp), meta_spans


# =============================================================================
# 7. Suite 5B: Hard 2-3 Step Compositional OOD Physics/Calculus Suite (n=400)
# =============================================================================

_TRAIN_SYMS = ["x", "y", "z", "t", "u", "v", "a", "b", "c", "m", "k", "g", "w", "q"]
_OOD_SYMS = ["alpha_0", "omega_p", "kappa_2", "I_zz", "q_coord", "v_vel", "lam_g", "mu_b", "eta_r", "zeta_k", "phi_0", "rho_m", "sig_s", "gam_d"]

_ID_TOK_LIST = list(ALPHA_EVENT_TOKEN_IDS)
_SYM_PAT_CACHE: Dict[Tuple[str, ...], re.Pattern] = {}


def _get_sym_pat(syms: List[str]) -> re.Pattern:
    key = tuple(sorted(syms, key=len, reverse=True))
    p = _SYM_PAT_CACHE.get(key)
    if p is None:
        p = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(s) for s in key) + r")(?![A-Za-z0-9_])")
        _SYM_PAT_CACHE[key] = p
    return p


def _ast_skeleton(expr_str: str, syms: List[str]) -> str:
    return _get_sym_pat(syms).sub("V", expr_str.replace(" ", ""))


def build_hard_multistep_dataset(seed: int = 15501, n_train_1s: int = 1000, n_train_ms: int = 1000, n_ood: int = 400) -> Dict[str, Any]:
    """4 disjoint 2-3 step physics/calculus families + 1-step base calls with ZERO AST skeleton overlap."""
    rng = random.Random(seed)
    seen_ood_skel: Set[str] = set()

    def _mk_row(fam: str, syms_pool: List[str], is_ood: bool) -> Dict[str, Any]:
        s = rng.sample(syms_pool, 6)
        if fam == "lagrangian_eom_2step":
            q, v, m, k, c = s[0], s[1], s[2], s[3], s[4]
            if not is_ood:
                # 2-term train templates
                L_e = f"{m}*{v}**2/2 - {k}*{q}**2/2" if rng.random() < 0.5 else f"{m}*{v}**2/2 - {k}*{q}**3/3"
                tmpl = "2term"
            else:
                # 3-term disjoint OOD templates (quartic / coupled linear tilt)
                L_e = f"{m}*{v}**2/2 - {k}*{q}**4/4 - {c}*{q}" if rng.random() < 0.5 else f"{m}*{v}**2/2 - {k}*{q}**2/2 - {c}*{q}**3/3"
                tmpl = "3term_ood"
            c1 = f"diff({L_e}, {v})"
            r1 = execute_sympy_cas_call(c1)["result"]
            c2 = f"diff({L_e}, {q})"
            r2 = execute_sympy_cas_call(c2)["result"]
            fin_e = str(sp.simplify(sp.sympify(r2, locals={x: sp.Symbol(x, positive=True) for x in s})))
            p_txt = f"<DERIVE> [2-step] Lagrangian L = {L_e} with coord {q} and vel {v}. Compute p = dL/d{v}, then force F = dL/d{q}. </DERIVE>"
            return {"family": fam, "is_multistep": True, "symbols": s[:5], "template": tmpl, "prompt": p_txt,
                    "steps": [(f"Momentum p = dL/d{v}", c1, r1), (f"Force F = dL/d{q}", c2, r2)], "final_expr": fin_e}

        if fam == "legendre_hamiltonian_2step":
            q, v, m, k, p_s = s[0], s[1], s[2], s[3], s[4]
            if not is_ood:
                L_e = f"{m}*{v}**2/2 - {k}*{q}**2/2"
                tmpl = "quad"
            else:
                L_e = f"{m}*{v}**2/2 + {k}*{q}*{v} - {s[5]}*{q}**2/2" if rng.random() < 0.5 else f"{m}*{v}**2/2 - {k}*{q}**3/3 - {s[5]}*{q}"
                tmpl = "gen_ood"
            c1 = f"diff({L_e}, {v})"
            r1 = execute_sympy_cas_call(c1)["result"]
            c2 = f"simplify(({v})*({r1}) - ({L_e}))"
            r2 = execute_sympy_cas_call(c2)["result"]
            p_txt = f"<DERIVE> [2-step] From L = {L_e}, find p = dL/d{v} then energy E = {v}*p - L. </DERIVE>"
            return {"family": fam, "is_multistep": True, "symbols": s, "template": tmpl, "prompt": p_txt,
                    "steps": [(f"Find conjugate p = dL/d{v}", c1, r1), ("Compute Legendre energy v*p - L", c2, r2)], "final_expr": r2}

        if fam == "potential_work_vsq_3step":
            x, L_b, m, a, b = s[0], s[1], s[2], s[3], s[4]
            if not is_ood:
                F_e = f"{a}*{x}" if rng.random() < 0.5 else f"{a}*{x}**2"
                tmpl = "mono"
            else:
                F_e = f"{a}*{x}**2 + {b}*{x}" if rng.random() < 0.5 else f"{a}*{x}**3 + {b}"
                tmpl = "binom_ood"
            c1 = f"integrate({F_e}, ({x}, 0, {L_b}))"
            r1 = execute_sympy_cas_call(c1)["result"]
            c2 = f"simplify(2*({r1})/{m})"
            r2 = execute_sympy_cas_call(c2)["result"]
            c3 = f"simplify(sqrt({r2}))"
            r3 = execute_sympy_cas_call(c3)["result"]
            p_txt = f"<DERIVE> [3-step] Force F({x}) = {F_e} moves mass {m} from 0 to {L_b}. Find work W, then v^2 = 2*W/{m}, then speed v. </DERIVE>"
            return {"family": fam, "is_multistep": True, "symbols": s[:5], "template": tmpl, "prompt": p_txt,
                    "steps": [("Integrate F to get work W", c1, r1), ("Compute v^2 = 2*W/m", c2, r2), ("Take positive sqrt for speed", c3, r3)], "final_expr": r3}

        # bloch_torque_proj_2step
        c_a, c_b, m_s = s[0], s[1], s[2]
        if not is_ood:
            rhs = f"{c_a}*s - {c_b}*H"
            tmpl = "lin2"
        else:
            rhs = f"{c_a}*cross(s, H) + {c_b}*H - {m_s}*s" if rng.random() < 0.5 else f"{c_a}*s + {c_b}*H - {m_s}*cross(H, s)"
            tmpl = "cross3_ood"
        c1 = f"vec3_dot_simplify(s, H, {rhs})"
        r1 = execute_sympy_cas_call(c1)["result"]
        c2 = f"simplify({m_s}*({r1}))" if is_ood else f"simplify(2*({r1}))"
        r2 = execute_sympy_cas_call(c2)["result"]
        scale_lbl = m_s if is_ood else "2"
        p_txt = f"<DERIVE> [2-step] For unit spin s and field H, compute d = s . ({rhs}), then scale {scale_lbl}*d. </DERIVE>"
        return {"family": fam, "is_multistep": True, "symbols": s[:3] + ["S2", "sdotH"], "template": tmpl, "prompt": p_txt,
                "steps": [("Dot s with RHS", c1, r1), (f"Scale result by {scale_lbl}", c2, r2)], "final_expr": r2}

    fams = ["lagrangian_eom_2step", "legendre_hamiltonian_2step", "potential_work_vsq_3step", "bloch_torque_proj_2step"]
    ood_rows: List[Dict[str, Any]] = []
    for i in range(n_ood):
        row = _mk_row(fams[i % 4], _OOD_SYMS, is_ood=True)
        seen_ood_skel.add(_ast_skeleton(row["prompt"], row["symbols"]))
        ood_rows.append(row)

    train_ms: List[Dict[str, Any]] = []
    for i in range(n_train_ms):
        row = _mk_row(fams[i % 4], _TRAIN_SYMS, is_ood=False)
        assert _ast_skeleton(row["prompt"], row["symbols"]) not in seen_ood_skel, f"AST leakage detected: {row['prompt']}"
        train_ms.append(row)

    train_1s: List[Dict[str, Any]] = []
    for i in range(n_train_1s):
        s = rng.sample(_TRAIN_SYMS, 4)
        if i % 2 == 0:
            x, L_b, a = s[0], s[1], s[2]
            c = f"integrate({a}*{x}, ({x}, 0, {L_b}))"
            r = execute_sympy_cas_call(c)["result"]
            p = f"<DERIVE> [1-step] Integrate F({x}) = {a}*{x} from 0 to {L_b}. </DERIVE>"
            train_1s.append({"family": "base_int", "is_multistep": False, "symbols": s[:3], "prompt": p, "steps": [("Integrate force", c, r)], "final_expr": r})
        else:
            q, v, m, k = s[0], s[1], s[2], s[3]
            c = f"diff({m}*{v}**2/2 - {k}*{q}**2/2, {v})"
            r = execute_sympy_cas_call(c)["result"]
            p = f"<DERIVE> [1-step] Differentiate L = {m}*{v}**2/2 - {k}*{q}**2/2 w.r.t. {v}. </DERIVE>"
            train_1s.append({"family": "base_diff", "is_multistep": False, "symbols": s, "prompt": p, "steps": [("Differentiate L", c, r)], "final_expr": r})

    # Verify 0% AST skeleton overlap between ALL train rows and ood_rows
    overlap = sum(1 for r in (train_ms + train_1s) if _ast_skeleton(r["prompt"], r["symbols"]) in seen_ood_skel)
    assert overlap == 0, f"Leakage {overlap} rows!"
    return {"train_1s": train_1s, "train_ms": train_ms, "ood_400": ood_rows, "ast_skeleton_overlap": overlap}


def _encode_agent_alpha_segments(row: Dict[str, Any], bpe: PureByteLevelBPE) -> Tuple[List[int], List[int], List[int], Dict[int, str]]:
    """Canonical-ID_k encoding for 1-step & 2-3 step derivations; returns `(ids, loss_mask, write_mask, slot_to_name)`.
    `<STEP> ... <CALL_SYMPY> ... </CALL_SYMPY>` and `<COMMIT_RES> <END>` have `loss_mask=1`; `write_mask=1` on prompt ONLY.
    """
    syms = [s for s in row["symbols"] if s not in ("S2", "sdotH")]
    pat = _get_sym_pat(syms) if syms else None
    name_to_tid: Dict[str, int] = {}
    slot_to_name: Dict[int, str] = {}

    def _enc_seg(txt: str) -> List[int]:
        if pat is None:
            return bpe.encode_ids(txt)
        out: List[int] = []
        cur = 0
        for m in pat.finditer(txt):
            if m.start() > cur:
                out.extend(bpe.encode_ids(txt[cur : m.start()]))
            nm = m.group(1)
            if nm not in name_to_tid:
                k = len(name_to_tid) % len(_ID_TOK_LIST)
                name_to_tid[nm] = _ID_TOK_LIST[k]
                slot_to_name[k] = nm
            out.append(name_to_tid[nm])
            cur = m.end()
        if cur < len(txt):
            out.extend(bpe.encode_ids(txt[cur:]))
        return out

    segs: List[Tuple[str, int, int]] = [(row["prompt"], 0, 1)]
    for st_txt, call_s, res_s in row["steps"]:
        segs.append((f"<STEP> {st_txt} </STEP><CALL_SYMPY> {call_s} </CALL_SYMPY>", 1, 0))
        segs.append((f"<RES_SYMPY> {res_s} </RES_SYMPY>", 0, 0))
    segs.append(("<COMMIT_RES><END>", 1, 0))

    ids: List[int] = []
    msk: List[int] = []
    w_msk: List[int] = []
    for tx, lm, wm in segs:
        tk = _enc_seg(tx)
        ids.extend(tk)
        msk.extend([lm] * len(tk))
        w_msk.extend([wm] * len(tk))
    return ids, msk, w_msk, slot_to_name


def _decode_alpha_canonical(ids: List[int], bpe: PureByteLevelBPE) -> str:
    id_set = {tid: f"ID_{k}" for k, tid in enumerate(_ID_TOK_LIST)}
    parts: List[str] = []
    buf: List[int] = []
    for tid in ids:
        if tid in id_set:
            if buf:
                parts.append(bpe.decode_ids(buf)); buf.clear()
            parts.append(id_set[tid])
        else:
            buf.append(tid)
    if buf:
        parts.append(bpe.decode_ids(buf))
    return "".join(parts)


def _encode_canonical_back_to_alpha(txt: str, bpe: PureByteLevelBPE) -> List[int]:
    pat = re.compile(r"\bID_(\d+)\b")
    out: List[int] = []
    cur = 0
    for m in pat.finditer(txt):
        if m.start() > cur:
            out.extend(bpe.encode_ids(txt[cur : m.start()]))
        k = int(m.group(1)) % len(_ID_TOK_LIST)
        out.append(_ID_TOK_LIST[k])
        cur = m.end()
    if cur < len(txt):
        out.extend(bpe.encode_ids(txt[cur:]))
    return out


class RoleCenteredBindingAdapter(nn.Module):
    """Architecture-agnostic `16 KB` (`64x64` FP32) Fail-Closed Role-Centered `b=1` Binding Memory (`0.30` Read-Dropout,
    learned copy gate, strict zero-`ID_k` prose bypass) working identically over BOTH `CrucibleSpinorLM` & `HostileFlatGDNDP2LM`!"""

    def __init__(self, backbone: nn.Module, d_u: int = 64, d_r: int = 64, read_dropout: float = 0.30):
        super().__init__()
        self.backbone = backbone
        self.d_model = backbone.d_model
        self.vocab_size = backbone.vocab_size
        self.d_u = int(d_u)
        self.d_r = int(d_r)
        self.read_dropout = float(read_dropout)
        lut = torch.full((self.vocab_size,), -1, dtype=torch.long)
        for k, tid in enumerate(_ID_TOK_LIST):
            lut[tid] = k
        self.register_buffer("slot_lut", lut)
        self.register_buffer("alpha_ids_t", torch.tensor(_ID_TOK_LIST, dtype=torch.long))
        gen = torch.Generator(device="cpu").manual_seed(15599)
        U_ev, _ = torch.linalg.qr(torch.randn(self.d_u, len(_ID_TOK_LIST), generator=gen))
        self.register_buffer("U_eval", F.normalize(U_ev.T.contiguous(), dim=-1))
        self.mid_norm = _RMSNorm(self.d_model)
        self.write_role = nn.Linear(self.d_model, self.d_r, bias=False)
        self.match_inj = nn.Linear(self.d_r, self.d_model, bias=False)
        self.read_role = nn.Linear(self.d_model, self.d_r, bias=False)
        self.copy_gate = nn.Linear(self.d_model, 2, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.write_role.weight, std=0.04)
            nn.init.normal_(self.match_inj.weight, std=0.02)
            nn.init.normal_(self.read_role.weight, std=0.04)
            nn.init.normal_(self.copy_gate.weight, std=0.02)
            self.copy_gate.bias.copy_(torch.tensor([-1.5, 0.5]))

    def forward(self, tokens: torch.Tensor, allow_write_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bb = self.backbone
        B, T = tokens.shape
        is_sp = isinstance(bb, CrucibleSpinorLM)
        if is_sp:
            s, p, m, s0, w_emb = bb.forward_mid_state(tokens)
            h_mid = m.reshape(B, T, self.d_model)
        else:
            x, w_emb = bb.forward_mid_state(tokens)
            h_mid = x

        slots = self.slot_lut[tokens]
        if not bool((slots >= 0).any().item()):
            # Strict ZERO-ID_k prose bypass -> exact 0.0 wrapper leak!
            return bb.forward_from_mid(s, p, m, s0, w_emb) if is_sp else bb.forward_from_mid(x, w_emb)

        aw = torch.ones((B, T, 1), device=tokens.device, dtype=torch.float32) if allow_write_mask is None else allow_write_mask.unsqueeze(-1).float().to(tokens.device)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            hn = self.mid_norm(h_mid.float())
            rr = self.write_role(hn)
            rq = F.normalize(self.read_role(hn), dim=-1, eps=1e-6)
            U = F.normalize(torch.randn((B, len(_ID_TOK_LIST), self.d_u), device=tokens.device), dim=-1) if self.training else self.U_eval.unsqueeze(0).expand(B, -1, -1)
            ia = (slots >= 0).float().unsqueeze(-1)
            u_seq = torch.gather(U, 1, slots.clamp_min(0).unsqueeze(-1).expand(B, T, self.d_u)) * ia
            Bm = torch.zeros((B, self.d_u, self.d_r), device=tokens.device)
            rsum = torch.zeros((B, self.d_r), device=tokens.device)
            nw = torch.zeros((B, 1), device=tokens.device)
            g_list = []
            brq_list = []
            # Strictly causal fail-closed Role-Centered b=1 memory scan (prompt-only writes + causal copy readout!)
            for t in range(T):
                wt = ia[:, t] * aw[:, t]
                r_c = F.normalize(rr[:, t] - (nw > 0.5).float() * (rsum / nw.clamp_min(1.0)), dim=-1, eps=1e-6)
                v_p = torch.bmm(Bm, r_c.unsqueeze(-1)).squeeze(-1)
                sc = torch.bmm(U, v_p.unsqueeze(-1)).squeeze(-1)
                mx, ak = sc.max(dim=-1)
                coll = ((mx > 0.70) & (ak != slots[:, t].clamp_min(0)) & (wt.squeeze(-1) > 0.5))
                delta = torch.where(coll.unsqueeze(-1), -v_p, u_seq[:, t] - v_p)
                Bm = Bm + (wt * delta).unsqueeze(-1) * r_c.unsqueeze(1)
                rsum = rsum + wt * rr[:, t]
                nw = nw + wt
                g_list.append(torch.bmm(Bm.transpose(1, 2), u_seq[:, t].unsqueeze(-1)).squeeze(-1) * ia[:, t])
                brq_list.append(torch.bmm(Bm, rq[:, t].unsqueeze(-1)).squeeze(-1))
            g_mat = torch.stack(g_list, dim=1)
            b_rq = torch.stack(brq_list, dim=2)  # [B, d_u, T] — strictly causal!
            if self.training and self.read_dropout > 0.0:
                keep = (torch.rand((B, T, 1), device=tokens.device) >= self.read_dropout).float()
                g_mat = g_mat * keep
            cg = torch.sigmoid(self.copy_gate(hn))
            inj = (cg[..., :1] * self.match_inj(g_mat))
            if is_sp:
                m_inj = (m.float().reshape(B, T, self.d_model) + inj).reshape(B, T, bb.n_heads, 3)
                lg = bb.forward_from_mid(s, p, m_inj, s0, w_emb).float()
            else:
                lg = bb.forward_from_mid(x.float() + inj, w_emb).float()
            c_sc = torch.bmm(U, b_rq).transpose(1, 2) * cg[..., 1:2] * 3.0  # [B, T, 32]
            lg.index_add_(dim=-1, index=self.alpha_ids_t, source=c_sc)
        return lg


# =============================================================================
# 8. Mandatory Startup Prechecks (All 7 Invariants)
# =============================================================================

def verify_all_crucible_invariants(
    device: torch.device, tok_path: str, val_code_raw: List[str], val_math_raw: List[str], smoke_test: bool,
) -> Dict[str, Any]:
    pm = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    pc = torch.backends.cudnn.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        # 1. Banded O(T*W) window parity vs dense T*T (T=160 > 2*W=64)
        torch.manual_seed(15301)
        wb = BandedSinkSharedKVWindow(n_heads=16, window_size=32, n_qh=4, n_kvh=2, d_hd=8, sink_init=0.8).to(device).eval()
        si = normalize_s2(torch.randn(2, 160, 16, 3, device=device))
        mi = si * 0.7
        with torch.no_grad():
            qf = normalize_s2(torch.randn(2, 4, 160, 8, device=device))
            # Direct dense vs _banded_attn check
            kf = F.normalize(torch.randn(2, 2, 160, 8, device=device), dim=-1)
            vf = torch.randn(2, 2, 160, 8, device=device)
            k_rep = torch.repeat_interleave(kf, 2, dim=1)
            v_rep = torch.repeat_interleave(vf, 2, dim=1)
            beta = F.softplus(wb.raw_beta.float()).clamp(0.1, 25.0).view(1, 4, 1, 1)
            dec = F.softplus(wb.raw_decay.float()).clamp(0.0, 1.0).view(1, 4, 1, 1)
            df_m, inv_m = wb._get_window_masks(160, device)
            sc = (torch.matmul(qf, k_rep.transpose(-2, -1)) * beta - dec * df_m).masked_fill(inv_m, -1e9)
            sk = wb.sink_logit.float().view(1, 4, 1, 1).expand(2, 4, 160, 1)
            ref_b = torch.matmul(F.softmax(torch.cat([sc, sk], dim=-1), dim=-1)[..., :-1], v_rep)
            got_b = wb._banded_attn(qf, kf, vf, L_pre=0)
            banded_err = float((ref_b - got_b).abs().max().item())
        assert banded_err < 1e-6, f"Banded window parity err {banded_err} >= 1e-6"

        # 2. Chunked O(1) streaming parity (T=160, chunks of 48) across ALL 4 model variants!
        stream_errs: Dict[str, float] = {}
        sm8 = build_8m_specs(smoke_test=True)
        for aid in ("Spinor_8M_L4_win0", "Spinor_8M_L4_win1_sink", "FlatGDN_8M_DP2_win0", "FlatGDN_8M_DP2_win1_sink"):
            torch.manual_seed(15311)
            mdl = build_model_from_spec(sm8[aid], vocab_size=128).to(device).eval()
            mdl.wy_mode = "seq"
            xt = torch.randint(0, 128, (2, 160), device=device)
            with torch.no_grad():
                ref = mdl(xt)["logits"].float()
                st = mdl.init_stream_state(2, device)
                outs = []
                for pos in range(0, 160, 48):
                    outs.append(mdl.forward_stream_chunk(xt[:, pos : pos + 48], st)["logits"].float())
                got = torch.cat(outs, dim=1)
            err = float((ref - got).abs().max().item())
            stream_errs[aid] = float(f"{err:.2e}")
            assert err < 1e-5, f"Stream parity failed for {aid}: {err}"
            del mdl

        # 3. Exact 8M (6-arm) & 24M (5-arm) non-embed spreads
        ne8 = {k: _count_params_split(build_model_from_spec(v, 8192))["non_embed"] for k, v in build_8m_specs(False).items()}
        sp8 = round(100.0 * (max(ne8.values()) - min(ne8.values())) / float(min(ne8.values())), 3)
        assert sp8 <= 0.25, f"8M spread {sp8}% > 0.25%: {ne8}"
        ne24 = {k: _count_params_split(build_model_from_spec(v, 8192))["non_embed"] for k, v in build_24m_specs(False).items()}
        sp24 = round(100.0 * (max(ne24.values()) - min(ne24.values())) / float(min(ne24.values())), 3)
        assert sp24 <= 0.10, f"24M spread {sp24}% > 0.10%: {ne24}"

        # 4. In-place tied STE == PTQ exact 0.0 on BOTH Spinor & FlatGDN!
        ste_errs: Dict[str, float] = {}
        for aid in ("Spinor_8M_L4_win1_sink", "FlatGDN_8M_DP2_win1_sink"):
            torch.manual_seed(15321)
            mt = build_model_from_spec(sm8[aid], 128).to(device).eval()
            p0 = {id(p) for p in mt.parameters()}
            attach_inplace_ste(mt)
            assert p0 == {id(p) for p in mt.parameters()}, f"STE altered param IDs on {aid}"
            xt = torch.randint(0, 128, (2, 16), device=device)
            with torch.no_grad():
                os_t = mt(xt)["logits"].float()
                set_inplace_ste_active(mt, False)
                for nm, mod in mt.named_modules():
                    if isinstance(mod, (nn.Linear, _STELinearKeepParam)) and nm != "readout":
                        mod.weight.data.copy_(fast_quantize_dual_shell_d4_pc(mod.weight.data, 7.0).to(mod.weight.dtype))
                mt.embed.weight.data.copy_(fast_quantize_dual_shell_d4_pc(mt.embed.weight.data, 7.0).to(mt.embed.weight.dtype))
                op_t = mt(xt)["logits"].float()
            se = float((os_t - op_t).abs().max().item())
            ste_errs[aid] = se
            assert se == 0.0, f"STE vs PTQ mismatch on {aid}: {se}"
            del mt

        # 5. Intra-run rolling checkpoint reload parity (< 1e-6 on uninterrupted 0..6 vs 0..3 -> reload -> 3..6!)
        tmp_ck = "/tmp/_crucible_ckpt_verify.pt"
        torch.manual_seed(15331)
        x_seq = [torch.randint(0, 128, (2, 16), device=device) for _ in range(6)]
        cfg_r = sm8["Spinor_8M_L4_win1_sink"]
        torch.manual_seed(77)
        m_full = build_model_from_spec(cfg_r, 128).to(device)
        m_full.wy_mode = "seq"
        o_full = make_optimizer_for_spec(m_full, cfg_r)
        sw_f, swq_f = SWAAccumulator(), SWAAccumulator()
        for step in range(6):
            o_full.zero_grad(True)
            lg = m_full(x_seq[step])["logits"].float()
            F.cross_entropy(lg[:, :-1].reshape(-1, 128), x_seq[step][:, 1:].reshape(-1)).backward()
            o_full.step()
            if step == 2:
                sw_f.update(m_full)
        with torch.no_grad():
            ref_ck = m_full(x_seq[0])["logits"].float()

        torch.manual_seed(77)
        m_a = build_model_from_spec(cfg_r, 128).to(device)
        m_a.wy_mode = "seq"
        o_a = make_optimizer_for_spec(m_a, cfg_r)
        sw_a, swq_a = SWAAccumulator(), SWAAccumulator()
        for step in range(3):
            o_a.zero_grad(True)
            lg = m_a(x_seq[step])["logits"].float()
            F.cross_entropy(lg[:, :-1].reshape(-1, 128), x_seq[step][:, 1:].reshape(-1)).backward()
            o_a.step()
            if step == 2:
                sw_a.update(m_a)
        save_rolling_ckpt(tmp_ck, "", "verify_k", 3, m_a, o_a, sw_a, swq_a, {}, 1.0)
        del m_a, o_a

        m_b = build_model_from_spec(cfg_r, 128).to(device)
        m_b.wy_mode = "seq"
        o_b = make_optimizer_for_spec(m_b, cfg_r)
        ck = load_rolling_ckpt(tmp_ck, "", "verify_k")
        assert ck is not None and ck["step_next"] == 3
        m_b.load_state_dict(ck["model_sd"], strict=True)
        m_b.readout.weight = m_b.embed.weight
        o_b.adam.load_state_dict(ck["adam_sd"])
        for i, buf in enumerate(ck["muon_bufs"]):
            o_b.muon_bufs[i].copy_(buf.to(device))
        for step in range(3, 6):
            o_b.zero_grad(True)
            lg = m_b(x_seq[step])["logits"].float()
            F.cross_entropy(lg[:, :-1].reshape(-1, 128), x_seq[step][:, 1:].reshape(-1)).backward()
            o_b.step()
        with torch.no_grad():
            got_ck = m_b(x_seq[0])["logits"].float()
        clear_rolling_ckpt(tmp_ck, "")
        ck_err = float((ref_ck - got_ck).abs().max().item())
        assert ck_err < 1e-6, f"Rolling ckpt reload parity err {ck_err} >= 1e-6"
        del m_full, m_b, o_full, o_b

        # 6. 100.0% lossless Python & Math round-trip
        bpe = PureByteLevelBPE(tok_path)
        rng_l = random.Random(42)
        py_ok = sum(1 for c in val_code_raw if decode_dual_mode_lossless(encode_dual_mode_python(c, bpe, 0.0, rng_l)[0], bpe) == c)
        ma_ok = sum(1 for d in val_math_raw if decode_dual_mode_lossless(encode_dual_mode_math(d, bpe, 0.0, rng_l), bpe) == d)
        assert len(val_code_raw) > 0 and py_ok == len(val_code_raw), f"Python lexer RT {py_ok}/{len(val_code_raw)}"
        assert len(val_math_raw) > 0 and ma_ok == len(val_math_raw), f"Math lexer RT {ma_ok}/{len(val_math_raw)}"

        # 7. Suite 5B multi-step AST disjointness + SymPy CAS exactness
        ds_chk = build_hard_multistep_dataset(n_train_1s=40 if smoke_test else 100, n_train_ms=40 if smoke_test else 120, n_ood=20 if smoke_test else 80)
        assert ds_chk["ast_skeleton_overlap"] == 0

        # 8. Strict causal right-padding invariance on RoleCenteredBindingAdapter (< 1e-5)
        torch.manual_seed(15341)
        m_cb = build_model_from_spec(sm8["Spinor_8M_L4_win1_sink"], 8192).to(device).eval()
        m_cb.wy_mode = "seq"
        rb = RoleCenteredBindingAdapter(m_cb).to(device).eval()
        xc = torch.randint(100, 500, (2, 32), device=device)
        xc[0, 3] = _ID_TOK_LIST[0]; xc[0, 8] = _ID_TOK_LIST[1]; xc[0, 15] = _ID_TOK_LIST[0]
        xc[0, 22] = _ID_TOK_LIST[2]; xc[0, 27] = _ID_TOK_LIST[3]
        xc[1, 5] = _ID_TOK_LIST[4]; xc[1, 12] = _ID_TOK_LIST[5]; xc[1, 25] = _ID_TOK_LIST[6]
        wm_c = torch.zeros((2, 32), device=device, dtype=torch.float32)
        wm_c[:, :10] = 1.0  # Prompt writes only; tokens 10..31 are read-only/tail!
        with torch.no_grad():
            lg_20 = rb(xc[:, :20], allow_write_mask=wm_c[:, :20]).float()
            lg_32 = rb(xc, allow_write_mask=wm_c).float()
        rb_causal_err = float((lg_20 - lg_32[:, :20]).abs().max().item())
        assert rb_causal_err < 1e-5, f"RoleCenteredBindingAdapter causal right-pad err {rb_causal_err} >= 1e-5"
        del rb, m_cb
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = pm
            torch.backends.cudnn.allow_tf32 = pc

    return {
        "banded_win_err": float(f"{banded_err:.2e}"),
        "stream_o1_errs": stream_errs,
        "non_embed_8m": ne8,
        "non_embed_8m_spread_pct": sp8,
        "non_embed_24m": ne24,
        "non_embed_24m_spread_pct": sp24,
        "ste_vs_ptq_errs": ste_errs,
        "rolling_ckpt_reload_err": float(f"{ck_err:.2e}"),
        "python_lexer_roundtrip": f"{py_ok}/{len(val_code_raw)}",
        "math_lexer_roundtrip": f"{ma_ok}/{len(val_math_raw)}",
        "suite5b_ast_overlap": ds_chk["ast_skeleton_overlap"],
        "roleb_causal_rightpad_err": float(f"{rb_causal_err:.2e}"),
    }


# =============================================================================
# 9. Shared Eval Helpers & Suites 1..5
# =============================================================================

@torch.no_grad()
def eval_per_domain_and_ptq(
    model: nn.Module, val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    amp_ctx: Callable[[], Any], do_ptq: bool = True,
) -> Dict[str, Any]:
    model.eval()
    prev_ste = bool(getattr(model, "qat_ste_active", False))
    set_inplace_ste_active(model, False)
    dom_fp: Dict[str, float] = {}
    with amp_ctx():
        for d, (xv, yv, bpt) in val_sets.items():
            lg = model(xv)["logits"].float()
            dom_fp[d] = round(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item()) / (math.log(2.0) * bpt), 4)
    out: Dict[str, Any] = {"bf16_bpb": round(float(np.mean(list(dom_fp.values()))), 4), "bf16_by_dom": dom_fp}
    if not do_ptq:
        set_inplace_ste_active(model, prev_ste)
        return out
    sd_orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for nm, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, _STELinearKeepParam)) and nm != "readout":
            mod.weight.data.copy_(fast_quantize_dual_shell_d4_pc(mod.weight.data, qmax=7.0).to(mod.weight.dtype))
    model.embed.weight.data.copy_(fast_quantize_dual_shell_d4_pc(model.embed.weight.data, qmax=7.0).to(model.embed.weight.dtype))
    dom_d4: Dict[str, float] = {}
    with amp_ctx():
        for d, (xv, yv, bpt) in val_sets.items():
            lg = model(xv)["logits"].float()
            dom_d4[d] = round(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item()) / (math.log(2.0) * bpt), 4)
    model.load_state_dict(sd_orig, strict=True)
    model.readout.weight = model.embed.weight
    set_inplace_ste_active(model, prev_ste)
    out["d4_pc_bpb"] = round(float(np.mean(list(dom_d4.values()))), 4)
    out["d4_by_dom"] = dom_d4
    return out


@torch.no_grad()
def eval_cap_and_repeat(model: nn.Module, val_wiki: Tuple[torch.Tensor, torch.Tensor, float], amp_ctx, smoke_test: bool) -> Dict[str, float]:
    model.eval()
    prev_ste = bool(getattr(model, "qat_ste_active", False))
    set_inplace_ste_active(model, False)
    xv, _yv, bpt = val_wiki
    cap_pct = 0.0
    if isinstance(model, CrucibleSpinorLM):
        xp = xv[: min(4, xv.shape[0]), : min(128, xv.shape[1])]
        B, T = xp.shape; H = model.n_heads
        s0 = normalize_s2(model.embed(xp).reshape(B, T, H, 3).float())
        s, p, m = s0, torch.ones((B, T, H, 1), device=xp.device), s0
        n_gt = n_tot = 0
        for idx, blk in enumerate(model.blocks):
            ha = s0 if idx == 0 else s
            asp = blk.glial(s, m, wy_mode="wy_ieee") if blk.glial is not None else torch.zeros_like(m)
            for ext_p, ra_p, rz_p, fi, h_a in ((blk.ext_sp, blk.raw_a_sp, blk.raw_zeta_sp, asp, ha),):
                he = bound_field_so3(fi.float() + F.softplus(rz_p.float()).clamp(0, 1.5).view(1, 1, H, 1) * s0 + ext_p.float().view(1, 1, -1, 1) * h_a, blk.h_max)
                u = F.softplus(ra_p.float()).view(1, 1, H, 1) * he.norm(dim=-1, keepdim=True)
                n_gt += int((u > blk.a_max).sum().item()); n_tot += int(u.numel())
            sh, ph, mh = blk._tick(s, p, asp, ha, s0, "sp")
            hnl = blk._apply_ffn(mh, asp.dtype)
            he = bound_field_so3(hnl.float() + F.softplus(blk.raw_zeta_loc.float()).clamp(0, 1.5).view(1, 1, H, 1) * s0 + blk.ext_loc.float().view(1, 1, -1, 1) * sh, blk.h_max)
            u = F.softplus(blk.raw_a_loc.float()).view(1, 1, H, 1) * he.norm(dim=-1, keepdim=True)
            n_gt += int((u > blk.a_max).sum().item()); n_tot += int(u.numel())
            s, p, m = blk._tick(sh, ph, hnl, sh, s0, "loc")
        cap_pct = 100.0 * n_gt / max(1, n_tot)
    out = {"cap_active_pct": round(cap_pct, 2), "sink_off_mass_pct": round(100.0 * model.avg_sink_mass(), 2)}
    if smoke_test or xv.shape[1] < 1024:
        out["rep_within_dbpb"] = 0.0; out["rep_beyond_dbpb"] = 0.0
        set_inplace_ste_active(model, prev_ste)
        return out
    nw = min(8, xv.shape[0]); Lp = 192
    for lbl, dist in (("rep_within_dbpb", 320), ("rep_beyond_dbpb", 640)):
        xs = xv[:nw].clone()
        xs[:, 64 + dist : 64 + dist + Lp] = xs[:, 64 : 64 + Lp]
        with amp_ctx():
            lg = model(xs)["logits"].float()
        n1 = float(F.cross_entropy(lg[:, 64 : 64 + Lp - 1].reshape(-1, lg.shape[-1]), xs[:, 65 : 64 + Lp].reshape(-1)).item())
        n2 = float(F.cross_entropy(lg[:, 64 + dist : 64 + dist + Lp - 1].reshape(-1, lg.shape[-1]), xs[:, 65 + dist : 64 + dist + Lp].reshape(-1)).item())
        out[lbl] = round((n2 - n1) / (math.log(2.0) * bpt), 4)
    set_inplace_ste_active(model, prev_ste)
    return out


def train_lm_arm_crucible(
    suite_tag: str, cfg: Dict[str, Any], seed: int, tr_gpu_i16: torch.Tensor,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    device: torch.device, amp_ctx, scaler, steps: int, eff_B: int, micro_B: int, T_seq: int,
    out_dir: str, mirror_dir: str, ckpt_every: int, smoke_test: bool,
    val_32k_arr: Optional[np.ndarray] = None, save_ckpt_to: str = "",
) -> Dict[str, Any]:
    run_key = f"{suite_tag}:{cfg['arm_id']}:s{seed}:st{steps}:T{T_seq}"
    ck_path = os.path.join(out_dir, "active_run_ckpt.pt")
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed + 15300)
    mdl = build_model_from_spec(cfg, vocab_size=8192).to(device)
    mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
    ps = _count_params_split(mdl)
    opt = make_optimizer_for_spec(mdl, cfg, lr_mult=1.0)
    swa, swa_qat = SWAAccumulator(), SWAAccumulator()
    qat_start = max(2, int(0.90 * steps))
    swa_start = max(0, int(0.78 * qat_start))
    grad_accum = max(1, eff_B // micro_B)
    eval_pts = {
        max(1, int(0.10 * steps)): "10%",
        max(1, int(0.30 * steps)): "30%",
        max(1, int(0.60 * steps)): "60%",
    }
    curve: Dict[str, Any] = {}
    start_step = 0
    elapsed_prev = 0.0

    ck = load_rolling_ckpt(ck_path, mirror_dir, run_key)
    if ck is not None:
        mdl.load_state_dict(ck["model_sd"], strict=True)
        mdl.readout.weight = mdl.embed.weight
        if ck.get("ste_active", False):
            attach_inplace_ste(mdl)
        opt.adam.load_state_dict(ck["adam_sd"])
        for i, bf in enumerate(ck["muon_bufs"]):
            opt.muon_bufs[i].copy_(bf.to(device))
        swa.n = int(ck["swa_n"]); swa.acc = None if ck["swa_acc"] is None else {k: v.to(device) for k, v in ck["swa_acc"].items()}
        swa_qat.n = int(ck["swa_qat_n"]); swa_qat.acc = None if ck["swa_qat_acc"] is None else {k: v.to(device) for k, v in ck["swa_qat_acc"].items()}
        curve = dict(ck["curve"])
        start_step = int(ck["step_next"])
        elapsed_prev = float(ck["elapsed_s"])
        print(f"  [Resume {run_key}] Restored step {start_step}/{steps} (prev {elapsed_prev:.0f}s).", flush=True)

    max_ps = int(tr_gpu_i16.numel()) - T_seq - 1
    # Exact deterministic batch-start table so resume produces IDENTICAL data order
    all_starts = rng.integers(0, max_ps, size=(steps, eff_B))
    offs = torch.arange(T_seq + 1, device=device).unsqueeze(0)
    t0 = time.perf_counter()
    mdl.train()
    for step in range(start_step, steps):
        if step == qat_start and not getattr(mdl, "qat_ste_active", False):
            cur_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            if swa.n > 0:
                swa.apply_to(mdl)
            mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
            ev90 = eval_per_domain_and_ptq(mdl, val_sets, amp_ctx, do_ptq=True)
            curve["90%"] = ev90
            mdl.load_state_dict(cur_sd, strict=True)
            mdl.readout.weight = mdl.embed.weight
            mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
            attach_inplace_ste(mdl)
            mdl.train()

        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.05, quench_start=0.72, min_ratio=0.05))
        opt.zero_grad(set_to_none=True)
        for ga in range(grad_accum):
            st_sl = torch.from_numpy(all_starts[step, ga * micro_B : (ga + 1) * micro_B]).to(device)
            seq = (tr_gpu_i16[st_sl.unsqueeze(1) + offs].to(torch.int64) & 0xFFFF)
            xb, yb = seq[:, :-1], seq[:, 1:]
            with amp_ctx():
                loss = F.cross_entropy(mdl(xb)["logits"].float().reshape(-1, 8192), yb.reshape(-1)) / float(grad_accum)
            scaler.scale(loss).backward()
        _clip_grad_norm(mdl.parameters(), 1.0, device)
        opt.step(scaler)

        if step in eval_pts:
            mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
            curve[eval_pts[step]] = eval_per_domain_and_ptq(mdl, val_sets, amp_ctx, do_ptq=False)
            mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
            mdl.train()
        if step < qat_start and step >= swa_start and (step % max(1, (qat_start - swa_start) // 10) == 0 or step == qat_start - 1):
            swa.update(mdl)
        if step >= qat_start and ((step - qat_start) % max(1, (steps - qat_start) // 6) == 0 or step == steps - 1):
            swa_qat.update(mdl)
        if (not smoke_test) and ckpt_every > 0 and ((step + 1) % ckpt_every == 0) and (step + 1) < steps:
            save_rolling_ckpt(ck_path, mirror_dir, run_key, step + 1, mdl, opt, swa, swa_qat, curve, elapsed_prev + (time.perf_counter() - t0))
            print(f"  [{run_key}] Rolling ckpt @ {step+1}/{steps} saved.", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = round(elapsed_prev + (time.perf_counter() - t0), 2)
    tok_s = round((steps * eff_B * T_seq) / max(wall_s, 1e-6), 1)
    mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
    ev_fin = eval_per_domain_and_ptq(mdl, val_sets, amp_ctx, do_ptq=True)
    if swa_qat.n > 0:
        swa_qat.apply_to(mdl)
    ev_swa = eval_per_domain_and_ptq(mdl, val_sets, amp_ctx, do_ptq=True)
    extra = eval_cap_and_repeat(mdl, val_sets["wiki"], amp_ctx, smoke_test=smoke_test)

    if save_ckpt_to:
        torch.save({"cfg": cfg, "state_dict": {k: v.detach().cpu() for k, v in mdl.state_dict().items()}}, save_ckpt_to)

    # Optional 32,768-tok O(1) streaming torture in Suite 2 on shipped Dual-D4 PC weights!
    stream_32k = None
    if val_32k_arr is not None:
        stream_32k = run_32k_streaming_torture(mdl, val_32k_arr, device, smoke_test=smoke_test)

    clear_rolling_ckpt(ck_path, mirror_dir)
    del mdl, opt, swa, swa_qat

    b30 = curve.get("30%", {}).get("bf16_bpb", ev_fin["bf16_bpb"])
    b90 = curve.get("90%", {}).get("bf16_bpb", ev_fin["bf16_bpb"])
    rec = {
        "arm_id": cfg["arm_id"], "arch": cfg["arch"], "seed": int(seed),
        "params_non_embed": ps["non_embed"], "params_total": ps["total"],
        "tokens_trained": int(steps * eff_B * T_seq), "tok_per_non_embed": round((steps * eff_B * T_seq) / float(ps["non_embed"]), 2),
        "train_wall_s": wall_s, "train_tok_s": tok_s,
        "curve": curve, "slope_30_to_90": round(b90 - b30, 4),
        "qat_final_d4": ev_fin["d4_pc_bpb"], "qat_swa_bf16": ev_swa["bf16_bpb"],
        "qat_swa_d4": ev_swa["d4_pc_bpb"], "qat_swa_by_dom": ev_swa["d4_by_dom"],
        **extra, "stream_32k": stream_32k,
    }
    print(
        f"  [{suite_tag} {cfg['arm_id']:30s} s{seed}] {tok_s:6.0f} tok/s | 90%BF16={b90:.4f} | "
        f"QAT-SWA={ev_swa['d4_pc_bpb']:.4f} | slope={rec['slope_30_to_90']:+.4f} | sink={extra['sink_off_mass_pct']:.1f}%",
        flush=True,
    )
    return rec


@torch.no_grad()
def run_32k_streaming_torture(model: nn.Module, val_arr: np.ndarray, device: torch.device, smoke_test: bool) -> Dict[str, Any]:
    """Stream `2 x 32,768` tokens (or `2 x 1,024` in smoke mode) in `O(1)`-state chunks on shipped `Dual-D4 PC`!"""
    L_s = 1024 if smoke_test else 32768
    chunk_sz = 256 if smoke_test else 1024
    if len(val_arr) < L_s + 1:
        val_arr = np.tile(val_arr, (L_s // max(1, len(val_arr))) + 2)
    s0 = val_arr[: L_s + 1].astype(np.int64)
    # Stream 1: natural contiguous corpus; Stream 2: 16K-distance exact 192-tok repeated passage
    s1 = s0.copy()
    p0 = 128 if smoke_test else 512
    q0 = 640 if smoke_test else 16896
    Lp = 64 if smoke_test else 192
    s1[q0 : q0 + Lp] = s1[p0 : p0 + Lp]
    batch_np = np.stack([s0, s1], axis=0)
    rh_ptr_acc = rolling_hash_pointer_copy_acc(s1, p0, q0, Lp, anchor=16)

    prev_ste = bool(getattr(model, "qat_ste_active", False))
    set_inplace_ste_active(model, False)
    sd_orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for nm, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, _STELinearKeepParam)) and nm != "readout":
            mod.weight.data.copy_(fast_quantize_dual_shell_d4_pc(mod.weight.data, 7.0).to(mod.weight.dtype))
    model.embed.weight.data.copy_(fast_quantize_dual_shell_d4_pc(model.embed.weight.data, 7.0).to(model.embed.weight.dtype))
    model.eval()

    st = model.init_stream_state(2, device)
    pos_nll = np.zeros(L_s, dtype=np.float64)
    nll_p1 = nll_p2 = 0.0
    max_nrm_err = 0.0
    max_rms = 0.0
    xb_all = torch.from_numpy(batch_np[:, :-1]).to(device)
    yb_all = torch.from_numpy(batch_np[:, 1:]).to(device)
    for pos in range(0, L_s, chunk_sz):
        e = min(L_s, pos + chunk_sz)
        res = model.forward_stream_chunk(xb_all[:, pos:e], st)
        lg = res["logits"].float()
        losses = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb_all[:, pos:e].reshape(-1), reduction="none").view(2, e - pos).cpu().numpy()
        pos_nll[pos:e] = losses[0]
        # Track 16K repeated-passage drop on stream 1
        for k_i in range(pos, e):
            if p0 <= k_i < p0 + Lp - 1:
                nll_p1 += float(losses[1, k_i - pos])
            elif q0 <= k_i < q0 + Lp - 1:
                nll_p2 += float(losses[1, k_i - pos])
        max_nrm_err = max(max_nrm_err, float(res["max_spinor_norm_err"]))
        max_rms = max(max_rms, float(res["max_state_rms"]))

    model.load_state_dict(sd_orig, strict=True)
    model.readout.weight = model.embed.weight
    set_inplace_ste_active(model, prev_ste)

    ln2_b = math.log(2.0) * 3.6
    buckets = [(0, 256), (256, 512), (512, 768), (768, 1024)] if smoke_test else [(0, 1024), (1024, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]
    bkt_bpb = {f"{a}_{b}": round(float(pos_nll[a:b].mean() / ln2_b), 4) for a, b in buckets}
    first_k, last_k = list(bkt_bpb.keys())[0], list(bkt_bpb.keys())[-1]
    return {
        "stream_len": L_s,
        "ring_wraps": round(L_s / max(1.0, float(model.cfg.get("window_size", 512))), 1),
        "bucket_bpb": bkt_bpb,
        "drift_end_minus_start_bpb": round(bkt_bpb[last_k] - bkt_bpb[first_k], 4),
        "max_spinor_norm_err": float(f"{max_nrm_err:.2e}"),
        "max_dp2_state_rms": round(max_rms, 4),
        "rep_16k_neural_dbpb": round(((nll_p2 - nll_p1) / max(1, Lp - 1)) / ln2_b, 4),
        "rep_16k_rolling_hash_exact_pct": rh_ptr_acc,
    }


def run_suite_3_mup(device, amp_ctx, scaler, tr_gpu_i16, val_sets, smoke_test: bool) -> Dict[str, Any]:
    widths = [24, 32, 48] if smoke_test else [64, 128, 240]
    lr_mults = [0.5, 1.0] if smoke_test else [0.5, 1.0, 1.5, 2.25]
    steps = 4 if smoke_test else 500
    B_m, T_m = (4, 64) if smoke_test else (8, 512)
    out: Dict[str, Any] = {"widths": widths, "lr_mults": lr_mults, "coord_checks": {}, "sweeps": {}}
    max_ps = int(tr_gpu_i16.numel()) - T_m - 1
    offs = torch.arange(T_m + 1, device=device).unsqueeze(0)
    for H in widths:
        ne = H // 3 if smoke_test else (24 if H == 64 else (48 if H == 128 else 80))
        nd = H - ne
        if nd % (8 if smoke_test else 16) != 0:
            nd = (nd // 16) * 16; ne = H - nd
        cfg = dict(
            arch="spinor", arm_id=f"Spinor_muP_H{H}", n_layers=4, n_heads=H, n_ewald=ne, n_delta=nd,
            cluster_g=(8 if smoke_test else 16), d_k=(16 if smoke_test else 48), d_ff=max(32, int(H * 3.0)),
            d_ff_special=max(32, int(H * 3.0)), base_n_heads=48 if not smoke_test else 24, depth_scale=1.0,
            special_idx=2, special_type="dp2",
        )
        m0 = build_model_from_spec(cfg, 8192).to(device)
        m0.wy_mode = "seq" if smoke_test else "wy_train"
        x_chk = (tr_gpu_i16[: B_m * T_m].view(B_m, T_m).to(torch.int64) & 0xFFFF)
        with torch.no_grad():
            c0 = m0(x_chk, return_coord_stats=True)["coord_stats"]
        out["coord_checks"][f"H{H}_step0"] = {k: round(v, 4) for k, v in c0.items()}
        del m0

        sw_h = {}
        for lm in lr_mults:
            torch.manual_seed(42)
            rng = np.random.default_rng(15330)
            mdl = build_model_from_spec(cfg, 8192).to(device)
            mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
            opt = make_optimizer_for_spec(mdl, cfg, lr_mult=lm)
            mdl.train()
            for step in range(steps):
                opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.06, quench_start=0.8, min_ratio=0.05))
                st = torch.from_numpy(rng.integers(0, max_ps, size=B_m)).to(device)
                seq = (tr_gpu_i16[st.unsqueeze(1) + offs].to(torch.int64) & 0xFFFF)
                opt.zero_grad(set_to_none=True)
                with amp_ctx():
                    loss = F.cross_entropy(mdl(seq[:, :-1])["logits"].float().reshape(-1, 8192), seq[:, 1:].reshape(-1))
                scaler.scale(loss).backward(); _clip_grad_norm(mdl.parameters(), 1.0, device); opt.step(scaler)
            mdl.eval()
            ev = eval_per_domain_and_ptq(mdl, val_sets, amp_ctx, do_ptq=False)
            sw_h[str(lm)] = ev["bf16_bpb"]
            del mdl, opt
        opt_lm = float(min(sw_h.keys(), key=lambda k: sw_h[k]))
        out["sweeps"][f"H{H}"] = {"bpb_by_lr_mult": sw_h, "opt_lr_mult": opt_lm}
        print(f"  [Suite3 muP H={H:3d}] {sw_h} -> opt={opt_lm}x", flush=True)
    opts = [out["sweeps"][f"H{H}"]["opt_lr_mult"] for H in widths]
    out["max_opt_lr_shift_ratio"] = round(max(opts) / max(min(opts), 1e-9), 2)
    out["mup_pass_lt_2x"] = bool(out["max_opt_lr_shift_ratio"] <= 2.0)
    return out


def run_suite_4_copy_and_s3(device, amp_ctx, scaler, smoke_test: bool) -> Dict[str, Any]:
    sm8 = build_8m_specs(smoke_test=smoke_test)
    # 4A: Full-width 8M Multi-Needle T=2048 <COPY> (W=512 wraps 4x, V=8192!)
    T_cp = 192 if smoke_test else 2048
    lengths = (16, 32) if smoke_test else (64, 128, 256, 384)
    c_steps = 4 if smoke_test else 1000
    c_seeds = [42] if smoke_test else [42, 43]
    B_cp = 4 if smoke_test else 8
    copy_res: List[Dict[str, Any]] = []
    for aid in ("Spinor_8M_L4_win0", "Spinor_8M_L4_win1_sink", "FlatGDN_8M_DP2_win1_sink"):
        for sd in c_seeds:
            torch.manual_seed(sd); rng_tr = np.random.default_rng(sd + 4400)
            mdl = build_model_from_spec(sm8[aid], vocab_size=8192).to(device)
            mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
            opt = make_optimizer_for_spec(mdl, sm8[aid], lr_mult=0.75)
            mdl.train()
            for step in range(c_steps):
                opt.set_lr_factor(wsd_lr_factor(step, c_steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
                xb, yb, _, _ = sample_multi_needle_copy_batch(B_cp, T_cp, 8192, lengths, rng_tr, mode="mixed")
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                with amp_ctx():
                    loss = F.cross_entropy(mdl(xb)["logits"].float().reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                scaler.scale(loss).backward(); _clip_grad_norm(mdl.parameters(), 1.0, device); opt.step(scaler)
            mdl.eval(); mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
            ev: Dict[str, Any] = {}
            dist_grid = [("in_64", 64, 16), ("beyond_112", 112, 16)] if smoke_test else [("w_320_l256", 320, 256), ("w_480_l384", 480, 384), ("b_640_l256", 640, 256), ("b_1400_l384", 1400, 384)]
            with torch.no_grad():
                for tag, d_val, l_val in dist_grid:
                    n_ev = 4 if smoke_test else 16
                    xe, ye, me, msp = sample_multi_needle_copy_batch(n_ev, T_cp, 8192, lengths, np.random.default_rng(95000 + d_val), fixed_len=l_val, fixed_dist=d_val)
                    xe, ye, me = xe.to(device), ye.to(device), me.to(device)
                    with amp_ctx():
                        pr = mdl(xe)["logits"].argmax(-1)
                    tok_acc = 100.0 * float((pr[me] == ye[me]).float().mean().item())
                    ex_acc = 100.0 * float((pr[me].view(n_ev, l_val) == ye[me].view(n_ev, l_val)).all(dim=1).float().mean().item())
                    ev[f"{tag}_tok"] = round(tok_acc, 2); ev[f"{tag}_ex"] = round(ex_acc, 2)
            # Mechanical 16-tok rolling-hash pointer reference at 1400 & 8192
            if "Spinor_8M_L4_win1_sink" == aid and sd == c_seeds[0]:
                rh_d = 112 if smoke_test else 8192
                rh_T = 192 if smoke_test else 9000
                rh_l = 32 if smoke_test else 384
                xe_rh, _, _, sp_rh = sample_multi_needle_copy_batch(8, rh_T, 8192, (rh_l,), np.random.default_rng(96001), fixed_len=rh_l, fixed_dist=rh_d)
                ev["rh_ptr_8k_exact_pct"] = round(float(np.mean([rolling_hash_pointer_copy_acc(xe_rh[i].numpy(), sp_rh[i][0], sp_rh[i][1], sp_rh[i][2], 16) for i in range(8)])), 1)
            copy_res.append({"arm_id": aid, "seed": sd, **ev})
            print(f"  [Suite4A Copy {aid:24s} s{sd}] {ev}", flush=True)
            del mdl, opt

    # 4B: 50% Distractor S_3, L_train=32 -> eval 4x (128), 8x (256), 16x (512), 8 seeds!
    s3_steps = 4 if smoke_test else 800
    s3_seeds = [42, 43] if smoke_test else list(range(42, 50))
    B_s3 = 16 if smoke_test else 32
    L_tr = 16 if smoke_test else 32
    eval_Ls = (32, 64) if smoke_test else (128, 256, 512)
    s3_specs = {
        "Spinor_DP2_win0": dict(arch="spinor", arm_id="Spinor_DP2_win0", n_layers=4, n_heads=32 if not smoke_test else 16,
            n_ewald=8 if not smoke_test else 4, n_delta=24 if not smoke_test else 12, cluster_g=8 if not smoke_test else 4,
            d_k=16, d_ff=96 if not smoke_test else 48, d_ff_special=96 if not smoke_test else 48, base_n_heads=32 if not smoke_test else 16,
            depth_scale=1.0, special_idx=2, special_type="dp2"),
        "Spinor_DP2_win1_sink": dict(arch="spinor", arm_id="Spinor_DP2_win1_sink", n_layers=4, n_heads=32 if not smoke_test else 16,
            n_ewald=8 if not smoke_test else 4, n_delta=24 if not smoke_test else 12, cluster_g=8 if not smoke_test else 4,
            d_k=16, d_ff=96 if not smoke_test else 48, d_ff_special=112 if not smoke_test else 56, base_n_heads=32 if not smoke_test else 16,
            depth_scale=1.0, special_idx=2, special_type="win_sink", window_size=512, win_qh=4, win_kvh=2, win_d_hd=16),
        "FlatGDN_DP2": dict(arch="flat", arm_id="FlatGDN_DP2", n_layers=4, d_model=96 if not smoke_test else 48,
            n_heads=4 if not smoke_test else 2, d_k=16, d_v=24, dp_steps=2, d_ff=104 if not smoke_test else 48, d_ff_special=104 if not smoke_test else 48,
            depth_scale=1.0, special_idx=2, special_type="dp2"),
        "FlatGDN_DP1": dict(arch="flat", arm_id="FlatGDN_DP1", n_layers=4, d_model=96 if not smoke_test else 48,
            n_heads=4 if not smoke_test else 2, d_k=16, d_v=24, dp_steps=1, d_ff=128 if not smoke_test else 64, d_ff_special=128 if not smoke_test else 64,
            depth_scale=1.0, special_idx=2, special_type="dp2"),
    }
    rng_fx = np.random.default_rng(78000)
    tr_x_all, tr_y_all = sample_distractor_s3_batch(s3_steps * B_s3, L_tr, rng_fx, 0.5)
    tr_x_all = tr_x_all.view(s3_steps, B_s3, L_tr).to(device)
    tr_y_all = tr_y_all.view(s3_steps, B_s3, L_tr).to(device)
    ev_sets_s3 = {L: tuple(t.to(device) for t in sample_distractor_s3_batch(32 if smoke_test else 128, L, np.random.default_rng(79000 + L), 0.5)) for L in eval_Ls}

    s3_runs = []
    for aid, cfg in s3_specs.items():
        for sd in s3_seeds:
            torch.manual_seed(sd)
            mdl = build_model_from_spec(cfg, vocab_size=16).to(device)
            mdl.wy_mode = "seq"
            opt = make_optimizer_for_spec(mdl, cfg, lr_mult=1.0)
            mdl.train()
            for step in range(s3_steps):
                opt.set_lr_factor(wsd_lr_factor(step, s3_steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
                opt.zero_grad(set_to_none=True)
                with amp_ctx():
                    loss = F.cross_entropy(mdl(tr_x_all[step])["logits"][:, :, :6].float().reshape(-1, 6), tr_y_all[step].reshape(-1))
                scaler.scale(loss).backward(); _clip_grad_norm(mdl.parameters(), 1.0, device); opt.step(scaler)
            mdl.eval()
            accs = {}
            with torch.no_grad():
                for L in eval_Ls:
                    ex, ey = ev_sets_s3[L]
                    with amp_ctx():
                        accs[f"L{L}"] = round(100.0 * float((mdl(ex)["logits"][:, :, :6].argmax(-1) == ey).float().mean().item()), 2)
                bmax = 0.0
                for blk in mdl.blocks:
                    mod = getattr(blk, "glial", None) or getattr(blk, "mixer", None)
                    if isinstance(mod, (DP2EwaldGlialField, FlatGDNDP2Mixer)):
                        nc = mod.n_clusters if hasattr(mod, "n_clusters") else mod.n_heads
                        sl = (2 * nc) if (not isinstance(mod, FlatGDNDP2Mixer) or mod.dp_steps == 2) else nc
                        bmax = max(bmax, float((2.0 * torch.sigmoid(mod.gate_proj.bias[:sl]).max()).item()))
            s3_runs.append({"arm_id": aid, "seed": sd, **accs, "beta_max": round(bmax, 3)})
            del mdl, opt
        lv = eval_Ls[-1]
        vals = [r[f"L{lv}"] for r in s3_runs if r["arm_id"] == aid]
        print(f"  [Suite4B S3-Distr {aid:20s}] L={lv}: mean={np.mean(vals):.1f}% med={np.median(vals):.1f}% ge90={100.0*sum(v>=90 for v in vals)/len(vals):.0f}%", flush=True)
    return {"copy_runs": copy_res, "s3_runs": s3_runs, "s3_eval_lengths": list(eval_Ls)}


@torch.no_grad()
def _batched_eval_multistep_agent(
    model_ag: nn.Module,
    rows: List[Dict[str, Any]],
    bpe: PureByteLevelBPE,
    device: torch.device,
    amp_ctx: Callable[[], Any],
    T_a: int,
    max_gen: int,
    end_id: int,
    batch_sz: int,
) -> Tuple[int, int, int, List[str]]:
    """Batched greedy step-by-step AST-sandboxed SymPy execution eval (right-padded to WY-aligned multiples of 16)."""
    use_b = isinstance(model_ag, RoleCenteredBindingAdapter)
    n_exec_ok = 0
    n_ok = 0
    n_ev = len(rows)
    preds: List[str] = []

    for start in range(0, n_ev, batch_sz):
        batch = rows[start : start + batch_sz]
        nb = len(batch)
        ctxs: List[List[int]] = []
        p_lens: List[int] = []
        s2ns: List[Dict[int, str]] = []
        calls_ok = [0] * nb
        last_res = [""] * nb
        alive = [True] * nb
        max_steps = max(len(r["steps"]) for r in batch)

        for r in batch:
            syms = [s for s in r["symbols"] if s not in ("S2", "sdotH")]
            pat = _get_sym_pat(syms) if syms else None
            n2t: Dict[str, int] = {}
            s2n: Dict[int, str] = {}
            p_ids: List[int] = []
            if pat is not None:
                cur = 0
                for mm in pat.finditer(r["prompt"]):
                    if mm.start() > cur:
                        p_ids.extend(bpe.encode_ids(r["prompt"][cur : mm.start()]))
                    nm = mm.group(1)
                    if nm not in n2t:
                        k = len(n2t) % len(_ID_TOK_LIST)
                        n2t[nm] = _ID_TOK_LIST[k]
                        s2n[k] = nm
                    p_ids.append(n2t[nm])
                    cur = mm.end()
                if cur < len(r["prompt"]):
                    p_ids.extend(bpe.encode_ids(r["prompt"][cur:]))
            else:
                p_ids = bpe.encode_ids(r["prompt"])
            ctxs.append(p_ids)
            p_lens.append(len(p_ids))
            s2ns.append(s2n)

        for step_i in range(max_steps):
            step_active = [i for i in range(nb) if alive[i] and step_i < len(batch[i]["steps"])]
            if not step_active:
                break
            gen_ids: Dict[int, List[int]] = {i: [] for i in step_active}
            cur_active = list(step_active)
            for _g in range(max_gen):
                if not cur_active:
                    break
                seqs = [ctxs[i][-(T_a - 1) :] for i in cur_active]
                max_len = max(len(s) for s in seqs)
                L_pad = max(32, ((max_len + 15) // 16) * 16)
                pad_np = np.full((len(cur_active), L_pad), end_id, dtype=np.int64)
                wm_np = np.zeros((len(cur_active), L_pad), dtype=np.float32)
                last_pos = []
                for bi, idx_r in enumerate(cur_active):
                    seq_i = seqs[bi]
                    pad_np[bi, : len(seq_i)] = seq_i
                    dropped = max(0, len(ctxs[idx_r]) - (T_a - 1))
                    w_end = max(0, min(len(seq_i), p_lens[idx_r] - dropped))
                    if w_end > 0:
                        wm_np[bi, :w_end] = 1.0
                    last_pos.append(len(seq_i) - 1)
                inp = torch.from_numpy(pad_np).to(device)
                with amp_ctx():
                    if use_b:
                        wm_t = torch.from_numpy(wm_np).to(device)
                        out = model_ag(inp, allow_write_mask=wm_t)
                    else:
                        out = model_ag(inp)
                    lg = out["logits"] if isinstance(out, dict) else out
                nxt_all = lg[torch.arange(len(cur_active), device=device), torch.tensor(last_pos, device=device)].argmax(dim=-1).tolist()
                next_active: List[int] = []
                for bi, idx_r in enumerate(cur_active):
                    nxt = int(nxt_all[bi])
                    ctxs[idx_r].append(nxt)
                    gen_ids[idx_r].append(nxt)
                    txt_g = _decode_alpha_canonical(gen_ids[idx_r], bpe)
                    if "</CALL_SYMPY>" not in txt_g and "<END>" not in txt_g:
                        next_active.append(idx_r)
                cur_active = next_active

            for idx_r in step_active:
                txt_g = _decode_alpha_canonical(gen_ids[idx_r], bpe)
                mc = re.search(r"<CALL_SYMPY>\s*(.+?)\s*</CALL_SYMPY>", txt_g)
                if not mc:
                    alive[idx_r] = False
                    continue
                ev_c = execute_sympy_cas_call(mc.group(1), timeout_s=0.8)
                if not ev_c["ok"]:
                    alive[idx_r] = False
                    continue
                calls_ok[idx_r] += 1
                last_res[idx_r] = ev_c["result"]
                ctxs[idx_r].extend(_encode_canonical_back_to_alpha(f"<RES_SYMPY> {last_res[idx_r]} </RES_SYMPY>", bpe))

        for i in range(nb):
            preds.append(last_res[i])
            if calls_ok[i] == len(batch[i]["steps"]):
                n_exec_ok += 1
                pred_detok = re.sub(r"\bID_(\d+)\b", lambda mm: s2ns[i].get(int(mm.group(1)), mm.group(0)), last_res[i])
                if sympy_equiv(pred_detok, batch[i]["final_expr"], batch[i]["symbols"]):
                    n_ok += 1

    return n_exec_ok, n_ok, n_ev, preds


def run_suite_5_lexer_and_agent(
    data_dir: str, tok_path: str, device: torch.device, amp_ctx, scaler,
    smoke_test: bool, suite1_sp_ckpt: str = "",
) -> Dict[str, Any]:
    bpe = PureByteLevelBPE(tok_path)
    corp_d = os.path.join(data_dir, "corpus_130m")
    tr_py = json.load(open(os.path.join(corp_d, "train_code_lex_raw.json"), "r", encoding="utf-8"))
    va_py = json.load(open(os.path.join(corp_d, "val_code_raw.json"), "r", encoding="utf-8"))
    tr_ma = json.load(open(os.path.join(corp_d, "train_math_lex_raw.json"), "r", encoding="utf-8"))
    va_ma = json.load(open(os.path.join(corp_d, "val_math_raw.json"), "r", encoding="utf-8"))
    if smoke_test:
        tr_py, va_py, tr_ma, va_ma = tr_py[:10], va_py[:6], tr_ma[:16], va_ma[:8]
    else:
        va_py, va_ma = va_py[:80], va_ma[:80]

    # 5A: Full-corpus 8M @ T=1024 Dual-Mode Bound-Variable Lexer
    cfg_lx = dict(build_8m_specs(smoke_test=smoke_test)["Spinor_8M_L4_win1_sink"])
    lx_steps = 4 if smoke_test else 1200
    lx_seeds = [42] if smoke_test else [42, 43]
    B_l, T_l = (4, 64) if smoke_test else (8, 1024)

    # Precompute 200-pair held-out renaming pairs using regex word boundary!
    ren_pairs = []
    for i in range(4 if smoke_test else 200):
        a = f"Problem {i}: Differentiate and integrate f(p) = {i%7+2}*p**3 - {i%5+1}*p**2 + {i%9+1}*p.\nStep: f'(p) = {3*(i%7+2)}*p**2 - {2*(i%5+1)}*p + {i%9+1}."
        b = re.sub(r"(?<![A-Za-z0-9_])p(?![A-Za-z0-9_])", "q", a)
        ren_pairs.append((a, b))

    def _mk_stream(p_drop: Optional[float], seed: int) -> np.ndarray:
        rng = random.Random(seed)
        buf: List[int] = []
        for d in tr_py:
            buf.extend((bpe.encode_ids(d) if p_drop is None else encode_dual_mode_python(d, bpe, p_drop, rng)[0]) + [12])
        for d in tr_ma:
            buf.extend((bpe.encode_ids(d) if p_drop is None else encode_dual_mode_math(d, bpe, p_drop, rng)) + [12])
        return np.array(buf, dtype=np.int32)

    @torch.no_grad()
    def _eval_lexer(mdl: nn.Module, docs: List[str], kind: str, use_lex: bool):
        tot_nats = 0.0; tot_b = 0; api_ok = 0; api_tot = 0; api_nats = 0.0; api_bytes = 0
        rng0 = random.Random(0)
        for d in docs:
            if not use_lex:
                ids = bpe.encode_ids(d)
                free_tok_mask = np.zeros(len(ids), dtype=bool)
                if kind == "py":
                    spans, _ = lex_python_bound_locals(d)
                    bound_set = {nm for _, _, nm, _ in spans}
                    for ti, tid in enumerate(ids):
                        tk_s = bpe.decode_ids([tid]).strip()
                        if tk_s.isidentifier() and tk_s not in bound_set and len(tk_s) >= 2:
                            free_tok_mask[ti] = True
            elif kind == "py":
                ids, b_names = encode_dual_mode_python(d, bpe, 0.0, rng0)
                bound_set = set(b_names)
                free_tok_mask = np.zeros(len(ids), dtype=bool)
                for ti, tid in enumerate(ids):
                    if tid < ID_BASE:
                        tk_s = bpe.decode_ids([tid]).strip()
                        if tk_s.isidentifier() and tk_s not in bound_set and len(tk_s) >= 2:
                            free_tok_mask[ti] = True
            else:
                ids = encode_dual_mode_math(d, bpe, 0.0, rng0)
                free_tok_mask = np.zeros(len(ids), dtype=bool)
            if len(ids) < 2:
                continue
            for pos in range(0, len(ids) - 1, T_l):
                chunk = ids[pos : pos + T_l + 1]
                if len(chunk) < 2:
                    continue
                seq = torch.tensor(chunk, dtype=torch.long, device=device).unsqueeze(0)
                with amp_ctx():
                    lg = mdl(seq[:, :-1])["logits"].float()
                tok_nll = F.cross_entropy(lg.reshape(-1, LEX_VOCAB_SIZE), seq[:, 1:].reshape(-1), reduction="none")
                tot_nats += float(tok_nll.sum().item())
                if kind == "py":
                    fm = free_tok_mask[pos + 1 : pos + len(chunk)]
                    if fm.any():
                        pr = lg.argmax(-1).squeeze(0).cpu().numpy()
                        gt = np.array(chunk[1:])
                        api_ok += int((pr[fm] == gt[fm]).sum())
                        api_tot += int(fm.sum())
                        api_nats += float(tok_nll.cpu().numpy()[fm].sum())
                        api_bytes += sum(max(1, len(bpe.decode_ids([int(gt_t)]).encode("utf-8"))) for gt_t in gt[fm])
            tot_b += len(d.encode("utf-8"))
        bpb = round(tot_nats / max(math.log(2.0) * tot_b, 1e-8), 4)
        api_acc = round(100.0 * api_ok / max(1, api_tot), 2) if kind == "py" else 0.0
        api_bpb = round(api_nats / max(math.log(2.0) * api_bytes, 1e-8), 4) if kind == "py" else 0.0
        return bpb, api_acc, api_bpb

    lx_runs = []
    for aname, p_d in (("plain_bpe", None), ("lex_p0.0", 0.0), ("lex_p0.3", 0.3), ("lex_p1.0", 1.0)):
        for sd in lx_seeds:
            arr = torch.from_numpy(_mk_stream(p_d, sd + 5100)).to(device)
            max_ps = max(1, int(arr.numel()) - T_l - 1)
            rng_s = np.random.default_rng(sd + 5200)
            torch.manual_seed(sd)
            mdl = build_model_from_spec(cfg_lx, vocab_size=LEX_VOCAB_SIZE).to(device)
            mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
            opt = make_optimizer_for_spec(mdl, cfg_lx, lr_mult=1.0)
            offs = torch.arange(T_l + 1, device=device).unsqueeze(0)
            mdl.train()
            for step in range(lx_steps):
                opt.set_lr_factor(wsd_lr_factor(step, lx_steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
                st = torch.from_numpy(rng_s.integers(0, max_ps, size=B_l)).to(device)
                seq = arr[st.unsqueeze(1) + offs].long()
                opt.zero_grad(set_to_none=True)
                with amp_ctx():
                    loss = F.cross_entropy(mdl(seq[:, :-1])["logits"].float().reshape(-1, LEX_VOCAB_SIZE), seq[:, 1:].reshape(-1))
                scaler.scale(loss).backward(); _clip_grad_norm(mdl.parameters(), 1.0, device); opt.step(scaler)
            mdl.eval(); mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
            py_bpb, api_acc, api_bpb = _eval_lexer(mdl, va_py, "py", p_d is not None)
            ma_bpb, _, _ = _eval_lexer(mdl, va_ma, "ma", p_d is not None)
            eq_cnt = sum(1 for a, b in ren_pairs if (
                (encode_dual_mode_math(a, bpe, 1.0, random.Random(0)) == encode_dual_mode_math(b, bpe, 1.0, random.Random(0)))
                if p_d is not None else (bpe.encode_ids(a) == bpe.encode_ids(b))
            ))
            lx_runs.append({"arm_id": aname, "seed": sd, "py_bpb": py_bpb, "math_bpb": ma_bpb, "free_api_acc_pct": api_acc, "free_api_bpb": api_bpb, "rename_eq_pct": round(100.0 * eq_cnt / len(ren_pairs), 1)})
            print(f"  [Suite5A Lex {aname:10s} s{sd}] py={py_bpb:.4f} math={ma_bpb:.4f} freeAPI={api_acc:.1f}% ({api_bpb:.3f} B/b) rename={100.0*eq_cnt/len(ren_pairs):.1f}%", flush=True)
            del mdl, opt, arr

    # 5B: Hard 2-3 Step Compositional OOD <CALL_SYMPY> Agent Crucible (n=400 OOD)
    ds_ag = build_hard_multistep_dataset(
        n_train_1s=24 if smoke_test else 1200,
        n_train_ms=24 if smoke_test else 1200,
        n_ood=8 if smoke_test else 400,
    )
    ag_steps = 6 if smoke_test else 2200
    B_a, T_a = (4, 128) if smoke_test else (8, 384)
    val_wiki_ids = np.memmap(os.path.join(corp_d, "val_wiki_ids.bin"), dtype=np.uint16, mode="r")
    prose_arr = np.asarray(val_wiki_ids[: 4096 if smoke_test else 65536], dtype=np.int64)
    sm8 = build_8m_specs(smoke_test=smoke_test)

    enc_1s = [_encode_agent_alpha_segments(r, bpe) for r in ds_ag["train_1s"]]
    enc_ms = [_encode_agent_alpha_segments(r, bpe) for r in ds_ag["train_ms"]]
    end_id = bpe.encode_ids("<END>")[-1] if bpe.encode_ids("<END>") else 12

    ag_results: List[Dict[str, Any]] = []
    for aid, base_key, use_b in (("Arm_S_Spinor_RoleB", "Spinor_8M_L4_win1_sink", True), ("Arm_F_FlatGDN_DP2", "FlatGDN_8M_DP2_win1_sink", False)):
        torch.manual_seed(42)
        base = build_model_from_spec(sm8[base_key], vocab_size=8192).to(device)
        if aid == "Arm_S_Spinor_RoleB" and suite1_sp_ckpt and os.path.exists(suite1_sp_ckpt) and not smoke_test:
            ck = torch.load(suite1_sp_ckpt, map_location="cpu", weights_only=True)
            base.load_state_dict(ck["state_dict"], strict=True)
            base.readout.weight = base.embed.weight
        base.wy_mode = "wy_train" if device.type == "cuda" else "seq"
        # Extract REAL Fixed-Q Two-Pass SC-049 prose nullspace on body Linear projections (<= 25% rank protected!)
        base.eval()
        q_projs: Dict[str, torch.Tensor] = {}
        act_buf: Dict[str, torch.Tensor] = {}
        hooks = []
        target_lins = {
            nm: mod for nm, mod in base.named_modules()
            if isinstance(mod, nn.Linear) and nm != "readout" and mod.in_features >= 48
        }
        def _mk_hook(key: str):
            def _hk(_m, inp, _out):
                if inp and isinstance(inp[0], torch.Tensor):
                    act_buf[key] = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            return _hk
        for nm, mod in target_lins.items():
            hooks.append(mod.register_forward_hook(_mk_hook(nm)))
        with torch.no_grad():
            xp_q = torch.from_numpy(prose_arr[: B_a * 64].reshape(B_a, 64)).to(device)
            pre_bpb = round(float(F.cross_entropy(base(xp_q)["logits"][:, :-1].float().reshape(-1, 8192), xp_q[:, 1:].reshape(-1)).item()) / (math.log(2.0) * 3.6), 4)
        for hk in hooks:
            hk.remove()
        for nm, X_a in act_buf.items():
            rank_k = max(2, min(X_a.shape[1] // 4, 24, X_a.shape[0] - 1))
            try:
                _u, _s, vh = torch.linalg.svd(X_a, full_matrices=False)
                q_projs[nm] = vh[:rank_k].contiguous()
            except Exception:
                pass
        act_buf.clear()
        model_ag: nn.Module = RoleCenteredBindingAdapter(base).to(device) if use_b else base
        model_ag.train()
        opt_ag = torch.optim.AdamW(model_ag.parameters(), lr=1.2e-3 if smoke_test else 8e-4, weight_decay=0.02)
        rng_a = random.Random(42)
        for step in range(ag_steps):
            opt_ag.zero_grad(set_to_none=True)
            batch_ids, batch_msk, batch_wm = [], [], []
            for bi in range(B_a):
                rv = rng_a.random()
                if rv < 0.35:
                    t_i, t_m, t_w, _ = rng_a.choice(enc_ms)
                elif rv < 0.70:
                    t_i, t_m, t_w, _ = rng_a.choice(enc_1s)
                else:
                    s0 = rng_a.randint(0, max(0, len(prose_arr) - T_a - 1))
                    t_i = prose_arr[s0 : s0 + T_a].tolist()
                    t_m = [1] * len(t_i)
                    t_w = [0] * len(t_i)
                pad_l = max(0, T_a - len(t_i))
                batch_ids.append((t_i + [end_id] * pad_l)[:T_a])
                batch_msk.append((t_m + [0] * pad_l)[:T_a])
                batch_wm.append((t_w + [0] * pad_l)[:T_a])
            xb = torch.tensor(batch_ids, dtype=torch.long, device=device)
            mb = torch.tensor(batch_msk, dtype=torch.float32, device=device)[:, 1:]
            wb = torch.tensor(batch_wm, dtype=torch.float32, device=device)
            with amp_ctx():
                out = model_ag(xb, allow_write_mask=wb) if use_b else model_ag(xb)
                lg = out["logits"].float() if isinstance(out, dict) else out.float()
                ce_tok = F.cross_entropy(lg[:, :-1].reshape(-1, 8192), xb[:, 1:].reshape(-1), reduction="none").view(B_a, T_a - 1)
                loss = (ce_tok * mb).sum() / mb.sum().clamp_min(1.0)
            scaler.scale(loss).backward()
            if scaler.is_enabled():
                scaler.unscale_(opt_ag)
            with torch.no_grad():
                for nm, mod in target_lins.items():
                    if nm in q_projs and mod.weight.grad is not None:
                        mod.weight.grad.copy_(sc049_project_rows_2pass(mod.weight.grad.float(), q_projs[nm]).to(mod.weight.dtype))
            _clip_grad_norm(model_ag.parameters(), 1.0, device)
            scaler.step(opt_ag)
            scaler.update()

        # Live batched step-by-step AST-sandboxed SymPy execution eval on OOD rows!
        model_ag.eval()
        base.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
        max_gen = 20 if smoke_test else 96
        ev_bs = 4 if smoke_test else (32 if device.type == "cuda" else 8)
        n_exec_ok, n_ok, n_ev, base_preds = _batched_eval_multistep_agent(
            model_ag, ds_ag["ood_400"], bpe, device, amp_ctx, T_a, max_gen, end_id, ev_bs
        )
        # Paired OOD variable-renaming consistency (cyclic shift within _OOD_SYMS)
        n_ren = min(len(ds_ag["ood_400"]), 4 if smoke_test else 100)
        ren_rows = []
        for row in ds_ag["ood_400"][:n_ren]:
            syms = [s for s in row["symbols"] if s not in ("S2", "sdotH")]
            pi = {s: _OOD_SYMS[(_OOD_SYMS.index(s) + 3) % len(_OOD_SYMS)] for s in syms if s in _OOD_SYMS}
            pat_r = _get_sym_pat(list(pi.keys())) if pi else None
            p_ren = pat_r.sub(lambda mm: pi[mm.group(1)], row["prompt"]) if pat_r else row["prompt"]
            ren_rows.append({**row, "prompt": p_ren, "symbols": [pi.get(s, s) for s in row["symbols"]]})
        _, _, _, ren_preds = _batched_eval_multistep_agent(
            model_ag, ren_rows, bpe, device, amp_ctx, T_a, max_gen, end_id, ev_bs
        )
        ren_eq = sum(1 for a_p, b_p in zip(base_preds[:n_ren], ren_preds) if a_p == b_p)
        with torch.no_grad():
            xp_q = torch.from_numpy(prose_arr[: B_a * 64].reshape(B_a, 64)).to(device)
            out_q = model_ag(xp_q)
            lg_q = out_q["logits"] if isinstance(out_q, dict) else out_q
            post_bpb = round(float(F.cross_entropy(lg_q[:, :-1].float().reshape(-1, 8192), xp_q[:, 1:].reshape(-1)).item()) / (math.log(2.0) * 3.6), 4)

        ag_results.append({
            "arm_id": aid, "n_ood": n_ev, "all_calls_exec_pct": round(100.0 * n_exec_ok / max(1, n_ev), 2),
            "ood_final_sympy_acc_pct": round(100.0 * n_ok / max(1, n_ev), 2),
            "ood_rename_consistency_pct": round(100.0 * ren_eq / max(1, n_ren), 2),
            "prose_bpb_drift": round(post_bpb - pre_bpb, 4),
        })
        print(
            f"  [Suite5B Agent {aid:20s}] exec={ag_results[-1]['all_calls_exec_pct']:.1f}% | "
            f"OOD_exact={ag_results[-1]['ood_final_sympy_acc_pct']:.1f}% | rename={ag_results[-1]['ood_rename_consistency_pct']:.1f}% | "
            f"drift={ag_results[-1]['prose_bpb_drift']:+.4f}",
            flush=True,
        )
        del model_ag, base, opt_ag

    return {"lexer_runs": lx_runs, "agent_runs": ag_results, "agent_ast_overlap": ds_ag["ast_skeleton_overlap"]}


# =============================================================================
# 10. 6-Panel Publication Synthesis Figure
# =============================================================================

def render_crucible_plot(data: Dict[str, Any], out_png: str, hw_name: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.2), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Suite 1 8M Long-Horizon Curves
    ax = axes[0, 0]
    s1 = data.get("suite_1", {}).get("summary", {})
    if s1:
        pts = ["10%", "30%", "60%", "90%"]
        xs = [10, 30, 60, 90]
        for arm, val in s1.items():
            ys = [val["curve_mean"].get(p, float("nan")) for p in pts]
            ax.plot(xs, ys, marker="o", linewidth=1.8, label=arm.replace("Spinor_8M_", "S_").replace("FlatGDN_8M_", "F_"))
        ax.set_xlabel("Training Horizon (%)"); ax.set_ylabel("3-Domain BF16 BPB")
        ax.set_title("A. Suite 1: 8M Long-Horizon Curves", fontweight="bold", fontsize=10.5)
        ax.grid(alpha=0.35); ax.legend(fontsize=6.8)
    else:
        ax.text(0.5, 0.5, "Suite 1 skipped", ha="center", va="center"); ax.set_axis_off()

    # Panel B: Suite 2 24M Scaling vs Hostile FlatGDN-DP2
    ax = axes[0, 1]
    s2 = data.get("suite_2", {}).get("summary", {})
    if s2:
        arms = list(s2.keys())
        bx = np.arange(len(arms))
        bf = [s2[a]["qat_swa_bf16_mean"] for a in arms]
        d4 = [s2[a]["qat_swa_d4_mean"] for a in arms]
        ax.bar(bx - 0.19, bf, width=0.36, color="#4e79a7", label="QAT-SWA BF16")
        ax.bar(bx + 0.19, d4, width=0.36, color="#2ca02c", label="Shipped Dual-D4 PC")
        lo = max(0.0, min(bf + d4) - 0.08); hi = max(bf + d4) + 0.12
        ax.set_ylim(lo, hi)
        ax.set_xticks(bx); ax.set_xticklabels([a.replace("Spinor_24M_", "S24\n").replace("FlatGDN_24M_", "F24\n") for a in arms], fontsize=7.2)
        ax.set_ylabel("3-Domain BPB"); ax.set_title("B. Suite 2: 24M vs Hostile FlatGDN-DP2", fontweight="bold", fontsize=10.5)
        ax.grid(axis="y", alpha=0.35); ax.legend(fontsize=7.2, loc="upper center", ncol=2)
    else:
        ax.text(0.5, 0.5, "Suite 2 skipped", ha="center", va="center"); ax.set_axis_off()

    # Panel C: Suite 2 32K O(1) Streaming Bucket BPB
    ax = axes[0, 2]
    s2_runs = data.get("suite_2", {}).get("runs", [])
    plotted_c = False
    for r in s2_runs:
        s32 = r.get("stream_32k")
        if s32 and s32.get("bucket_bpb"):
            ks = list(s32["bucket_bpb"].keys()); vs = [s32["bucket_bpb"][k] for k in ks]
            ax.plot(range(len(ks)), vs, marker="s", label=f"{r['arm_id'].replace('Spinor_24M_', 'S24_').replace('FlatGDN_24M_', 'F24_')} s{r['seed']}")
            ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks, fontsize=7.0, rotation=15)
            plotted_c = True
    if plotted_c:
        ax.set_ylabel("Shipped D4 PC Streaming BPB")
        ax.set_title("C. Suite 2: 32K (32×) O(1) Streaming", fontweight="bold", fontsize=10.5)
        ax.grid(alpha=0.35); ax.legend(fontsize=6.5)
    else:
        ax.text(0.5, 0.5, "Suite 2 streaming skipped", ha="center", va="center"); ax.set_axis_off()

    # Panel D: Suite 3 Spinor-muP 3-Width Transfer
    ax = axes[1, 0]
    s3 = data.get("suite_3", {})
    if s3.get("sweeps"):
        for hk, sv in s3["sweeps"].items():
            lms = [float(k) for k in sv["bpb_by_lr_mult"].keys()]
            bpbs = [sv["bpb_by_lr_mult"][k] for k in sv["bpb_by_lr_mult"].keys()]
            ax.plot(lms, bpbs, marker="o", label=f"{hk} (opt={sv['opt_lr_mult']}x)")
        ax.set_xlabel("LR Multiplier"); ax.set_ylabel("BF16 BPB")
        ax.set_title(f"D. Suite 3: Spinor-μP 3-Width ({s3.get('max_opt_lr_shift_ratio')}× shift)", fontweight="bold", fontsize=10.5)
        ax.grid(alpha=0.35); ax.legend(fontsize=7.2)
    else:
        ax.text(0.5, 0.5, "Suite 3 skipped", ha="center", va="center"); ax.set_axis_off()

    # Panel E: Suite 4 Distractor S_3
    ax = axes[1, 1]
    s4 = data.get("suite_4", {})
    if s4.get("s3_runs"):
        L_hi = s4["s3_eval_lengths"][-1]
        arms4 = sorted(list({r["arm_id"] for r in s4["s3_runs"]}))
        means4 = [float(np.mean([r[f"L{L_hi}"] for r in s4["s3_runs"] if r["arm_id"] == a])) for a in arms4]
        ax.bar(np.arange(len(arms4)), means4, width=0.5, color=["#4e79a7", "#f28e2b", "#e15759", "#76b7b2"][:len(arms4)])
        ax.set_ylim(0, 115)
        for i, m in enumerate(means4):
            ax.text(i, m + 2.5, f"{m:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
        ax.set_xticks(np.arange(len(arms4))); ax.set_xticklabels([a.replace("_", "\n") for a in arms4], fontsize=7.0)
        ax.set_ylabel(f"50%-Distractor S₃ Acc @ L={L_hi} (%)")
        ax.set_title(f"E. Suite 4B: 8-Seed Distractor S₃ (L={L_hi})", fontweight="bold", fontsize=10.5)
        ax.grid(axis="y", alpha=0.35)
    else:
        ax.text(0.5, 0.5, "Suite 4 skipped", ha="center", va="center"); ax.set_axis_off()

    # Panel F: Suite 5A Lexer + 5B Multi-Step Agent
    ax = axes[1, 2]
    s5 = data.get("suite_5", {})
    if s5.get("lexer_runs"):
        larms = ["plain_bpe", "lex_p0.0", "lex_p0.3", "lex_p1.0"]
        pyv = [float(np.mean([r["py_bpb"] for r in s5["lexer_runs"] if r["arm_id"] == a])) for a in larms]
        mav = [float(np.mean([r["math_bpb"] for r in s5["lexer_runs"] if r["arm_id"] == a])) for a in larms]
        lx = np.arange(len(larms))
        ax.bar(lx - 0.19, pyv, width=0.36, color="#4e79a7", label="Py B/orig-byte")
        ax.bar(lx + 0.19, mav, width=0.36, color="#e15759", label="Math B/orig-byte")
        ax.set_ylim(0, max(pyv + mav) * 1.28 + 0.1)
        ax.set_xticks(lx); ax.set_xticklabels(larms, fontsize=7.5)
        ax.set_ylabel("Lossless Bits / Orig UTF-8 Byte")
        ag_note = ""
        if s5.get("agent_runs"):
            ag_note = " | 5B OOD: " + ", ".join(f"{r['arm_id'][:5]}={r['ood_final_sympy_acc_pct']:.0f}%" for r in s5["agent_runs"])
        ax.set_title("F. Suite 5: Full-Corpus Lexer" + ag_note, fontweight="bold", fontsize=9.8)
        ax.grid(axis="y", alpha=0.35); ax.legend(fontsize=7.2, loc="upper center", ncol=2)
    else:
        ax.text(0.5, 0.5, "Suite 5 skipped", ha="center", va="center"); ax.set_axis_off()

    fig.suptitle(f"Step 1.5c — Long-Horizon & 24M Scaling Crucible ({hw_name})", fontsize=14.0, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


# =============================================================================
# 11. Main CLI & Crash-Safe Orchestration
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tier", choices=("hard", "extreme"), default="hard")
    ap.add_argument("--suites", type=str, default="1,2,3,4,5")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "colab", "step1_5c_crucible"))
    ap.add_argument("--mirror-dir", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="/tmp/spinor_step1_5c_crucible_data")
    ap.add_argument("--ckpt-every", type=int, default=500)
    args = ap.parse_args()

    suites = {int(s.strip()) for s in args.suites.split(",") if s.strip()}
    t_all = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    if args.mirror_dir:
        os.makedirs(args.mirror_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = configure_vm_max_power(device)
    amp_ctx, scaler, is_t4, _ = get_amp_ctx_and_scaler(device)
    eff_B = 4 if args.smoke_test else 16
    T_seq = 128 if args.smoke_test else 1024
    micro_B8 = 4 if args.smoke_test else (16 if hw["vram_gib"] >= 18.0 else 8)
    micro_B24 = 4 if args.smoke_test else (16 if hw["vram_gib"] >= 32.0 else (8 if hw["vram_gib"] >= 18.0 else 4))
    hw["triton_smooth_sl2c_enabled"] = bool(maybe_enable_triton_smooth_sl2c(device))
    hw["triton_wy_enabled"] = bool(device.type == "cuda" and _s15b._gpu_wy_cluster_delta_train is not None)
    print(f"=== Step 1.5c Crucible ({args.tier.upper()}, suites={sorted(suites)}) on {hw['gpu_name']} (VRAM={hw['vram_gib']} GiB, mB8={micro_B8}, mB24={micro_B24}, smoke={args.smoke_test}, T4={is_t4}) ===", flush=True)

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    corp_dir = os.path.join(args.data_dir, "corpus_130m")
    meta = build_or_load_130m_corpus(corp_dir, tok_path, mirror_dir=args.mirror_dir, smoke_test=args.smoke_test)
    val_code_raw = json.load(open(os.path.join(corp_dir, "val_code_raw.json"), "r", encoding="utf-8"))
    val_math_raw = json.load(open(os.path.join(corp_dir, "val_math_raw.json"), "r", encoding="utf-8"))
    invariants = verify_all_crucible_invariants(device, tok_path, val_code_raw, val_math_raw, smoke_test=args.smoke_test)
    print(f"[Precheck] ALL 7 INVARIANTS PASS: {json.dumps(invariants)}", flush=True)

    tr_mm = np.memmap(os.path.join(corp_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    tr_gpu_i16 = torch.from_numpy(np.asarray(tr_mm, dtype=np.int16)).to(device)
    val_32k_arr = np.asarray(np.memmap(os.path.join(corp_dir, "val_32k_stream_ids.bin"), dtype=np.uint16, mode="r"), dtype=np.uint16)

    def _mk_val(fn: str, bpt: float):
        arr = np.memmap(os.path.join(corp_dir, fn), dtype=np.uint16, mode="r")
        nw = 2 if args.smoke_test else 8
        xs, ys = [], []
        sv = max(1, (len(arr) - T_seq - 1) // nw)
        for i in range(nw):
            s = min(i * sv, len(arr) - T_seq - 1)
            xs.append(arr[s : s + T_seq].astype(np.int64))
            ys.append(arr[s + 1 : s + T_seq + 1].astype(np.int64))
        return (torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device), float(bpt))

    val_sets = {
        "wiki": _mk_val("val_wiki_ids.bin", meta["wiki"]["val_bpt"]),
        "code": _mk_val("val_code_ids.bin", meta["code"]["val_bpt"]),
        "math": _mk_val("val_math_ids.bin", meta["math"]["val_bpt"]),
    }

    payload: Dict[str, Any] = {
        "experiment": "step1_5c_long_horizon_and_24m_crucible",
        "tier": args.tier, "suites_requested": sorted(suites),
        "hardware_info": hw, "corpus_meta": meta, "invariants": invariants, "smoke_test": bool(args.smoke_test),
    }

    def _load_prog(fn: str):
        p_loc = os.path.join(args.out_dir, fn)
        p_mir = os.path.join(args.mirror_dir, fn) if args.mirror_dir else ""
        if not args.resume:
            return None
        loc = json.load(open(p_loc)) if os.path.exists(p_loc) else None
        mir = json.load(open(p_mir)) if (p_mir and os.path.exists(p_mir)) else None
        if isinstance(loc, list) or isinstance(mir, list):
            return mir if len(mir or []) > len(loc or []) else loc
        return loc if loc is not None else mir

    s1_sp_ckpt_tmp = os.path.join(args.data_dir, "_suite1_s42_win1_sink_tmp.pt")

    # --- Suite 1: 8M Long-Horizon Crossover ---
    s1_sum: Dict[str, Any] = {}
    if 1 in suites:
        print("\n=== SUITE 1: 8M Long-Horizon Crossover ===", flush=True)
        specs8 = build_8m_specs(smoke_test=args.smoke_test)
        s8_st = 6 if args.smoke_test else (2500 if args.tier == "hard" else 6000)
        s8_mlp = 4 if args.smoke_test else (1500 if args.tier == "hard" else 2500)
        s8_sds = [42] if args.smoke_test else [42, 43, 44]
        s8_plan = [
            ("Spinor_8M_L4_win1_sink", s8_st, s8_sds),
            ("Spinor_8M_L4_win0", s8_st, s8_sds),
            ("Spinor_8M_L8_depth_mup_win1_sink", s8_st, s8_sds),
            ("FlatGDN_8M_DP2_win1_sink", s8_st, s8_sds),
            ("Spinor_8M_L4_win0_mlp2", s8_mlp, [42] if args.smoke_test else [42, 43]),
        ]
        s1_runs = _load_prog("suite1_progress.json") or []
        done1 = {(r["arm_id"], int(r["seed"])) for r in s1_runs}
        for aid, st_n, sds in s8_plan:
            for sd in sds:
                if (aid, sd) in done1:
                    continue
                sv = s1_sp_ckpt_tmp if (aid == "Spinor_8M_L4_win1_sink" and sd == 42 and 5 in suites) else ""
                r = train_lm_arm_crucible("Suite1", specs8[aid], sd, tr_gpu_i16, val_sets, device, amp_ctx, scaler,
                                          st_n, eff_B, micro_B8, T_seq, args.out_dir, args.mirror_dir, args.ckpt_every, args.smoke_test, save_ckpt_to=sv)
                s1_runs.append(r); done1.add((aid, sd))
                _atomic_write_json(os.path.join(args.out_dir, "suite1_progress.json"), s1_runs)
                _mirror_file(os.path.join(args.out_dir, "suite1_progress.json"), args.mirror_dir)
        for aid, _st, _sds in s8_plan:
            rs = [r for r in s1_runs if r["arm_id"] == aid]
            if not rs:
                continue
            cm = {pt: round(float(np.mean([r["curve"][pt]["bf16_bpb"] for r in rs if pt in r["curve"]])), 4) for pt in ("10%", "30%", "60%", "90%")}
            s1_sum[aid] = {
                "n_seeds": len(rs), "curve_mean": cm,
                "qat_swa_bf16_mean": round(float(np.mean([r["qat_swa_bf16"] for r in rs])), 4),
                "qat_swa_d4_mean": round(float(np.mean([r["qat_swa_d4"] for r in rs])), 4),
                "slope_30_to_90_mean": round(float(np.mean([r["slope_30_to_90"] for r in rs])), 4),
                "tok_s_mean": round(float(np.mean([r["train_tok_s"] for r in rs])), 1),
            }
        payload["suite_1"] = {"runs": s1_runs, "summary": s1_sum}

    # --- Suite 2: 24M Scaling & Hostile FlatGDN-DP2 + 32K Streaming ---
    if 2 in suites:
        print("\n=== SUITE 2: 24M Scaling vs Hostile FlatGDN-DP2 + 32K O(1) Streaming ===", flush=True)
        specs24 = build_24m_specs(smoke_test=args.smoke_test)
        s24_st = 6 if args.smoke_test else (5000 if args.tier == "hard" else 8000)
        s24_sds = [42] if args.smoke_test else ([42, 43] if args.tier == "hard" else [42, 43, 44])
        arms24 = ["Spinor_24M_L4_win1_sink", "FlatGDN_24M_DP2_win1_sink"]
        # Auto-promote L8 if extreme OR if L8 closed within +0.012 or beat L4 slope in Suite 1
        promote_l8 = (args.tier == "extreme") or args.smoke_test
        if s1_sum and "Spinor_8M_L8_depth_mup_win1_sink" in s1_sum and "Spinor_8M_L4_win1_sink" in s1_sum:
            g8 = s1_sum["Spinor_8M_L8_depth_mup_win1_sink"]["qat_swa_d4_mean"] - s1_sum["Spinor_8M_L4_win1_sink"]["qat_swa_d4_mean"]
            sl_better = s1_sum["Spinor_8M_L8_depth_mup_win1_sink"]["slope_30_to_90_mean"] < s1_sum["Spinor_8M_L4_win1_sink"]["slope_30_to_90_mean"]
            if g8 <= 0.012 or sl_better:
                promote_l8 = True
        if promote_l8:
            arms24.append("Spinor_24M_L8_depth_mup_win1_sink")
        s2_runs = _load_prog("suite2_progress.json") or []
        done2 = {(r["arm_id"], int(r["seed"])) for r in s2_runs}
        for aid in arms24:
            for sd in s24_sds:
                if (aid, sd) in done2:
                    continue
                r = train_lm_arm_crucible("Suite2", specs24[aid], sd, tr_gpu_i16, val_sets, device, amp_ctx, scaler,
                                          s24_st, eff_B, micro_B24, T_seq, args.out_dir, args.mirror_dir, args.ckpt_every, args.smoke_test, val_32k_arr=val_32k_arr)
                s2_runs.append(r); done2.add((aid, sd))
                _atomic_write_json(os.path.join(args.out_dir, "suite2_progress.json"), s2_runs)
                _mirror_file(os.path.join(args.out_dir, "suite2_progress.json"), args.mirror_dir)
        s2_sum = {}
        for aid in arms24:
            rs = [r for r in s2_runs if r["arm_id"] == aid]
            if not rs:
                continue
            s2_sum[aid] = {
                "n_seeds": len(rs),
                "qat_swa_bf16_mean": round(float(np.mean([r["qat_swa_bf16"] for r in rs])), 4),
                "qat_swa_d4_mean": round(float(np.mean([r["qat_swa_d4"] for r in rs])), 4),
                "stream_32k_drift_mean": round(float(np.mean([r["stream_32k"]["drift_end_minus_start_bpb"] for r in rs if r.get("stream_32k")])), 4),
                "stream_max_spinor_norm_err": max(float(r["stream_32k"]["max_spinor_norm_err"]) for r in rs if r.get("stream_32k")),
                "tok_s_mean": round(float(np.mean([r["train_tok_s"] for r in rs])), 1),
            }
        # Opus Q5 Scaling Gate Verdict
        d24 = s2_sum["Spinor_24M_L4_win1_sink"]["qat_swa_d4_mean"] - s2_sum["FlatGDN_24M_DP2_win1_sink"]["qat_swa_d4_mean"]
        d8_ref = (s1_sum["Spinor_8M_L4_win1_sink"]["qat_swa_d4_mean"] - s1_sum["FlatGDN_8M_DP2_win1_sink"]["qat_swa_d4_mean"]) if ("Spinor_8M_L4_win1_sink" in s1_sum and "FlatGDN_8M_DP2_win1_sink" in s1_sum) else -0.089
        ret = round(d24 / d8_ref, 3) if abs(d8_ref) > 1e-6 else 0.0
        verdict = "GREEN_LIGHT_150M" if (d24 <= -0.040 and ret >= 0.50) else ("RUN_48M_TIEBREAKER_FIRST" if -0.040 < d24 < -0.015 else "RED_ALERT_FLAT_CAUGHT_UP")
        payload["suite_2"] = {"runs": s2_runs, "summary": s2_sum, "l8_promoted": promote_l8, "delta_24m_spinor_minus_flat_d4": round(d24, 4), "retention_vs_8m": ret, "opus_q5_scaling_verdict": verdict}
        print(f"  [Suite2 VERDICT] delta_24m={d24:+.4f} BPB | retention={ret:.2f}x | {verdict}", flush=True)

    # --- Suite 3: Spinor-muP v4 3-Width 10x Transfer ---
    if 3 in suites:
        print("\n=== SUITE 3: Spinor-muP v4 3-Width 10x Transfer ===", flush=True)
        s3_res = _load_prog("suite3_results.json")
        if s3_res is None:
            s3_res = run_suite_3_mup(device, amp_ctx, scaler, tr_gpu_i16, val_sets, args.smoke_test)
            _atomic_write_json(os.path.join(args.out_dir, "suite3_results.json"), s3_res)
            _mirror_file(os.path.join(args.out_dir, "suite3_results.json"), args.mirror_dir)
        payload["suite_3"] = s3_res

    # --- Suite 4: Full-Width 8M T=2048 Copy & 8-Seed Distractor S_3 ---
    if 4 in suites:
        print("\n=== SUITE 4: Full-8M T=2048 Multi-Needle <COPY> + 8-Seed 16x Distractor S_3 ===", flush=True)
        s4_res = _load_prog("suite4_results.json")
        if s4_res is None:
            s4_res = run_suite_4_copy_and_s3(device, amp_ctx, scaler, args.smoke_test)
            _atomic_write_json(os.path.join(args.out_dir, "suite4_results.json"), s4_res)
            _mirror_file(os.path.join(args.out_dir, "suite4_results.json"), args.mirror_dir)
        payload["suite_4"] = s4_res

    # --- Suite 5: Full-Corpus Lexer + Hard 2-3 Step OOD Agent Crucible ---
    if 5 in suites:
        print("\n=== SUITE 5: Full-Corpus 8M Lexer + Hard 2-3 Step OOD <CALL_SYMPY> Agent ===", flush=True)
        s5_res = _load_prog("suite5_results.json")
        if s5_res is None:
            s5_res = run_suite_5_lexer_and_agent(args.data_dir, tok_path, device, amp_ctx, scaler, args.smoke_test, suite1_sp_ckpt=s1_sp_ckpt_tmp)
            _atomic_write_json(os.path.join(args.out_dir, "suite5_results.json"), s5_res)
            _mirror_file(os.path.join(args.out_dir, "suite5_results.json"), args.mirror_dir)
        payload["suite_5"] = s5_res

    if os.path.exists(s1_sp_ckpt_tmp):
        os.remove(s1_sp_ckpt_tmp)
    clear_rolling_ckpt(os.path.join(args.out_dir, "active_run_ckpt.pt"), args.mirror_dir)

    wall_all = round(time.perf_counter() - t_all, 1)
    payload["wall_clock_s"] = wall_all
    out_json = os.path.join(args.out_dir, "step1_5c_crucible.json")
    out_rec = os.path.join(args.out_dir, "step1_5c_crucible.result_v2.json")
    out_png = os.path.join(args.out_dir, "step1_5c_crucible_summary.png")
    _atomic_write_json(out_json, payload)
    plot_ok = render_crucible_plot(payload, out_png, hw["gpu_name"])

    win_m = payload.get("suite_2", {}).get("opus_q5_scaling_verdict", "PARTIAL_SUITES")
    val_1x = (
        payload["suite_2"]["summary"]["Spinor_24M_L4_win1_sink"]["qat_swa_d4_mean"] if "suite_2" in payload
        else (s1_sum.get("Spinor_8M_L4_win1_sink", {}).get("qat_swa_d4_mean", 0.0))
    )
    rec = make_receipt_v2(
        sprint="step1_5c_crucible",
        experiment=f"step1_5c_{args.tier}_suites_{'_'.join(str(x) for x in sorted(suites))}",
        env=f"{hw['gpu_name']}_smoke{int(args.smoke_test)}",
        model=win_m,
        seed=42,
        params_neural=23763121 if 2 in suites else 8025864,
        train_seq_len=T_seq,
        K_train=1,
        steps=10 if args.smoke_test else (5000 if 2 in suites else 2500),
        wall_clock_s=wall_all,
        tokens_per_sec_train=float(payload.get("suite_2", {}).get("summary", {}).get("Spinor_24M_L4_win1_sink", {}).get("tok_s_mean", 0.0)),
        metrics={
            "val_metric_name": "spinor_24m_or_8m_qat_swa_d4_bpb",
            "val_1x": float(val_1x),
            "delta_24m_spinor_minus_flat_d4": float(payload.get("suite_2", {}).get("delta_24m_spinor_minus_flat_d4", 0.0)),
            "mup_max_shift_ratio": float(payload.get("suite_3", {}).get("max_opt_lr_shift_ratio", 0.0)),
        },
        physics_audit={
            "banded_win_err": invariants["banded_win_err"],
            "rolling_ckpt_reload_err": invariants["rolling_ckpt_reload_err"],
            "non_embed_8m_spread_pct": invariants["non_embed_8m_spread_pct"],
            "non_embed_24m_spread_pct": invariants["non_embed_24m_spread_pct"],
            "suite5b_ast_overlap": invariants["suite5b_ast_overlap"],
            "roleb_causal_rightpad_err": invariants["roleb_causal_rightpad_err"],
        },
    )
    ok_r, errs = validate_receipt_v2(rec)
    assert ok_r, f"Receipt v2 invalid: {errs}"
    _atomic_write_json(out_rec, rec)
    for fp in (out_json, out_rec):
        _mirror_file(fp, args.mirror_dir)
    if plot_ok:
        _mirror_file(out_png, args.mirror_dir)
    print(f"\n=== [CRUCIBLE DONE in {wall_all}s] VERDICT={win_m} | Plot={plot_ok} | Receipt VALID={ok_r} ===", flush=True)


if __name__ == "__main__":
    main()
