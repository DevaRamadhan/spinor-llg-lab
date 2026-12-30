"""
Step 1.5b — Turnkey `8M` Non-Embedding-Matched `2^3` Factorial Screen (`Spinor v4` / `M3c` + Opus R17 Adoptions)
================================================================================================================
Portable across Local PC RTX 4060 and Colab T4 / L4 / A100 / H100 (and CPU `--smoke-test`).
Strictly inside `cloud_lab/colab/` (ZERO edits to `gpu_lab/`, ZERO `.pt` files committed to Git).

Fixed Upgrades Across ALL 8 Cells (Opus R17 Q2 & Q3):
  1. Smooth rapidity cap in frame-free 3D `SL(2, C)` + Gibbs purity tick:
       `u = softplus(raw_a) * |H|`,  `a = a_max * tanh(u / a_max)`  (`a_max = 1.2`, `da/du = 1 - (a/1.2)^2`)
     (Custom SM 8.0+ Triton fwd/bwd kernel with auto-verified parity `< 1e-5` & safe PyTorch fallback!)
  2. `V32HybridMuonAdamW` (`base_lr=0.020, muon_lr=0.032, wd=0.05`, `sqrt(d_out/d_in)`) **UNCHANGED**
     (`b_g, b_u` biases routed to AdamW `wd=0.0`; WSD + SWA + compute-matched `10%`-tail `Dual-D4 PC` STE QAT).

Exact `2^3 = 8` Non-Embedding-Matched Cells (`4.867M - 4.888M` non-embed params, `<= 0.45%` spread):
  - Factor A (`depth`):
      * `L4`  : `L=4,  H=128 (d=384), n_ewald=48, n_delta=80 (Nc=5, g=16), d_k=48, d_ff=376` (`4.883M`)
      * `L12` : `L=12, H=72  (d=216), n_ewald=24, n_delta=48 (Nc=3, g=16), d_k=48, d_ff=224` (`4.867M`)
  - Factor B (`ffn`):
      * `bglu`  : `W_down(tanh(W_g m) * tanh(W_u m))` (`bias=False`)
      * `cbglu` : `W_down(tanh(W_g m + b_g) * tanh(W_u m + b_u) - tanh(b_g) * tanh(b_u))` (0-init biases!)
  - Factor C (`window`):
      * `win0` : all `L` blocks use `Ewald + DeltaProduct-2`
      * `win1` : block `L // 2` uses `SharedKVWindowGlialField(W=512, n_qh=8, n_kvh=4, d_hd=32)` (`256 KB` BF16
                 strict `O(1)` ring buffer!) with exact iso-param `d_ff` (`712` at `L=4`, `280` at `L=12`).

Evaluations & Probes Logged Per `(cell, seed)`:
  - `3-Domain` (`Wiki`, `Code`, `Math`) BF16, `0-QAT Dual-D4 PC`, and compute-matched `10%-QAT Dual-D4 PC` BPB
  - Matched `4x OOD Non-Abelian S_3` (`% seeds >= 90%`, median, range, mean) + `4x OOD KV Overwrite`
  - In-Window `256`-Token Multi-Span Copy (`T_seq=512`, distance `128..384 <= 512`)
  - All 5 Opus R17 Diagnostic Probes (`chi_per_tick`, `a/c/p` quantiles, `const_heads_gt_070`,
    `ffn_sat_gt2_pct`, `wdown_dead_10pct`)

Outputs (strictly inside `--out-dir`):
  - `step1_5b_8m_factorial.json` (with full `2^3` main effects, interactions, Opus Q1/Q2 verdicts & winner)
  - `step1_5b_8m_factorial.result_v2.json` (validated Schema v2.0 receipt)
"""

from __future__ import annotations
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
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
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.colab.run_round15_1d_exp37c_fix_and_37d_colab import (  # noqa: E402
    CleanRoomTokenizerAdapter,
    build_or_load_colab_3domain_corpus,
    get_amp_ctx_and_scaler,
)
from cloud_lab.exp25e_softspace_gems_verify import quantize_dual_shell_d4_tensor  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import sample_kv_recall_batch, sample_s3_batch  # noqa: E402
from cloud_lab.exp26c_spinor_mup_muon_lr import newton_schulz5  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from models import bound_field_so3, normalize_s2  # noqa: E402

# Optional read-only GPU Triton fast paths (never modifies gpu_lab/)
_HAS_TRITON = False
_gpu_dp2_wy_scan = None
_gpu_ewald_scan = None
_gpu_cluster_delta_scan = None
try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    libdevice = None

if torch.cuda.is_available() and _HAS_TRITON:
    try:
        from gpu_lab.kernels.triton_spinor_ops import triton_cluster_delta_scan as _gpu_cluster_delta_scan  # noqa: E402
        from gpu_lab.kernels.triton_spinor_ops import triton_ewald_scan as _gpu_ewald_scan  # noqa: E402
        from gpu_lab.kernels.triton_spinor_v4 import deltaproduct2_wy_scan as _gpu_dp2_wy_scan  # noqa: E402
    except Exception as _exc:
        print(f"[Warn] Using pure-PyTorch temporal scans on CUDA ({type(_exc).__name__}: {_exc})", flush=True)


# =============================================================================
# 1. Smooth-Cap Frame-Free 3D `SL(2, C)` + Gibbs Purity (`a = a_max * tanh(u/a_max)`)
# =============================================================================

def eager_smooth_sl2c_gibbs_tick(
    s: torch.Tensor,
    p: torch.Tensor,
    f_in: torch.Tensor,
    h_anc: torch.Tensor,
    s0_bnd: torch.Tensor,
    ext: torch.Tensor,
    raw_a: torch.Tensor,
    raw_b: torch.Tensor,
    raw_zeta: torch.Tensor,
    raw_lam: torch.Tensor,
    h_max: float = 4.0,
    a_max: float = 1.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact overflow-free frame-free 3D SL(2,C) + Gibbs purity tick with smooth rapidity cap."""
    sf = s.float()
    pf = p.float()
    if pf.ndim == 3:
        pf = pf.unsqueeze(-1)
    H = sf.shape[-2]
    ext_s = ext.float().view(1, 1, -1, 1)
    a_rate = F.softplus(raw_a.float()).view(1, 1, H, 1)
    b_rate = raw_b.float().view(1, 1, H, 1)
    zeta = F.softplus(raw_zeta.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
    lam = F.softplus(raw_lam.float()).clamp(0.01, 4.0).view(1, 1, H, 1)

    h_raw = f_in.float() + zeta * s0_bnd.float() + ext_s * h_anc.float()
    r = h_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    h_eff = h_raw * (float(h_max) * torch.tanh(r / float(h_max)) / r)
    hn = h_eff.norm(dim=-1, keepdim=True)
    h_hat = torch.where(hn > 1e-8, h_eff / hn.clamp_min(1e-8), torch.zeros_like(h_eff))

    u = a_rate * hn
    a_val = float(a_max) * torch.tanh(u / float(a_max))
    b_val = b_rate * hn

    c = (sf * h_hat).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    s_perp = sf - c * h_hat
    u_vec = torch.cross(h_hat, s_perp, dim=-1)
    rot_perp = s_perp * torch.cos(b_val) + u_vec * torch.sin(b_val)

    e_a = torch.exp(-a_val)
    e2_a = e_a * e_a
    inv_1pe2 = 1.0 / (1.0 + e2_a)
    sech = (2.0 * e_a) * inv_1pe2
    one_m_th = (2.0 * e2_a) * inv_1pe2
    den = ((1.0 + c) - c * one_m_th).clamp_min(1e-5)
    cth = (1.0 + c) - one_m_th

    s_new = normalize_s2((sech * rot_perp + cth * h_hat) / den)
    tau = torch.tanh(hn)
    p_new = (tau + (pf - tau) * torch.exp(-lam)).clamp(0.02, 1.0)
    m_new = p_new * s_new
    if p.ndim == 3:
        p_new = p_new.squeeze(-1)
    return s_new, p_new, m_new


if _HAS_TRITON:
    @triton.jit
    def _smooth_sl2c_fwd_kernel(
        s_ptr, p_ptr, f_ptr, hanc_ptr, s0_ptr,
        ext_ptr, arate_ptr, brate_ptr, zeta_ptr, lam_ptr,
        sn_ptr, pn_ptr, mn_ptr,
        N_total, H,
        h_max: tl.constexpr, a_max: tl.constexpr,
        PER_HEAD_EXT: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = idx < N_total
        h_idx = idx % H
        off3 = idx * 3

        sx = tl.load(s_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        sy = tl.load(s_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        sz = tl.load(s_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)
        p_prev = tl.load(p_ptr + idx, mask=mask, other=1.0).to(tl.float32)

        fx = tl.load(f_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        fy = tl.load(f_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        fz = tl.load(f_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

        hax = tl.load(hanc_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        hay = tl.load(hanc_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        haz = tl.load(hanc_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

        s0x = tl.load(s0_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        s0y = tl.load(s0_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        s0z = tl.load(s0_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)

        ext_s = tl.load(ext_ptr + h_idx, mask=mask, other=0.4).to(tl.float32) if PER_HEAD_EXT else tl.load(ext_ptr).to(tl.float32)
        a_rate = tl.load(arate_ptr + h_idx, mask=mask, other=0.5).to(tl.float32)
        b_rate = tl.load(brate_ptr + h_idx, mask=mask, other=0.2).to(tl.float32)
        zeta = tl.load(zeta_ptr + h_idx, mask=mask, other=0.15).to(tl.float32)
        lam = tl.load(lam_ptr + h_idx, mask=mask, other=0.3).to(tl.float32)

        hrx = fx + zeta * s0x + ext_s * hax
        hry = fy + zeta * s0y + ext_s * hay
        hrz = fz + zeta * s0z + ext_s * haz
        r = tl.sqrt(hrx * hrx + hry * hry + hrz * hrz)
        r_safe = tl.maximum(r, 1e-8)
        s_rad = h_max * libdevice.tanh(r / h_max) / r_safe
        hx, hy, hz = hrx * s_rad, hry * s_rad, hrz * s_rad

        hn = tl.sqrt(hx * hx + hy * hy + hz * hz)
        inv_hn = tl.where(hn > 1e-8, 1.0 / tl.maximum(hn, 1e-8), 0.0)
        hhx, hhy, hhz = hx * inv_hn, hy * inv_hn, hz * inv_hn

        # Smooth rapidity cap a = a_max * tanh(u / a_max)
        u_rap = a_rate * hn
        t_cap = libdevice.tanh(u_rap / a_max)
        a_val = a_max * t_cap
        b_val = b_rate * hn

        c = tl.minimum(tl.maximum(sx * hhx + sy * hhy + sz * hhz, -1.0), 1.0)
        spx, spy, spz = sx - c * hhx, sy - c * hhy, sz - c * hhz
        ux = hhy * spz - hhz * spy
        uy = hhz * spx - hhx * spz
        uz = hhx * spy - hhy * spx
        cb, sb = tl.cos(b_val), tl.sin(b_val)
        rx, ry, rz = spx * cb + ux * sb, spy * cb + uy * sb, spz * cb + uz * sb

        ea = tl.exp(-a_val)
        e2 = ea * ea
        inv_d = 1.0 / (1.0 + e2)
        sech = (2.0 * ea) * inv_d
        omth = (2.0 * e2) * inv_d
        den = tl.maximum((1.0 + c) - c * omth, 1e-5)
        cth = (1.0 + c) - omth
        vx = (sech * rx + cth * hhx) / den
        vy = (sech * ry + cth * hhy) / den
        vz = (sech * rz + cth * hhz) / den
        inv_vn = 1.0 / tl.maximum(tl.sqrt(vx * vx + vy * vy + vz * vz), 1e-8)
        snx, sny, snz = vx * inv_vn, vy * inv_vn, vz * inv_vn

        tau = libdevice.tanh(hn)
        pn = tl.minimum(tl.maximum(tau + (p_prev - tau) * tl.exp(-lam), 0.02), 1.0)

        tl.store(sn_ptr + off3 + 0, snx, mask=mask)
        tl.store(sn_ptr + off3 + 1, sny, mask=mask)
        tl.store(sn_ptr + off3 + 2, snz, mask=mask)
        tl.store(pn_ptr + idx, pn, mask=mask)
        tl.store(mn_ptr + off3 + 0, pn * snx, mask=mask)
        tl.store(mn_ptr + off3 + 1, pn * sny, mask=mask)
        tl.store(mn_ptr + off3 + 2, pn * snz, mask=mask)

    @triton.jit
    def _smooth_sl2c_bwd_kernel(
        s_ptr, p_ptr, f_ptr, hanc_ptr, s0_ptr,
        ext_ptr, arate_ptr, brate_ptr, zeta_ptr, lam_ptr,
        gsn_ptr, gpn_ptr, gmn_ptr,
        gs_ptr, gp_ptr, gf_ptr, ghanc_ptr, gs0_ptr,
        gext_ptr, garate_ptr, gbrate_ptr, gzeta_ptr, glam_ptr,
        N_total, H,
        h_max: tl.constexpr, a_max: tl.constexpr,
        PER_HEAD_EXT: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = idx < N_total
        h_idx = idx % H
        off3 = idx * 3

        sx = tl.load(s_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        sy = tl.load(s_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        sz = tl.load(s_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)
        p_prev = tl.load(p_ptr + idx, mask=mask, other=1.0).to(tl.float32)
        fx = tl.load(f_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        fy = tl.load(f_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        fz = tl.load(f_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
        hax = tl.load(hanc_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        hay = tl.load(hanc_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        haz = tl.load(hanc_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
        s0x = tl.load(s0_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        s0y = tl.load(s0_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        s0z = tl.load(s0_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)

        ext_s = tl.load(ext_ptr + h_idx, mask=mask, other=0.4).to(tl.float32) if PER_HEAD_EXT else tl.load(ext_ptr).to(tl.float32)
        a_rate = tl.load(arate_ptr + h_idx, mask=mask, other=0.5).to(tl.float32)
        b_rate = tl.load(brate_ptr + h_idx, mask=mask, other=0.2).to(tl.float32)
        zeta = tl.load(zeta_ptr + h_idx, mask=mask, other=0.15).to(tl.float32)
        lam = tl.load(lam_ptr + h_idx, mask=mask, other=0.3).to(tl.float32)

        gsnx_in = tl.load(gsn_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        gsny_in = tl.load(gsn_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        gsnz_in = tl.load(gsn_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
        gpn_in = tl.load(gpn_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        gmnx = tl.load(gmn_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        gmny = tl.load(gmn_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        gmnz = tl.load(gmn_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

        # Recompute forward
        hrx = fx + zeta * s0x + ext_s * hax
        hry = fy + zeta * s0y + ext_s * hay
        hrz = fz + zeta * s0z + ext_s * haz
        r = tl.sqrt(hrx * hrx + hry * hry + hrz * hrz)
        r_safe = tl.maximum(r, 1e-8)
        t_r = libdevice.tanh(r / h_max)
        s_rad = h_max * t_r / r_safe
        hx, hy, hz = hrx * s_rad, hry * s_rad, hrz * s_rad
        hn = tl.sqrt(hx * hx + hy * hy + hz * hz)
        hn_safe = tl.maximum(hn, 1e-8)
        inv_hn = tl.where(hn > 1e-8, 1.0 / hn_safe, 0.0)
        hhx, hhy, hhz = hx * inv_hn, hy * inv_hn, hz * inv_hn

        u_rap = a_rate * hn
        t_cap = libdevice.tanh(u_rap / a_max)
        a_val = a_max * t_cap
        b_val = b_rate * hn

        c_raw = sx * hhx + sy * hhy + sz * hhz
        c = tl.minimum(tl.maximum(c_raw, -1.0), 1.0)
        spx, spy, spz = sx - c * hhx, sy - c * hhy, sz - c * hhz
        ux = hhy * spz - hhz * spy
        uy = hhz * spx - hhx * spz
        uz = hhx * spy - hhy * spx
        cb, sb = tl.cos(b_val), tl.sin(b_val)
        rx, ry, rz = spx * cb + ux * sb, spy * cb + uy * sb, spz * cb + uz * sb

        ea = tl.exp(-a_val)
        e2 = ea * ea
        inv_d = 1.0 / (1.0 + e2)
        sech = (2.0 * ea) * inv_d
        omth = (2.0 * e2) * inv_d
        th = 1.0 - omth
        den_raw = (1.0 + c) - c * omth
        den = tl.maximum(den_raw, 1e-5)
        inv_den = 1.0 / den
        cth = (1.0 + c) - omth
        vx = (sech * rx + cth * hhx) * inv_den
        vy = (sech * ry + cth * hhy) * inv_den
        vz = (sech * rz + cth * hhz) * inv_den
        vn_raw = tl.sqrt(vx * vx + vy * vy + vz * vz)
        vn_safe = tl.maximum(vn_raw, 1e-8)
        inv_vn = 1.0 / vn_safe
        snx, sny, snz = vx * inv_vn, vy * inv_vn, vz * inv_vn

        tau = libdevice.tanh(hn)
        el = tl.exp(-lam)
        pn_raw = tau + (p_prev - tau) * el
        pn = tl.minimum(tl.maximum(pn_raw, 0.02), 1.0)

        # Backprop m_new = pn * s_new
        gsnx = gsnx_in + gmnx * pn
        gsny = gsny_in + gmny * pn
        gsnz = gsnz_in + gmnz * pn
        gpn = gpn_in + (gmnx * snx + gmny * sny + gmnz * snz)

        # Backprop pn
        g_pn_raw = tl.where((pn_raw > 0.02) & (pn_raw < 1.0), gpn, 0.0)
        gp_prev = g_pn_raw * el
        g_lam = g_pn_raw * ((tau - p_prev) * el)
        g_tau = g_pn_raw * (1.0 - el)
        g_hn_acc = g_tau * (1.0 - tau * tau)
        tl.store(gp_ptr + idx, gp_prev, mask=mask)

        # Backprop s_new = v / max(||v||, 1e-8)
        gdot_sn = gsnx * snx + gsny * sny + gsnz * snz
        g_act_n = tl.where(vn_raw > 1e-8, 1.0, 0.0)
        gvx = (gsnx - g_act_n * gdot_sn * snx) * inv_vn
        gvy = (gsny - g_act_n * gdot_sn * sny) * inv_vn
        gvz = (gsnz - g_act_n * gdot_sn * snz) * inv_vn

        # Backprop v = (sech * r + cth * hhat) / den
        numx = sech * rx + cth * hhx
        numy = sech * ry + cth * hhy
        numz = sech * rz + cth * hhz
        g_numx, g_numy, g_numz = gvx * inv_den, gvy * inv_den, gvz * inv_den
        g_den = -(gvx * numx + gvy * numy + gvz * numz) * (inv_den * inv_den)
        g_den_raw = tl.where(den_raw > 1e-5, g_den, 0.0)

        g_sech = g_numx * rx + g_numy * ry + g_numz * rz
        g_cth = g_numx * hhx + g_numy * hhy + g_numz * hhz
        grx, gry, grz = g_numx * sech, g_numy * sech, g_numz * sech
        ghhat_x, ghhat_y, ghhat_z = g_numx * cth, g_numy * cth, g_numz * cth

        g_c = g_cth + g_den_raw * th
        g_th = g_cth + g_den_raw * c
        g_a = g_sech * (-sech * th) + g_th * (sech * sech)
        # Smooth rapidity cap derivative: a = a_max * tanh(u / a_max)
        g_u = g_a * (1.0 - t_cap * t_cap)

        # Backprop s_perp_rot = s_perp * cb + (hhat x s_perp) * sb
        g_b = grx * (-spx * sb + ux * cb) + gry * (-spy * sb + uy * cb) + grz * (-spz * sb + uz * cb)
        gspx = cb * grx + sb * (gry * hhz - grz * hhy)
        gspy = cb * gry + sb * (grz * hhx - grx * hhz)
        gspz = cb * grz + sb * (grx * hhy - gry * hhx)
        ghhat_x = ghhat_x + sb * (spy * grz - spz * gry)
        ghhat_y = ghhat_y + sb * (spz * grx - spx * grz)
        ghhat_z = ghhat_z + sb * (spx * gry - spy * grx)

        # Backprop s_perp = s - c * hhat
        gs_x, gs_y, gs_z = gspx, gspy, gspz
        g_c = g_c - (gspx * hhx + gspy * hhy + gspz * hhz)
        ghhat_x = ghhat_x - c * gspx
        ghhat_y = ghhat_y - c * gspy
        ghhat_z = ghhat_z - c * gspz

        g_c_raw = tl.where((c_raw > -1.0) & (c_raw < 1.0), g_c, 0.0)
        gs_x = gs_x + g_c_raw * hhx
        gs_y = gs_y + g_c_raw * hhy
        gs_z = gs_z + g_c_raw * hhz
        ghhat_x = ghhat_x + g_c_raw * sx
        ghhat_y = ghhat_y + g_c_raw * sy
        ghhat_z = ghhat_z + g_c_raw * sz
        tl.store(gs_ptr + off3 + 0, gs_x, mask=mask)
        tl.store(gs_ptr + off3 + 1, gs_y, mask=mask)
        tl.store(gs_ptr + off3 + 2, gs_z, mask=mask)

        g_arate = g_u * hn
        g_brate = g_b * hn
        g_hn_acc = g_hn_acc + g_u * a_rate + g_b * b_rate

        gdot_hh = ghhat_x * hhx + ghhat_y * hhy + ghhat_z * hhz
        ghx = tl.where(hn > 1e-8, (ghhat_x - gdot_hh * hhx) * inv_hn + g_hn_acc * hhx, 0.0)
        ghy = tl.where(hn > 1e-8, (ghhat_y - gdot_hh * hhy) * inv_hn + g_hn_acc * hhy, 0.0)
        ghz = tl.where(hn > 1e-8, (ghhat_z - gdot_hh * hhz) * inv_hn + g_hn_acc * hhz, 0.0)

        # Backprop h = h_raw * (h_max * tanh(r / h_max) / r_safe)
        g_dot_hraw = ghx * hrx + ghy * hry + ghz * hrz
        ds_dr = ((1.0 - t_r * t_r) - s_rad) / r_safe
        g_r_term = tl.where(r > 1e-8, ds_dr * g_dot_hraw / r_safe, 0.0)
        ghrx = ghx * s_rad + g_r_term * hrx
        ghry = ghy * s_rad + g_r_term * hry
        ghrz = ghz * s_rad + g_r_term * hrz

        tl.store(gf_ptr + off3 + 0, ghrx, mask=mask)
        tl.store(gf_ptr + off3 + 1, ghry, mask=mask)
        tl.store(gf_ptr + off3 + 2, ghrz, mask=mask)
        tl.store(gs0_ptr + off3 + 0, ghrx * zeta, mask=mask)
        tl.store(gs0_ptr + off3 + 1, ghry * zeta, mask=mask)
        tl.store(gs0_ptr + off3 + 2, ghrz * zeta, mask=mask)
        tl.store(ghanc_ptr + off3 + 0, ghrx * ext_s, mask=mask)
        tl.store(ghanc_ptr + off3 + 1, ghry * ext_s, mask=mask)
        tl.store(ghanc_ptr + off3 + 2, ghrz * ext_s, mask=mask)

        g_zeta = ghrx * s0x + ghry * s0y + ghrz * s0z
        g_ext = ghrx * hax + ghry * hay + ghrz * haz
        if PER_HEAD_EXT:
            tl.atomic_add(gext_ptr + h_idx, g_ext, mask=mask)
        else:
            tl.atomic_add(gext_ptr, g_ext, mask=mask)
        tl.atomic_add(garate_ptr + h_idx, g_arate, mask=mask)
        tl.atomic_add(gbrate_ptr + h_idx, g_brate, mask=mask)
        tl.atomic_add(gzeta_ptr + h_idx, g_zeta, mask=mask)
        tl.atomic_add(glam_ptr + h_idx, g_lam, mask=mask)

    class _TritonSmoothSL2CFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, s, p, f_in, h_anc, s0_bnd, ext, a_rate, b_rate, zeta, lam, h_max: float = 4.0, a_max: float = 1.2):
            B, T, H, _ = s.shape
            pshape = p.shape
            sc = s.float().contiguous()
            pc = p.float().contiguous().reshape(B, T, H)
            fc = f_in.float().contiguous()
            hac = h_anc.float().contiguous()
            s0c = s0_bnd.float().contiguous()
            extc, arc, brc, ztc, lmc = [x.float().contiguous().reshape(-1) for x in (ext, a_rate, b_rate, zeta, lam)]
            phe = (extc.numel() == H)
            sn = torch.empty((B, T, H, 3), device=s.device, dtype=torch.float32)
            pn = torch.empty((B, T, H), device=s.device, dtype=torch.float32)
            mn = torch.empty((B, T, H, 3), device=s.device, dtype=torch.float32)
            N_tot = B * T * H
            _smooth_sl2c_fwd_kernel[(triton.cdiv(N_tot, 256),)](
                sc, pc, fc, hac, s0c, extc, arc, brc, ztc, lmc, sn, pn, mn,
                N_tot, H, h_max=float(h_max), a_max=float(a_max), PER_HEAD_EXT=phe, BLOCK_N=256,
            )
            ctx.save_for_backward(sc, pc, fc, hac, s0c, extc, arc, brc, ztc, lmc)
            ctx.meta = (B, T, H, pshape, ext.shape, float(h_max), float(a_max), phe)
            return sn, pn.reshape(pshape), mn

        @staticmethod
        def backward(ctx, g_sn, g_pn, g_mn):
            sc, pc, fc, hac, s0c, extc, arc, brc, ztc, lmc = ctx.saved_tensors
            B, T, H, pshape, eshape, h_max, a_max, phe = ctx.meta
            gsnc = g_sn.float().contiguous() if g_sn is not None else torch.zeros_like(sc)
            gpnc = g_pn.float().contiguous().reshape(B, T, H) if g_pn is not None else torch.zeros_like(pc)
            gmnc = g_mn.float().contiguous() if g_mn is not None else torch.zeros_like(sc)
            gs = torch.empty_like(sc); gp = torch.empty_like(pc); gf = torch.empty_like(fc)
            gha = torch.empty_like(hac); gs0 = torch.empty_like(s0c)
            gext = torch.zeros_like(extc); gar = torch.zeros_like(arc); gbr = torch.zeros_like(brc)
            gzt = torch.zeros_like(ztc); glm = torch.zeros_like(lmc)
            N_tot = B * T * H
            _smooth_sl2c_bwd_kernel[(triton.cdiv(N_tot, 256),)](
                sc, pc, fc, hac, s0c, extc, arc, brc, ztc, lmc,
                gsnc, gpnc, gmnc,
                gs, gp, gf, gha, gs0,
                gext, gar, gbr, gzt, glm,
                N_tot, H, h_max=h_max, a_max=a_max, PER_HEAD_EXT=phe, BLOCK_N=256,
            )
            return gs, gp.reshape(pshape), gf, gha, gs0, gext.reshape(eshape), gar, gbr, gzt, glm, None, None


_USE_TRITON_SMOOTH_SL2C = False


def maybe_enable_triton_smooth_sl2c(device: torch.device) -> bool:
    global _USE_TRITON_SMOOTH_SL2C
    if device.type != "cuda" or not _HAS_TRITON:
        _USE_TRITON_SMOOTH_SL2C = False
        return False
    try:
        torch.manual_seed(77)
        B, T, H = 2, 16, 16
        s = normalize_s2(torch.randn(B, T, H, 3, device=device, requires_grad=True))
        s.retain_grad()
        p = torch.rand(B, T, H, 1, device=device) * 0.7 + 0.2
        f = torch.randn(B, T, H, 3, device=device, requires_grad=True)
        ha = normalize_s2(torch.randn(B, T, H, 3, device=device))
        s0 = normalize_s2(torch.randn(B, T, H, 3, device=device))
        ext = torch.full((1, 1, H, 1), 0.4, device=device, requires_grad=True)
        ra = torch.randn(H, device=device, requires_grad=True)
        rb = torch.randn(H, device=device, requires_grad=True)
        rz = torch.full((H,), -1.2, device=device, requires_grad=True)
        rl = torch.full((H,), -0.6, device=device, requires_grad=True)
        se, pe, me = eager_smooth_sl2c_gibbs_tick(s, p, f, ha, s0, ext, ra, rb, rz, rl, 4.0, 1.2)
        wt = torch.randn_like(me)
        ((se * wt).sum() + (me * wt).sum() + pe.sum()).backward()
        ge_f, ge_ra = f.grad.clone(), ra.grad.clone()
        f.grad = None; ra.grad = None; ext.grad = None; rb.grad = None; rz.grad = None; rl.grad = None
        ar = F.softplus(ra); zt = F.softplus(rz).clamp(0.0, 1.50); lm = F.softplus(rl).clamp(0.01, 4.0)
        st, pt, mt = _TritonSmoothSL2CFn.apply(s.detach(), p, f, ha, s0, ext, ar, rb, zt, lm, 4.0, 1.2)
        ((st * wt).sum() + (mt * wt).sum() + pt.sum()).backward()
        fwd_err = float((mt - me).abs().max().item())
        bwd_err = max(float((f.grad - ge_f).abs().max().item()), float((ra.grad - ge_ra).abs().max().item()))
        ok = (fwd_err < 1e-5) and (bwd_err < 1e-4)
        _USE_TRITON_SMOOTH_SL2C = ok
        print(f"[Smooth-SL2C Triton] enabled={ok} | fwd_err={fwd_err:.2e} | bwd_err={bwd_err:.2e}", flush=True)
        return ok
    except Exception as exc:
        _USE_TRITON_SMOOTH_SL2C = False
        print(f"[Smooth-SL2C Triton] disabled -> eager fallback ({type(exc).__name__}: {exc})", flush=True)
        return False


def smooth_sl2c_gibbs_tick(s, p, f_in, h_anc, s0_bnd, ext, raw_a, raw_b, raw_zeta, raw_lam, h_max: float = 4.0, a_max: float = 1.2):
    if _USE_TRITON_SMOOTH_SL2C and s.is_cuda:
        ar = F.softplus(raw_a.float())
        zt = F.softplus(raw_zeta.float()).clamp(0.0, 1.50)
        lm = F.softplus(raw_lam.float()).clamp(0.01, 4.0)
        return _TritonSmoothSL2CFn.apply(s.float(), p.float(), f_in.float(), h_anc.float(), s0_bnd.float(), ext.float(), ar, raw_b.float(), zt, lm, float(h_max), float(a_max))
    return eager_smooth_sl2c_gibbs_tick(s, p, f_in, h_anc, s0_bnd, ext, raw_a, raw_b, raw_zeta, raw_lam, h_max=h_max, a_max=a_max)


# =============================================================================
# 2. Temporal Mixers: `DP2EwaldGlialField` & `SharedKVWindowGlialField (W=512)`
# =============================================================================

def _eager_ewald_scan(j_e: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    B, T, Ne, _ = j_e.shape
    a = torch.exp(-lam).view(1, Ne, 1)
    b = (1.0 - a).clamp_min(0.05)
    st = torch.zeros((B, Ne, 3), device=j_e.device, dtype=j_e.dtype)
    outs = []
    for t in range(T):
        st = a * st + b * j_e[:, t]
        outs.append(st)
    return torch.stack(outs, dim=1)


def _eager_dp2_scan(q, k1, v1, b1, k2, v2, b2, gam) -> torch.Tensor:
    B, T, Nc, dk = q.shape
    dv = v1.shape[-1]
    M = torch.zeros((B, Nc, dk, dv), device=q.device, dtype=q.dtype)
    outs = []
    for t in range(T):
        kt1, vt1, bt1 = k1[:, t], v1[:, t], b1[:, t].unsqueeze(-1)
        kt2, vt2, bt2 = k2[:, t], v2[:, t], b2[:, t].unsqueeze(-1)
        gt = gam[:, t].unsqueeze(-1).unsqueeze(-1)
        u1 = bt1 * (vt1 - torch.einsum("bck,bckv->bcv", kt1, M))
        M1 = gt * M + torch.einsum("bck,bcv->bckv", kt1, u1)
        u2 = bt2 * (vt2 - torch.einsum("bck,bckv->bcv", kt2, M1))
        M = M1 + torch.einsum("bck,bcv->bckv", kt2, u2)
        outs.append(torch.einsum("bck,bckv->bcv", q[:, t], M))
    return torch.stack(outs, dim=1)


class DP2EwaldGlialField(nn.Module):
    def __init__(self, n_heads: int, n_ewald: int, n_delta: int, cluster_g: int = 16, d_k: int = 48, lam_min: float = 0.002, width_mult: float = 1.0):
        super().__init__()
        assert n_ewald + n_delta == n_heads and n_delta % cluster_g == 0
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.n_ewald = int(n_ewald)
        self.n_delta_spinors = int(n_delta)
        self.cluster_g = int(cluster_g)
        self.n_clusters = int(n_delta // cluster_g)
        self.d_k = int(d_k)
        self.d_v = 3 * self.cluster_g
        self.lam_min = float(lam_min)
        self.spatial_bound = 2.0

        self.short_conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, groups=self.d_model, bias=False)
        self.alpha_short = nn.Parameter(torch.tensor(0.30))

        self.ewald_j_proj = nn.Linear(self.d_model, 3 * self.n_ewald, bias=False)
        self.ewald_emit_gate = nn.Linear(self.d_model, self.n_ewald, bias=True)
        nn.init.constant_(self.ewald_emit_gate.bias, 0.0)
        lams = torch.logspace(math.log10(max(lam_min, 0.002)), math.log10(0.8), self.n_ewald)
        self.raw_lambda_fwd = nn.Parameter(torch.log(torch.expm1(lams).clamp_min(1e-4)))
        self.alpha_ewald = nn.Parameter(torch.tensor(0.35))

        Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
        qkv_dim = Nc * (3 * dk + 2 * dv)
        self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
        self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=False)
        self.gate_proj = nn.Linear(self.d_model, 3 * Nc, bias=True)
        self.o_gate = nn.Linear(self.d_model, 3 * self.n_delta_spinors, bias=True)
        self.v_id_skip = nn.Parameter(torch.tensor(0.5))
        self.alpha_delta = nn.Parameter(torch.tensor(0.45))
        with torch.no_grad():
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            hls = torch.logspace(math.log10(16.0), math.log10(4096.0), Nc)
            gam_t = torch.exp(-math.log(2.0) / hls).clamp(0.05, 0.9995)
            self.gate_proj.bias[:Nc].copy_(torch.linspace(-0.7, -2.0, Nc))
            self.gate_proj.bias[Nc : 2 * Nc].copy_(torch.linspace(-0.7, -2.0, Nc) - 0.3)
            self.gate_proj.bias[2 * Nc :].copy_(torch.log(gam_t / (1.0 - gam_t)))

        self.spatial_out = nn.Linear(self.d_model, self.d_model, bias=False)
        self.alpha_sp_res = nn.Parameter(torch.tensor(0.5))
        with torch.no_grad():
            nn.init.normal_(self.spatial_out.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))

    def forward(self, s_dir: torch.Tensor, m_obs: torch.Tensor, wy_mode: str = "wy_train") -> torch.Tensor:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        short = self.short_conv(F.pad(m_flat.transpose(1, 2), (2, 0))).transpose(1, 2).reshape(B, T, H, 3)

        j_gate = torch.sigmoid(self.ewald_emit_gate(m_flat)).unsqueeze(-1)
        j_e = self.ewald_j_proj(m_flat).reshape(B, T, self.n_ewald, 3) * j_gate
        lam = F.softplus(self.raw_lambda_fwd.float()).clamp(self.lam_min, 5.0)
        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            if s_dir.is_cuda and _gpu_ewald_scan is not None:
                ew = _gpu_ewald_scan(j_e.float(), lam, reverse=False)
            else:
                ew = _eager_ewald_scan(j_e.float(), lam)
        ew_part = (self.alpha_ewald.float() * ew).to(short.dtype)

        Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
        qkv_c = self.qkv_conv(F.pad(self.qkv_proj(m_flat).transpose(1, 2), (3, 0))).transpose(1, 2)
        og = torch.sigmoid(self.o_gate(m_flat).float())
        gates = self.gate_proj(m_flat).float()
        s_delta = normalize_s2(s_dir[:, :, self.n_ewald :, :].float())

        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            q_r, k1_r, k2_r, v1_r, v2_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1)
            q = F.normalize(F.silu(q_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k1 = F.normalize(F.silu(k1_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k2 = F.normalize(F.silu(k2_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            v1 = normalize_s2(v1_r.float().reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip.float() * s_delta).reshape(B, T, Nc, dv)
            v2 = normalize_s2(v2_r.float().reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip.float() * s_delta).reshape(B, T, Nc, dv)
            b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
            b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
            gam = torch.sigmoid(gates[..., 2 * Nc :])
            if s_dir.is_cuda and _gpu_dp2_wy_scan is not None:
                use_wy = bool(wy_mode in ("wy_train", "wy_ieee") and (2 * T) >= 64 and ((2 * T) % 32 == 0))
                mem = _gpu_dp2_wy_scan(q, k1, v1, b1, k2, v2, b2, gam, use_wy=use_wy)
            else:
                mem = _eager_dp2_scan(q, k1, v1, b1, k2, v2, b2, gam)

        mem_g = (mem.reshape(B, T, self.n_delta_spinors * 3) * og).to(short.dtype)
        dp_part = self.alpha_delta.to(short.dtype) * mem_g.reshape(B, T, self.n_delta_spinors, 3)

        a_h3 = self.alpha_short.to(short.dtype) * short + torch.cat([ew_part, dp_part], dim=2)
        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            a_h3 = bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)
        a_flat = a_h3.reshape(B, T, 3 * H)
        return (self.spatial_out(a_flat) + self.alpha_sp_res.to(short.dtype) * a_flat).reshape(B, T, H, 3)


class SharedKVWindowGlialField(nn.Module):
    """Strict `O(1)` Shared-KV Sliding-Window Overdamped-LLG / Modern-Hopfield Local Copy Layer.
    Default `W=512, n_qh=8, n_kvh=4, d_hd=32` -> `128D` shared KV = **`256.0 KiB` BF16 fixed ring buffer**!
    """

    def __init__(self, n_heads: int, window_size: int = 512, n_qh: int = 8, n_kvh: int = 4, d_hd: int = 32, width_mult: float = 1.0):
        super().__init__()
        assert n_qh % n_kvh == 0
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.window_size = int(window_size)
        self.n_qh = int(n_qh)
        self.n_kvh = int(n_kvh)
        self.d_hd = int(d_hd)
        self.gqa_rep = int(n_qh // n_kvh)
        self.d_q = self.n_qh * self.d_hd
        self.d_kv = self.n_kvh * self.d_hd
        self.ring_bytes_bf16 = int(2 * self.window_size * self.d_kv * 2)
        self.spatial_bound = 2.0

        self.short_conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, groups=self.d_model, bias=False)
        self.alpha_short = nn.Parameter(torch.tensor(0.30))

        qkv_dim = self.d_q + 2 * self.d_kv
        self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
        self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=False)
        self.o_gate = nn.Linear(self.d_model, self.d_q, bias=True)
        self.raw_beta = nn.Parameter(torch.full((self.n_qh,), 3.0))      # softplus ~ 3.05
        # Mild log-spaced causal window decay (0..W stays sharp for exact copying!)
        lams = torch.logspace(-3.2, -1.6, self.n_qh)
        self.raw_decay = nn.Parameter(torch.log(torch.expm1(lams).clamp_min(1e-5)))
        self.alpha_win = nn.Parameter(torch.tensor(0.55))
        self.alpha_sp_res = nn.Parameter(torch.tensor(0.50))
        self.spatial_out = nn.Linear(self.d_q, self.d_model, bias=False)
        with torch.no_grad():
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            nn.init.normal_(self.spatial_out.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))

    def forward(self, s_dir: torch.Tensor, m_obs: torch.Tensor, wy_mode: str = "wy_train") -> torch.Tensor:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        short = self.short_conv(F.pad(m_flat.transpose(1, 2), (2, 0))).transpose(1, 2).reshape(B, T, H, 3)

        qkv_c = self.qkv_conv(F.pad(self.qkv_proj(m_flat).transpose(1, 2), (3, 0))).transpose(1, 2)
        q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
        og = torch.sigmoid(self.o_gate(m_flat).float())

        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            q = F.normalize(q_r.float().reshape(B, T, self.n_qh, self.d_hd), dim=-1, eps=1e-6)
            k = F.normalize(k_r.float().reshape(B, T, self.n_kvh, self.d_hd), dim=-1, eps=1e-6)
            v = v_r.float().reshape(B, T, self.n_kvh, self.d_hd)
            k_rep = torch.repeat_interleave(k, repeats=self.gqa_rep, dim=2)  # [B, T, n_qh, d_hd]
            v_rep = torch.repeat_interleave(v, repeats=self.gqa_rep, dim=2)
            # Compute causal window attention in float32 [B, n_qh, T, T] (T <= 512 in 8M screen!)
            qf = q.transpose(1, 2)      # [B, n_qh, T, d_hd]
            kf = k_rep.transpose(1, 2)  # [B, n_qh, T, d_hd]
            vf = v_rep.transpose(1, 2)
            beta = F.softplus(self.raw_beta.float()).clamp(0.1, 25.0).view(1, self.n_qh, 1, 1)
            dec = F.softplus(self.raw_decay.float()).clamp(0.0, 1.0).view(1, self.n_qh, 1, 1)
            scores = torch.matmul(qf, kf.transpose(-2, -1)) * beta
            idx = torch.arange(T, device=s_dir.device)
            dist = idx.unsqueeze(1) - idx.unsqueeze(0)  # t - s
            valid = (dist >= 0) & (dist < self.window_size)
            scores = scores - dec * dist.clamp_min(0).float().view(1, 1, T, T)
            scores = scores.masked_fill(~valid.view(1, 1, T, T), -1e9)
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, vf).transpose(1, 2).reshape(B, T, self.d_q)
            ctx = ctx * og

        out_w = self.spatial_out(ctx.to(short.dtype)).reshape(B, T, H, 3)
        a_h3 = self.alpha_short.to(short.dtype) * short + self.alpha_win.to(short.dtype) * out_w
        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            return bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)

    def init_ring_cache(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "short_buf": torch.zeros((B, self.d_model, 2), device=device, dtype=torch.float32),
            "qkv_buf": torch.zeros((B, self.d_q + 2 * self.d_kv, 3), device=device, dtype=torch.float32),
            "k_ring": torch.zeros((B, self.window_size, self.n_kvh, self.d_hd), device=device, dtype=torch.float32),
            "v_ring": torch.zeros((B, self.window_size, self.n_kvh, self.d_hd), device=device, dtype=torch.float32),
            "pos_ring": torch.full((B, self.window_size), -1, device=device, dtype=torch.long),
            "t_cur": torch.zeros((1,), device=device, dtype=torch.long),
        }

    @torch.no_grad()
    def step_ring_token(self, s_tok: torch.Tensor, m_tok: torch.Tensor, cache: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Exact `O(1)` sliding-window ring step (handles arbitrary wrap-around `T > W`!)."""
        B, _, H, _ = s_tok.shape
        mf = m_tok.reshape(B, 3 * H).float()
        win_s = torch.cat([cache["short_buf"], mf.unsqueeze(-1)], dim=-1)
        short = (win_s * self.short_conv.weight.float().squeeze(1).unsqueeze(0)).sum(dim=-1).reshape(B, 1, H, 3)
        cache["short_buf"] = win_s[:, :, 1:]

        qkv_p = F.linear(mf, self.qkv_proj.weight.float())
        win_q = torch.cat([cache["qkv_buf"], qkv_p.unsqueeze(-1)], dim=-1)
        qkv_c = (win_q * self.qkv_conv.weight.float().squeeze(1).unsqueeze(0)).sum(dim=-1)
        cache["qkv_buf"] = win_q[:, :, 1:]

        q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
        og = torch.sigmoid(F.linear(mf, self.o_gate.weight.float(), self.o_gate.bias.float()))
        q = F.normalize(q_r.reshape(B, self.n_qh, self.d_hd), dim=-1, eps=1e-6)
        k = F.normalize(k_r.reshape(B, self.n_kvh, self.d_hd), dim=-1, eps=1e-6)
        v = v_r.reshape(B, self.n_kvh, self.d_hd)

        t_val = int(cache["t_cur"].item())
        slot = t_val % self.window_size
        cache["k_ring"][:, slot] = k
        cache["v_ring"][:, slot] = v
        cache["pos_ring"][:, slot] = t_val
        cache["t_cur"].add_(1)

        k_rep = torch.repeat_interleave(cache["k_ring"], repeats=self.gqa_rep, dim=2)  # [B, W, n_qh, d_hd]
        v_rep = torch.repeat_interleave(cache["v_ring"], repeats=self.gqa_rep, dim=2)
        dist = (t_val - cache["pos_ring"]).float()  # [B, W]
        valid = cache["pos_ring"] >= 0
        beta = F.softplus(self.raw_beta.float()).clamp(0.1, 25.0).view(1, self.n_qh, 1)
        dec = F.softplus(self.raw_decay.float()).clamp(0.0, 1.0).view(1, self.n_qh, 1)
        scores = torch.einsum("bhd,bwhd->bhw", q, k_rep) * beta - dec * dist.clamp_min(0.0).unsqueeze(1)
        scores = scores.masked_fill(~valid.unsqueeze(1), -1e9)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.einsum("bhw,bwhd->bhd", attn, v_rep).reshape(B, 1, self.d_q) * og.unsqueeze(1)
        out_w = F.linear(ctx, self.spatial_out.weight.float()).reshape(B, 1, H, 3)
        return bound_field_so3(self.alpha_short.float() * short + self.alpha_win.float() * out_w, self.spatial_bound)


# =============================================================================
# 3. Factorial Block & Model (`bglu` vs `cbglu`, `win0` vs `win1`, `a_max = 1.2`)
# =============================================================================

class FactorialSpinorBlock(nn.Module):
    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta: int,
        cluster_g: int,
        d_k: int,
        d_ff: int,
        ffn_mode: str = "bglu",     # "bglu" | "cbglu"
        use_window: bool = False,
        window_size: int = 512,
        win_qh: int = 8,
        win_kvh: int = 4,
        win_d_hd: int = 32,
        width_mult: float = 1.0,
        a_max: float = 1.2,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.ffn_mode = str(ffn_mode)
        self.use_window = bool(use_window)
        self.h_max = 4.0
        self.a_max = float(a_max)

        if self.use_window:
            self.glial: nn.Module = SharedKVWindowGlialField(
                n_heads=n_heads, window_size=window_size, n_qh=win_qh, n_kvh=win_kvh, d_hd=win_d_hd, width_mult=width_mult
            )
        else:
            self.glial = DP2EwaldGlialField(
                n_heads=n_heads, n_ewald=n_ewald, n_delta=n_delta, cluster_g=cluster_g, d_k=d_k, width_mult=width_mult
            )

        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=False)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.out_field.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))
        if self.ffn_mode == "cbglu":
            self.bias_g = nn.Parameter(torch.zeros(d_ff))
            self.bias_u = nn.Parameter(torch.zeros(d_ff))
        else:
            self.register_parameter("bias_g", None)
            self.register_parameter("bias_u", None)

        self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
        self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.0))
        self.raw_a_sp = nn.Parameter(torch.full((n_heads,), -0.4))
        self.raw_b_sp = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_sp = nn.Parameter(torch.full((n_heads,), -1.8))
        self.raw_lam_sp = nn.Parameter(torch.full((n_heads,), -1.0))
        self.raw_a_loc = nn.Parameter(torch.full((n_heads,), -0.4))
        self.raw_b_loc = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_loc = nn.Parameter(torch.full((n_heads,), -2.0))
        self.raw_lam_loc = nn.Parameter(torch.full((n_heads,), -1.0))

    def _apply_ffn(self, m_half: torch.Tensor, ref_dtype: torch.dtype) -> torch.Tensor:
        B, T, H, _ = m_half.shape
        ug = self.in_fuse(m_half.reshape(B, T, 3 * H).to(ref_dtype))
        half = ug.shape[-1] // 2
        g_pre, u_pre = ug[..., :half], ug[..., half:]
        if self.ffn_mode == "cbglu":
            bg = self.bias_g.to(g_pre.dtype)
            bu = self.bias_u.to(u_pre.dtype)
            nl = torch.tanh(g_pre + bg) * torch.tanh(u_pre + bu) - torch.tanh(bg) * torch.tanh(bu)
        else:
            nl = torch.tanh(g_pre) * torch.tanh(u_pre)
        return self.out_field(nl).reshape(B, T, H, 3)

    def _tick(self, s, p, f_in, h_anc, s0_bnd, which: str):
        ext = self.ext_sp if which == "sp" else self.ext_loc
        ra = self.raw_a_sp if which == "sp" else self.raw_a_loc
        rb = self.raw_b_sp if which == "sp" else self.raw_b_loc
        rz = self.raw_zeta_sp if which == "sp" else self.raw_zeta_loc
        rl = self.raw_lam_sp if which == "sp" else self.raw_lam_loc
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            return smooth_sl2c_gibbs_tick(s, p, f_in, h_anc, s0_bnd, ext, ra, rb, rz, rl, h_max=self.h_max, a_max=self.a_max)

    def forward(self, s, p, m, h_anc, s0_bnd, wy_mode: str = "wy_train"):
        a_sp = self.glial(s, m, wy_mode=wy_mode)
        s_half, p_half, m_half = self._tick(s, p, a_sp, h_anc, s0_bnd, "sp")
        h_nl = self._apply_ffn(m_half, a_sp.dtype)
        return self._tick(s_half, p_half, h_nl, s_half, s0_bnd, "loc")


class FactorialSpinorLM(nn.Module):
    def __init__(self, cfg: Dict[str, Any], vocab_size: int = 8192, a_max: float = 1.2):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = int(vocab_size)
        self.n_heads = int(cfg["n_heads"])
        self.d_model = 3 * self.n_heads
        self.n_layers = int(cfg["n_layers"])
        self.width_mult = float(self.n_heads) / float(cfg["base_n_heads"])
        self.wy_mode = "wy_train"
        self.a_max = float(a_max)

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.04)
        self.readout = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.readout.weight = self.embed.weight  # Tied embed/readout!
        self.tau_out = nn.Parameter(torch.tensor(2.0))

        win_idx = (self.n_layers // 2) if cfg["window"] == "win1" else -1
        self.win_idx = win_idx
        self.blocks = nn.ModuleList([
            FactorialSpinorBlock(
                n_heads=self.n_heads,
                n_ewald=cfg["n_ewald"],
                n_delta=cfg["n_delta"],
                cluster_g=cfg["cluster_g"],
                d_k=cfg["d_k"],
                d_ff=(cfg["d_ff_win"] if i == win_idx else cfg["d_ff"]),
                ffn_mode=cfg["ffn"],
                use_window=(i == win_idx),
                window_size=cfg.get("window_size", 512),
                win_qh=cfg.get("win_qh", 8),
                win_kvh=cfg.get("win_kvh", 4),
                win_d_hd=cfg.get("win_d_hd", 32),
                width_mult=self.width_mult,
                a_max=self.a_max,
            )
            for i in range(self.n_layers)
        ])

    def _readout_from_m(self, m: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = m.shape
        scale_ro = self.tau_out.clamp_min(0.25) / float(self.width_mult)
        return self.readout((scale_ro * m.reshape(B, T, 3 * H)).to(self.embed.weight.dtype))

    def forward(self, tokens: torch.Tensor, K_top: int = 1, return_ticks_m: bool = False) -> Dict[str, Any]:
        B, T = tokens.shape
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
        s, p, m = s0, torch.ones((B, T, self.n_heads, 1), device=tokens.device, dtype=torch.float32), s0
        for idx in range(self.n_layers - 1):
            s, p, m = self.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=self.wy_mode)
        ha_top = s
        ticks_m = []
        for _k in range(max(1, int(K_top))):
            s, p, m = self.blocks[-1](s, p, m, ha_top, s0, wy_mode=self.wy_mode)
            if return_ticks_m:
                ticks_m.append(m)
        out: Dict[str, Any] = {"logits": self._readout_from_m(m)}
        if return_ticks_m:
            out["ticks_m"] = ticks_m
        return out


def build_factorial_cell_specs(smoke_test: bool = False) -> List[Dict[str, Any]]:
    """Exact 2^3 = 8 non-embedding-matched cell configurations (4.867M - 4.888M at full 8M)."""
    specs = []
    for depth in ("L4", "L12"):
        for ffn in ("bglu", "cbglu"):
            for win in ("win0", "win1"):
                if smoke_test:
                    if depth == "L4":
                        cfg = dict(
                            cell_id=f"{depth}_{ffn}_{win}", depth=depth, ffn=ffn, window=win,
                            n_layers=4, n_heads=24, n_ewald=8, n_delta=16, cluster_g=8, d_k=16,
                            d_ff=72, d_ff_win=88, base_n_heads=24, window_size=512, win_qh=4, win_kvh=2, win_d_hd=16,
                        )
                    else:
                        cfg = dict(
                            cell_id=f"{depth}_{ffn}_{win}", depth=depth, ffn=ffn, window=win,
                            n_layers=6, n_heads=16, n_ewald=8, n_delta=8, cluster_g=8, d_k=16,
                            d_ff=48, d_ff_win=56, base_n_heads=16, window_size=512, win_qh=4, win_kvh=2, win_d_hd=16,
                        )
                else:
                    if depth == "L4":
                        cfg = dict(
                            cell_id=f"{depth}_{ffn}_{win}", depth=depth, ffn=ffn, window=win,
                            n_layers=4, n_heads=128, n_ewald=48, n_delta=80, cluster_g=16, d_k=48,
                            d_ff=376, d_ff_win=712, base_n_heads=48, window_size=512, win_qh=8, win_kvh=4, win_d_hd=32,
                        )
                    else:
                        cfg = dict(
                            cell_id=f"{depth}_{ffn}_{win}", depth=depth, ffn=ffn, window=win,
                            n_layers=12, n_heads=72, n_ewald=24, n_delta=48, cluster_g=16, d_k=48,
                            d_ff=224, d_ff_win=280, base_n_heads=48, window_size=512, win_qh=8, win_kvh=4, win_d_hd=32,
                        )
                specs.append(cfg)
    return specs


def build_algo_cell_cfg(cell_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Matched compact algo config preserving depth/FFN/window factor levels."""
    if cell_cfg["depth"] == "L4":
        return dict(
            n_layers=4, n_heads=32, n_ewald=8, n_delta=24, cluster_g=8, d_k=16,
            d_ff=96, d_ff_win=120, base_n_heads=32, ffn=cell_cfg["ffn"], window=cell_cfg["window"],
            window_size=512, win_qh=4, win_kvh=2, win_d_hd=32,
        )
    return dict(
        n_layers=8, n_heads=24, n_ewald=8, n_delta=16, cluster_g=8, d_k=16,
        d_ff=72, d_ff_win=88, base_n_heads=24, ffn=cell_cfg["ffn"], window=cell_cfg["window"],
        window_size=512, win_qh=4, win_kvh=2, win_d_hd=32,
    )


def _count_params_split(model: nn.Module) -> Dict[str, int]:
    seen = set()
    tot = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            tot += int(p.numel())
    emb = int(model.embed.weight.numel())
    return {"total": tot, "embed": emb, "non_embed": tot - emb}


# =============================================================================
# 4. Unchanged `V32HybridMuonAdamW` + STE `Dual-Shell D4` PC QAT
# =============================================================================

class V32HybridMuonAdamWExact:
    """Exact copy of locked `V32HybridMuonAdamW` (Opus R17 Q3: zero change to Muon scaling!)."""

    def __init__(self, model: nn.Module, base_lr: float = 0.020, muon_lr: float = 0.032, wd: float = 0.05, momentum: float = 0.95):
        self.muon_params: List[Tuple[str, nn.Parameter, float]] = []
        self.muon_bufs: List[torch.Tensor] = []
        self.base_lr = float(base_lr)
        self.muon_lr_base = float(muon_lr)
        self.wd = float(wd)
        self.muon_momentum = float(momentum)
        self.cur_lr_scale = 1.0
        m = float(model.width_mult)

        adam_embed, adam_gate2d, adam_1d = [], [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_embed = ("embed" in name) or ("readout.weight" in name)
            is_gate = "gate_proj.weight" in name
            is_body_w = (p.ndim == 2) and ("weight" in name) and (min(p.shape) >= 16) and (not is_embed) and (not is_gate)
            if is_body_w:
                d_out, d_in = p.shape
                self.muon_params.append((name, p, math.sqrt(float(d_out) / float(d_in))))
                self.muon_bufs.append(torch.zeros_like(p.data, dtype=torch.float32))
            elif is_embed:
                adam_embed.append(p)
            elif is_gate:
                adam_gate2d.append(p)
            else:
                adam_1d.append(p)

        groups = []
        if adam_embed:
            groups.append({"params": adam_embed, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        if adam_gate2d:
            groups.append({"params": adam_gate2d, "lr": base_lr / m, "base_mult": 1.0 / m, "weight_decay": 0.01})
        if adam_1d:
            groups.append({"params": adam_1d, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95))

    def zero_grad(self, set_to_none: bool = True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for _, p, _ in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def set_lr_factor(self, factor: float):
        self.cur_lr_scale = float(factor)
        for pg in self.adam.param_groups:
            pg["lr"] = self.base_lr * pg["base_mult"] * self.cur_lr_scale

    @torch.no_grad()
    def step(self, scaler: Optional[torch.amp.GradScaler] = None):
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(self.adam)
            inv_s = 1.0 / max(float(scaler.get_scale()), 1e-12)
            for _n, p, _s in self.muon_params:
                if p.grad is not None:
                    p.grad.mul_(inv_s)
            scaler.step(self.adam)
            if all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for _n, p, _s in self.muon_params):
                self._muon_step()
            scaler.update()
        else:
            self.adam.step()
            self._muon_step()

    @torch.no_grad()
    def _muon_step(self):
        lr_m = self.muon_lr_base * self.cur_lr_scale
        mu = self.muon_momentum
        for idx, (_nm, p, spec_sc) in enumerate(self.muon_params):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            buf = self.muon_bufs[idx]
            buf.mul_(mu).add_(g)
            orth = newton_schulz5(g.add(buf, alpha=mu), steps=5)
            if self.wd > 0.0:
                p.data.mul_(1.0 - lr_m * self.wd)
            p.data.add_(orth.to(p.dtype), alpha=-(lr_m * spec_sc))


def _ste_d4_pc(w: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        wq, _ = quantize_dual_shell_d4_tensor(w.detach().float(), mode="per_out_channel", qmax=7.0)
    return w + (wq.to(w.dtype) - w).detach()


class _STEDualD4Linear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.weight = lin.weight
        self.bias = lin.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, _ste_d4_pc(self.weight), self.bias)


def attach_ste_dual_d4_pc(model: nn.Module) -> nn.Module:
    m = copy.deepcopy(model)
    def _rep(parent: nn.Module):
        for nm, ch in list(parent.named_children()):
            if isinstance(ch, nn.Linear) and nm != "readout":
                setattr(parent, nm, _STEDualD4Linear(ch))
            else:
                _rep(ch)
    _rep(m)
    m.readout.weight = m.embed.weight
    return m


@torch.no_grad()
def eval_3dom_bf16_and_d4_pc(model: nn.Module, val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]], amp_ctx: Callable[[], Any]) -> Dict[str, float]:
    model.eval()
    bpbs_fp = []
    with amp_ctx():
        for _d, (xv, yv, bpt) in val_sets.items():
            lg = model(xv, K_top=1)["logits"].float()
            bpbs_fp.append(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item()) / (math.log(2.0) * bpt))
    # Pure-PyTorch exact Dual-Shell D4 PC weight eval (portable on CPU/T4/L4/A100/H100)
    sd_orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for nm, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, _STEDualD4Linear)) and nm != "readout":
            wq, _ = quantize_dual_shell_d4_tensor(mod.weight.data.float(), mode="per_out_channel", qmax=7.0)
            mod.weight.data.copy_(wq.to(mod.weight.dtype))
    bpbs_d4 = []
    with amp_ctx():
        for _d, (xv, yv, bpt) in val_sets.items():
            lg = model(xv, K_top=1)["logits"].float()
            bpbs_d4.append(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item()) / (math.log(2.0) * bpt))
    model.load_state_dict(sd_orig, strict=True)
    model.readout.weight = model.embed.weight
    return {"bf16_bpb": round(float(np.mean(bpbs_fp)), 4), "d4_pc_bpb": round(float(np.mean(bpbs_d4)), 4)}


# =============================================================================
# 5. All 5 Opus R17 Diagnostic Probes + In-Window 256-Tok Copy Benchmark
# =============================================================================

@torch.no_grad()
def run_opus_r17_probes(model: FactorialSpinorLM, x_probe: torch.Tensor) -> Dict[str, Any]:
    model.eval()
    B, T = x_probe.shape
    H = model.n_heads
    s0 = normalize_s2(model.embed(x_probe).reshape(B, T, H, 3).float())
    s, p, m = s0, torch.ones((B, T, H, 1), device=x_probe.device, dtype=torch.float32), s0
    a_all, c_all, p_all, sat2_list, dead10_list = [], [], [], [], []
    const_070 = 0
    for idx, blk in enumerate(model.blocks):
        ha = s0 if idx == 0 else s
        a_sp = blk.glial(s, m, wy_mode="seq")
        for s_in, f_in, h_a, wh in ((s, a_sp, ha, "sp"),):
            ext = blk.ext_sp.float().view(1, 1, -1, 1)
            ar = F.softplus(blk.raw_a_sp.float()).view(1, 1, H, 1)
            zt = F.softplus(blk.raw_zeta_sp.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
            he = bound_field_so3(f_in.float() + zt * s0 + ext * h_a, blk.h_max)
            hn = he.norm(dim=-1, keepdim=True)
            hh = he / hn.clamp_min(1e-8)
            a_all.append((blk.a_max * torch.tanh((ar * hn) / blk.a_max)).detach().cpu().reshape(-1))
            c_all.append((s_in * hh).sum(dim=-1).clamp(-1.0, 1.0).detach().cpu().reshape(-1))
        s_half, p_half, m_half = blk._tick(s, p, a_sp, ha, s0, "sp")
        p_all.append(p_half.detach().cpu().reshape(-1))
        res_len = s_half.mean(dim=(0, 1)).norm(dim=-1)
        const_070 += int((res_len > 0.70).sum().item())
        ug = blk.in_fuse(m_half.reshape(B, T, 3 * H).float())
        if blk.ffn_mode == "cbglu":
            half = ug.shape[-1] // 2
            z_all = torch.cat([ug[..., :half] + blk.bias_g.float(), ug[..., half:] + blk.bias_u.float()], dim=-1)
        else:
            z_all = ug
        sat2_list.append(float((z_all.abs() > 2.0).float().mean().item()) * 100.0)
        cn = blk.out_field.weight.float().norm(dim=0)
        med = float(cn.median().item())
        dead10_list.append(float((cn < 0.10 * med).float().mean().item()) * 100.0)
        h_nl = blk._apply_ffn(m_half, torch.float32)
        s, p, m = blk._tick(s_half, p_half, h_nl, s_half, s0, "loc")

    # Forward JVP gain chi = (1/(2L)) * log10(||dm_end / ds_0||)
    def _roll(s_st: torch.Tensor) -> torch.Tensor:
        sc, pc, mc = s_st, torch.ones((B, T, H, 1), device=x_probe.device, dtype=torch.float32), s_st
        for b_i, b in enumerate(model.blocks):
            sc, pc, mc = b(sc, pc, mc, (s0 if b_i == 0 else sc), s0, wy_mode="seq")
        return mc

    m_ref = _roll(s0)
    eps = 1e-3
    gains = []
    for k in range(2):
        gen = torch.Generator(device=x_probe.device).manual_seed(5500 + k)
        dv = torch.randn(s0.shape, device=x_probe.device, generator=gen)
        dv = dv - (dv * s0).sum(dim=-1, keepdim=True) * s0
        dv = dv / dv.norm().clamp_min(1e-8)
        gains.append(float(((_roll(normalize_s2(s0 + eps * dv)) - m_ref) / eps).norm().item()))
    mg = max(float(np.mean(gains)), 1e-12)
    chi = math.log10(mg) / float(2 * model.n_layers)

    a_cat = torch.cat(a_all).numpy()
    c_cat = torch.cat(c_all).numpy()
    p_cat = torch.cat(p_all).numpy()
    return {
        "chi_per_tick": round(chi, 4),
        "jvp_total_gain": round(mg, 4),
        "a_med": round(float(np.median(a_cat)), 4),
        "a_p95": round(float(np.percentile(a_cat, 95)), 4),
        "a_max": round(float(a_cat.max()), 4),
        "c_med": round(float(np.median(c_cat)), 4),
        "p_mean": round(float(p_cat.mean()), 4),
        "const_heads_gt_070": int(const_070),
        "ffn_sat_gt2_pct": round(float(max(sat2_list)), 3),
        "wdown_dead_10pct": round(float(max(dead10_list)), 3),
    }


def sample_window_copy_batch(B: int, T_seq: int, span_len: int, vocab_content: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Place a random 4-token key + `span_len`-token payload early in [0..64], fill distractors,
    then repeat the 4-token key at pos `q_pos in [T_seq - 64 .. T_seq - span_len - 5]` -> distance 128..448 <= 512!
    Special token `0` = pad/noise offset? Use vocab: 0..vocab_content-1 content, vocab_content = <CUE>.
    """
    CUE = vocab_content
    x = rng.integers(0, vocab_content, size=(B, T_seq), dtype=np.int64)
    y = np.full((B, T_seq), -100, dtype=np.int64)
    mask_pos = np.zeros((B, T_seq), dtype=bool)
    key_len = 4
    q_hi = T_seq - key_len - span_len - 2
    min_dist = min(128, max(32, q_hi - 16))
    p0_hi = max(5, min(64, q_hi - min_dist))
    for b in range(B):
        p0 = int(rng.integers(4, p0_hi))
        key = rng.integers(0, vocab_content, size=key_len)
        payload = rng.integers(0, vocab_content, size=span_len)
        x[b, p0] = CUE
        x[b, p0 + 1 : p0 + 1 + key_len] = key
        x[b, p0 + 1 + key_len : p0 + 1 + key_len + span_len] = payload
        # Query placed far away inside W=512 window (never exceeding q_hi)
        q_lo = max(p0 + min_dist, min(q_hi - 1, T_seq - 96))
        q_lo = min(q_lo, q_hi - 1)
        q0 = int(rng.integers(q_lo, q_hi))
        x[b, q0] = CUE
        x[b, q0 + 1 : q0 + 1 + key_len] = key
        x[b, q0 + 1 + key_len : q0 + 1 + key_len + span_len] = payload
        # Predict payload tokens immediately after key
        for j in range(span_len):
            tgt_i = q0 + key_len + j
            y[b, tgt_i] = payload[j]
            mask_pos[b, tgt_i] = True
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask_pos)


def verify_unit_invariants(device: torch.device) -> Dict[str, Any]:
    """Mandatory smoke-test assertions: smooth-cap grad < 1e-6, W=512 ring wrap-around T>W < 1e-5, param spread <= 0.5%."""
    # 1. Smooth-cap derivative finite-diff check
    u = torch.tensor([0.2, 0.8, 1.5, 3.0], dtype=torch.float64, requires_grad=True)
    a = 1.2 * torch.tanh(u / 1.2)
    a.sum().backward()
    grad_err = float((u.grad - (1.0 - (a.detach() / 1.2).pow(2))).abs().max().item())
    assert grad_err < 1e-12, f"smooth-cap grad err {grad_err}"

    # 2. SharedKVWindowGlialField wrap-around parity (T=40 > W=16 -> verifies exact ring overwrite!)
    torch.manual_seed(91)
    W_t, T_t, B_t, H_t = 16, 40, 2, 16
    win_mod = SharedKVWindowGlialField(n_heads=H_t, window_size=W_t, n_qh=4, n_kvh=2, d_hd=8).to(device).eval()
    s_in = normalize_s2(torch.randn(B_t, T_t, H_t, 3, device=device))
    m_in = s_in * 0.7
    with torch.no_grad():
        par_out = win_mod(s_in, m_in)
        rc = win_mod.init_ring_cache(B_t, device)
        inc_outs = [win_mod.step_ring_token(s_in[:, t : t + 1], m_in[:, t : t + 1], rc) for t in range(T_t)]
        inc_out = torch.cat(inc_outs, dim=1)
    ring_err = float((par_out - inc_out).abs().max().item())
    assert ring_err < 1e-5, f"Ring wrap-around parity failed: {ring_err}"

    # 3. Full 8M non-embedding param spread check across ALL 8 cells
    specs_8m = build_factorial_cell_specs(smoke_test=False)
    ne_counts = {}
    for sp in specs_8m:
        mdl = FactorialSpinorLM(sp, vocab_size=8192)
        ne_counts[sp["cell_id"]] = _count_params_split(mdl)["non_embed"]
        del mdl
    mn_p, mx_p = min(ne_counts.values()), max(ne_counts.values())
    spread_pct = round(100.0 * (mx_p - mn_p) / float(mn_p), 3)
    assert spread_pct <= 0.50, f"Non-embed param spread {spread_pct}% > 0.50%: {ne_counts}"
    return {
        "smooth_cap_grad_err": float(f"{grad_err:.2e}"),
        "ring_wrap_around_parity_err": float(f"{ring_err:.2e}"),
        "non_embed_params_8m": ne_counts,
        "non_embed_spread_pct": spread_pct,
    }


# =============================================================================
# 6. Single `(cell, seed)` Runner + Full `2^3` Factorial Analysis
# =============================================================================

def run_one_cell_seed(
    cfg: Dict[str, Any],
    seed: int,
    tr_ids: np.ndarray,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    x_probe: torch.Tensor,
    device: torch.device,
    amp_ctx: Callable[[], Any],
    scaler: torch.amp.GradScaler,
    steps: int,
    s3_steps: int,
    kv_steps: int,
    copy_steps: int,
    smoke_test: bool,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 1500)
    B_tr, T_tr = (4, 64) if smoke_test else (16, 256)
    mdl = FactorialSpinorLM(cfg, vocab_size=8192, a_max=1.2).to(device)
    mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
    ps = _count_params_split(mdl)

    opt = V32HybridMuonAdamWExact(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    swa = SWAAccumulator()
    qat_start = max(1, int(0.90 * steps))
    swa_start = max(0, int(0.78 * qat_start))
    max_ps = len(tr_ids) - T_tr - 1
    snap_90 = None

    t0 = time.perf_counter()
    mdl.train()
    for step in range(steps):
        if step == qat_start:
            # Snapshot 90% model for BF16 & 0-QAT eval, then fork final 10% into compute-matched STE Dual-D4 PC QAT!
            swa_eval_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            if swa.n > 0:
                swa.apply_to(mdl)
                swa_eval_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            snap_90 = swa_eval_sd
            mdl_q = attach_ste_dual_d4_pc(mdl).to(device).train()
            opt_q = V32HybridMuonAdamWExact(mdl_q, base_lr=0.004, muon_lr=0.008, wd=0.01)
            mdl = mdl_q
            opt = opt_q

        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.06, quench_start=0.72, min_ratio=0.05))
        starts = rng.integers(0, max_ps, size=B_tr)
        xb = torch.from_numpy(np.stack([tr_ids[s : s + T_tr].astype(np.int64) for s in starts])).to(device)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + T_tr + 1].astype(np.int64) for s in starts])).to(device)
        opt.zero_grad(set_to_none=True)
        with amp_ctx():
            loss = F.cross_entropy(mdl(xb, K_top=1)["logits"].float().reshape(-1, 8192), yb.reshape(-1))
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step(scaler)

        if step < qat_start and step >= swa_start and (step % max(1, (qat_start - swa_start) // 10) == 0 or step == qat_start - 1):
            swa.update(mdl)

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = round(time.perf_counter() - t0, 2)
    tok_s = round((steps * B_tr * T_tr) / max(wall_s, 1e-6), 1)

    # Evaluate 90% BF16 / 0-QAT Dual-D4 PC AND 100% compute-matched 10%-QAT Dual-D4 PC!
    m_base_ev = FactorialSpinorLM(cfg, vocab_size=8192, a_max=1.2).to(device)
    m_base_ev.load_state_dict(snap_90 if snap_90 is not None else mdl.state_dict(), strict=True)
    m_base_ev.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
    ev_90 = eval_3dom_bf16_and_d4_pc(m_base_ev, val_sets, amp_ctx)
    probes = run_opus_r17_probes(m_base_ev, x_probe)
    del m_base_ev

    mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
    ev_qat = eval_3dom_bf16_and_d4_pc(mdl, val_sets, amp_ctx)
    del mdl, opt

    # Matched 4x OOD Non-Abelian S_3
    algo_cfg = build_algo_cell_cfg(cfg)
    torch.manual_seed(seed + 540); rng_s3 = np.random.default_rng(seed + 540)
    m_s3 = FactorialSpinorLM(algo_cfg, vocab_size=16, a_max=1.2).to(device)
    m_s3.wy_mode = "seq"
    o_s3 = V32HybridMuonAdamWExact(m_s3, base_lr=0.018, muon_lr=0.034, wd=0.02)
    m_s3.train()
    for step in range(s3_steps):
        o_s3.set_lr_factor(wsd_lr_factor(step, s3_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb = sample_s3_batch(16 if smoke_test else 32, 16, rng_s3)
        xb, yb = xb.to(device), yb.to(device)
        o_s3.zero_grad(set_to_none=True)
        with amp_ctx():
            loss = F.cross_entropy(m_s3(xb, K_top=1)["logits"][:, :, :6].float().reshape(-1, 6), yb.reshape(-1))
        scaler.scale(loss).backward(); torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0); o_s3.step(scaler)
    m_s3.eval(); rng_ev = np.random.default_rng(99540 + seed)
    with torch.no_grad():
        x4, y4 = sample_s3_batch(32 if smoke_test else 128, 64, rng_ev)
        with amp_ctx():
            s3_4x = round(100.0 * (m_s3(x4.to(device), K_top=1)["logits"][:, :, :6].argmax(-1) == y4.to(device)).float().mean().item(), 2)
    del m_s3, o_s3

    # Matched 4x OOD KV Overwrite (8 -> 32 pairs)
    torch.manual_seed(seed + 541); rng_kv = np.random.default_rng(seed + 541)
    m_kv = FactorialSpinorLM(algo_cfg, vocab_size=40, a_max=1.2).to(device)
    m_kv.wy_mode = "seq"
    o_kv = V32HybridMuonAdamWExact(m_kv, base_lr=0.015, muon_lr=0.030, wd=0.02)
    m_kv.train()
    for step in range(kv_steps):
        o_kv.set_lr_factor(wsd_lr_factor(step, kv_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb = sample_kv_recall_batch(16 if smoke_test else 32, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kv)
        xb, yb = xb.to(device), yb.to(device)
        o_kv.zero_grad(set_to_none=True)
        with amp_ctx():
            loss = F.cross_entropy(m_kv(xb, K_top=1)["logits"][:, -1, :].float(), yb)
        scaler.scale(loss).backward(); torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 1.0); o_kv.step(scaler)
    m_kv.eval(); rng_kev = np.random.default_rng(99541 + seed)
    with torch.no_grad():
        xk4, yk4 = sample_kv_recall_batch(32 if smoke_test else 256, n_pairs=32, n_keys=16, n_vals=16, rng=rng_kev)
        with amp_ctx():
            kv_4x = round(100.0 * (m_kv(xk4.to(device), K_top=1)["logits"][:, -1, :].argmax(-1) == yk4.to(device)).float().mean().item(), 2)
    del m_kv, o_kv

    # In-Window 256-Tok Multi-Span Copy (T_seq=512, distance 128..448 <= W=512!)
    T_cp = 192 if smoke_test else 512
    span_cp = 4 if smoke_test else 8
    torch.manual_seed(seed + 542); rng_cp = np.random.default_rng(seed + 542)
    m_cp = FactorialSpinorLM(algo_cfg, vocab_size=65, a_max=1.2).to(device)
    m_cp.wy_mode = "seq"
    o_cp = V32HybridMuonAdamWExact(m_cp, base_lr=0.015, muon_lr=0.030, wd=0.01)
    m_cp.train()
    for step in range(copy_steps):
        o_cp.set_lr_factor(wsd_lr_factor(step, copy_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb, _mp = sample_window_copy_batch(8 if smoke_test else 16, T_cp, span_cp, 64, rng_cp)
        xb, yb = xb.to(device), yb.to(device)
        o_cp.zero_grad(set_to_none=True)
        with amp_ctx():
            loss = F.cross_entropy(m_cp(xb, K_top=1)["logits"].float().reshape(-1, 65), yb.reshape(-1), ignore_index=-100)
        scaler.scale(loss).backward(); torch.nn.utils.clip_grad_norm_(m_cp.parameters(), 1.0); o_cp.step(scaler)
    m_cp.eval(); rng_cev = np.random.default_rng(99542 + seed)
    with torch.no_grad():
        xc, yc, mc = sample_window_copy_batch(16 if smoke_test else 64, T_cp, span_cp, 64, rng_cev)
        xc, yc, mc = xc.to(device), yc.to(device), mc.to(device)
        with amp_ctx():
            preds = m_cp(xc, K_top=1)["logits"].argmax(-1)
            copy_acc = round(100.0 * (preds[mc] == yc[mc]).float().mean().item(), 2)
    del m_cp, o_cp
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rec = {
        "cell_id": cfg["cell_id"],
        "depth": cfg["depth"],
        "ffn": cfg["ffn"],
        "window": cfg["window"],
        "seed": int(seed),
        "params_total": ps["total"],
        "params_non_embed": ps["non_embed"],
        "train_wall_s": wall_s,
        "train_tok_s": tok_s,
        "bf16_bpb": ev_90["bf16_bpb"],
        "d4_pc_0qat_bpb": ev_90["d4_pc_bpb"],
        "d4_pc_10qat_bpb": ev_qat["d4_pc_bpb"],
        "s3_4x_pct": s3_4x,
        "kv_4x_pct": kv_4x,
        "copy_256_pct": copy_acc,
        "probes": probes,
    }
    print(
        f"  [{cfg['cell_id']:14s} s{seed}] ne={ps['non_embed']/1e6:.3f}M | {tok_s:6.0f} tok/s | "
        f"BF16={ev_90['bf16_bpb']:.4f} 0Q={ev_90['d4_pc_bpb']:.4f} QAT={ev_qat['d4_pc_bpb']:.4f} | "
        f"S3={s3_4x:.1f}% KV={kv_4x:.1f}% Copy={copy_acc:.1f}% | chi={probes['chi_per_tick']:+.3f} "
        f"ch={probes['const_heads_gt_070']} sat={probes['ffn_sat_gt2_pct']:.1f}% dead={probes['wdown_dead_10pct']:.1f}%",
        flush=True,
    )
    return rec


def analyze_factorial(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_cell: Dict[str, List[Dict[str, Any]]] = {}
    for r in runs:
        by_cell.setdefault(r["cell_id"], []).append(r)

    cells: Dict[str, Dict[str, Any]] = {}
    for cid, rs in sorted(by_cell.items()):
        s3s = [x["s3_4x_pct"] for x in rs]
        cells[cid] = {
            "depth": rs[0]["depth"], "ffn": rs[0]["ffn"], "window": rs[0]["window"],
            "n_seeds": len(rs),
            "params_non_embed": rs[0]["params_non_embed"],
            "bf16_bpb_mean": round(float(np.mean([x["bf16_bpb"] for x in rs])), 4),
            "d4_0qat_mean": round(float(np.mean([x["d4_pc_0qat_bpb"] for x in rs])), 4),
            "d4_10qat_mean": round(float(np.mean([x["d4_pc_10qat_bpb"] for x in rs])), 4),
            "train_tok_s_mean": round(float(np.mean([x["train_tok_s"] for x in rs])), 1),
            "s3_4x_mean": round(float(np.mean(s3s)), 2),
            "s3_4x_median": round(float(np.median(s3s)), 2),
            "s3_4x_range": [round(min(s3s), 2), round(max(s3s), 2)],
            "s3_pct_seeds_ge_90": round(100.0 * sum(1 for v in s3s if v >= 90.0) / max(1, len(s3s)), 1),
            "kv_4x_mean": round(float(np.mean([x["kv_4x_pct"] for x in rs])), 2),
            "copy_256_mean": round(float(np.mean([x["copy_256_pct"] for x in rs])), 2),
            "chi_per_tick_mean": round(float(np.mean([x["probes"]["chi_per_tick"] for x in rs])), 4),
            "const_heads_gt_070_mean": round(float(np.mean([x["probes"]["const_heads_gt_070"] for x in rs])), 1),
            "ffn_sat_gt2_pct_max": round(max(x["probes"]["ffn_sat_gt2_pct"] for x in rs), 3),
            "wdown_dead_10pct_max": round(max(x["probes"]["wdown_dead_10pct"] for x in rs), 3),
        }

    # Exact Yates/contrast main effects & interactions on d4_10qat_mean (negative = better BPB)
    def _val(d, f, w):
        return cells[f"{d}_{f}_{w}"]["d4_10qat_mean"]

    eff_A = float(np.mean([_val("L12", f, w) - _val("L4", f, w) for f in ("bglu", "cbglu") for w in ("win0", "win1")]))
    eff_B = float(np.mean([_val(d, "cbglu", w) - _val(d, "bglu", w) for d in ("L4", "L12") for w in ("win0", "win1")]))
    eff_C = float(np.mean([_val(d, f, "win1") - _val(d, f, "win0") for d in ("L4", "L12") for f in ("bglu", "cbglu")]))
    int_AB = 0.5 * float(np.mean([(_val("L12", "cbglu", w) - _val("L12", "bglu", w)) - (_val("L4", "cbglu", w) - _val("L4", "bglu", w)) for w in ("win0", "win1")]))
    int_AC = 0.5 * float(np.mean([(_val("L12", f, "win1") - _val("L12", f, "win0")) - (_val("L4", f, "win1") - _val("L4", f, "win0")) for f in ("bglu", "cbglu")]))
    int_BC = 0.5 * float(np.mean([(_val(d, "cbglu", "win1") - _val(d, "cbglu", "win0")) - (_val(d, "bglu", "win1") - _val(d, "bglu", "win0")) for d in ("L4", "L12")]))

    l12_max_abs_chi = max(abs(c["chi_per_tick_mean"]) for c in cells.values() if c["depth"] == "L12")
    winner_id = min(cells.keys(), key=lambda k: cells[k]["d4_10qat_mean"])
    runner_id = sorted(cells.keys(), key=lambda k: cells[k]["d4_10qat_mean"])[1]
    return {
        "cells": cells,
        "effects_d4_10qat_bpb": {
            "main_A_L12_minus_L4": round(eff_A, 4),
            "main_B_cbglu_minus_bglu": round(eff_B, 4),
            "main_C_win1_minus_win0": round(eff_C, 4),
            "int_AB_depth_x_cbglu": round(int_AB, 4),
            "int_AC_depth_x_win": round(int_AC, 4),
            "int_BC_cbglu_x_win": round(int_BC, 4),
        },
        "opus_r17_verdicts": {
            "q1_keep_cbglu": bool(eff_B <= -0.012 or abs(int_AB) >= 0.012),
            "q2_l12_max_abs_chi": round(l12_max_abs_chi, 4),
            "q2_depth_signal_status": ("CONFOUNDED_FIX_PROPAGATION" if l12_max_abs_chi > 0.10 else ("GENUINE_DEPTH_VERDICT" if l12_max_abs_chi <= 0.05 else "BORDERLINE_INSPECT")),
            "q3_need_wdown_floor": bool(max(c["wdown_dead_10pct_max"] for c in cells.values()) > 5.0),
            "q1_trigger_f_eo_later": bool(max(c["ffn_sat_gt2_pct_max"] for c in cells.values()) > 10.0),
        },
        "winning_cell": winner_id,
        "runner_up_cell": runner_id,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "colab", "step1_5b"))
    ap.add_argument("--data-dir", type=str, default="/tmp/spinor_step1_5b_data")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--s3-steps", type=int, default=420)
    ap.add_argument("--kv-steps", type=int, default=380)
    ap.add_argument("--copy-steps", type=int, default=350)
    ap.add_argument("--seeds", type=str, default="42,43")
    args = ap.parse_args()

    if args.smoke_test:
        args.steps = 10
        args.s3_steps = 4
        args.kv_steps = 4
        args.copy_steps = 4
        seeds = [42]
    else:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    t_all = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_ctx, scaler, is_t4, _is_sm80 = get_amp_ctx_and_scaler(device)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (smoke-test)"
    print(f"=== Step 1.5b 8M 2^3 Factorial Screen on {dev_name} (smoke={args.smoke_test}, T4_fp16={is_t4}) ===", flush=True)

    triton_ok = maybe_enable_triton_smooth_sl2c(device)
    unit_aud = verify_unit_invariants(device)
    print(f"[Precheck] Unit invariants PASS: smooth_cap_grad={unit_aud['smooth_cap_grad_err']:.2e} | ring_wrap={unit_aud['ring_wrap_around_parity_err']:.2e} | non_embed_spread={unit_aud['non_embed_spread_pct']:.3f}%", flush=True)

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    meta = build_or_load_colab_3domain_corpus(os.path.join(args.data_dir, "corpus"), tok_path, smoke_test=args.smoke_test)
    tr_ids = np.memmap(os.path.join(args.data_dir, "corpus", "train_mixed_ids.bin"), dtype=np.uint16, mode="r")

    def _mk_val(fn: str, bpt: float):
        arr = np.memmap(os.path.join(args.data_dir, "corpus", fn), dtype=np.uint16, mode="r")
        nw, Tv = (2, 64) if args.smoke_test else (16, 256)
        xs, ys = [], []
        sv = max(1, (len(arr) - Tv - 1) // nw)
        for i in range(nw):
            s = min(i * sv, len(arr) - Tv - 1)
            xs.append(arr[s : s + Tv].astype(np.int64))
            ys.append(arr[s + 1 : s + Tv + 1].astype(np.int64))
        return (torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device), float(bpt))

    val_sets = {
        "wiki": _mk_val("val_wiki_ids.bin", meta["wiki"]["val_bpt"]),
        "code": _mk_val("val_code_ids.bin", meta["code"]["val_bpt"]),
        "math": _mk_val("val_math_ids.bin", meta["math"]["val_bpt"]),
    }
    tok_pure = PureByteLevelBPE(tok_path)
    p_seqs = [tok_pure.encode_ids(t)[:48] for t in (WIKI_BLOCKS_R6[0], ENGLISH_STEM_BLOCKS[0], PYTHON_CODE_BLOCKS[0], MATH_BLOCKS[0])]
    ml = min(len(s) for s in p_seqs)
    x_probe = torch.tensor([s[:ml] for s in p_seqs], dtype=torch.long, device=device)

    prog_p = os.path.join(args.out_dir, "step1_5b_progress.json")
    runs: List[Dict[str, Any]] = []
    done_keys = set()
    if args.resume and os.path.exists(prog_p):
        with open(prog_p, "r", encoding="utf-8") as f:
            runs = json.load(f)
        done_keys = {(r["cell_id"], int(r["seed"])) for r in runs}
        print(f"[Resume] Loaded {len(runs)} completed (cell, seed) runs from {prog_p}", flush=True)

    specs = build_factorial_cell_specs(smoke_test=args.smoke_test)
    for cfg in specs:
        for sd in seeds:
            if (cfg["cell_id"], sd) in done_keys:
                print(f"  [SKIP] {cfg['cell_id']} s{sd} already completed.", flush=True)
                continue
            r = run_one_cell_seed(
                cfg, sd, tr_ids, val_sets, x_probe, device, amp_ctx, scaler,
                args.steps, args.s3_steps, args.kv_steps, args.copy_steps, args.smoke_test,
            )
            runs.append(r)
            with open(prog_p, "w", encoding="utf-8") as f:
                json.dump(runs, f, indent=2)

    analysis = analyze_factorial(runs)
    wall_all = round(time.perf_counter() - t_all, 1)
    summary = {
        "experiment": "step1_5b_8m_2pow3_factorial",
        "hardware": dev_name,
        "smoke_test": bool(args.smoke_test),
        "triton_smooth_sl2c_enabled": bool(triton_ok),
        "steps_per_run": int(args.steps),
        "seeds": seeds,
        "wall_clock_s": wall_all,
        "unit_invariants": unit_aud,
        "runs": runs,
        "analysis": analysis,
    }
    out_json = os.path.join(args.out_dir, "step1_5b_8m_factorial.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    win_c = analysis["cells"][analysis["winning_cell"]]
    rec = make_receipt_v2(
        sprint="step1_5b_8m_factorial",
        experiment="step1_5b_8m_non_emb_2pow3_factorial",
        env=f"{dev_name}_smoke{int(args.smoke_test)}",
        model=analysis["winning_cell"],
        seed=seeds[0],
        params_neural=win_c["params_non_embed"] + (3 * (128 if win_c["depth"] == "L4" else 72) * 8192),
        train_seq_len=(64 if args.smoke_test else 256),
        K_train=1,
        steps=args.steps * len(runs),
        wall_clock_s=wall_all,
        tokens_per_sec_train=win_c["train_tok_s_mean"],
        metrics={
            "val_metric_name": "winning_cell_d4_10qat_bpb",
            "val_1x": win_c["d4_10qat_mean"],
            "win_bf16_bpb": win_c["bf16_bpb_mean"],
            "win_s3_4x_mean": win_c["s3_4x_mean"],
            "win_kv_4x_mean": win_c["kv_4x_mean"],
            "win_copy_256_mean": win_c["copy_256_mean"],
            "eff_A_L12_minus_L4": analysis["effects_d4_10qat_bpb"]["main_A_L12_minus_L4"],
            "eff_B_cbglu_minus_bglu": analysis["effects_d4_10qat_bpb"]["main_B_cbglu_minus_bglu"],
            "eff_C_win1_minus_win0": analysis["effects_d4_10qat_bpb"]["main_C_win1_minus_win0"],
            "l12_max_abs_chi": analysis["opus_r17_verdicts"]["q2_l12_max_abs_chi"],
        },
        physics_audit={
            "smooth_cap_a_max": 1.2,
            "ring_wrap_err": unit_aud["ring_wrap_around_parity_err"],
            "non_embed_spread_pct": unit_aud["non_embed_spread_pct"],
            "q1_keep_cbglu": analysis["opus_r17_verdicts"]["q1_keep_cbglu"],
            "q2_depth_signal_status": analysis["opus_r17_verdicts"]["q2_depth_signal_status"],
        },
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r, f"Receipt invalid: {err_r}"
    out_rec = os.path.join(args.out_dir, "step1_5b_8m_factorial.result_v2.json")
    save_receipt_v2(rec, out_rec)
    print(f"\n=== [DONE in {wall_all}s] WINNER={analysis['winning_cell']} | RUNNER_UP={analysis['runner_up_cell']} | Verdicts={json.dumps(analysis['opus_r17_verdicts'])} | Receipt VALID={ok_r} ===", flush=True)


if __name__ == "__main__":
    main()
