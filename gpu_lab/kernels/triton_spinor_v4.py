"""
Round 15 (`Exp 36B`) — Fused SM 8.9 Triton `Spinor v4` Physics Kernels
=======================================================================
Self-contained inside `gpu_lab/kernels/`:
  1. `triton_sl2c_gibbs_tick`: Singularity-free, frame-free 3D `SL(2, C)` step (simultaneous Larmor
     precession `b = raw_b * |H|` + Lorentz boost `a = softplus(raw_a) * |H|` in overflow-free
     `sech(a) / tanh(a)` coordinates — ZERO `arccos/tan` pole NaNs, exact `||s_new|| == 1.000000`!)
     + GENERIC Gibbs purity relaxation (`tau = tanh(|H|)`, `p_new = tau + (p - tau) * exp(-lam)`,
     ZERO Eq. 7 magic constants, ZERO tripartite EMA, ZERO redundant Cayley+Aberration double boost!).
  2. `exact_rho_sl2c_step`: Exact real-3D `2x2` Bloch-ball density-matrix `SL(2, C)` step
     (`m_new = (1 - d_h) * (sech(a) * m_perp_rot + (c_m + tanh(a)) * H_hat) / (1 + c_m * tanh(a))`),
     which stays strictly inside the unit Bloch ball `||m|| <= 1 - d_h` and naturally dips purity on
     anti-parallel conflict `s = -H_hat`!
  3. `deltaproduct2_wy_scan`: Exact 2-step Householder `DeltaProduct-2` (`beta_1, beta_2 in (0, 2)`)
     via `2*T` interleaving directly into our verified zero-inversion `triton_wy_cluster_delta_train`
     (falls back cleanly to `triton_cluster_delta_scan` for short/non-multiple-of-16 lengths).
"""

from __future__ import annotations
import json
import time
from typing import Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from gpu_lab.kernels.triton_spinor_ops import triton_cluster_delta_scan
from gpu_lab.kernels.triton_wy_prefill import triton_wy_cluster_delta_train


# =============================================================================
# 1. Fused Frame-Free 3D `SL(2, C)` + GENERIC Gibbs Purity Kernel (Fwd + Bwd)
# =============================================================================

@triton.jit
def _sl2c_gibbs_fwd_kernel(
    s_ptr, p_ptr, f_ptr, hanc_ptr, s0_ptr,
    ext_ptr, arate_ptr, brate_ptr, zeta_ptr, lam_ptr,
    sn_ptr, pn_ptr, mn_ptr,
    N_total, H,
    h_max: tl.constexpr,
    a_max: tl.constexpr,
    PER_HEAD_EXT: tl.constexpr,
    BLOCK_N: tl.constexpr,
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

    # 1. Effective field H = bound_field_so3(f + zeta * s0 + ext * h_anc, h_max)
    hrx = fx + zeta * s0x + ext_s * hax
    hry = fy + zeta * s0y + ext_s * hay
    hrz = fz + zeta * s0z + ext_s * haz

    r = tl.sqrt(hrx * hrx + hry * hry + hrz * hrz)
    r_safe = tl.maximum(r, 1e-8)
    s_rad = h_max * libdevice.tanh(r / h_max) / r_safe
    hx = hrx * s_rad
    hy = hry * s_rad
    hz = hrz * s_rad

    hn = tl.sqrt(hx * hx + hy * hy + hz * hz)
    hn_safe = tl.maximum(hn, 1e-8)
    inv_hn = tl.where(hn > 1e-8, 1.0 / hn_safe, 0.0)
    hhx = hx * inv_hn
    hhy = hy * inv_hn
    hhz = hz * inv_hn

    # 2. Frame-free 3D SL(2, C) step (overflow-free sech(a)/tanh(a) form, ZERO pole singularities!)
    a_val = tl.minimum(a_rate * hn, a_max)
    b_val = b_rate * hn

    c = tl.minimum(tl.maximum(sx * hhx + sy * hhy + sz * hhz, -1.0), 1.0)
    spx = sx - c * hhx
    spy = sy - c * hhy
    spz = sz - c * hhz

    # H_hat x s_perp
    ux = hhy * spz - hhz * spy
    uy = hhz * spx - hhx * spz
    uz = hhx * spy - hhy * spx

    cb = tl.cos(b_val)
    sb = tl.sin(b_val)
    rx = spx * cb + ux * sb
    ry = spy * cb + uy * sb
    rz = spz * cb + uz * sb

    e_a = tl.exp(-a_val)
    e2_a = e_a * e_a
    inv_1pe2 = 1.0 / (1.0 + e2_a)
    sech = (2.0 * e_a) * inv_1pe2
    one_m_th = (2.0 * e2_a) * inv_1pe2
    th = (1.0 - e2_a) * inv_1pe2
    den = tl.maximum((1.0 + c) - c * one_m_th, 1e-5)
    inv_den = 1.0 / den
    cth = (1.0 + c) - one_m_th

    snx_r = (sech * rx + cth * hhx) * inv_den
    sny_r = (sech * ry + cth * hhy) * inv_den
    snz_r = (sech * rz + cth * hhz) * inv_den
    inv_sn = tl.rsqrt(tl.maximum(snx_r * snx_r + sny_r * sny_r + snz_r * snz_r, 1e-12))
    snx = snx_r * inv_sn
    sny = sny_r * inv_sn
    snz = snz_r * inv_sn

    # 3. GENERIC Gibbs Purity Relaxation (ZERO Eq. 7 magic constants!)
    tau = libdevice.tanh(hn)
    dec = tl.exp(-lam)
    p_raw = tau + (p_prev - tau) * dec
    p_new = tl.minimum(tl.maximum(p_raw, 0.02), 1.0)

    tl.store(sn_ptr + off3 + 0, snx, mask=mask)
    tl.store(sn_ptr + off3 + 1, sny, mask=mask)
    tl.store(sn_ptr + off3 + 2, snz, mask=mask)
    tl.store(pn_ptr + idx, p_new, mask=mask)
    tl.store(mn_ptr + off3 + 0, p_new * snx, mask=mask)
    tl.store(mn_ptr + off3 + 1, p_new * sny, mask=mask)
    tl.store(mn_ptr + off3 + 2, p_new * snz, mask=mask)


@triton.jit
def _sl2c_gibbs_bwd_kernel(
    s_ptr, p_ptr, f_ptr, hanc_ptr, s0_ptr,
    ext_ptr, arate_ptr, brate_ptr, zeta_ptr, lam_ptr,
    gsn_ptr, gpn_ptr, gmn_ptr,
    gs_ptr, gp_ptr, gf_ptr, ghanc_ptr, gs0_ptr,
    gext_ptr, garate_ptr, gbrate_ptr, gzeta_ptr, glam_ptr,
    N_total, H,
    h_max: tl.constexpr,
    a_max: tl.constexpr,
    PER_HEAD_EXT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < N_total
    h_idx = idx % H
    off3 = idx * 3

    # --- Recompute forward in registers (ZERO saved 3D HBM activations!) ---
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
    th_r = libdevice.tanh(r / h_max)
    s_rad = h_max * th_r / r_safe
    hx = hrx * s_rad
    hy = hry * s_rad
    hz = hrz * s_rad

    hn = tl.sqrt(hx * hx + hy * hy + hz * hz)
    hn_safe = tl.maximum(hn, 1e-8)
    inv_hn = tl.where(hn > 1e-8, 1.0 / hn_safe, 0.0)
    hhx = hx * inv_hn
    hhy = hy * inv_hn
    hhz = hz * inv_hn

    a_raw = a_rate * hn
    a_val = tl.minimum(a_raw, a_max)
    b_val = b_rate * hn

    c_raw = sx * hhx + sy * hhy + sz * hhz
    c = tl.minimum(tl.maximum(c_raw, -1.0), 1.0)
    spx = sx - c * hhx
    spy = sy - c * hhy
    spz = sz - c * hhz

    ux = hhy * spz - hhz * spy
    uy = hhz * spx - hhx * spz
    uz = hhx * spy - hhy * spx

    cb = tl.cos(b_val)
    sb = tl.sin(b_val)
    rx = spx * cb + ux * sb
    ry = spy * cb + uy * sb
    rz = spz * cb + uz * sb

    e_a = tl.exp(-a_val)
    e2_a = e_a * e_a
    inv_1pe2 = 1.0 / (1.0 + e2_a)
    sech = (2.0 * e_a) * inv_1pe2
    one_m_th = (2.0 * e2_a) * inv_1pe2
    th = (1.0 - e2_a) * inv_1pe2
    den_raw = (1.0 + c) - c * one_m_th
    den = tl.maximum(den_raw, 1e-5)
    inv_den = 1.0 / den
    cth = (1.0 + c) - one_m_th

    snx_r = (sech * rx + cth * hhx) * inv_den
    sny_r = (sech * ry + cth * hhy) * inv_den
    snz_r = (sech * rz + cth * hhz) * inv_den
    inv_sn = tl.rsqrt(tl.maximum(snx_r * snx_r + sny_r * sny_r + snz_r * snz_r, 1e-12))
    snx = snx_r * inv_sn
    sny = sny_r * inv_sn
    snz = snz_r * inv_sn

    tau = libdevice.tanh(hn)
    dec = tl.exp(-lam)
    p_raw = tau + (p_prev - tau) * dec
    p_new = tl.minimum(tl.maximum(p_raw, 0.02), 1.0)

    # --- Incoming Gradients ---
    gsnx = tl.load(gsn_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    gsny = tl.load(gsn_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    gsnz = tl.load(gsn_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
    gpn = tl.load(gpn_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    gmnx = tl.load(gmn_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    gmny = tl.load(gmn_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    gmnz = tl.load(gmn_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

    # 1. Backprop m_new = p_new * s_new, then exact tangent-plane pullback through unit-norm re-projection
    gsnx = gsnx + p_new * gmnx
    gsny = gsny + p_new * gmny
    gsnz = gsnz + p_new * gmnz
    gpn = gpn + (snx * gmnx + sny * gmny + snz * gmnz)

    gsn_dot_sn = gsnx * snx + gsny * sny + gsnz * snz
    gsnx = (gsnx - gsn_dot_sn * snx) * inv_sn
    gsny = (gsny - gsn_dot_sn * sny) * inv_sn
    gsnz = (gsnz - gsn_dot_sn * snz) * inv_sn

    # 2. Backprop Gibbs Purity Law
    g_pr = tl.where((p_raw > 0.02) & (p_raw < 1.0), gpn, 0.0)
    tl.store(gp_ptr + idx, g_pr * dec, mask=mask)
    g_tau = g_pr * (1.0 - dec)
    g_lam = g_pr * (p_prev - tau) * (-dec)
    g_hn_acc = g_tau * (1.0 - tau * tau)

    # 3. Backprop SL(2, C) step: s_raw = (sech * r + (c + th) * hhat) / den
    gnx = gsnx * inv_den
    gny = gsny * inv_den
    gnz = gsnz * inv_den
    g_den = -(gsnx * snx_r + gsny * sny_r + gsnz * snz_r) * inv_den
    g_den_raw = tl.where(den_raw > 1e-5, g_den, 0.0)

    grx = sech * gnx
    gry = sech * gny
    grz = sech * gnz
    g_sech = gnx * rx + gny * ry + gnz * rz
    g_cth = gnx * hhx + gny * hhy + gnz * hhz

    ghhat_x = cth * gnx
    ghhat_y = cth * gny
    ghhat_z = cth * gnz

    g_c = g_cth + g_den_raw * th
    g_th = g_cth + g_den_raw * c
    g_a = g_th * (sech * sech) + g_sech * (-th * sech)
    g_a_raw = tl.where(a_raw < a_max, g_a, 0.0)

    # 4. Backprop s_perp_rot = s_perp * cb + (hhat x s_perp) * sb
    g_b = grx * (-spx * sb + ux * cb) + gry * (-spy * sb + uy * cb) + grz * (-spz * sb + uz * cb)

    # g_sperp = cb * g_r + sb * (g_r x hhat)
    gspx = cb * grx + sb * (gry * hhz - grz * hhy)
    gspy = cb * gry + sb * (grz * hhx - grx * hhz)
    gspz = cb * grz + sb * (grx * hhy - gry * hhx)

    # g_hhat += sb * (s_perp x g_r)
    ghhat_x = ghhat_x + sb * (spy * grz - spz * gry)
    ghhat_y = ghhat_y + sb * (spz * grx - spx * grz)
    ghhat_z = ghhat_z + sb * (spx * gry - spy * grx)

    # 5. Backprop s_perp = s - c * hhat
    gs_x = gspx
    gs_y = gspy
    gs_z = gspz
    g_c = g_c - (gspx * hhx + gspy * hhy + gspz * hhz)
    ghhat_x = ghhat_x - c * gspx
    ghhat_y = ghhat_y - c * gspy
    ghhat_z = ghhat_z - c * gspz

    # 6. Backprop c = clamp(<s, hhat>, -1, 1)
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

    # 7. Backprop a_raw = a_rate * hn, b_val = b_rate * hn, hhat = h / (hn + 1e-6)
    g_arate = g_a_raw * hn
    g_brate = g_b * hn
    g_hn_acc = g_hn_acc + g_a_raw * a_rate + g_b * b_rate

    ghhat_dot_h = ghhat_x * hx + ghhat_y * hy + ghhat_z * hz
    c_hn = tl.where(hn > 1e-8, (g_hn_acc - ghhat_dot_h * inv_hn * inv_hn) * inv_hn, 0.0)
    ghx = ghhat_x * inv_hn + c_hn * hx
    ghy = ghhat_y * inv_hn + c_hn * hy
    ghz = ghhat_z * inv_hn + c_hn * hz

    # 8. Backprop bound_field_so3
    sech2_r = 1.0 - th_r * th_r
    gh_dot_hr = ghx * hrx + ghy * hry + ghz * hrz
    coeff_r = tl.where(r > 1e-8, (sech2_r - s_rad) / (r_safe * r_safe), 0.0)
    ghrx = ghx * s_rad + hrx * (gh_dot_hr * coeff_r)
    ghry = ghy * s_rad + hry * (gh_dot_hr * coeff_r)
    ghrz = ghz * s_rad + hrz * (gh_dot_hr * coeff_r)

    # 9. Backprop h_raw = f + zeta * s0 + ext * h_anc
    tl.store(gf_ptr + off3 + 0, ghrx, mask=mask)
    tl.store(gf_ptr + off3 + 1, ghry, mask=mask)
    tl.store(gf_ptr + off3 + 2, ghrz, mask=mask)
    tl.store(ghanc_ptr + off3 + 0, ext_s * ghrx, mask=mask)
    tl.store(ghanc_ptr + off3 + 1, ext_s * ghry, mask=mask)
    tl.store(ghanc_ptr + off3 + 2, ext_s * ghrz, mask=mask)
    tl.store(gs0_ptr + off3 + 0, zeta * ghrx, mask=mask)
    tl.store(gs0_ptr + off3 + 1, zeta * ghry, mask=mask)
    tl.store(gs0_ptr + off3 + 2, zeta * ghrz, mask=mask)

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


class _TritonSL2CGibbsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, p, f_in, h_anc, s0_bnd, ext, a_rate, b_rate, zeta, lam, h_max: float = 4.0, a_max: float = 6.0):
        B, T, H, _ = s.shape
        p_shape = p.shape
        s_c = s.float().contiguous()
        p_c = p.float().contiguous().reshape(B, T, H)
        f_c = f_in.float().contiguous()
        ha_c = h_anc.float().contiguous()
        s0_c = s0_bnd.float().contiguous()

        ext_c = ext.float().contiguous().reshape(-1)
        ar_c = a_rate.float().contiguous().reshape(-1)
        br_c = b_rate.float().contiguous().reshape(-1)
        zt_c = zeta.float().contiguous().reshape(-1)
        lm_c = lam.float().contiguous().reshape(-1)
        per_head_ext = (ext_c.numel() == H)

        s_new = torch.empty((B, T, H, 3), device=s.device, dtype=torch.float32)
        p_new = torch.empty((B, T, H), device=s.device, dtype=torch.float32)
        m_new = torch.empty((B, T, H, 3), device=s.device, dtype=torch.float32)

        N_total = B * T * H
        BLOCK_N = 256
        _sl2c_gibbs_fwd_kernel[(triton.cdiv(N_total, BLOCK_N),)](
            s_c, p_c, f_c, ha_c, s0_c,
            ext_c, ar_c, br_c, zt_c, lm_c,
            s_new, p_new, m_new,
            N_total, H,
            h_max=float(h_max), a_max=float(a_max),
            PER_HEAD_EXT=per_head_ext, BLOCK_N=BLOCK_N,
        )
        ctx.save_for_backward(s_c, p_c, f_c, ha_c, s0_c, ext_c, ar_c, br_c, zt_c, lm_c)
        ctx.meta = (
            B, T, H, p_shape, ext.shape, float(h_max), float(a_max), per_head_ext,
            s.dtype, p.dtype, f_in.dtype, h_anc.dtype, s0_bnd.dtype,
            ext.dtype, a_rate.dtype, b_rate.dtype, zeta.dtype, lam.dtype,
        )
        return s_new, p_new.reshape(p_shape), m_new

    @staticmethod
    def backward(ctx, g_sn, g_pn, g_mn):
        s_c, p_c, f_c, ha_c, s0_c, ext_c, ar_c, br_c, zt_c, lm_c = ctx.saved_tensors
        (
            B, T, H, p_shape, ext_shape, h_max, a_max, per_head_ext,
            s_dt, p_dt, f_dt, ha_dt, s0_dt, ext_dt, ar_dt, br_dt, zt_dt, lm_dt,
        ) = ctx.meta

        gsn_c = g_sn.float().contiguous() if g_sn is not None else torch.zeros_like(s_c)
        gpn_c = g_pn.float().contiguous().reshape(B, T, H) if g_pn is not None else torch.zeros_like(p_c)
        gmn_c = g_mn.float().contiguous() if g_mn is not None else torch.zeros_like(s_c)

        gs = torch.empty_like(s_c)
        gp = torch.empty_like(p_c)
        gf = torch.empty_like(f_c)
        gha = torch.empty_like(ha_c)
        gs0 = torch.empty_like(s0_c)
        gext = torch.zeros_like(ext_c)
        gar = torch.zeros_like(ar_c)
        gbr = torch.zeros_like(br_c)
        gzt = torch.zeros_like(zt_c)
        glm = torch.zeros_like(lm_c)

        N_total = B * T * H
        BLOCK_N = 256
        _sl2c_gibbs_bwd_kernel[(triton.cdiv(N_total, BLOCK_N),)](
            s_c, p_c, f_c, ha_c, s0_c,
            ext_c, ar_c, br_c, zt_c, lm_c,
            gsn_c, gpn_c, gmn_c,
            gs, gp, gf, gha, gs0,
            gext, gar, gbr, gzt, glm,
            N_total, H,
            h_max=h_max, a_max=a_max,
            PER_HEAD_EXT=per_head_ext, BLOCK_N=BLOCK_N,
        )
        return (
            gs.to(s_dt), gp.reshape(p_shape).to(p_dt), gf.to(f_dt), gha.to(ha_dt), gs0.to(s0_dt),
            gext.reshape(ext_shape).to(ext_dt), gar.to(ar_dt), gbr.to(br_dt), gzt.to(zt_dt), glm.to(lm_dt),
            None, None,
        )


def triton_sl2c_gibbs_tick(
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
    a_max: float = 6.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Singularity-free 3D SL(2, C) + GENERIC Gibbs purity tick (ZERO Eq.7 constants, ZERO tripartite!)."""
    a_rate = F.softplus(raw_a.float()).clamp(0.01, 4.0)
    b_rate = raw_b.float().clamp(-4.0, 4.0)
    zeta = F.softplus(raw_zeta.float()).clamp(0.0, 1.50)
    lam = F.softplus(raw_lam.float()).clamp(0.01, 6.0)
    return _TritonSL2CGibbsFn.apply(s, p, f_in, h_anc, s0_bnd, ext, a_rate, b_rate, zeta, lam, h_max, a_max)


def eager_sl2c_gibbs_tick(
    s, p, f_in, h_anc, s0_bnd, ext, raw_a, raw_b, raw_zeta, raw_lam, h_max: float = 4.0, a_max: float = 6.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, _ = s.shape
    sf = s.float()
    pf = p.float().reshape(B, T, H, 1)
    a_rate = F.softplus(raw_a.float()).clamp(0.01, 4.0).view(1, 1, H, 1)
    b_rate = raw_b.float().clamp(-4.0, 4.0).view(1, 1, H, 1)
    zeta = F.softplus(raw_zeta.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
    lam = F.softplus(raw_lam.float()).clamp(0.01, 6.0).view(1, 1, H, 1)
    ext_v = ext.float().reshape(1, 1, -1, 1)

    h_raw = f_in.float() + zeta * s0_bnd.float() + ext_v * h_anc.float()
    r = h_raw.norm(dim=-1, keepdim=True)
    h = h_raw * (h_max * torch.tanh(r / h_max) / r.clamp_min(1e-8))
    hn = h.norm(dim=-1, keepdim=True)
    h_hat = torch.where(hn > 1e-8, h / hn.clamp_min(1e-8), torch.zeros_like(h))

    a = (a_rate * hn).clamp_max(a_max)
    b = b_rate * hn
    c = (sf * h_hat).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    s_perp = sf - c * h_hat
    u = torch.cross(h_hat, s_perp, dim=-1)
    s_perp_rot = s_perp * torch.cos(b) + u * torch.sin(b)
    e_a = torch.exp(-a)
    e2_a = e_a * e_a
    inv_1pe2 = 1.0 / (1.0 + e2_a)
    sech = (2.0 * e_a) * inv_1pe2
    one_m_th = (2.0 * e2_a) * inv_1pe2
    den = ((1.0 + c) - c * one_m_th).clamp_min(1e-5)
    s_raw = (sech * s_perp_rot + ((1.0 + c) - one_m_th) * h_hat) / den
    s_new = s_raw * torch.rsqrt((s_raw * s_raw).sum(dim=-1, keepdim=True).clamp_min(1e-12))

    tau = torch.tanh(hn)
    p_new = (tau + (pf - tau) * torch.exp(-lam)).clamp(0.02, 1.0)
    m_new = p_new * s_new
    return s_new, p_new.reshape(p.shape), m_new


# =============================================================================
# 2. Exact Real-3D 2x2 Density-Matrix SL(2, C) Step (`M1b_v4_exact_rho`)
# =============================================================================

def exact_rho_sl2c_step(
    m_prev: torch.Tensor,     # [B, T, H, 3] Bloch vector inside B^3 (||m|| <= 1)
    f_in: torch.Tensor,       # [B, T, H, 3]
    h_anc: torch.Tensor,      # [B, T, H, 3]
    s0_bnd: torch.Tensor,     # [B, T, H, 3]
    ext: torch.Tensor,        # [1, 1, H, 1]
    raw_a: torch.Tensor,      # [H]
    raw_b: torch.Tensor,      # [H]
    raw_zeta: torch.Tensor,   # [H]
    raw_depol: torch.Tensor,  # [H] -> depol_h = 0.25 * sigmoid(raw_depol) in (0, 0.25)
    h_max: float = 4.0,
    a_max: float = 6.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact real-3D `2x2` Bloch density-matrix `SL(2, C)` update (automatically dips purity on conflict `s = -H_hat`!)."""
    B, T, H, _ = m_prev.shape
    mf = m_prev.float()
    a_rate = F.softplus(raw_a.float()).clamp(0.01, 4.0).view(1, 1, H, 1)
    b_rate = raw_b.float().clamp(-4.0, 4.0).view(1, 1, H, 1)
    zeta = F.softplus(raw_zeta.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
    depol = (0.25 * torch.sigmoid(raw_depol.float())).view(1, 1, H, 1)
    ext_v = ext.float().reshape(1, 1, -1, 1)

    h_raw = f_in.float() + zeta * s0_bnd.float() + ext_v * h_anc.float()
    r = h_raw.norm(dim=-1, keepdim=True)
    h = h_raw * (h_max * torch.tanh(r / h_max) / r.clamp_min(1e-8))
    hn = h.norm(dim=-1, keepdim=True)
    h_hat = torch.where(hn > 1e-8, h / hn.clamp_min(1e-8), torch.zeros_like(h))

    a = (a_rate * hn).clamp_max(a_max)
    b = b_rate * hn
    c_m = (mf * h_hat).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    m_perp = mf - c_m * h_hat
    u = torch.cross(h_hat, m_perp, dim=-1)
    m_perp_rot = m_perp * torch.cos(b) + u * torch.sin(b)

    e_a = torch.exp(-a)
    e2_a = e_a * e_a
    inv_1pe2 = 1.0 / (1.0 + e2_a)
    sech = (2.0 * e_a) * inv_1pe2
    one_m_th = (2.0 * e2_a) * inv_1pe2
    den = ((1.0 + c_m) - c_m * one_m_th).clamp_min(1e-5)
    m_new = (1.0 - depol) * (sech * m_perp_rot + ((1.0 + c_m) - one_m_th) * h_hat) / den
    p_new = m_new.norm(dim=-1, keepdim=True).clamp(0.02, 1.0)
    s_new = m_new / (m_new.norm(dim=-1, keepdim=True) + 1e-6)
    return s_new, p_new, m_new


# =============================================================================
# 3. Exact 2-Step Householder `DeltaProduct-2` (`beta_1, beta_2 in (0, 2)`) via WY!
# =============================================================================

def deltaproduct2_wy_scan(
    q: torch.Tensor,      # [B, T, Nc, d_k]
    k1: torch.Tensor,     # [B, T, Nc, d_k]
    v1: torch.Tensor,     # [B, T, Nc, d_v]
    b1: torch.Tensor,     # [B, T, Nc] in (0, 2)
    k2: torch.Tensor,     # [B, T, Nc, d_k]
    v2: torch.Tensor,     # [B, T, Nc, d_v]
    b2: torch.Tensor,     # [B, T, Nc] in (0, 2)
    gamma: torch.Tensor,  # [B, T, Nc] in (0, 1)
    use_wy: bool = True,
) -> torch.Tensor:
    """Exact 2-step Householder `DeltaProduct-2` recurrence:
      M_t^{(1)} = gamma_t M_{t-1} + b1_t k1_t (v1_t - k1_t^T M_{t-1})
      M_t^{(2)} = 1.0 * M_t^{(1)} + b2_t k2_t (v2_t - k2_t^T M_t^{(1)})
      o_t       = q_t^T M_t^{(2)}
    Executed via 2*T interleaving into our exact zero-inversion `triton_wy_cluster_delta_train`!
    """
    B, T, Nc, dk = q.shape
    dv = v1.shape[-1]
    T2 = 2 * T

    # Interleave even=step1, odd=step2 along time dim
    q_2 = torch.stack([q, q], dim=2).reshape(B, T2, Nc, dk)
    k_2 = torch.stack([k1, k2], dim=2).reshape(B, T2, Nc, dk)
    v_2 = torch.stack([v1, v2], dim=2).reshape(B, T2, Nc, dv)
    b_2 = torch.stack([b1, b2], dim=2).reshape(B, T2, Nc)
    g_2 = torch.stack([gamma, torch.ones_like(gamma)], dim=2).reshape(B, T2, Nc)

    if use_wy and q.is_cuda and T2 >= 64 and (T2 % 32 == 0) and dk <= 64 and dv <= 64:
        out_2 = triton_wy_cluster_delta_train(q_2, k_2, v_2, b_2, g_2, chunk_size=32, input_precision="ieee")
    else:
        out_2 = triton_cluster_delta_scan(q_2, k_2, v_2, b_2, g_2)
    return out_2[:, 1::2].contiguous()


# =============================================================================
# 4. Built-In Parity, Pole-Singularity & Beta in (0, 2) DeltaProduct-2 Verification
# =============================================================================

def verify_spinor_v4_kernels(device: torch.device) -> dict:
    torch.manual_seed(15360)
    B, T, H = 4, 64, 96
    s = F.normalize(torch.randn(B, T, H, 3, device=device), dim=-1)
    p = 0.25 + 0.70 * torch.rand(B, T, H, 1, device=device)
    f_in = torch.randn(B, T, H, 3, device=device) * 1.2
    h_anc = F.normalize(torch.randn(B, T, H, 3, device=device), dim=-1)
    s0_bnd = F.normalize(torch.randn(B, T, H, 3, device=device), dim=-1)
    ext = torch.randn(1, 1, H, 1, device=device) * 0.3 + 0.4
    raw_a = torch.randn(H, device=device) * 0.4 + 0.3
    raw_b = torch.randn(H, device=device) * 0.8
    raw_zeta = torch.randn(H, device=device) * 0.3 - 1.2
    raw_lam = torch.randn(H, device=device) * 0.4 - 0.8

    ins = [s, p, f_in, h_anc, s0_bnd, ext, raw_a, raw_b, raw_zeta, raw_lam]
    nms = ["s", "p", "f_in", "h_anc", "s0_bnd", "ext", "raw_a", "raw_b", "raw_zeta", "raw_lam"]
    ref_in = [x.detach().clone().requires_grad_(True) for x in ins]
    tri_in = [x.detach().clone().requires_grad_(True) for x in ins]
    gs, gp, gm = torch.randn_like(s), torch.randn_like(p), torch.randn_like(s)

    sr, pr, mr = eager_sl2c_gibbs_tick(*ref_in)
    st, pt, mt = triton_sl2c_gibbs_tick(*tri_in)
    fwd_diff = max(float((sr - st).abs().max()), float((pr - pt).abs().max()), float((mr - mt).abs().max()))
    norm_err = float((st.norm(dim=-1) - 1.0).abs().max())

    ((sr * gs).sum() + (pr * gp).sum() + (mr * gm).sum()).backward()
    ((st * gs).sum() + (pt * gp).sum() + (mt * gm).sum()).backward()
    bwd_diffs = {nm: float((a.grad - b.grad).abs().max()) for nm, a, b in zip(nms, ref_in, tri_in)}
    bwd_rel = {nm: float((a.grad - b.grad).abs().max() / (a.grad.abs().max().clamp_min(1e-6))) for nm, a, b in zip(nms, ref_in, tri_in)}
    bwd_max_abs_grad = {nm: float(a.grad.abs().max()) for nm, a in zip(nms, ref_in)}
    max_bwd = max(bwd_diffs.values())
    max_bwd_rel = max(bwd_rel.values())
    print("  [SL2C bwd abs]:", {k: f"{v:.2e}" for k, v in bwd_diffs.items()}, flush=True)
    print("  [SL2C bwd rel]:", {k: f"{v:.2e}" for k, v in bwd_rel.items()}, flush=True)
    print("  [SL2C max |g|]:", {k: f"{v:.2e}" for k, v in bwd_max_abs_grad.items()}, flush=True)

    # Adversarial North/South Pole & Zero-Field check (exact c = +1, -1, H = 0!)
    pole_ok = True
    for mode in ("north_pole", "south_pole", "zero_field"):
        sa = torch.zeros(2, 16, 32, 3, device=device)
        sa[..., 2] = 1.0
        sa = sa.requires_grad_(True)
        pa = torch.full((2, 16, 32, 1), 0.7, device=device, requires_grad=True)
        fa = torch.zeros_like(sa)
        if mode == "north_pole":
            fa[..., 2] = 3.0
        elif mode == "south_pole":
            fa[..., 2] = -3.0
        fa = fa.requires_grad_(True)
        s0a = torch.zeros_like(sa)
        haa = torch.zeros_like(sa)
        s_o, p_o, m_o = triton_sl2c_gibbs_tick(sa, pa, fa, haa, s0a, ext[:1, :1, :32], raw_a[:32], raw_b[:32], raw_zeta[:32], raw_lam[:32])
        (s_o.pow(2).sum() + p_o.pow(2).sum() + m_o.pow(2).sum()).backward()
        if not (torch.isfinite(s_o).all() and torch.isfinite(sa.grad).all() and torch.isfinite(fa.grad).all()):
            pole_ok = False

    # Verify DeltaProduct-2 with beta_1, beta_2 in (0, 2) via WY vs exact sequential PyTorch loop!
    Bd, Td, Nc, dk, dv = 2, 64, 3, 32, 24
    q1 = F.normalize(torch.randn(Bd, Td, Nc, dk, device=device), dim=-1).requires_grad_(True)
    k1 = F.normalize(torch.randn(Bd, Td, Nc, dk, device=device), dim=-1).requires_grad_(True)
    v1 = F.normalize(torch.randn(Bd, Td, Nc, dv, device=device), dim=-1).requires_grad_(True)
    b1 = (2.0 * torch.sigmoid(torch.randn(Bd, Td, Nc, device=device))).detach().requires_grad_(True)
    k2 = F.normalize(torch.randn(Bd, Td, Nc, dk, device=device), dim=-1).requires_grad_(True)
    v2 = F.normalize(torch.randn(Bd, Td, Nc, dv, device=device), dim=-1).requires_grad_(True)
    b2 = (2.0 * torch.sigmoid(torch.randn(Bd, Td, Nc, device=device))).detach().requires_grad_(True)
    gm_t = (0.2 + 0.79 * torch.sigmoid(torch.randn(Bd, Td, Nc, device=device))).detach().requires_grad_(True)

    dp_in1 = [q1, k1, v1, b1, k2, v2, b2, gm_t]
    dp_in2 = [x.detach().clone().requires_grad_(True) for x in dp_in1]
    god = torch.randn(Bd, Td, Nc, dv, device=device)

    # Exact sequential reference
    M = torch.zeros((Bd, Nc, dk, dv), device=device)
    outs_ref = []
    for t in range(Td):
        u1 = dp_in1[3][:, t, :, None] * (dp_in1[2][:, t] - torch.einsum("bhk,bhkv->bhv", dp_in1[1][:, t], M))
        M = dp_in1[7][:, t, :, None, None] * M + torch.einsum("bhk,bhv->bhkv", dp_in1[1][:, t], u1)
        u2 = dp_in1[6][:, t, :, None] * (dp_in1[5][:, t] - torch.einsum("bhk,bhkv->bhv", dp_in1[4][:, t], M))
        M = M + torch.einsum("bhk,bhv->bhkv", dp_in1[4][:, t], u2)
        outs_ref.append(torch.einsum("bhk,bhkv->bhv", dp_in1[0][:, t], M))
    o_dp_ref = torch.stack(outs_ref, dim=1)
    o_dp_wy = deltaproduct2_wy_scan(*dp_in2, use_wy=True)
    dp_fwd_err = float((o_dp_ref - o_dp_wy).abs().max())
    (o_dp_ref * god).sum().backward()
    (o_dp_wy * god).sum().backward()
    dp_bwd_err = max(float((a.grad - b.grad).abs().max()) for a, b in zip(dp_in1, dp_in2))

    # Verify exact_rho conflict purity dip (s = -H_hat -> purity drops cleanly!)
    m_c = torch.zeros(1, 1, 4, 3, device=device); m_c[..., 2] = -0.9
    f_c = torch.zeros(1, 1, 4, 3, device=device); f_c[..., 2] = 2.0
    _, p_dip, m_dip = exact_rho_sl2c_step(
        m_c, f_c, torch.zeros_like(m_c), torch.zeros_like(m_c),
        torch.zeros(1, 1, 4, 1, device=device), torch.full((4,), 0.4, device=device),
        torch.zeros(4, device=device), torch.full((4,), -10.0, device=device),
        torch.full((4,), -4.0, device=device),
    )
    rho_dip_ok = bool(float(p_dip.mean().item()) < 0.85 and float(m_dip.norm(dim=-1).max().item()) <= 1.0)

    res = {
        "sl2c_fwd_max_diff": float(f"{fwd_diff:.2e}"),
        "sl2c_bwd_max_diff": float(f"{max_bwd:.2e}"),
        "sl2c_bwd_max_rel": float(f"{max_bwd_rel:.2e}"),
        "sl2c_bwd_worst": max(bwd_diffs, key=bwd_diffs.get),
        "sl2c_s2_norm_err": float(f"{norm_err:.2e}"),
        "sl2c_poles_3of3_finite": pole_ok,
        "deltaproduct2_beta02_wy_fwd_err": float(f"{dp_fwd_err:.2e}"),
        "deltaproduct2_beta02_wy_bwd_err": float(f"{dp_bwd_err:.2e}"),
        "exact_rho_conflict_dip_ok": rho_dip_ok,
        "all_pass": bool(fwd_diff < 5e-5 and max_bwd_rel < 5e-5 and norm_err < 1e-6 and pole_ok and dp_fwd_err < 1e-5 and dp_bwd_err < 1e-4 and rho_dip_ok),
    }
    return res


if __name__ == "__main__":
    assert torch.cuda.is_available()
    r = verify_spinor_v4_kernels(torch.device("cuda"))
    print(json.dumps(r, indent=2), flush=True)
    assert r["all_pass"], f"Spinor v4 kernel check failed: {r}"
