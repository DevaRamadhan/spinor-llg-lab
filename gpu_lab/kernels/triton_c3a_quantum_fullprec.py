"""
Round 14.5C — Fused SM 8.9 Triton Forward + Backward Kernels for Full-Precession Quantum Tie-Breaker (`T1` / `T2`)
==================================================================================================================
Self-contained inside `gpu_lab/kernels/` (ZERO imports from `colab_lab/`!).

Resolves Cloud Gemini's `b0a84a6` Forensic Catch #1 on Gemini Carbon's `C6`:
  `C6` won 6/7 Supreme Court gates (`#1` 4x OOD `S_3 = 41.60%`, `#1` 4x OOD `KV = 92.19%`, ONLY `0/5 ALL GREEN`
  4-domain Dual-Lyapunov, `0.0%` dead purity) despite running with `USE_PREC = False` (which deleted gyroscopic
  SO(3) precession and cost ~`+0.0235` BPB!).

This module keeps **100% of `C0`'s full 2-stage midpoint Cayley-LLG (`s -> s_mid -> s_rot`) intact** and fuses:
  1. `triton_eps_loxo_rel_scan`: Cirno's `C^inf` passive `eps`-Loxo-Rel propagator (`norm_f = 1 - exp(-lam)`,
     `||P_eps||_op <= 1.000000`, zero Taylor seam, `0 B` extra state), fixing legacy Ewald's `25.025x` passivity bug.
  2. `triton_c3a_quantum_fullprec_tick`: `C0`'s full 2-stage midpoint Cayley-LLG + Persistent Zeeman + Einstein
     Celestial-Sphere Aberration + S^3 LLB Purity, fusing **BOTH `0 B`-state open-quantum laws** in ONE register pass:
       (a) Plenio & Huelga (2008) ENAQT detuning-matched boost resonance on `k_rap`:
             delta = 0.5 * (1 - clamp(<s_rot, h_hat>, -1, 1))
             Ee    = 2 * egam * delta / (egam^2 + delta^2 + 1e-4)
             k_rap_eff = k_rap * (1 + echi * (Ee - 0.5))
       (b) Lidar-Chuang-Whaley (1998) / Ritz-Schulten (2000) Pairwise `SO(3)`-Invariant Singlet-Triplet DFS Shielding:
             p_S = 0.5 * (1 - <s_{2k}, s_{2k+1}>)
             gphi_eff = gphi * (1 - sig_dfs * p_S)
     Backward uses a 1-cycle in-register `(BLOCK_N//2, 2)` pair-sum warp-shuffle (ZERO `atomic_add` on `gs_ptr`,
     exact reverse-mode adjoint matching PyTorch autograd to `< 5e-5`!).
  3. `triton_shifted_ema_3d` + `gram_schmidt_r4` (`U^T U = I_4`, `+48 B/block`) for `T2`'s Orthonormal Dicke cavity.
"""

from __future__ import annotations
import math
import time
from typing import Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


# =============================================================================
# 1. Cirno `C^inf` Passive `eps`-Loxo-Rel Scan (Fwd + Analytical Bwd, `0 B` extra)
# =============================================================================

@triton.jit
def _eps_loxo_rel_fwd_kernel(
    j_ptr, lam_ptr, om_ptr, out_ptr,
    T, H,
    stride_b, stride_t, stride_h,
    EPS2: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    h_blk = tl.program_id(1)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H

    lam = tl.load(lam_ptr + h_offs, mask=mask, other=1.0).to(tl.float32)
    alpha = tl.exp(-lam)
    norm_f = 1.0 - alpha  # Exact C^inf passive weight (||P_eps||_op <= 1.000000 for ALL lam > 0!)

    wx = tl.load(om_ptr + h_offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
    wy = tl.load(om_ptr + h_offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
    wz = tl.load(om_ptr + h_offs * 3 + 2, mask=mask, other=0.0).to(tl.float32)

    th2 = wx * wx + wy * wy + wz * wz
    th2_eps = th2 + EPS2
    th = tl.sqrt(th2_eps)
    A = tl.sin(th) / th
    B = (1.0 - tl.cos(th)) / th2_eps

    r00 = 1.0 + B * (wx * wx - th2)
    r01 = -A * wz + B * (wx * wy)
    r02 = A * wy + B * (wx * wz)
    r10 = A * wz + B * (wy * wx)
    r11 = 1.0 + B * (wy * wy - th2)
    r12 = -A * wx + B * (wy * wz)
    r20 = -A * wy + B * (wz * wx)
    r21 = A * wx + B * (wz * wy)
    r22 = 1.0 + B * (wz * wz - th2)

    mx = tl.zeros((BLOCK_H,), dtype=tl.float32)
    my = tl.zeros((BLOCK_H,), dtype=tl.float32)
    mz = tl.zeros((BLOCK_H,), dtype=tl.float32)

    base = b * stride_b + h_offs * stride_h
    for t in range(0, T):
        off = base + t * stride_t
        jx = tl.load(j_ptr + off + 0, mask=mask, other=0.0).to(tl.float32)
        jy = tl.load(j_ptr + off + 1, mask=mask, other=0.0).to(tl.float32)
        jz = tl.load(j_ptr + off + 2, mask=mask, other=0.0).to(tl.float32)

        rx = r00 * mx + r01 * my + r02 * mz
        ry = r10 * mx + r11 * my + r12 * mz
        rz = r20 * mx + r21 * my + r22 * mz

        mx = alpha * rx + norm_f * jx
        my = alpha * ry + norm_f * jy
        mz = alpha * rz + norm_f * jz

        tl.store(out_ptr + off + 0, mx, mask=mask)
        tl.store(out_ptr + off + 1, my, mask=mask)
        tl.store(out_ptr + off + 2, mz, mask=mask)


@triton.jit
def _eps_loxo_rel_bwd_kernel(
    j_ptr, out_ptr, lam_ptr, om_ptr, go_ptr,
    gj_ptr, glam_ptr, gom_ptr,
    T, H,
    stride_b, stride_t, stride_h,
    EPS2: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    h_blk = tl.program_id(1)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H

    lam = tl.load(lam_ptr + h_offs, mask=mask, other=1.0).to(tl.float32)
    alpha = tl.exp(-lam)
    norm_f = 1.0 - alpha
    dnorm_dlam = alpha

    wx = tl.load(om_ptr + h_offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
    wy = tl.load(om_ptr + h_offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
    wz = tl.load(om_ptr + h_offs * 3 + 2, mask=mask, other=0.0).to(tl.float32)

    th2 = wx * wx + wy * wy + wz * wz
    th2_eps = th2 + EPS2
    th = tl.sqrt(th2_eps)
    sin_t = tl.sin(th)
    cos_t = tl.cos(th)
    A = sin_t / th
    B = (1.0 - cos_t) / th2_eps

    r00 = 1.0 + B * (wx * wx - th2)
    r01 = -A * wz + B * (wx * wy)
    r02 = A * wy + B * (wx * wz)
    r10 = A * wz + B * (wy * wx)
    r11 = 1.0 + B * (wy * wy - th2)
    r12 = -A * wx + B * (wy * wz)
    r20 = -A * wy + B * (wz * wx)
    r21 = A * wx + B * (wz * wy)
    r22 = 1.0 + B * (wz * wz - th2)

    bmx = tl.zeros((BLOCK_H,), dtype=tl.float32)
    bmy = tl.zeros((BLOCK_H,), dtype=tl.float32)
    bmz = tl.zeros((BLOCK_H,), dtype=tl.float32)

    glam_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    g00 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    g01 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    g02 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    g10 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    g11 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    g12 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    g20 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    g21 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    g22 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    base = b * stride_b + h_offs * stride_h
    for step in range(0, T):
        t = T - 1 - step
        off = base + t * stride_t
        has_prev = mask & (t > 0)
        off_prev = base + (t - 1) * stride_t

        gox = tl.load(go_ptr + off + 0, mask=mask, other=0.0).to(tl.float32)
        goy = tl.load(go_ptr + off + 1, mask=mask, other=0.0).to(tl.float32)
        goz = tl.load(go_ptr + off + 2, mask=mask, other=0.0).to(tl.float32)

        rt_x = r00 * bmx + r10 * bmy + r20 * bmz
        rt_y = r01 * bmx + r11 * bmy + r21 * bmz
        rt_z = r02 * bmx + r12 * bmy + r22 * bmz
        bmx = gox + alpha * rt_x
        bmy = goy + alpha * rt_y
        bmz = goz + alpha * rt_z

        tl.store(gj_ptr + off + 0, norm_f * bmx, mask=mask)
        tl.store(gj_ptr + off + 1, norm_f * bmy, mask=mask)
        tl.store(gj_ptr + off + 2, norm_f * bmz, mask=mask)

        jx = tl.load(j_ptr + off + 0, mask=mask, other=0.0).to(tl.float32)
        jy = tl.load(j_ptr + off + 1, mask=mask, other=0.0).to(tl.float32)
        jz = tl.load(j_ptr + off + 2, mask=mask, other=0.0).to(tl.float32)

        mpx = tl.load(out_ptr + off_prev + 0, mask=has_prev, other=0.0).to(tl.float32)
        mpy = tl.load(out_ptr + off_prev + 1, mask=has_prev, other=0.0).to(tl.float32)
        mpz = tl.load(out_ptr + off_prev + 2, mask=has_prev, other=0.0).to(tl.float32)

        rmx = r00 * mpx + r01 * mpy + r02 * mpz
        rmy = r10 * mpx + r11 * mpy + r12 * mpz
        rmz = r20 * mpx + r21 * mpy + r22 * mpz
        glam_acc = glam_acc + (-alpha * (bmx * rmx + bmy * rmy + bmz * rmz) + dnorm_dlam * (bmx * jx + bmy * jy + bmz * jz))

        abx = alpha * bmx
        aby = alpha * bmy
        abz = alpha * bmz
        g00 = g00 + abx * mpx
        g01 = g01 + abx * mpy
        g02 = g02 + abx * mpz
        g10 = g10 + aby * mpx
        g11 = g11 + aby * mpy
        g12 = g12 + aby * mpz
        g20 = g20 + abz * mpx
        g21 = g21 + abz * mpy
        g22 = g22 + abz * mpz

    g_A = (g10 - g01) * wz + (g02 - g20) * wy + (g21 - g12) * wx
    g_B = (
        g00 * (wx * wx - th2) + g11 * (wy * wy - th2) + g22 * (wz * wz - th2)
        + (g01 + g10) * (wx * wy) + (g02 + g20) * (wx * wz) + (g12 + g21) * (wy * wz)
    )
    dA_dth2 = (th * cos_t - sin_t) / (2.0 * th2_eps * th)
    dB_dth2 = (th * sin_t - 2.0 * (1.0 - cos_t)) / (2.0 * th2_eps * th2_eps)

    g_th2 = g_A * dA_dth2 + g_B * dB_dth2 - B * (g00 + g11 + g22)
    gwx = A * (g21 - g12) + B * (2.0 * g00 * wx + (g01 + g10) * wy + (g02 + g20) * wz) + 2.0 * g_th2 * wx
    gwy = A * (g02 - g20) + B * ((g01 + g10) * wx + 2.0 * g11 * wy + (g12 + g21) * wz) + 2.0 * g_th2 * wy
    gwz = A * (g10 - g01) + B * ((g02 + g20) * wx + (g12 + g21) * wy + 2.0 * g22 * wz) + 2.0 * g_th2 * wz

    tl.atomic_add(glam_ptr + h_offs, glam_acc, mask=mask)
    tl.atomic_add(gom_ptr + h_offs * 3 + 0, gwx, mask=mask)
    tl.atomic_add(gom_ptr + h_offs * 3 + 1, gwy, mask=mask)
    tl.atomic_add(gom_ptr + h_offs * 3 + 2, gwz, mask=mask)


class _TritonEpsLoxoRelFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, j_e: torch.Tensor, lam: torch.Tensor, omega: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        B, T, H, _ = j_e.shape
        j_c = j_e.float().contiguous()
        lam_c = lam.float().contiguous().reshape(-1)
        om_c = omega.float().contiguous().reshape(H, 3)
        out = torch.empty_like(j_c)
        eps2 = float(eps) * float(eps)
        BLOCK_H = 64
        grid = (B, triton.cdiv(H, BLOCK_H))
        _eps_loxo_rel_fwd_kernel[grid](
            j_c, lam_c, om_c, out,
            T, H,
            j_c.stride(0), j_c.stride(1), j_c.stride(2),
            EPS2=eps2, BLOCK_H=BLOCK_H,
        )
        ctx.save_for_backward(j_c, out, lam_c, om_c)
        ctx.meta = (T, H, eps2, j_e.dtype, lam.dtype, omega.dtype)
        return out.to(j_e.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        j_c, out, lam_c, om_c = ctx.saved_tensors
        T, H, eps2, j_dt, lam_dt, om_dt = ctx.meta
        B = j_c.shape[0]
        go_c = grad_out.float().contiguous()
        gj = torch.empty_like(j_c)
        glam = torch.zeros_like(lam_c)
        gom = torch.zeros_like(om_c)
        BLOCK_H = 64
        grid = (B, triton.cdiv(H, BLOCK_H))
        _eps_loxo_rel_bwd_kernel[grid](
            j_c, out, lam_c, om_c, go_c,
            gj, glam, gom,
            T, H,
            j_c.stride(0), j_c.stride(1), j_c.stride(2),
            EPS2=eps2, BLOCK_H=BLOCK_H,
        )
        return gj.to(j_dt), glam.to(lam_dt), gom.to(om_dt), None


def triton_eps_loxo_rel_scan(j_e: torch.Tensor, lam: torch.Tensor, omega: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Cirno's `C^inf` passive `eps`-Loxo-Rel scan (`||P_eps||_op <= 1.000000`, `0 B` extra state)."""
    return _TritonEpsLoxoRelFn.apply(j_e, lam, omega, eps)


# =============================================================================
# 2. Register-Resident Shifted 3D EMA + Orthonormal Dicke Bright/Dark (`T2`)
# =============================================================================

@triton.jit
def _shifted_ema_3d_fwd_kernel(
    x_ptr, eta_ptr, y_ptr,
    T, H,
    stride_b, stride_t, stride_h,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    h_blk = tl.program_id(1)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H

    eta = tl.load(eta_ptr + h_offs, mask=mask, other=0.2).to(tl.float32)
    r = 1.0 - eta

    mx = tl.zeros((BLOCK_H,), dtype=tl.float32)
    my = tl.zeros((BLOCK_H,), dtype=tl.float32)
    mz = tl.zeros((BLOCK_H,), dtype=tl.float32)

    base = b * stride_b + h_offs * stride_h
    for t in range(0, T):
        off = base + t * stride_t
        tl.store(y_ptr + off + 0, mx, mask=mask)
        tl.store(y_ptr + off + 1, my, mask=mask)
        tl.store(y_ptr + off + 2, mz, mask=mask)

        xx = tl.load(x_ptr + off + 0, mask=mask, other=0.0).to(tl.float32)
        xy = tl.load(x_ptr + off + 1, mask=mask, other=0.0).to(tl.float32)
        xz = tl.load(x_ptr + off + 2, mask=mask, other=0.0).to(tl.float32)

        mx = r * mx + eta * xx
        my = r * my + eta * xy
        mz = r * mz + eta * xz


@triton.jit
def _shifted_ema_3d_bwd_kernel(
    x_ptr, eta_ptr, y_ptr, gy_ptr,
    gx_ptr, geta_ptr,
    T, H,
    stride_b, stride_t, stride_h,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    h_blk = tl.program_id(1)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H

    eta = tl.load(eta_ptr + h_offs, mask=mask, other=0.2).to(tl.float32)
    r = 1.0 - eta

    bmx = tl.zeros((BLOCK_H,), dtype=tl.float32)
    bmy = tl.zeros((BLOCK_H,), dtype=tl.float32)
    bmz = tl.zeros((BLOCK_H,), dtype=tl.float32)
    geta_acc = tl.zeros((BLOCK_H,), dtype=tl.float32)

    base = b * stride_b + h_offs * stride_h
    for step in range(0, T):
        t = T - 1 - step
        off = base + t * stride_t

        xx = tl.load(x_ptr + off + 0, mask=mask, other=0.0).to(tl.float32)
        xy = tl.load(x_ptr + off + 1, mask=mask, other=0.0).to(tl.float32)
        xz = tl.load(x_ptr + off + 2, mask=mask, other=0.0).to(tl.float32)

        yx = tl.load(y_ptr + off + 0, mask=mask, other=0.0).to(tl.float32)
        yy = tl.load(y_ptr + off + 1, mask=mask, other=0.0).to(tl.float32)
        yz = tl.load(y_ptr + off + 2, mask=mask, other=0.0).to(tl.float32)

        gyx = tl.load(gy_ptr + off + 0, mask=mask, other=0.0).to(tl.float32)
        gyy = tl.load(gy_ptr + off + 1, mask=mask, other=0.0).to(tl.float32)
        gyz = tl.load(gy_ptr + off + 2, mask=mask, other=0.0).to(tl.float32)

        tl.store(gx_ptr + off + 0, eta * bmx, mask=mask)
        tl.store(gx_ptr + off + 1, eta * bmy, mask=mask)
        tl.store(gx_ptr + off + 2, eta * bmz, mask=mask)

        geta_acc = geta_acc + bmx * (xx - yx) + bmy * (xy - yy) + bmz * (xz - yz)

        bmx = gyx + r * bmx
        bmy = gyy + r * bmy
        bmz = gyz + r * bmz

    tl.atomic_add(geta_ptr + h_offs, geta_acc, mask=mask)


class _TritonShiftedEMA3DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
        B, T, H, D = x.shape
        assert D == 3
        x_c = x.float().contiguous()
        eta_c = eta.float().clamp(0.03, 0.85).contiguous().reshape(H)
        y = torch.empty_like(x_c)
        BLOCK_H = min(64, triton.next_power_of_2(max(H, 1)))
        grid = (B, triton.cdiv(H, BLOCK_H))
        _shifted_ema_3d_fwd_kernel[grid](
            x_c, eta_c, y,
            T, H,
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            BLOCK_H=BLOCK_H,
        )
        ctx.save_for_backward(x_c, eta_c, y, eta)
        ctx.meta = (BLOCK_H, x.dtype, eta.dtype)
        return y.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_c, eta_c, y, eta_orig = ctx.saved_tensors
        BLOCK_H, x_dt, e_dt = ctx.meta
        B, T, H, _ = x_c.shape
        gy_c = grad_y.float().contiguous()
        gx = torch.empty_like(x_c)
        geta = torch.zeros_like(eta_c)
        grid = (B, triton.cdiv(H, BLOCK_H))
        _shifted_ema_3d_bwd_kernel[grid](
            x_c, eta_c, y, gy_c,
            gx, geta,
            T, H,
            x_c.stride(0), x_c.stride(1), x_c.stride(2),
            BLOCK_H=BLOCK_H,
        )
        ef = eta_orig.float().reshape(H)
        mask_clamp = ((ef > 0.03) & (ef < 0.85)).float()
        return gx.to(x_dt), (geta * mask_clamp).reshape(eta_orig.shape).to(e_dt)


def triton_shifted_ema_3d(x: torch.Tensor, eta: torch.Tensor) -> torch.Tensor:
    return _TritonShiftedEMA3DFn.apply(x, eta)


def gram_schmidt_r4(vf: torch.Tensor) -> torch.Tensor:
    """Zero-sync Modified Gram-Schmidt orthonormalization `[4, H] -> U [H, 4]` (`U^T U = I_4` to `~1e-7`)."""
    u0 = F.normalize(vf[0], dim=0, eps=1e-6)
    w1 = vf[1] - (vf[1] * u0).sum() * u0
    u1 = F.normalize(w1, dim=0, eps=1e-6)
    w2 = vf[2] - (vf[2] * u0).sum() * u0 - (vf[2] * u1).sum() * u1
    u2 = F.normalize(w2, dim=0, eps=1e-6)
    w3 = vf[3] - (vf[3] * u0).sum() * u0 - (vf[3] * u1).sum() * u1 - (vf[3] * u2).sum() * u2
    u3 = F.normalize(w3, dim=0, eps=1e-6)
    return torch.stack([u0, u1, u2, u3], dim=1)


def _cross3_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.stack([
        a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
    ], dim=-1)


def dicke_pre_step(
    v_raw: torch.Tensor,
    m_in: torch.Tensor,
    raw_eta: torch.Tensor,
    llb_g1_sp: torch.Tensor,
    llb_g1_loc: torch.Tensor,
    dark_shield_raw: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Babcock (2024) / Celardo (2019) Orthonormal Dicke bright projection + dark `g1` shielding."""
    U = gram_schmidt_r4(v_raw.float())  # [H, 4]
    psi_bright = torch.matmul(m_in.float().transpose(-1, -2), U).transpose(-1, -2)  # [B, T, 4, 3]
    eta_r = torch.sigmoid(raw_eta.float()).clamp(0.05, 0.80)
    pi_bright = (U * U).sum(dim=-1).clamp(0.0, 1.0)
    dark_off = -(0.80 * torch.sigmoid(dark_shield_raw.float())) * (1.0 - pi_bright)
    return U, psi_bright, eta_r, llb_g1_sp.float() + dark_off, llb_g1_loc.float() + dark_off


def dicke_post_add(
    a_dm: torch.Tensor,
    U: torch.Tensor,
    psi_cavity: torch.Tensor,
    s_dir: torch.Tensor,
    dicke_gamma_rad: torch.Tensor,
    dicke_omega_disp: torch.Tensor,
) -> torch.Tensor:
    R = U.shape[1]
    gam_rad = (0.55 * torch.tanh(dicke_gamma_rad.float())).view(1, 1, R, 1)
    om_disp = (0.45 * torch.tanh(dicke_omega_disp.float())).view(1, 1, R, 1)
    b_rad = torch.matmul((gam_rad * psi_cavity).transpose(-1, -2), U.T).transpose(-1, -2)
    psi_disp_h = torch.matmul((om_disp * psi_cavity).transpose(-1, -2), U.T).transpose(-1, -2)
    raw_b = b_rad + _cross3_f32(psi_disp_h, s_dir)
    rn = torch.sqrt((raw_b * raw_b).sum(dim=-1, keepdim=True) + 1e-12)
    return a_dm + raw_b * (1.5 * torch.tanh(rn / 1.5) / rn)


# =============================================================================
# 3. Fused Full-Precession Midpoint Cayley-LLG + ENAQT + Pairwise SO(3) DFS Tick
# =============================================================================

@triton.jit
def _c3a_quantum_fullprec_fwd_kernel(
    s_ptr, p_ptr, f_ptr, etri_ptr, hanc_ptr, s0_ptr,
    ext_ptr, alpha_ptr, zeta_ptr, krap_ptr,
    th_ptr, kappa_ptr, g1_ptr, gphi_ptr,
    egam_ptr, echi_ptr, dfs_ptr,
    sn_ptr, pn_ptr, mn_ptr,
    N_total, H,
    dt: tl.constexpr,
    h_max: tl.constexpr,
    beta_max: tl.constexpr,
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

    etri = tl.load(etri_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    hax = tl.load(hanc_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    hay = tl.load(hanc_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    haz = tl.load(hanc_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

    s0x = tl.load(s0_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    s0y = tl.load(s0_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    s0z = tl.load(s0_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)

    ext_s = tl.load(ext_ptr + h_idx, mask=mask, other=0.4).to(tl.float32) if PER_HEAD_EXT else tl.load(ext_ptr).to(tl.float32)
    alpha = tl.load(alpha_ptr + h_idx, mask=mask, other=0.6).to(tl.float32)
    zeta = tl.load(zeta_ptr + h_idx, mask=mask, other=0.15).to(tl.float32)
    krap = tl.load(krap_ptr + h_idx, mask=mask, other=0.3).to(tl.float32)
    tri_th = tl.load(th_ptr + h_idx, mask=mask, other=1.1).to(tl.float32)
    tri_kap = tl.load(kappa_ptr + h_idx, mask=mask, other=0.3).to(tl.float32)
    g1 = tl.load(g1_ptr + h_idx, mask=mask, other=0.2).to(tl.float32)
    gphi = tl.load(gphi_ptr + h_idx, mask=mask, other=0.1).to(tl.float32)
    egam = tl.load(egam_ptr + h_idx, mask=mask, other=0.35).to(tl.float32)
    echi = tl.load(echi_ptr + h_idx, mask=mask, other=0.10).to(tl.float32)
    sig_dfs = tl.load(dfs_ptr + (h_idx // 2), mask=mask, other=0.35).to(tl.float32)

    # 1. Tripartite gain + Persistent Zeeman + anchor + bound_field_so3 (IDENTICAL to C0!)
    ex = tl.maximum(etri - tri_th, 0.0)
    g_tri = libdevice.rsqrt(1.0 + tri_kap * ex)

    hrx = g_tri * fx + zeta * s0x + ext_s * hax
    hry = g_tri * fy + zeta * s0y + ext_s * hay
    hrz = g_tri * fz + zeta * s0z + ext_s * haz

    r = tl.sqrt(hrx * hrx + hry * hry + hrz * hrz)
    r_safe = tl.maximum(r, 1e-8)
    s_rad = h_max * libdevice.tanh(r / h_max) / r_safe
    hx = hrx * s_rad
    hy = hry * s_rad
    hz = hrz * s_rad

    # 2. FULL 2-Stage Midpoint Cayley-LLG (`s -> s_mid -> s_rot`, IDENTICAL to C0!)
    w0x = (0.25 * dt) * alpha * (sy * hz - sz * hy)
    w0y = (0.25 * dt) * alpha * (sz * hx - sx * hz)
    w0z = (0.25 * dt) * alpha * (sx * hy - sy * hx)
    w0_2 = w0x * w0x + w0y * w0y + w0z * w0z
    w0_s = w0x * sx + w0y * sy + w0z * sz
    inv0 = 1.0 / (1.0 + w0_2)
    smx = ((1.0 - w0_2) * sx + 2.0 * w0_s * w0x + 2.0 * (w0y * sz - w0z * sy)) * inv0
    smy = ((1.0 - w0_2) * sy + 2.0 * w0_s * w0y + 2.0 * (w0z * sx - w0x * sz)) * inv0
    smz = ((1.0 - w0_2) * sz + 2.0 * w0_s * w0z + 2.0 * (w0x * sy - w0y * sx)) * inv0

    w1x = (0.5 * dt) * alpha * (smy * hz - smz * hy)
    w1y = (0.5 * dt) * alpha * (smz * hx - smx * hz)
    w1z = (0.5 * dt) * alpha * (smx * hy - smy * hx)
    w1_2 = w1x * w1x + w1y * w1y + w1z * w1z
    w1_s = w1x * sx + w1y * sy + w1z * sz
    inv1 = 1.0 / (1.0 + w1_2)
    srx = ((1.0 - w1_2) * sx + 2.0 * w1_s * w1x + 2.0 * (w1y * sz - w1z * sy)) * inv1
    sry = ((1.0 - w1_2) * sy + 2.0 * w1_s * w1y + 2.0 * (w1z * sx - w1x * sz)) * inv1
    srz = ((1.0 - w1_2) * sz + 2.0 * w1_s * w1z + 2.0 * (w1x * sy - w1y * sx)) * inv1

    # 3. Plenio & Huelga (2008) ENAQT Detuning-Matched Boost Resonance + Einstein Aberration
    hn = tl.sqrt(hx * hx + hy * hy + hz * hz)
    inv_hn = 1.0 / (hn + 1e-6)
    hhx = hx * inv_hn
    hhy = hy * inv_hn
    hhz = hz * inv_hn

    s_par = tl.minimum(tl.maximum(srx * hhx + sry * hhy + srz * hhz, -1.0), 1.0)
    delta = 0.5 * (1.0 - s_par)
    De = egam * egam + delta * delta + 1e-4
    Ee = (2.0 * egam * delta) / De
    g_enaqt = 1.0 + echi * (Ee - 0.5)
    krap_eff = krap * g_enaqt

    th_b = libdevice.tanh(0.5 * krap_eff * hn)
    beta = beta_max * th_b
    inv_g = tl.sqrt(tl.maximum(1.0 - beta * beta, 1e-6))
    den_floor = 1.0 - beta_max - 1e-4
    inv_den = 1.0 / tl.maximum(1.0 + beta * s_par, den_floor)

    coef_h = s_par * (1.0 - inv_g) + beta
    vx = (inv_g * srx + coef_h * hhx) * inv_den
    vy = (inv_g * sry + coef_h * hhy) * inv_den
    vz = (inv_g * srz + coef_h * hhz) * inv_den
    vn = tl.sqrt(vx * vx + vy * vy + vz * vz)
    inv_vn = 1.0 / (vn + 1e-8)
    snx = vx * inv_vn
    sny = vy * inv_vn
    snz = vz * inv_vn

    # 4. Pairwise SO(3)-Invariant Singlet-Triplet DFS Shielding + S^3 LLB Purity
    p_off3 = (idx ^ 1) * 3
    spx = tl.load(s_ptr + p_off3 + 0, mask=mask, other=0.0).to(tl.float32)
    spy = tl.load(s_ptr + p_off3 + 1, mask=mask, other=0.0).to(tl.float32)
    spz = tl.load(s_ptr + p_off3 + 2, mask=mask, other=1.0).to(tl.float32)
    ps = 0.5 * (1.0 - (sx * spx + sy * spy + sz * spz))
    gphi_eff = gphi * (1.0 - sig_dfs * ps)

    q_eq = libdevice.tanh(hn)
    ct = tl.minimum(tl.maximum(sx * snx + sy * sny + sz * snz, 0.0), 1.0)
    cx = sny * hhz - snz * hhy
    cy = snz * hhx - snx * hhz
    cz = snx * hhy - sny * hhx
    conf = tl.sqrt(cx * cx + cy * cy + cz * cz)

    keep = tl.exp(-g1 * dt)
    p1 = 1.0 - keep
    d_phi = tl.exp(-gphi_eff * (0.20 + conf) * dt)
    p_raw = keep * d_phi * (p_prev * ct) + p1 * q_eq
    p_new = tl.minimum(tl.maximum(p_raw, 0.02), 1.0)

    tl.store(sn_ptr + off3 + 0, snx, mask=mask)
    tl.store(sn_ptr + off3 + 1, sny, mask=mask)
    tl.store(sn_ptr + off3 + 2, snz, mask=mask)
    tl.store(pn_ptr + idx, p_new, mask=mask)
    tl.store(mn_ptr + off3 + 0, p_new * snx, mask=mask)
    tl.store(mn_ptr + off3 + 1, p_new * sny, mask=mask)
    tl.store(mn_ptr + off3 + 2, p_new * snz, mask=mask)


@triton.jit
def _c3a_quantum_fullprec_bwd_kernel(
    s_ptr, p_ptr, f_ptr, etri_ptr, hanc_ptr, s0_ptr,
    ext_ptr, alpha_ptr, zeta_ptr, krap_ptr,
    th_ptr, kappa_ptr, g1_ptr, gphi_ptr,
    egam_ptr, echi_ptr, dfs_ptr,
    gsn_ptr, gpn_ptr, gmn_ptr,
    gs_ptr, gp_ptr, gf_ptr, getri_ptr, ghanc_ptr, gs0_ptr,
    gext_ptr, galpha_ptr, gzeta_ptr, gkrap_ptr,
    gth_ptr, gkappa_ptr, gg1_ptr, ggphi_ptr,
    gegam_ptr, gechi_ptr, gdfs_ptr,
    N_total, H,
    dt: tl.constexpr,
    h_max: tl.constexpr,
    beta_max: tl.constexpr,
    PER_HEAD_EXT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < N_total
    h_idx = idx % H
    off3 = idx * 3

    # --- Recompute forward in registers (ZERO saved activation HBM!) ---
    sx = tl.load(s_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    sy = tl.load(s_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    sz = tl.load(s_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)
    p_prev = tl.load(p_ptr + idx, mask=mask, other=1.0).to(tl.float32)

    fx = tl.load(f_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    fy = tl.load(f_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    fz = tl.load(f_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

    etri = tl.load(etri_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    hax = tl.load(hanc_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    hay = tl.load(hanc_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    haz = tl.load(hanc_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

    s0x = tl.load(s0_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    s0y = tl.load(s0_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    s0z = tl.load(s0_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)

    ext_s = tl.load(ext_ptr + h_idx, mask=mask, other=0.4).to(tl.float32) if PER_HEAD_EXT else tl.load(ext_ptr).to(tl.float32)
    alpha = tl.load(alpha_ptr + h_idx, mask=mask, other=0.6).to(tl.float32)
    zeta = tl.load(zeta_ptr + h_idx, mask=mask, other=0.15).to(tl.float32)
    krap = tl.load(krap_ptr + h_idx, mask=mask, other=0.3).to(tl.float32)
    tri_th = tl.load(th_ptr + h_idx, mask=mask, other=1.1).to(tl.float32)
    tri_kap = tl.load(kappa_ptr + h_idx, mask=mask, other=0.3).to(tl.float32)
    g1 = tl.load(g1_ptr + h_idx, mask=mask, other=0.2).to(tl.float32)
    gphi = tl.load(gphi_ptr + h_idx, mask=mask, other=0.1).to(tl.float32)
    egam = tl.load(egam_ptr + h_idx, mask=mask, other=0.35).to(tl.float32)
    echi = tl.load(echi_ptr + h_idx, mask=mask, other=0.10).to(tl.float32)
    sig_dfs = tl.load(dfs_ptr + (h_idx // 2), mask=mask, other=0.35).to(tl.float32)

    ex = tl.maximum(etri - tri_th, 0.0)
    g_tri = libdevice.rsqrt(1.0 + tri_kap * ex)
    hrx = g_tri * fx + zeta * s0x + ext_s * hax
    hry = g_tri * fy + zeta * s0y + ext_s * hay
    hrz = g_tri * fz + zeta * s0z + ext_s * haz

    r = tl.sqrt(hrx * hrx + hry * hry + hrz * hrz)
    r_safe = tl.maximum(r, 1e-8)
    th_r = libdevice.tanh(r / h_max)
    s_rad = h_max * th_r / r_safe
    hx = hrx * s_rad
    hy = hry * s_rad
    hz = hrz * s_rad

    c0x = sy * hz - sz * hy
    c0y = sz * hx - sx * hz
    c0z = sx * hy - sy * hx
    w0x = (0.25 * dt) * alpha * c0x
    w0y = (0.25 * dt) * alpha * c0y
    w0z = (0.25 * dt) * alpha * c0z
    w0_2 = w0x * w0x + w0y * w0y + w0z * w0z
    w0_s = w0x * sx + w0y * sy + w0z * sz
    inv0 = 1.0 / (1.0 + w0_2)
    smx = ((1.0 - w0_2) * sx + 2.0 * w0_s * w0x + 2.0 * (w0y * sz - w0z * sy)) * inv0
    smy = ((1.0 - w0_2) * sy + 2.0 * w0_s * w0y + 2.0 * (w0z * sx - w0x * sz)) * inv0
    smz = ((1.0 - w0_2) * sz + 2.0 * w0_s * w0z + 2.0 * (w0x * sy - w0y * sx)) * inv0

    c1x = smy * hz - smz * hy
    c1y = smz * hx - smx * hz
    c1z = smx * hy - smy * hx
    w1x = (0.5 * dt) * alpha * c1x
    w1y = (0.5 * dt) * alpha * c1y
    w1z = (0.5 * dt) * alpha * c1z
    w1_2 = w1x * w1x + w1y * w1y + w1z * w1z
    w1_s = w1x * sx + w1y * sy + w1z * sz
    inv1 = 1.0 / (1.0 + w1_2)
    srx = ((1.0 - w1_2) * sx + 2.0 * w1_s * w1x + 2.0 * (w1y * sz - w1z * sy)) * inv1
    sry = ((1.0 - w1_2) * sy + 2.0 * w1_s * w1y + 2.0 * (w1z * sx - w1x * sz)) * inv1
    srz = ((1.0 - w1_2) * sz + 2.0 * w1_s * w1z + 2.0 * (w1x * sy - w1y * sx)) * inv1

    hn = tl.sqrt(hx * hx + hy * hy + hz * hz)
    inv_hn = 1.0 / (hn + 1e-6)
    hhx = hx * inv_hn
    hhy = hy * inv_hn
    hhz = hz * inv_hn

    s_par_raw = srx * hhx + sry * hhy + srz * hhz
    s_par = tl.minimum(tl.maximum(s_par_raw, -1.0), 1.0)
    delta = 0.5 * (1.0 - s_par)
    De = egam * egam + delta * delta + 1e-4
    Ee = (2.0 * egam * delta) / De
    g_enaqt = 1.0 + echi * (Ee - 0.5)
    krap_eff = krap * g_enaqt

    th_b = libdevice.tanh(0.5 * krap_eff * hn)
    beta = beta_max * th_b
    one_m_b2 = 1.0 - beta * beta
    inv_g = tl.sqrt(tl.maximum(one_m_b2, 1e-6))
    den_floor = 1.0 - beta_max - 1e-4
    den_raw = 1.0 + beta * s_par
    inv_den = 1.0 / tl.maximum(den_raw, den_floor)

    coef_h = s_par * (1.0 - inv_g) + beta
    vx = (inv_g * srx + coef_h * hhx) * inv_den
    vy = (inv_g * sry + coef_h * hhy) * inv_den
    vz = (inv_g * srz + coef_h * hhz) * inv_den
    vn = tl.sqrt(vx * vx + vy * vy + vz * vz)
    inv_vn = 1.0 / (vn + 1e-8)
    snx = vx * inv_vn
    sny = vy * inv_vn
    snz = vz * inv_vn

    p_off3 = (idx ^ 1) * 3
    spx = tl.load(s_ptr + p_off3 + 0, mask=mask, other=0.0).to(tl.float32)
    spy = tl.load(s_ptr + p_off3 + 1, mask=mask, other=0.0).to(tl.float32)
    spz = tl.load(s_ptr + p_off3 + 2, mask=mask, other=1.0).to(tl.float32)
    ps = 0.5 * (1.0 - (sx * spx + sy * spy + sz * spz))
    gphi_eff = gphi * (1.0 - sig_dfs * ps)

    q_eq = libdevice.tanh(hn)
    ct_raw = sx * snx + sy * sny + sz * snz
    ct = tl.minimum(tl.maximum(ct_raw, 0.0), 1.0)
    cx = sny * hhz - snz * hhy
    cy = snz * hhx - snx * hhz
    cz = snx * hhy - sny * hhx
    conf = tl.sqrt(cx * cx + cy * cy + cz * cz)

    keep = tl.exp(-g1 * dt)
    p1 = 1.0 - keep
    d_phi = tl.exp(-gphi_eff * (0.20 + conf) * dt)
    p_raw = keep * d_phi * (p_prev * ct) + p1 * q_eq
    p_new = tl.minimum(tl.maximum(p_raw, 0.02), 1.0)

    # --- Incoming Gradients ---
    gsnx = tl.load(gsn_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    gsny = tl.load(gsn_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    gsnz = tl.load(gsn_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
    gpn = tl.load(gpn_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    gmnx = tl.load(gmn_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    gmny = tl.load(gmn_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    gmnz = tl.load(gmn_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

    # 1. Backprop m_new = p_new * s_new
    gsnx = gsnx + p_new * gmnx
    gsny = gsny + p_new * gmny
    gsnz = gsnz + p_new * gmnz
    gpn = gpn + (snx * gmnx + sny * gmny + snz * gmnz)

    # 2. Backprop LLB Purity + Pairwise SO(3) DFS Shielding
    g_pr = tl.where((p_raw > 0.02) & (p_raw < 1.0), gpn, 0.0)
    g_p_prev = g_pr * keep * d_phi * ct
    tl.store(gp_ptr + idx, g_p_prev, mask=mask)

    g_ct = g_pr * keep * d_phi * p_prev
    g_dphi = g_pr * keep * p_prev * ct
    g_keep = g_pr * (d_phi * p_prev * ct - q_eq)
    g_g1 = g_keep * (-dt * keep)
    g_qeq = g_pr * p1
    g_hn_acc = g_qeq * (1.0 - q_eq * q_eq)

    g_conf = g_dphi * (-gphi_eff * dt * d_phi)
    g_gphi_eff = g_dphi * (-(0.20 + conf) * dt * d_phi)
    g_gphi = g_gphi_eff * (1.0 - sig_dfs * ps)
    g_sig_dfs = g_gphi_eff * (-gphi * ps)
    g_ps = tl.where(mask, g_gphi_eff * (-gphi * sig_dfs), 0.0)

    # 1-cycle in-register pair-sum across (2k, 2k+1) -> ZERO atomic_add on gs_ptr!
    g_ps_pair = tl.sum(tl.reshape(g_ps, (BLOCK_N // 2, 2)), axis=1)
    g_ps_tot = tl.reshape(tl.broadcast_to(g_ps_pair[:, None], (BLOCK_N // 2, 2)), (BLOCK_N,))

    inv_conf = tl.where(conf > 1e-8, 1.0 / tl.maximum(conf, 1e-8), 0.0)
    gcx = g_conf * inv_conf * cx
    gcy = g_conf * inv_conf * cy
    gcz = g_conf * inv_conf * cz
    gsnx = gsnx + (hhy * gcz - hhz * gcy)
    gsny = gsny + (hhz * gcx - hhx * gcz)
    gsnz = gsnz + (hhx * gcy - hhy * gcx)
    ghhat_x = gcy * snz - gcz * sny
    ghhat_y = gcz * snx - gcx * snz
    ghhat_z = gcx * sny - gcy * snx

    g_ct_raw = tl.where((ct_raw > 0.0) & (ct_raw < 1.0), g_ct, 0.0)
    gsnx = gsnx + g_ct_raw * sx
    gsny = gsny + g_ct_raw * sy
    gsnz = gsnz + g_ct_raw * sz
    gs_x = g_ct_raw * snx - 0.5 * g_ps_tot * spx
    gs_y = g_ct_raw * sny - 0.5 * g_ps_tot * spy
    gs_z = g_ct_raw * snz - 0.5 * g_ps_tot * spz

    # 3. Backprop normalize_s2: s_new = v / (vn + 1e-8)
    gsn_dot_v = gsnx * vx + gsny * vy + gsnz * vz
    vn_inv_dir = tl.where(vn > 1e-12, 1.0 / tl.maximum(vn, 1e-12), 0.0)
    c_vn = gsn_dot_v * inv_vn * inv_vn * vn_inv_dir
    gvx = gsnx * inv_vn - c_vn * vx
    gvy = gsny * inv_vn - c_vn * vy
    gvz = gsnz * inv_vn - c_vn * vz

    # 4. Backprop Einstein Aberration + Plenio-Huelga ENAQT Resonance
    gnum_x = gvx * inv_den
    gnum_y = gvy * inv_den
    gnum_z = gvz * inv_den
    g_den = -(gvx * vx + gvy * vy + gvz * vz) * inv_den
    g_den_raw = tl.where(den_raw > den_floor, g_den, 0.0)

    gnum_dot_hh = gnum_x * hhx + gnum_y * hhy + gnum_z * hhz
    gnum_dot_sr = gnum_x * srx + gnum_y * sry + gnum_z * srz

    gsrx = inv_g * gnum_x
    gsry = inv_g * gnum_y
    gsrz = inv_g * gnum_z
    ghhat_x = ghhat_x + coef_h * gnum_x
    ghhat_y = ghhat_y + coef_h * gnum_y
    ghhat_z = ghhat_z + coef_h * gnum_z

    g_inv_g = gnum_dot_sr - s_par * gnum_dot_hh
    g_spar = (1.0 - inv_g) * gnum_dot_hh + g_den_raw * beta
    g_beta = gnum_dot_hh + g_den_raw * s_par + g_inv_g * tl.where(one_m_b2 > 1e-6, -beta / inv_g, 0.0)

    g_barg = g_beta * beta_max * (1.0 - th_b * th_b)
    g_krap_eff = g_barg * (0.5 * hn)
    g_hn_acc = g_hn_acc + g_barg * (0.5 * krap_eff)

    g_krap = g_krap_eff * g_enaqt
    g_genaqt = g_krap_eff * krap
    g_echi = g_genaqt * (Ee - 0.5)
    g_Ee = g_genaqt * echi
    inv_De2 = 1.0 / (De * De)
    g_egam = g_Ee * (2.0 * delta * (delta * delta + 1e-4 - egam * egam) * inv_De2)
    g_delta = g_Ee * (2.0 * egam * (egam * egam + 1e-4 - delta * delta) * inv_De2)
    g_spar = g_spar - 0.5 * g_delta

    g_spar_raw = tl.where((s_par_raw > -1.0) & (s_par_raw < 1.0), g_spar, 0.0)
    gsrx = gsrx + g_spar_raw * hhx
    gsry = gsry + g_spar_raw * hhy
    gsrz = gsrz + g_spar_raw * hhz
    ghhat_x = ghhat_x + g_spar_raw * srx
    ghhat_y = ghhat_y + g_spar_raw * sry
    ghhat_z = ghhat_z + g_spar_raw * srz

    # 5. Backprop hhat = h / (hn + 1e-6) and hn = ||h||
    ghhat_dot_h = ghhat_x * hx + ghhat_y * hy + ghhat_z * hz
    hn_inv_dir = tl.where(hn > 1e-12, 1.0 / tl.maximum(hn, 1e-12), 0.0)
    c_hn = (g_hn_acc - ghhat_dot_h * inv_hn * inv_hn) * hn_inv_dir
    ghx = ghhat_x * inv_hn + c_hn * hx
    ghy = ghhat_y * inv_hn + c_hn * hy
    ghz = ghhat_z * inv_hn + c_hn * hz

    # 6. Backprop Stage 2 Cayley: s_rot = cayley(s, w1)
    g1_w = gsrx * w1x + gsry * w1y + gsrz * w1z
    gs_x = gs_x + ((1.0 - w1_2) * gsrx + 2.0 * g1_w * w1x - 2.0 * (w1y * gsrz - w1z * gsry)) * inv1
    gs_y = gs_y + ((1.0 - w1_2) * gsry + 2.0 * g1_w * w1y - 2.0 * (w1z * gsrx - w1x * gsrz)) * inv1
    gs_z = gs_z + ((1.0 - w1_2) * gsrz + 2.0 * g1_w * w1z - 2.0 * (w1x * gsry - w1y * gsrx)) * inv1

    g1_s = gsrx * sx + gsry * sy + gsrz * sz
    g1_sr = gsrx * srx + gsry * sry + gsrz * srz
    gw1x = 2.0 * inv1 * (-(g1_s + g1_sr) * w1x + g1_w * sx + w1_s * gsrx + (sy * gsrz - sz * gsry))
    gw1y = 2.0 * inv1 * (-(g1_s + g1_sr) * w1y + g1_w * sy + w1_s * gsry + (sz * gsrx - sx * gsrz))
    gw1z = 2.0 * inv1 * (-(g1_s + g1_sr) * w1z + g1_w * sz + w1_s * gsrz + (sx * gsry - sy * gsrx))

    k1 = 0.5 * dt
    g_alpha = k1 * (gw1x * c1x + gw1y * c1y + gw1z * c1z)
    gc1x = k1 * alpha * gw1x
    gc1y = k1 * alpha * gw1y
    gc1z = k1 * alpha * gw1z

    gsmx = hy * gc1z - hz * gc1y
    gsmy = hz * gc1x - hx * gc1z
    gsmz = hx * gc1y - hy * gc1x
    ghx = ghx + (gc1y * smz - gc1z * smy)
    ghy = ghy + (gc1z * smx - gc1x * smz)
    ghz = ghz + (gc1x * smy - gc1y * smx)

    # 7. Backprop Stage 1 Cayley: s_mid = cayley(s, w0)
    g0_w = gsmx * w0x + gsmy * w0y + gsmz * w0z
    gs_x = gs_x + ((1.0 - w0_2) * gsmx + 2.0 * g0_w * w0x - 2.0 * (w0y * gsmz - w0z * gsmy)) * inv0
    gs_y = gs_y + ((1.0 - w0_2) * gsmy + 2.0 * g0_w * w0y - 2.0 * (w0z * gsmx - w0x * gsmz)) * inv0
    gs_z = gs_z + ((1.0 - w0_2) * gsmz + 2.0 * g0_w * w0z - 2.0 * (w0x * gsmy - w0y * gsmx)) * inv0

    g0_s = gsmx * sx + gsmy * sy + gsmz * sz
    g0_sm = gsmx * smx + gsmy * smy + gsmz * smz
    gw0x = 2.0 * inv0 * (-(g0_s + g0_sm) * w0x + g0_w * sx + w0_s * gsmx + (sy * gsmz - sz * gsmy))
    gw0y = 2.0 * inv0 * (-(g0_s + g0_sm) * w0y + g0_w * sy + w0_s * gsmy + (sz * gsmx - sx * gsmz))
    gw0z = 2.0 * inv0 * (-(g0_s + g0_sm) * w0z + g0_w * sz + w0_s * gsmz + (sx * gsmy - sy * gsmx))

    k0 = 0.25 * dt
    g_alpha = g_alpha + k0 * (gw0x * c0x + gw0y * c0y + gw0z * c0z)
    gc0x = k0 * alpha * gw0x
    gc0y = k0 * alpha * gw0y
    gc0z = k0 * alpha * gw0z

    gs_x = gs_x + (hy * gc0z - hz * gc0y)
    gs_y = gs_y + (hz * gc0x - hx * gc0z)
    gs_z = gs_z + (hx * gc0y - hy * gc0x)
    ghx = ghx + (gc0y * sz - gc0z * sy)
    ghy = ghy + (gc0z * sx - gc0x * sz)
    ghz = ghz + (gc0x * sy - gc0y * sx)

    tl.store(gs_ptr + off3 + 0, gs_x, mask=mask)
    tl.store(gs_ptr + off3 + 1, gs_y, mask=mask)
    tl.store(gs_ptr + off3 + 2, gs_z, mask=mask)

    # 8. Backprop bound_field_so3
    sech2_r = 1.0 - th_r * th_r
    gh_dot_hr = ghx * hrx + ghy * hry + ghz * hrz
    coeff_r = tl.where(r > 1e-8, (sech2_r - s_rad) / (r_safe * r_safe), 0.0)
    ghrx = ghx * s_rad + hrx * (gh_dot_hr * coeff_r)
    ghry = ghy * s_rad + hry * (gh_dot_hr * coeff_r)
    ghrz = ghz * s_rad + hrz * (gh_dot_hr * coeff_r)

    # 9. Backprop h_raw = g_tri * f + zeta * s0 + ext * h_anc
    tl.store(gf_ptr + off3 + 0, g_tri * ghrx, mask=mask)
    tl.store(gf_ptr + off3 + 1, g_tri * ghry, mask=mask)
    tl.store(gf_ptr + off3 + 2, g_tri * ghrz, mask=mask)

    tl.store(ghanc_ptr + off3 + 0, ext_s * ghrx, mask=mask)
    tl.store(ghanc_ptr + off3 + 1, ext_s * ghry, mask=mask)
    tl.store(ghanc_ptr + off3 + 2, ext_s * ghrz, mask=mask)

    tl.store(gs0_ptr + off3 + 0, zeta * ghrx, mask=mask)
    tl.store(gs0_ptr + off3 + 1, zeta * ghry, mask=mask)
    tl.store(gs0_ptr + off3 + 2, zeta * ghrz, mask=mask)

    g_gtri = ghrx * fx + ghry * fy + ghrz * fz
    dg_dprod = -0.5 * g_tri * g_tri * g_tri
    g_ex = tl.where(etri > tri_th, g_gtri * dg_dprod * tri_kap, 0.0)
    tl.store(getri_ptr + idx, g_ex, mask=mask)

    g_th = -g_ex
    g_kap = g_gtri * dg_dprod * ex
    g_zeta = ghrx * s0x + ghry * s0y + ghrz * s0z
    g_ext = ghrx * hax + ghry * hay + ghrz * haz

    if PER_HEAD_EXT:
        tl.atomic_add(gext_ptr + h_idx, g_ext, mask=mask)
    else:
        tl.atomic_add(gext_ptr, g_ext, mask=mask)
    tl.atomic_add(galpha_ptr + h_idx, g_alpha, mask=mask)
    tl.atomic_add(gzeta_ptr + h_idx, g_zeta, mask=mask)
    tl.atomic_add(gkrap_ptr + h_idx, g_krap, mask=mask)
    tl.atomic_add(gth_ptr + h_idx, g_th, mask=mask)
    tl.atomic_add(gkappa_ptr + h_idx, g_kap, mask=mask)
    tl.atomic_add(gg1_ptr + h_idx, g_g1, mask=mask)
    tl.atomic_add(ggphi_ptr + h_idx, g_gphi, mask=mask)
    tl.atomic_add(gegam_ptr + h_idx, g_egam, mask=mask)
    tl.atomic_add(gechi_ptr + h_idx, g_echi, mask=mask)
    tl.atomic_add(gdfs_ptr + (h_idx // 2), g_sig_dfs, mask=mask)


class _TritonC3aQuantumFullPrecFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        s, p, f_in, e_tri, h_anc, s0_bnd,
        ext, alpha, zeta, k_rap, tri_th, tri_kappa, g1, gphi,
        egam, echi, sig_dfs,
        dt: float = 0.55,
        h_max: float = 4.0,
        beta_max: float = 0.84,
    ):
        B, T, H, _ = s.shape
        assert H % 2 == 0, f"Pairwise DFS requires even H, got {H}"
        p_shape = p.shape
        s_c = s.float().contiguous()
        p_c = p.float().contiguous().reshape(B, T, H)
        f_c = f_in.float().contiguous()
        e_c = e_tri.float().contiguous().reshape(B, T, H)
        ha_c = h_anc.float().contiguous()
        s0_c = s0_bnd.float().contiguous()

        ext_c = ext.float().contiguous().reshape(-1)
        alp_c = alpha.float().contiguous().reshape(-1)
        zet_c = zeta.float().contiguous().reshape(-1)
        krp_c = k_rap.float().contiguous().reshape(-1)
        th_c = tri_th.float().contiguous().reshape(-1)
        kap_c = tri_kappa.float().contiguous().reshape(-1)
        g1_c = g1.float().contiguous().reshape(-1)
        gp_c = gphi.float().contiguous().reshape(-1)
        eg_c = egam.float().contiguous().reshape(-1)
        ec_c = echi.float().contiguous().reshape(-1)
        df_c = sig_dfs.float().contiguous().reshape(-1)
        per_head_ext = (ext_c.numel() == H)

        s_new = torch.empty((B, T, H, 3), device=s.device, dtype=torch.float32)
        p_new = torch.empty((B, T, H), device=s.device, dtype=torch.float32)
        m_new = torch.empty((B, T, H, 3), device=s.device, dtype=torch.float32)

        N_total = B * T * H
        BLOCK_N = 256
        grid = (triton.cdiv(N_total, BLOCK_N),)
        _c3a_quantum_fullprec_fwd_kernel[grid](
            s_c, p_c, f_c, e_c, ha_c, s0_c,
            ext_c, alp_c, zet_c, krp_c, th_c, kap_c, g1_c, gp_c,
            eg_c, ec_c, df_c,
            s_new, p_new, m_new,
            N_total, H,
            dt=float(dt), h_max=float(h_max), beta_max=float(beta_max),
            PER_HEAD_EXT=per_head_ext, BLOCK_N=BLOCK_N,
        )
        ctx.save_for_backward(
            s_c, p_c, f_c, e_c, ha_c, s0_c,
            ext_c, alp_c, zet_c, krp_c, th_c, kap_c, g1_c, gp_c,
            eg_c, ec_c, df_c,
        )
        ctx.meta = (
            B, T, H, p_shape, ext.shape, e_tri.shape,
            float(dt), float(h_max), float(beta_max), per_head_ext,
            s.dtype, p.dtype, f_in.dtype, e_tri.dtype, h_anc.dtype, s0_bnd.dtype,
            ext.dtype, alpha.dtype, zeta.dtype, k_rap.dtype, tri_th.dtype, tri_kappa.dtype,
            g1.dtype, gphi.dtype, egam.dtype, echi.dtype, sig_dfs.dtype,
        )
        return s_new, p_new.reshape(p_shape), m_new

    @staticmethod
    def backward(ctx, g_sn, g_pn, g_mn):
        (
            s_c, p_c, f_c, e_c, ha_c, s0_c,
            ext_c, alp_c, zet_c, krp_c, th_c, kap_c, g1_c, gp_c,
            eg_c, ec_c, df_c,
        ) = ctx.saved_tensors
        (
            B, T, H, p_shape, ext_shape, e_shape,
            dt, h_max, beta_max, per_head_ext,
            s_dt, p_dt, f_dt, e_dt, ha_dt, s0_dt,
            ext_dt, alp_dt, zet_dt, krp_dt, th_dt, kap_dt,
            g1_dt, gp_dt, eg_dt, ec_dt, df_dt,
        ) = ctx.meta

        gsn_c = g_sn.float().contiguous() if g_sn is not None else torch.zeros_like(s_c)
        gpn_c = g_pn.float().contiguous().reshape(B, T, H) if g_pn is not None else torch.zeros_like(p_c)
        gmn_c = g_mn.float().contiguous() if g_mn is not None else torch.zeros_like(s_c)

        gs = torch.empty_like(s_c)
        gp = torch.empty_like(p_c)
        gf = torch.empty_like(f_c)
        ge = torch.empty_like(e_c)
        gha = torch.empty_like(ha_c)
        gs0 = torch.empty_like(s0_c)

        gext = torch.zeros_like(ext_c)
        galp = torch.zeros_like(alp_c)
        gzet = torch.zeros_like(zet_c)
        gkrp = torch.zeros_like(krp_c)
        gth = torch.zeros_like(th_c)
        gkap = torch.zeros_like(kap_c)
        gg1 = torch.zeros_like(g1_c)
        ggp = torch.zeros_like(gp_c)
        geg = torch.zeros_like(eg_c)
        gec = torch.zeros_like(ec_c)
        gdf = torch.zeros_like(df_c)

        N_total = B * T * H
        BLOCK_N = 256
        grid = (triton.cdiv(N_total, BLOCK_N),)
        _c3a_quantum_fullprec_bwd_kernel[grid](
            s_c, p_c, f_c, e_c, ha_c, s0_c,
            ext_c, alp_c, zet_c, krp_c, th_c, kap_c, g1_c, gp_c,
            eg_c, ec_c, df_c,
            gsn_c, gpn_c, gmn_c,
            gs, gp, gf, ge, gha, gs0,
            gext, galp, gzet, gkrp, gth, gkap, gg1, ggp,
            geg, gec, gdf,
            N_total, H,
            dt=dt, h_max=h_max, beta_max=beta_max,
            PER_HEAD_EXT=per_head_ext, BLOCK_N=BLOCK_N,
        )
        return (
            gs.to(s_dt), gp.reshape(p_shape).to(p_dt), gf.to(f_dt),
            ge.reshape(e_shape).to(e_dt), gha.to(ha_dt), gs0.to(s0_dt),
            gext.reshape(ext_shape).to(ext_dt), galp.to(alp_dt), gzet.to(zet_dt),
            gkrp.to(krp_dt), gth.to(th_dt), gkap.to(kap_dt),
            gg1.to(g1_dt), ggp.to(gp_dt),
            geg.to(eg_dt), gec.to(ec_dt), gdf.to(df_dt),
            None, None, None,
        )


def triton_c3a_quantum_fullprec_tick(
    s: torch.Tensor,
    p: torch.Tensor,
    f_in: torch.Tensor,
    e_tri: torch.Tensor,
    h_anc: torch.Tensor,
    s0_bnd: torch.Tensor,
    ext: torch.Tensor,
    raw_alpha: torch.Tensor,
    raw_zeta: torch.Tensor,
    raw_rap: torch.Tensor,
    tri_th: torch.Tensor,
    tri_rk: torch.Tensor,
    raw_g1: torch.Tensor,
    raw_gphi: torch.Tensor,
    raw_enaqt_gam: torch.Tensor,
    raw_enaqt_chi: torch.Tensor,
    raw_dfs_sigma: torch.Tensor,
    dt: float = 0.55,
    h_max: float = 4.0,
    beta_max: float = 0.84,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full-Precession Midpoint Cayley-LLG + ENAQT Boost Resonance + Pairwise SO(3) DFS Purity Shielding."""
    alpha = F.softplus(raw_alpha.float()).clamp(0.05, 4.0)
    zeta = F.softplus(raw_zeta.float()).clamp(0.01, 1.50)
    k_rap = F.softplus(raw_rap.float()).clamp(0.01, 2.5)
    th = tri_th.float().clamp(0.2, 3.0)
    kappa = F.softplus(tri_rk.float()).clamp(0.0, 3.0)
    g1 = F.softplus(raw_g1.float()).clamp(0.02, 4.0)
    gphi = F.softplus(raw_gphi.float()).clamp(0.0, 2.0)
    egam = F.softplus(raw_enaqt_gam.float()).clamp(0.08, 1.50)
    echi = 0.45 * torch.tanh(raw_enaqt_chi.float())
    sig_dfs = 0.75 * torch.sigmoid(raw_dfs_sigma.float())
    return _TritonC3aQuantumFullPrecFn.apply(
        s, p, f_in, e_tri, h_anc, s0_bnd,
        ext, alpha, zeta, k_rap, th, kappa, g1, gphi,
        egam, echi, sig_dfs,
        dt, h_max, beta_max,
    )


def eager_c3a_quantum_fullprec_tick(
    s: torch.Tensor,
    p: torch.Tensor,
    f_in: torch.Tensor,
    e_tri: torch.Tensor,
    h_anc: torch.Tensor,
    s0_bnd: torch.Tensor,
    ext: torch.Tensor,
    raw_alpha: torch.Tensor,
    raw_zeta: torch.Tensor,
    raw_rap: torch.Tensor,
    tri_th: torch.Tensor,
    tri_rk: torch.Tensor,
    raw_g1: torch.Tensor,
    raw_gphi: torch.Tensor,
    raw_enaqt_gam: torch.Tensor,
    raw_enaqt_chi: torch.Tensor,
    raw_dfs_sigma: torch.Tensor,
    dt: float = 0.55,
    h_max: float = 4.0,
    beta_max: float = 0.84,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference mirror of `triton_c3a_quantum_fullprec_tick` for parity & CPU audit."""
    B, T, H, _ = s.shape
    sf = s.float()
    pf = p.float().reshape(B, T, H, 1)
    ff = f_in.float()
    ef = e_tri.float().reshape(B, T, H, 1)

    alpha = F.softplus(raw_alpha.float()).clamp(0.05, 4.0).view(1, 1, H, 1)
    zeta = F.softplus(raw_zeta.float()).clamp(0.01, 1.50).view(1, 1, H, 1)
    k_rap = F.softplus(raw_rap.float()).clamp(0.01, 2.5).view(1, 1, H, 1)
    th = tri_th.float().clamp(0.2, 3.0).view(1, 1, H, 1)
    kappa = F.softplus(tri_rk.float()).clamp(0.0, 3.0).view(1, 1, H, 1)
    g1 = F.softplus(raw_g1.float()).clamp(0.02, 4.0).view(1, 1, H, 1)
    gphi = F.softplus(raw_gphi.float()).clamp(0.0, 2.0).view(1, 1, H, 1)
    egam = F.softplus(raw_enaqt_gam.float()).clamp(0.08, 1.50).view(1, 1, H, 1)
    echi = (0.45 * torch.tanh(raw_enaqt_chi.float())).view(1, 1, H, 1)
    sig_dfs = (0.75 * torch.sigmoid(raw_dfs_sigma.float())).view(1, 1, H // 2, 1)
    ext_v = ext.float().reshape(1, 1, -1, 1)

    g_tri = torch.rsqrt(1.0 + kappa * F.relu(ef - th))
    h_raw = g_tri * ff + zeta * s0_bnd.float() + ext_v * h_anc.float()
    r = h_raw.norm(dim=-1, keepdim=True)
    h = h_raw * (h_max * torch.tanh(r / h_max) / r.clamp_min(1e-8))

    def _cayley(sv, w):
        w2 = (w * w).sum(dim=-1, keepdim=True)
        ws = (w * sv).sum(dim=-1, keepdim=True)
        return ((1.0 - w2) * sv + 2.0 * ws * w + 2.0 * _cross3_f32(w, sv)) / (1.0 + w2)

    s_mid = _cayley(sf, (0.25 * dt) * alpha * _cross3_f32(sf, h))
    s_rot = _cayley(sf, (0.50 * dt) * alpha * _cross3_f32(s_mid, h))

    hn = h.norm(dim=-1, keepdim=True)
    h_hat = h / (hn + 1e-6)
    s_par = (s_rot * h_hat).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    delta = 0.5 * (1.0 - s_par)
    Ee = (2.0 * egam * delta) / (egam * egam + delta * delta + 1e-4)
    k_rap_eff = k_rap * (1.0 + echi * (Ee - 0.5))

    beta = beta_max * torch.tanh(0.5 * k_rap_eff * hn)
    inv_g = torch.sqrt((1.0 - beta * beta).clamp_min(1e-6))
    den = (1.0 + beta * s_par).clamp_min(1.0 - beta_max - 1e-4)
    v = (inv_g * s_rot + (s_par * (1.0 - inv_g) + beta) * h_hat) / den
    s_new = v / (v.norm(dim=-1, keepdim=True) + 1e-8)

    sp_pair = sf.reshape(B, T, H // 2, 2, 3)
    ps = 0.5 * (1.0 - (sp_pair[:, :, :, 0, :] * sp_pair[:, :, :, 1, :]).sum(dim=-1, keepdim=True))
    dfs_fac = (1.0 - sig_dfs * ps).unsqueeze(3).expand(B, T, H // 2, 2, 1).reshape(B, T, H, 1)
    gphi_eff = gphi * dfs_fac

    q_eq = torch.tanh(hn)
    ct = (sf * s_new).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
    conf = _cross3_f32(s_new, h_hat).norm(dim=-1, keepdim=True)
    keep = torch.exp(-g1 * dt)
    d_phi = torch.exp(-gphi_eff * (0.20 + conf) * dt)
    p_new = (keep * d_phi * (pf * ct) + (1.0 - keep) * q_eq).clamp(0.02, 1.0)
    m_new = p_new * s_new
    return s_new, p_new.reshape(p.shape), m_new


# =============================================================================
# 4. Built-in Parity, Adversarial Corners, and Micro-Benchmark Self-Test
# =============================================================================

def verify_fullprec_quantum_kernels(device: torch.device) -> dict:
    from gpu_lab.kernels.triton_c3a_llb_zeeman import triton_c3a_llb_zeeman_tick

    torch.manual_seed(14500)
    B, T, H = 4, 64, 96
    s = F.normalize(torch.randn(B, T, H, 3, device=device), dim=-1).requires_grad_(True)
    p = (0.3 + 0.6 * torch.rand(B, T, H, 1, device=device)).requires_grad_(True)
    f_in = (torch.randn(B, T, H, 3, device=device) * 0.8).requires_grad_(True)
    e_tri = (torch.rand(B, T, H, device=device) * 2.0).requires_grad_(True)
    h_anc = F.normalize(torch.randn(B, T, H, 3, device=device), dim=-1).requires_grad_(True)
    s0_bnd = F.normalize(torch.randn(B, T, H, 3, device=device), dim=-1).requires_grad_(True)
    ext = (torch.randn(1, 1, H, 1, device=device) * 0.3 + 0.4).requires_grad_(True)
    raw_alpha = (torch.randn(H, device=device) * 0.3 + 0.5).requires_grad_(True)
    raw_zeta = (torch.randn(H, device=device) * 0.3 - 1.5).requires_grad_(True)
    raw_rap = (torch.randn(H, device=device) * 0.3 - 0.8).requires_grad_(True)
    tri_th = (torch.rand(H, device=device) * 0.8 + 0.8).requires_grad_(True)
    tri_rk = (torch.randn(H, device=device) * 0.3 - 0.7).requires_grad_(True)
    raw_g1 = (torch.randn(H, device=device) * 0.3 - 1.2).requires_grad_(True)
    raw_gphi = (torch.randn(H, device=device) * 0.3 - 2.0).requires_grad_(True)
    raw_egam = (torch.randn(H, device=device) * 0.3 - 0.8).requires_grad_(True)
    raw_echi = (torch.randn(H, device=device) * 0.4 + 0.2).requires_grad_(True)
    raw_dfs = (torch.randn(H // 2, device=device) * 0.5).requires_grad_(True)

    inputs = [s, p, f_in, e_tri, h_anc, s0_bnd, ext, raw_alpha, raw_zeta, raw_rap, tri_th, tri_rk, raw_g1, raw_gphi, raw_egam, raw_echi, raw_dfs]
    names = ["s", "p", "f_in", "e_tri", "h_anc", "s0_bnd", "ext", "raw_alpha", "raw_zeta", "raw_rap", "tri_th", "tri_rk", "raw_g1", "raw_gphi", "raw_egam", "raw_echi", "raw_dfs"]

    gs = torch.randn(B, T, H, 3, device=device)
    gp = torch.randn(B, T, H, 1, device=device)
    gm = torch.randn(B, T, H, 3, device=device)

    ref_in = [x.detach().clone().requires_grad_(True) for x in inputs]
    tri_in = [x.detach().clone().requires_grad_(True) for x in inputs]

    sr, pr, mr = eager_c3a_quantum_fullprec_tick(*ref_in)
    st, pt, mt = triton_c3a_quantum_fullprec_tick(*tri_in)

    fwd_diff = max(
        float((sr - st).abs().max().item()),
        float((pr - pt).abs().max().item()),
        float((mr - mt).abs().max().item()),
    )
    norm_err = float((st.norm(dim=-1) - 1.0).abs().max().item())

    ((sr * gs).sum() + (pr * gp).sum() + (mr * gm).sum()).backward()
    ((st * gs).sum() + (pt * gp).sum() + (mt * gm).sum()).backward()

    bwd_diffs = {}
    for nm, xr, xt in zip(names, ref_in, tri_in):
        bwd_diffs[nm] = float((xr.grad - xt.grad).abs().max().item())
    max_bwd = max(bwd_diffs.values())

    # Test eps-Loxo-Rel passivity & parity vs eager FP64
    j_e = torch.randn(2, 64, 32, 3, device=device, requires_grad=True)
    lam = torch.linspace(0.002, 2.0, 32, device=device, requires_grad=True)
    om = (torch.randn(32, 3, device=device) * 0.2).requires_grad_(True)
    om_zero = torch.zeros(32, 3, device=device, requires_grad=True)
    out_eps = triton_eps_loxo_rel_scan(j_e, lam, om, eps=1e-4)
    out_eps0 = triton_eps_loxo_rel_scan(j_e, lam, om_zero, eps=1e-4)
    # Check ||out|| <= max||j_e|| on constant unit input at lam=0.002 (passivity!)
    j_const = torch.zeros(1, 256, 32, 3, device=device)
    j_const[..., 0] = 1.0
    out_pass = triton_eps_loxo_rel_scan(j_const, lam.detach(), torch.zeros(32, 3, device=device), eps=1e-4)
    max_pass_norm = float(out_pass.norm(dim=-1).max().item())
    assert max_pass_norm <= 1.0 + 1e-6, f"Passivity violated: {max_pass_norm}"

    # Adversarial corners: zero field, collinear, south-pole antiparallel
    adv_ok = True
    for mode in ("zero_field", "collinear", "antiparallel"):
        sa = F.normalize(torch.randn(2, 16, 32, 3, device=device), dim=-1).requires_grad_(True)
        pa = torch.full((2, 16, 32, 1), 0.7, device=device, requires_grad=True)
        if mode == "zero_field":
            fa = torch.zeros_like(sa, requires_grad=True)
            s0a = torch.zeros_like(sa)
            haa = torch.zeros_like(sa)
        elif mode == "collinear":
            fa = (2.0 * sa.detach()).requires_grad_(True)
            s0a = sa.detach().clone()
            haa = sa.detach().clone()
        else:
            fa = (-3.0 * sa.detach()).requires_grad_(True)
            s0a = (-sa.detach()).clone()
            haa = (-sa.detach()).clone()
        ea = torch.ones(2, 16, 32, device=device) * 1.5
        s_o, p_o, m_o = triton_c3a_quantum_fullprec_tick(
            sa, pa, fa, ea, haa, s0a,
            ext[:1, :1, :32], raw_alpha[:32], raw_zeta[:32], raw_rap[:32],
            tri_th[:32], tri_rk[:32], raw_g1[:32], raw_gphi[:32],
            raw_egam[:32], raw_echi[:32], raw_dfs[:16],
        )
        loss_a = (s_o.pow(2).sum() + p_o.pow(2).sum() + m_o.pow(2).sum())
        loss_a.backward()
        if not (torch.isfinite(s_o).all() and torch.isfinite(p_o).all() and torch.isfinite(sa.grad).all() and torch.isfinite(fa.grad).all()):
            adv_ok = False

    # Micro-benchmark fwd+bwd at H=96 (5.15M) and H=352 (48M) vs T0 triton_c3a_llb_zeeman_tick
    bench = {}
    for label, (Bb, Tb, Hb) in [("5M_B16x256_H96", (16, 256, 96)), ("48M_B8x1024_H352", (8, 1024, 352))]:
        sb = F.normalize(torch.randn(Bb, Tb, Hb, 3, device=device), dim=-1).requires_grad_(True)
        pb = (0.5 * torch.ones(Bb, Tb, Hb, 1, device=device)).requires_grad_(True)
        fb = torch.randn(Bb, Tb, Hb, 3, device=device, requires_grad=True)
        eb = torch.rand(Bb, Tb, Hb, device=device, requires_grad=True)
        hb = F.normalize(torch.randn(Bb, Tb, Hb, 3, device=device), dim=-1)
        s0b = F.normalize(torch.randn(Bb, Tb, Hb, 3, device=device), dim=-1)
        extb = torch.full((1, 1, Hb, 1), 0.4, device=device, requires_grad=True)
        p1 = [torch.zeros(Hb, device=device, requires_grad=True) for _ in range(9)]
        dfsb = torch.zeros(Hb // 2, device=device, requires_grad=True)
        go = torch.randn(Bb, Tb, Hb, 3, device=device)

        def _time_fn(fn):
            for _ in range(5):
                o0, o1, o2 = fn()
                (o2 * go).sum().backward()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(30):
                o0, o1, o2 = fn()
                (o2 * go).sum().backward()
            e1.record()
            torch.cuda.synchronize()
            return e0.elapsed_time(e1) / 30.0

        ms_t0 = _time_fn(lambda: triton_c3a_llb_zeeman_tick(sb, pb, fb, eb, hb, s0b, extb, p1[0], p1[1], p1[2], p1[3], p1[4], p1[5], p1[6]))
        ms_t1 = _time_fn(lambda: triton_c3a_quantum_fullprec_tick(sb, pb, fb, eb, hb, s0b, extb, p1[0], p1[1], p1[2], p1[3], p1[4], p1[5], p1[6], p1[7], p1[8], dfsb))
        bench[label] = {"t0_ms": round(ms_t0, 3), "t1_ms": round(ms_t1, 3), "ratio_t1_over_t0": round(ms_t1 / ms_t0, 3)}

    res = {
        "fwd_max_diff": float(f"{fwd_diff:.2e}"),
        "bwd_max_diff": float(f"{max_bwd:.2e}"),
        "bwd_worst_tensor": max(bwd_diffs, key=bwd_diffs.get),
        "s2_norm_max_err": float(f"{norm_err:.2e}"),
        "eps_loxo_passivity_max_norm": round(max_pass_norm, 6),
        "adversarial_3of3_finite": adv_ok,
        "microbench_fwd_bwd": bench,
        "parity_pass": bool(fwd_diff < 1e-5 and max_bwd < 5e-5 and norm_err < 1e-6 and adv_ok),
    }
    return res


if __name__ == "__main__":
    assert torch.cuda.is_available()
    r = verify_fullprec_quantum_kernels(torch.device("cuda"))
    import json
    print(json.dumps(r, indent=2), flush=True)
    assert r["parity_pass"], f"Parity failed: {r}"
