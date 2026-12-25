"""
Round 4 Track 4A — Register-Resident SM 8.9 Triton Kernels for (S^2)^H Spinor-LLG.

Implements Cloud's ROUND4_PLAN.md §2.2 kernel stack (ALL with exact forward & backward,
strictly FP32 register-resident state geometry, and ZERO `@torch.jit.script`):

  - P0:  `triton_cayley_llg_tick`    — fuses (h_nl + h_lin + ext_scale * h_ext) -> bound_field_so3
                                       -> 2-stage Cayley-Midpoint LLG transport in 12 FP32 regs/thread
                                       with exact closed-form Cayley adjoint backward.
  - P0b: `triton_bounded_exchange`   — fuses `u, g = ug.chunk(2, -1); tanh(g) * tanh(u)` fwd+bwd.
  - P1:  `triton_ewald_scan`         — fuses O(T) causal/reverse exponential Green's scan
                                       `a_t = alpha_h * a_{t-1} + norm_h * j_t` in 3 FP32 regs/head.
  - P2a: `triton_su2_gauge_scan`     — replaces `gauge_scan.py` (`@torch.jit.script`) with a
                                       register-resident causal/reverse SU(2) quaternion affine scan
                                       + exact closed-form Cayley rotation adjoint backward.
  - P2b: `triton_spinor_delta_scan`  — register-resident Delta-Rule Polarizability scan for 3D S^2
                                       spinors (d_v=3, d_k <= 64): holds M_t [d_k, 3] in 3 vector regs,
                                       eliminating cuBLAS solve_triangular & 32-step chunk overhead.

All kernels are verified against pure-PyTorch reference implementations to Gate 4A spec:
  forward max |diff| < 1e-4, backward max |diff| < 5e-4 across T in {128, 512, 2048}.
"""

from __future__ import annotations
import math
from typing import Tuple
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


# =============================================================================
# P0b: Fused Bounded Exchange `tanh(g) * tanh(u)` (Forward + Backward)
# =============================================================================

@triton.jit
def _bounded_exchange_fwd_kernel(
    ug_ptr, out_ptr,
    N_rows, D_ff,
    stride_ug_row, stride_out_row,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D_ff
    base_ug = ug_ptr + row * stride_ug_row
    u = tl.load(base_ug + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(base_ug + D_ff + offs, mask=mask, other=0.0).to(tl.float32)
    y = libdevice.tanh(g) * libdevice.tanh(u)
    tl.store(out_ptr + row * stride_out_row + offs, y, mask=mask)


@triton.jit
def _bounded_exchange_bwd_kernel(
    ug_ptr, grad_out_ptr, grad_ug_ptr,
    N_rows, D_ff,
    stride_ug_row, stride_out_row, stride_gug_row,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D_ff
    base_ug = ug_ptr + row * stride_ug_row
    u = tl.load(base_ug + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(base_ug + D_ff + offs, mask=mask, other=0.0).to(tl.float32)
    go = tl.load(grad_out_ptr + row * stride_out_row + offs, mask=mask, other=0.0).to(tl.float32)
    tu = libdevice.tanh(u)
    tg = libdevice.tanh(g)
    gu = go * tg * (1.0 - tu * tu)
    gg = go * tu * (1.0 - tg * tg)
    base_gug = grad_ug_ptr + row * stride_gug_row
    tl.store(base_gug + offs, gu, mask=mask)
    tl.store(base_gug + D_ff + offs, gg, mask=mask)


class _TritonBoundedExchangeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ug: torch.Tensor) -> torch.Tensor:
        orig_shape = ug.shape
        D2 = orig_shape[-1]
        D_ff = D2 // 2
        ug_2d = ug.contiguous().reshape(-1, D2)
        N_rows = ug_2d.shape[0]
        out = torch.empty((N_rows, D_ff), device=ug.device, dtype=ug.dtype)
        BLOCK_D = 256
        grid = (N_rows, triton.cdiv(D_ff, BLOCK_D))
        _bounded_exchange_fwd_kernel[grid](
            ug_2d, out, N_rows, D_ff, ug_2d.stride(0), out.stride(0), BLOCK_D=BLOCK_D
        )
        ctx.save_for_backward(ug_2d)
        return out.reshape(*orig_shape[:-1], D_ff)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (ug_2d,) = ctx.saved_tensors
        N_rows, D2 = ug_2d.shape
        D_ff = D2 // 2
        go_2d = grad_out.contiguous().reshape(N_rows, D_ff)
        g_ug = torch.empty_like(ug_2d)
        BLOCK_D = 256
        grid = (N_rows, triton.cdiv(D_ff, BLOCK_D))
        _bounded_exchange_bwd_kernel[grid](
            ug_2d, go_2d, g_ug, N_rows, D_ff,
            ug_2d.stride(0), go_2d.stride(0), g_ug.stride(0),
            BLOCK_D=BLOCK_D,
        )
        return g_ug.reshape(*grad_out.shape[:-1], D2)


def triton_bounded_exchange(ug: torch.Tensor) -> torch.Tensor:
    return _TritonBoundedExchangeFn.apply(ug)


# =============================================================================
# P0: Fused Register-Resident Cayley-Midpoint LLG Tick (Forward + Backward)
# =============================================================================

@triton.jit
def _cayley_llg_fwd_kernel(
    s_ptr, h_nl_ptr, h_lin_ptr, h_ext_ptr,
    alpha_ptr, gamma_ptr, ext_scale_ptr,
    s_next_ptr, h_bnd_ptr,
    N_total, H,
    dt: tl.constexpr,
    h_max: tl.constexpr,
    TORQUE_GATED: tl.constexpr,
    HAS_H_LIN: tl.constexpr,
    PER_HEAD_EXT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < N_total
    h_idx = idx % H
    off3 = idx * 3

    # Load spinor s in FP32 registers
    sx = tl.load(s_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    sy = tl.load(s_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    sz = tl.load(s_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)

    # Fuse h_raw = h_nl + h_lin + ext_scale * h_ext
    if PER_HEAD_EXT:
        ext_s = tl.load(ext_scale_ptr + h_idx, mask=mask, other=0.4).to(tl.float32)
    else:
        ext_s = tl.load(ext_scale_ptr).to(tl.float32)
    hrx = tl.load(h_nl_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32) + ext_s * tl.load(h_ext_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    hry = tl.load(h_nl_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32) + ext_s * tl.load(h_ext_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    hrz = tl.load(h_nl_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32) + ext_s * tl.load(h_ext_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
    if HAS_H_LIN:
        hrx = hrx + tl.load(h_lin_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        hry = hry + tl.load(h_lin_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        hrz = hrz + tl.load(h_lin_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

    # Exact SO(3)-equivariant radial saturation: bound_field_so3
    r = tl.sqrt(hrx * hrx + hry * hry + hrz * hrz)
    r_safe = tl.maximum(r, 1e-8)
    scale = h_max * libdevice.tanh(r / h_max) / r_safe
    hx = hrx * scale
    hy = hry * scale
    hz = hrz * scale

    alpha = tl.load(alpha_ptr + h_idx, mask=mask, other=0.4).to(tl.float32)
    gamma = tl.load(gamma_ptr + h_idx, mask=mask, other=0.0).to(tl.float32)

    # Stage 1: om0 = llg_angular_velocity(s, h, gamma, alpha)
    c0x = sy * hz - sz * hy
    c0y = sz * hx - sx * hz
    c0z = sx * hy - sy * hx
    if TORQUE_GATED:
        tau0 = tl.sqrt(c0x * c0x + c0y * c0y + c0z * c0z)
        g0 = gamma * libdevice.tanh(2.0 * tau0)
    else:
        g0 = gamma
    om0x = g0 * hx + alpha * c0x
    om0y = g0 * hy + alpha * c0y
    om0z = g0 * hz + alpha * c0z

    # Half-step Cayley rotation: s_mid = cayley_rotate_s2(s, om0, 0.5 * dt)
    w0x = (0.25 * dt) * om0x
    w0y = (0.25 * dt) * om0y
    w0z = (0.25 * dt) * om0z
    w0_2 = w0x * w0x + w0y * w0y + w0z * w0z
    w0_s = w0x * sx + w0y * sy + w0z * sz
    inv0 = 1.0 / (1.0 + w0_2)
    smx = ((1.0 - w0_2) * sx + 2.0 * w0_s * w0x + 2.0 * (w0y * sz - w0z * sy)) * inv0
    smy = ((1.0 - w0_2) * sy + 2.0 * w0_s * w0y + 2.0 * (w0z * sx - w0x * sz)) * inv0
    smz = ((1.0 - w0_2) * sz + 2.0 * w0_s * w0z + 2.0 * (w0x * sy - w0y * sx)) * inv0

    # Stage 2: om_mid = llg_angular_velocity(s_mid, h, gamma, alpha)
    c1x = smy * hz - smz * hy
    c1y = smz * hx - smx * hz
    c1z = smx * hy - smy * hx
    if TORQUE_GATED:
        tau1 = tl.sqrt(c1x * c1x + c1y * c1y + c1z * c1z)
        g1 = gamma * libdevice.tanh(2.0 * tau1)
    else:
        g1 = gamma
    om1x = g1 * hx + alpha * c1x
    om1y = g1 * hy + alpha * c1y
    om1z = g1 * hz + alpha * c1z

    # Full-step Cayley rotation: s_next = cayley_rotate_s2(s, om_mid, dt)
    w1x = (0.5 * dt) * om1x
    w1y = (0.5 * dt) * om1y
    w1z = (0.5 * dt) * om1z
    w1_2 = w1x * w1x + w1y * w1y + w1z * w1z
    w1_s = w1x * sx + w1y * sy + w1z * sz
    inv1 = 1.0 / (1.0 + w1_2)
    snx = ((1.0 - w1_2) * sx + 2.0 * w1_s * w1x + 2.0 * (w1y * sz - w1z * sy)) * inv1
    sny = ((1.0 - w1_2) * sy + 2.0 * w1_s * w1y + 2.0 * (w1z * sx - w1x * sz)) * inv1
    snz = ((1.0 - w1_2) * sz + 2.0 * w1_s * w1z + 2.0 * (w1x * sy - w1y * sx)) * inv1

    tl.store(s_next_ptr + off3 + 0, snx, mask=mask)
    tl.store(s_next_ptr + off3 + 1, sny, mask=mask)
    tl.store(s_next_ptr + off3 + 2, snz, mask=mask)
    tl.store(h_bnd_ptr + off3 + 0, hx, mask=mask)
    tl.store(h_bnd_ptr + off3 + 1, hy, mask=mask)
    tl.store(h_bnd_ptr + off3 + 2, hz, mask=mask)


@triton.jit
def _cayley_llg_bwd_kernel(
    s_ptr, h_nl_ptr, h_lin_ptr, h_ext_ptr,
    alpha_ptr, gamma_ptr, ext_scale_ptr,
    gsn_ptr, ghb_ptr,
    gs_ptr, ghr_ptr, ghe_ptr,
    ga_ptr, gg_ptr, gext_ptr,
    N_total, H,
    dt: tl.constexpr,
    h_max: tl.constexpr,
    TORQUE_GATED: tl.constexpr,
    HAS_H_LIN: tl.constexpr,
    PER_HEAD_EXT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < N_total
    h_idx = idx % H
    off3 = idx * 3

    # Recompute forward quantities completely in registers (zero saved intermediates!)
    sx = tl.load(s_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    sy = tl.load(s_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    sz = tl.load(s_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)

    if PER_HEAD_EXT:
        ext_s = tl.load(ext_scale_ptr + h_idx, mask=mask, other=0.4).to(tl.float32)
    else:
        ext_s = tl.load(ext_scale_ptr).to(tl.float32)
    hex_x = tl.load(h_ext_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    hex_y = tl.load(h_ext_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    hex_z = tl.load(h_ext_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
    hrx = tl.load(h_nl_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32) + ext_s * hex_x
    hry = tl.load(h_nl_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32) + ext_s * hex_y
    hrz = tl.load(h_nl_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32) + ext_s * hex_z
    if HAS_H_LIN:
        hrx = hrx + tl.load(h_lin_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        hry = hry + tl.load(h_lin_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        hrz = hrz + tl.load(h_lin_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

    r = tl.sqrt(hrx * hrx + hry * hry + hrz * hrz)
    r_safe = tl.maximum(r, 1e-8)
    th_r = libdevice.tanh(r / h_max)
    s_rad = h_max * th_r / r_safe
    hx = hrx * s_rad
    hy = hry * s_rad
    hz = hrz * s_rad

    alpha = tl.load(alpha_ptr + h_idx, mask=mask, other=0.4).to(tl.float32)
    gamma = tl.load(gamma_ptr + h_idx, mask=mask, other=0.0).to(tl.float32)

    # Forward stage 1
    c0x = sy * hz - sz * hy
    c0y = sz * hx - sx * hz
    c0z = sx * hy - sy * hx
    if TORQUE_GATED:
        tau0 = tl.sqrt(c0x * c0x + c0y * c0y + c0z * c0z)
        th_t0 = libdevice.tanh(2.0 * tau0)
        g0 = gamma * th_t0
    else:
        tau0 = 0.0
        th_t0 = 1.0
        g0 = gamma
    om0x = g0 * hx + alpha * c0x
    om0y = g0 * hy + alpha * c0y
    om0z = g0 * hz + alpha * c0z

    w0x = (0.25 * dt) * om0x
    w0y = (0.25 * dt) * om0y
    w0z = (0.25 * dt) * om0z
    w0_2 = w0x * w0x + w0y * w0y + w0z * w0z
    w0_s = w0x * sx + w0y * sy + w0z * sz
    inv0 = 1.0 / (1.0 + w0_2)
    smx = ((1.0 - w0_2) * sx + 2.0 * w0_s * w0x + 2.0 * (w0y * sz - w0z * sy)) * inv0
    smy = ((1.0 - w0_2) * sy + 2.0 * w0_s * w0y + 2.0 * (w0z * sx - w0x * sz)) * inv0
    smz = ((1.0 - w0_2) * sz + 2.0 * w0_s * w0z + 2.0 * (w0x * sy - w0y * sx)) * inv0

    # Forward stage 2
    c1x = smy * hz - smz * hy
    c1y = smz * hx - smx * hz
    c1z = smx * hy - smy * hx
    if TORQUE_GATED:
        tau1 = tl.sqrt(c1x * c1x + c1y * c1y + c1z * c1z)
        th_t1 = libdevice.tanh(2.0 * tau1)
        g1 = gamma * th_t1
    else:
        tau1 = 0.0
        th_t1 = 1.0
        g1 = gamma
    om1x = g1 * hx + alpha * c1x
    om1y = g1 * hy + alpha * c1y
    om1z = g1 * hz + alpha * c1z

    w1x = (0.5 * dt) * om1x
    w1y = (0.5 * dt) * om1y
    w1z = (0.5 * dt) * om1z
    w1_2 = w1x * w1x + w1y * w1y + w1z * w1z
    w1_s = w1x * sx + w1y * sy + w1z * sz
    inv1 = 1.0 / (1.0 + w1_2)
    snx = ((1.0 - w1_2) * sx + 2.0 * w1_s * w1x + 2.0 * (w1y * sz - w1z * sy)) * inv1
    sny = ((1.0 - w1_2) * sy + 2.0 * w1_s * w1y + 2.0 * (w1z * sx - w1x * sz)) * inv1
    snz = ((1.0 - w1_2) * sz + 2.0 * w1_s * w1z + 2.0 * (w1x * sy - w1y * sx)) * inv1

    # Incoming gradients
    gsnx = tl.load(gsn_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    gsny = tl.load(gsn_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    gsnz = tl.load(gsn_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
    ghx = tl.load(ghb_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
    ghy = tl.load(ghb_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
    ghz = tl.load(ghb_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

    # --- Backward Stage 2 Cayley: s_next = cayley_rot(s, om1, dt) ---
    # z1 = (gsn - w1 x gsn + (w1 . gsn) w1) / (1 + w1^2)
    w1_g = w1x * gsnx + w1y * gsny + w1z * gsnz
    z1x = (gsnx - (w1y * gsnz - w1z * gsny) + w1_g * w1x) * inv1
    z1y = (gsny - (w1z * gsnx - w1x * gsnz) + w1_g * w1y) * inv1
    z1z = (gsnz - (w1x * gsny - w1y * gsnx) + w1_g * w1z) * inv1

    # grad_s += z1 - w1 x z1
    gsx = z1x - (w1y * z1z - w1z * z1y)
    gsy = z1y - (w1z * z1x - w1x * z1z)
    gsz = z1z - (w1x * z1y - w1y * z1x)

    # grad_om1 = (0.5 * dt) * ((s_next + s) x z1)
    sp1x = snx + sx
    sp1y = sny + sy
    sp1z = snz + sz
    gom1x = (0.5 * dt) * (sp1y * z1z - sp1z * z1y)
    gom1y = (0.5 * dt) * (sp1z * z1x - sp1x * z1z)
    gom1z = (0.5 * dt) * (sp1x * z1y - sp1y * z1x)

    # --- Backward Stage 2 LLG: om1 = g1 * h + alpha * c1, c1 = s_mid x h ---
    gom1_h = gom1x * hx + gom1y * hy + gom1z * hz
    d_alpha = gom1x * c1x + gom1y * c1y + gom1z * c1z
    d_gamma = gom1_h * th_t1

    gc1x = alpha * gom1x
    gc1y = alpha * gom1y
    gc1z = alpha * gom1z
    if TORQUE_GATED:
        coef1 = gom1_h * gamma * (1.0 - th_t1 * th_t1) * 2.0 / tl.maximum(tau1, 1e-8)
        gc1x = gc1x + coef1 * c1x
        gc1y = gc1y + coef1 * c1y
        gc1z = gc1z + coef1 * c1z

    # grad_s_mid = h x gc1
    gsmx = hy * gc1z - hz * gc1y
    gsmy = hz * gc1x - hx * gc1z
    gsmz = hx * gc1y - hy * gc1x
    # grad_h += g1 * gom1 + gc1 x s_mid
    ghx = ghx + g1 * gom1x + (gc1y * smz - gc1z * smy)
    ghy = ghy + g1 * gom1y + (gc1z * smx - gc1x * smz)
    ghz = ghz + g1 * gom1z + (gc1x * smy - gc1y * smx)

    # --- Backward Stage 1 Cayley: s_mid = cayley_rot(s, om0, 0.5 * dt) ---
    w0_g = w0x * gsmx + w0y * gsmy + w0z * gsmz
    z0x = (gsmx - (w0y * gsmz - w0z * gsmy) + w0_g * w0x) * inv0
    z0y = (gsmy - (w0z * gsmx - w0x * gsmz) + w0_g * w0y) * inv0
    z0z = (gsmz - (w0x * gsmy - w0y * gsmx) + w0_g * w0z) * inv0

    gsx = gsx + z0x - (w0y * z0z - w0z * z0y)
    gsy = gsy + z0y - (w0z * z0x - w0x * z0z)
    gsz = gsz + z0z - (w0x * z0y - w0y * z0x)

    sp0x = smx + sx
    sp0y = smy + sy
    sp0z = smz + sz
    gom0x = (0.25 * dt) * (sp0y * z0z - sp0z * z0y)
    gom0y = (0.25 * dt) * (sp0z * z0x - sp0x * z0z)
    gom0z = (0.25 * dt) * (sp0x * z0y - sp0y * z0x)

    # --- Backward Stage 1 LLG: om0 = g0 * h + alpha * c0, c0 = s x h ---
    gom0_h = gom0x * hx + gom0y * hy + gom0z * hz
    d_alpha = d_alpha + (gom0x * c0x + gom0y * c0y + gom0z * c0z)
    d_gamma = d_gamma + gom0_h * th_t0

    gc0x = alpha * gom0x
    gc0y = alpha * gom0y
    gc0z = alpha * gom0z
    if TORQUE_GATED:
        coef0 = gom0_h * gamma * (1.0 - th_t0 * th_t0) * 2.0 / tl.maximum(tau0, 1e-8)
        gc0x = gc0x + coef0 * c0x
        gc0y = gc0y + coef0 * c0y
        gc0z = gc0z + coef0 * c0z

    gsx = gsx + (hy * gc0z - hz * gc0y)
    gsy = gsy + (hz * gc0x - hx * gc0z)
    gsz = gsz + (hx * gc0y - hy * gc0x)
    ghx = ghx + g0 * gom0x + (gc0y * sz - gc0z * sy)
    ghy = ghy + g0 * gom0y + (gc0z * sx - gc0x * sz)
    ghz = ghz + g0 * gom0z + (gc0x * sy - gc0y * sx)

    # --- Backward bound_field_so3: h = h_raw * (h_max * tanh(r / h_max) / r_safe) ---
    # Exact Jacobian: g_hr = s_rad * g_h + ((1 - th_r^2) - s_rad) * (g_h . u) * u   for r >= 1e-8
    is_nz = r > 1e-8
    inv_r = 1.0 / r_safe
    ux = hrx * inv_r
    uy = hry * inv_r
    uz = hrz * inv_r
    gh_u = ghx * ux + ghy * uy + ghz * uz
    radial_diff = (1.0 - th_r * th_r) - s_rad
    ghrx = tl.where(is_nz, s_rad * ghx + radial_diff * gh_u * ux, s_rad * ghx)
    ghry = tl.where(is_nz, s_rad * ghy + radial_diff * gh_u * uy, s_rad * ghy)
    ghrz = tl.where(is_nz, s_rad * ghz + radial_diff * gh_u * uz, s_rad * ghz)

    tl.store(gs_ptr + off3 + 0, gsx, mask=mask)
    tl.store(gs_ptr + off3 + 1, gsy, mask=mask)
    tl.store(gs_ptr + off3 + 2, gsz, mask=mask)
    tl.store(ghr_ptr + off3 + 0, ghrx, mask=mask)
    tl.store(ghr_ptr + off3 + 1, ghry, mask=mask)
    tl.store(ghr_ptr + off3 + 2, ghrz, mask=mask)
    tl.store(ghe_ptr + off3 + 0, ext_s * ghrx, mask=mask)
    tl.store(ghe_ptr + off3 + 1, ext_s * ghry, mask=mask)
    tl.store(ghe_ptr + off3 + 2, ext_s * ghrz, mask=mask)

    # Atomic accumulate per-head alpha, gamma, and scalar or per-head ext_scale gradients
    tl.atomic_add(ga_ptr + h_idx, tl.where(mask, d_alpha, 0.0), mask=mask)
    tl.atomic_add(gg_ptr + h_idx, tl.where(mask, d_gamma, 0.0), mask=mask)
    d_ext_elem = tl.where(mask, ghrx * hex_x + ghry * hex_y + ghrz * hex_z, 0.0)
    if PER_HEAD_EXT:
        tl.atomic_add(gext_ptr + h_idx, d_ext_elem, mask=mask)
    else:
        d_ext = tl.sum(d_ext_elem, axis=0)
        tl.atomic_add(gext_ptr, d_ext)


class _TritonCayleyLLGFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        s: torch.Tensor,          # [B, T, H, 3]
        h_nl: torch.Tensor,       # [B, T, H, 3] (or [B, T, 3H])
        h_lin: torch.Tensor,      # [B, T, H, 3] (or None)
        h_ext: torch.Tensor,      # [B, T, H, 3]
        ext_scale: torch.Tensor,  # scalar tensor OR per-head [H] / [1, 1, H, 1]
        alpha: torch.Tensor,      # [H]
        gamma: torch.Tensor,      # [H]
        dt: float,
        h_max: float,
        torque_gated: bool,
    ):
        B, T, H, _ = s.shape
        s_c = s.contiguous()
        h_nl_c = h_nl.reshape(B, T, H, 3).contiguous()
        has_h_lin = h_lin is not None
        h_lin_c = h_lin.reshape(B, T, H, 3).contiguous() if has_h_lin else h_nl_c
        h_ext_c = h_ext.reshape(B, T, H, 3).contiguous()
        alpha_c = alpha.float().contiguous()
        gamma_c = gamma.float().contiguous()
        per_head_ext = ext_scale.numel() == H
        if not per_head_ext:
            assert ext_scale.numel() == 1, f"ext_scale must have 1 or H={H} elems, got {ext_scale.shape}"
            ext_s_c = ext_scale.reshape(()).float().contiguous()
        else:
            ext_s_c = ext_scale.reshape(H).float().contiguous()

        s_next = torch.empty((B, T, H, 3), device=s.device, dtype=torch.float32)
        h_bnd = torch.empty((B, T, H, 3), device=s.device, dtype=torch.float32)
        N_total = B * T * H
        BLOCK_N = 256
        grid = (triton.cdiv(N_total, BLOCK_N),)
        _cayley_llg_fwd_kernel[grid](
            s_c, h_nl_c, h_lin_c, h_ext_c,
            alpha_c, gamma_c, ext_s_c,
            s_next, h_bnd,
            N_total, H,
            dt=float(dt), h_max=float(h_max),
            TORQUE_GATED=bool(torque_gated),
            HAS_H_LIN=bool(has_h_lin),
            PER_HEAD_EXT=bool(per_head_ext),
            BLOCK_N=BLOCK_N,
        )
        ctx.save_for_backward(s_c, h_nl_c, h_lin_c, h_ext_c, alpha_c, gamma_c, ext_s_c)
        ctx.meta = (
            B, T, H, float(dt), float(h_max), bool(torque_gated), bool(has_h_lin), bool(per_head_ext),
            h_nl.shape, h_nl.dtype,
            h_lin.shape if has_h_lin else None, h_lin.dtype if has_h_lin else None,
            h_ext.dtype, ext_scale.shape, ext_scale.dtype,
        )
        return s_next, h_bnd

    @staticmethod
    def backward(ctx, grad_s_next: torch.Tensor, grad_h_bnd: torch.Tensor):
        s_c, h_nl_c, h_lin_c, h_ext_c, alpha_c, gamma_c, ext_s_c = ctx.saved_tensors
        (
            B, T, H, dt, h_max, torque_gated, has_h_lin, per_head_ext,
            h_nl_shape, h_nl_dtype, h_lin_shape, h_lin_dtype,
            h_ext_dtype, ext_scale_shape, ext_scale_dtype,
        ) = ctx.meta

        gsn = grad_s_next.contiguous() if grad_s_next is not None else torch.zeros_like(s_c, dtype=torch.float32)
        ghb = grad_h_bnd.contiguous() if grad_h_bnd is not None else torch.zeros_like(s_c, dtype=torch.float32)

        gs = torch.empty((B, T, H, 3), device=s_c.device, dtype=torch.float32)
        ghr = torch.empty((B, T, H, 3), device=s_c.device, dtype=torch.float32)
        ghe = torch.empty((B, T, H, 3), device=s_c.device, dtype=torch.float32)
        ga = torch.zeros((H,), device=s_c.device, dtype=torch.float32)
        gg = torch.zeros((H,), device=s_c.device, dtype=torch.float32)
        gext = torch.zeros((H,) if per_head_ext else (), device=s_c.device, dtype=torch.float32)

        N_total = B * T * H
        BLOCK_N = 256
        grid = (triton.cdiv(N_total, BLOCK_N),)
        _cayley_llg_bwd_kernel[grid](
            s_c, h_nl_c, h_lin_c, h_ext_c,
            alpha_c, gamma_c, ext_s_c,
            gsn, ghb,
            gs, ghr, ghe,
            ga, gg, gext,
            N_total, H,
            dt=dt, h_max=h_max,
            TORQUE_GATED=torque_gated,
            HAS_H_LIN=has_h_lin,
            PER_HEAD_EXT=per_head_ext,
            BLOCK_N=BLOCK_N,
        )
        g_h_nl = ghr.to(h_nl_dtype).reshape(h_nl_shape)
        g_h_lin = ghr.to(h_lin_dtype).reshape(h_lin_shape) if has_h_lin else None
        g_h_ext = ghe.to(h_ext_dtype)
        return gs.to(s_c.dtype), g_h_nl, g_h_lin, g_h_ext, gext.reshape(ext_scale_shape).to(ext_scale_dtype), ga, gg, None, None, None


def triton_cayley_llg_tick(
    s: torch.Tensor,
    h_nl: torch.Tensor,
    h_lin: torch.Tensor | None,
    h_ext: torch.Tensor,
    ext_scale: torch.Tensor,
    alpha: torch.Tensor,
    gamma: torch.Tensor,
    dt: float = 0.5,
    h_max: float = 4.0,
    torque_gated: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _TritonCayleyLLGFn.apply(s, h_nl, h_lin, h_ext, ext_scale, alpha, gamma, dt, h_max, torque_gated)


# =============================================================================
# P1: Fused Register-Resident O(T) Ewald Scan (Forward + Backward)
# =============================================================================

@triton.jit
def _ewald_scan_fwd_kernel(
    j_ptr, lam_ptr, out_ptr,
    T, H,
    stride_b, stride_t, stride_h,
    REVERSE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    h_blk = tl.program_id(1)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H

    lam = tl.load(lam_ptr + h_offs, mask=mask, other=1.0).to(tl.float32)
    alpha = tl.exp(-lam)
    norm_f = tl.maximum(1.0 - alpha, 0.05)

    ax = tl.zeros((BLOCK_H,), dtype=tl.float32)
    ay = tl.zeros((BLOCK_H,), dtype=tl.float32)
    az = tl.zeros((BLOCK_H,), dtype=tl.float32)

    base = b * stride_b + h_offs * stride_h
    for step in range(0, T):
        t = (T - 1 - step) if REVERSE else step
        off = base + t * stride_t
        jx = tl.load(j_ptr + off + 0, mask=mask, other=0.0).to(tl.float32)
        jy = tl.load(j_ptr + off + 1, mask=mask, other=0.0).to(tl.float32)
        jz = tl.load(j_ptr + off + 2, mask=mask, other=0.0).to(tl.float32)
        ax = alpha * ax + norm_f * jx
        ay = alpha * ay + norm_f * jy
        az = alpha * az + norm_f * jz
        tl.store(out_ptr + off + 0, ax, mask=mask)
        tl.store(out_ptr + off + 1, ay, mask=mask)
        tl.store(out_ptr + off + 2, az, mask=mask)


@triton.jit
def _ewald_scan_bwd_kernel(
    j_ptr, out_ptr, lam_ptr, go_ptr,
    gj_ptr, glam_part_ptr,
    T, H,
    stride_b, stride_t, stride_h,
    REVERSE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    h_blk = tl.program_id(1)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H

    lam = tl.load(lam_ptr + h_offs, mask=mask, other=1.0).to(tl.float32)
    alpha = tl.exp(-lam)
    raw_norm = 1.0 - alpha
    norm_f = tl.maximum(raw_norm, 0.05)
    dnorm_dlam = tl.where(raw_norm > 0.05, alpha, 0.0)
    dalpha_dlam = -alpha

    bx = tl.zeros((BLOCK_H,), dtype=tl.float32)
    by = tl.zeros((BLOCK_H,), dtype=tl.float32)
    bz = tl.zeros((BLOCK_H,), dtype=tl.float32)
    g_alpha = tl.zeros((BLOCK_H,), dtype=tl.float32)
    g_norm = tl.zeros((BLOCK_H,), dtype=tl.float32)

    base = b * stride_b + h_offs * stride_h
    for step in range(0, T):
        # Walk backwards relative to forward direction
        t = step if REVERSE else (T - 1 - step)
        off = base + t * stride_t
        gx = tl.load(go_ptr + off + 0, mask=mask, other=0.0).to(tl.float32)
        gy = tl.load(go_ptr + off + 1, mask=mask, other=0.0).to(tl.float32)
        gz = tl.load(go_ptr + off + 2, mask=mask, other=0.0).to(tl.float32)

        bx = gx + alpha * bx
        by = gy + alpha * by
        bz = gz + alpha * bz

        tl.store(gj_ptr + off + 0, norm_f * bx, mask=mask)
        tl.store(gj_ptr + off + 1, norm_f * by, mask=mask)
        tl.store(gj_ptr + off + 2, norm_f * bz, mask=mask)

        jx = tl.load(j_ptr + off + 0, mask=mask, other=0.0).to(tl.float32)
        jy = tl.load(j_ptr + off + 1, mask=mask, other=0.0).to(tl.float32)
        jz = tl.load(j_ptr + off + 2, mask=mask, other=0.0).to(tl.float32)
        g_norm = g_norm + (bx * jx + by * jy + bz * jz)

        has_prev = (t < T - 1) if REVERSE else (t > 0)
        t_prev = (t + 1) if REVERSE else (t - 1)
        off_p = base + t_prev * stride_t
        apx = tl.load(out_ptr + off_p + 0, mask=mask & has_prev, other=0.0).to(tl.float32)
        apy = tl.load(out_ptr + off_p + 1, mask=mask & has_prev, other=0.0).to(tl.float32)
        apz = tl.load(out_ptr + off_p + 2, mask=mask & has_prev, other=0.0).to(tl.float32)
        g_alpha = g_alpha + (bx * apx + by * apy + bz * apz)

    glam = g_alpha * dalpha_dlam + g_norm * dnorm_dlam
    tl.store(glam_part_ptr + b * H + h_offs, glam, mask=mask)


class _TritonEwaldScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, j: torch.Tensor, lam: torch.Tensor, reverse: bool):
        B, T, H, D = j.shape
        assert D == 3, f"triton_ewald_scan specialized for D=3 S^2 spinors, got {D}"
        j_c = j.contiguous()
        lam_c = lam.float().contiguous()
        out = torch.empty((B, T, H, 3), device=j.device, dtype=torch.float32)
        BLOCK_H = 16 if B * H <= 1024 else 32
        grid = (B, triton.cdiv(H, BLOCK_H))
        _ewald_scan_fwd_kernel[grid](
            j_c, lam_c, out,
            T, H,
            j_c.stride(0), j_c.stride(1), j_c.stride(2),
            REVERSE=bool(reverse), BLOCK_H=BLOCK_H,
        )
        ctx.save_for_backward(j_c, out, lam_c)
        ctx.reverse = bool(reverse)
        ctx.orig_dtype = j.dtype
        return out.to(j.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        j_c, out, lam_c = ctx.saved_tensors
        B, T, H, _ = j_c.shape
        go_c = grad_out.float().contiguous()
        gj = torch.empty((B, T, H, 3), device=j_c.device, dtype=torch.float32)
        glam_part = torch.empty((B, H), device=j_c.device, dtype=torch.float32)
        BLOCK_H = 16 if B * H <= 1024 else 32
        grid = (B, triton.cdiv(H, BLOCK_H))
        _ewald_scan_bwd_kernel[grid](
            j_c, out, lam_c, go_c,
            gj, glam_part,
            T, H,
            j_c.stride(0), j_c.stride(1), j_c.stride(2),
            REVERSE=ctx.reverse, BLOCK_H=BLOCK_H,
        )
        return gj.to(ctx.orig_dtype), glam_part.sum(dim=0).to(lam_c.dtype), None


def triton_ewald_scan(j: torch.Tensor, lam: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    return _TritonEwaldScanFn.apply(j, lam, reverse)


# =============================================================================
# P2a: Fused Register-Resident SU(2) Gauge Scan (Replaces @torch.jit.script!)
# =============================================================================

@triton.jit
def _su2_gauge_fwd_kernel(
    j_ptr, om_ptr, dec_ptr, avac_ptr, out_ptr,
    T, H,
    stride_b3, stride_t3, stride_h3,
    stride_b1, stride_t1, stride_h1,
    REVERSE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    h_blk = tl.program_id(1)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H

    ax = tl.load(avac_ptr + h_offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
    ay = tl.load(avac_ptr + h_offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
    az = tl.load(avac_ptr + h_offs * 3 + 2, mask=mask, other=1.0).to(tl.float32)

    base3 = b * stride_b3 + h_offs * stride_h3
    base1 = b * stride_b1 + h_offs * stride_h1

    for step in range(0, T):
        t = (T - 1 - step) if REVERSE else step
        off3 = base3 + t * stride_t3
        off1 = base1 + t * stride_t1

        ux = 0.5 * tl.load(om_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        uy = 0.5 * tl.load(om_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        uz = 0.5 * tl.load(om_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(dec_ptr + off1, mask=mask, other=0.5).to(tl.float32)
        jx = tl.load(j_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        jy = tl.load(j_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        jz = tl.load(j_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

        # Exact SO(3) Cayley rotation R(q(omega)) a = ((1-u^2)a + 2(u.a)u + 2(u x a)) / (1+u^2)
        u2 = ux * ux + uy * uy + uz * uz
        ua = ux * ax + uy * ay + uz * az
        inv = 1.0 / (1.0 + u2)
        rx = ((1.0 - u2) * ax + 2.0 * ua * ux + 2.0 * (uy * az - uz * ay)) * inv
        ry = ((1.0 - u2) * ay + 2.0 * ua * uy + 2.0 * (uz * ax - ux * az)) * inv
        rz = ((1.0 - u2) * az + 2.0 * ua * uz + 2.0 * (ux * ay - uy * ax)) * inv

        om_d = 1.0 - d
        ax = d * rx + om_d * jx
        ay = d * ry + om_d * jy
        az = d * rz + om_d * jz

        tl.store(out_ptr + off3 + 0, ax, mask=mask)
        tl.store(out_ptr + off3 + 1, ay, mask=mask)
        tl.store(out_ptr + off3 + 2, az, mask=mask)


@triton.jit
def _su2_gauge_bwd_kernel(
    j_ptr, om_ptr, dec_ptr, avac_ptr, out_ptr, go_ptr,
    gj_ptr, gom_ptr, gdec_ptr, gavac_part_ptr,
    T, H,
    stride_b3, stride_t3, stride_h3,
    stride_b1, stride_t1, stride_h1,
    REVERSE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    h_blk = tl.program_id(1)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h_offs < H

    vac_x = tl.load(avac_ptr + h_offs * 3 + 0, mask=mask, other=0.0).to(tl.float32)
    vac_y = tl.load(avac_ptr + h_offs * 3 + 1, mask=mask, other=0.0).to(tl.float32)
    vac_z = tl.load(avac_ptr + h_offs * 3 + 2, mask=mask, other=1.0).to(tl.float32)

    cx = tl.zeros((BLOCK_H,), dtype=tl.float32)
    cy = tl.zeros((BLOCK_H,), dtype=tl.float32)
    cz = tl.zeros((BLOCK_H,), dtype=tl.float32)

    base3 = b * stride_b3 + h_offs * stride_h3
    base1 = b * stride_b1 + h_offs * stride_h1

    for step in range(0, T):
        t = step if REVERSE else (T - 1 - step)
        off3 = base3 + t * stride_t3
        off1 = base1 + t * stride_t1

        barx = tl.load(go_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32) + cx
        bary = tl.load(go_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32) + cy
        barz = tl.load(go_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32) + cz

        ux = 0.5 * tl.load(om_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        uy = 0.5 * tl.load(om_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        uz = 0.5 * tl.load(om_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(dec_ptr + off1, mask=mask, other=0.5).to(tl.float32)
        jx = tl.load(j_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        jy = tl.load(j_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        jz = tl.load(j_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

        has_prev = (t < T - 1) if REVERSE else (t > 0)
        t_prev = (t + 1) if REVERSE else (t - 1)
        off_p = base3 + t_prev * stride_t3
        apx = tl.where(has_prev, tl.load(out_ptr + off_p + 0, mask=mask & has_prev, other=0.0).to(tl.float32), vac_x)
        apy = tl.where(has_prev, tl.load(out_ptr + off_p + 1, mask=mask & has_prev, other=0.0).to(tl.float32), vac_y)
        apz = tl.where(has_prev, tl.load(out_ptr + off_p + 2, mask=mask & has_prev, other=0.0).to(tl.float32), vac_z)

        u2 = ux * ux + uy * uy + uz * uz
        inv = 1.0 / (1.0 + u2)
        ua = ux * apx + uy * apy + uz * apz
        rx = ((1.0 - u2) * apx + 2.0 * ua * ux + 2.0 * (uy * apz - uz * apy)) * inv
        ry = ((1.0 - u2) * apy + 2.0 * ua * uy + 2.0 * (uz * apx - ux * apz)) * inv
        rz = ((1.0 - u2) * apz + 2.0 * ua * uz + 2.0 * (ux * apy - uy * apx)) * inv

        om_d = 1.0 - d
        tl.store(gj_ptr + off3 + 0, om_d * barx, mask=mask)
        tl.store(gj_ptr + off3 + 1, om_d * bary, mask=mask)
        tl.store(gj_ptr + off3 + 2, om_d * barz, mask=mask)

        gdec = barx * (rx - jx) + bary * (ry - jy) + barz * (rz - jz)
        tl.store(gdec_ptr + off1, gdec, mask=mask)

        # Closed-form Cayley rotation adjoint:
        # p = d * bar; z = (p - u x p + (u . p) u) / (1 + u^2); grad_omega = 0.5 * ((a_prev + r) x z)
        px = d * barx
        py = d * bary
        pz = d * barz
        up = ux * px + uy * py + uz * pz
        zx = (px - (uy * pz - uz * py) + up * ux) * inv
        zy = (py - (uz * px - ux * pz) + up * uy) * inv
        zz = (pz - (ux * py - uy * px) + up * uz) * inv

        spx = apx + rx
        spy = apy + ry
        spz = apz + rz
        tl.store(gom_ptr + off3 + 0, 0.5 * (spy * zz - spz * zy), mask=mask)
        tl.store(gom_ptr + off3 + 1, 0.5 * (spz * zx - spx * zz), mask=mask)
        tl.store(gom_ptr + off3 + 2, 0.5 * (spx * zy - spy * zx), mask=mask)

        # Carry = d * R(-u) bar = R(-u) p = ((1-u^2)p + 2(u.p)u - 2(u x p)) / (1+u^2)
        cx = ((1.0 - u2) * px + 2.0 * up * ux - 2.0 * (uy * pz - uz * py)) * inv
        cy = ((1.0 - u2) * py + 2.0 * up * uy - 2.0 * (uz * px - ux * pz)) * inv
        cz = ((1.0 - u2) * pz + 2.0 * up * uz - 2.0 * (ux * py - uy * px)) * inv

    tl.store(gavac_part_ptr + (b * H + h_offs) * 3 + 0, cx, mask=mask)
    tl.store(gavac_part_ptr + (b * H + h_offs) * 3 + 1, cy, mask=mask)
    tl.store(gavac_part_ptr + (b * H + h_offs) * 3 + 2, cz, mask=mask)


class _TritonSU2GaugeScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, j: torch.Tensor, omega: torch.Tensor, decay: torch.Tensor, a_vac: torch.Tensor, reverse: bool):
        B, T, H, _ = j.shape
        j_c = j.float().contiguous()
        om_c = omega.float().contiguous()
        dec_c = decay.float().contiguous()
        avac_c = a_vac.float().reshape(H, 3).contiguous()
        out = torch.empty((B, T, H, 3), device=j.device, dtype=torch.float32)

        BLOCK_H = 16 if B * H <= 1024 else 32
        grid = (B, triton.cdiv(H, BLOCK_H))
        _su2_gauge_fwd_kernel[grid](
            j_c, om_c, dec_c, avac_c, out,
            T, H,
            j_c.stride(0), j_c.stride(1), j_c.stride(2),
            dec_c.stride(0), dec_c.stride(1), dec_c.stride(2),
            REVERSE=bool(reverse), BLOCK_H=BLOCK_H,
        )
        ctx.save_for_backward(j_c, om_c, dec_c, avac_c, out)
        ctx.meta = (bool(reverse), j.dtype, omega.dtype, decay.dtype, a_vac.shape, a_vac.dtype)
        return out.to(j.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        j_c, om_c, dec_c, avac_c, out = ctx.saved_tensors
        reverse, j_dt, om_dt, dec_dt, avac_shape, avac_dt = ctx.meta
        B, T, H, _ = j_c.shape
        go_c = grad_out.float().contiguous()

        gj = torch.empty_like(j_c)
        gom = torch.empty_like(om_c)
        gdec = torch.empty_like(dec_c)
        gavac_part = torch.empty((B, H, 3), device=j_c.device, dtype=torch.float32)

        BLOCK_H = 16 if B * H <= 1024 else 32
        grid = (B, triton.cdiv(H, BLOCK_H))
        _su2_gauge_bwd_kernel[grid](
            j_c, om_c, dec_c, avac_c, out, go_c,
            gj, gom, gdec, gavac_part,
            T, H,
            j_c.stride(0), j_c.stride(1), j_c.stride(2),
            dec_c.stride(0), dec_c.stride(1), dec_c.stride(2),
            REVERSE=reverse, BLOCK_H=BLOCK_H,
        )
        gavac = gavac_part.sum(dim=0).reshape(avac_shape).to(avac_dt)
        return gj.to(j_dt), gom.to(om_dt), gdec.to(dec_dt), gavac, None


def triton_su2_gauge_scan(
    j: torch.Tensor,
    omega: torch.Tensor,
    decay: torch.Tensor,
    a_vac: torch.Tensor,
    reverse: bool = False,
) -> torch.Tensor:
    return _TritonSU2GaugeScanFn.apply(j, omega, decay, a_vac, reverse)


# =============================================================================
# P2b: Register-Resident 3D Spinor Delta-Rule Polarizability Scan (d_v = 3)
# =============================================================================

@triton.jit
def _spinor_delta_fwd_kernel(
    q_ptr, k_ptr, v_ptr, b_ptr, g_ptr,
    out_ptr, m_hist_ptr,
    T, d_k,
    s_qb, s_qt, s_qh,
    s_vb, s_vt, s_vh,
    s_bb, s_bt, s_bh,
    s_mb, s_mt, s_mh,
    SAVE_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < d_k

    # Hold entire M_t [d_k, 3] in 3 register vectors!
    m0 = tl.zeros((BLOCK_K,), dtype=tl.float32)
    m1 = tl.zeros((BLOCK_K,), dtype=tl.float32)
    m2 = tl.zeros((BLOCK_K,), dtype=tl.float32)

    q_base = b * s_qb + h * s_qh
    v_base = b * s_vb + h * s_vh
    bg_base = b * s_bb + h * s_bh
    m_base = b * s_mb + h * s_mh

    for t in range(0, T):
        if SAVE_M:
            moff = m_base + t * s_mt
            tl.store(m_hist_ptr + moff + 0 * BLOCK_K + k_offs, m0, mask=k_mask)
            tl.store(m_hist_ptr + moff + 1 * BLOCK_K + k_offs, m1, mask=k_mask)
            tl.store(m_hist_ptr + moff + 2 * BLOCK_K + k_offs, m2, mask=k_mask)

        qoff = q_base + t * s_qt
        voff = v_base + t * s_vt
        bgoff = bg_base + t * s_bt

        kt = tl.load(k_ptr + qoff + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        qt = tl.load(q_ptr + qoff + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        v0 = tl.load(v_ptr + voff + 0).to(tl.float32)
        v1 = tl.load(v_ptr + voff + 1).to(tl.float32)
        v2 = tl.load(v_ptr + voff + 2).to(tl.float32)
        bt = tl.load(b_ptr + bgoff).to(tl.float32)
        gt = tl.load(g_ptr + bgoff).to(tl.float32)

        # pred_v = M_{t-1}^T k_t
        p0 = tl.sum(m0 * kt, axis=0)
        p1 = tl.sum(m1 * kt, axis=0)
        p2 = tl.sum(m2 * kt, axis=0)

        # M_t = gamma_t * M_{t-1} + beta_t * k_t (v_t - pred_v)^T
        m0 = gt * m0 + (bt * (v0 - p0)) * kt
        m1 = gt * m1 + (bt * (v1 - p1)) * kt
        m2 = gt * m2 + (bt * (v2 - p2)) * kt

        # out_t = M_t^T q_t
        o0 = tl.sum(m0 * qt, axis=0)
        o1 = tl.sum(m1 * qt, axis=0)
        o2 = tl.sum(m2 * qt, axis=0)

        tl.store(out_ptr + voff + 0, o0)
        tl.store(out_ptr + voff + 1, o1)
        tl.store(out_ptr + voff + 2, o2)


@triton.jit
def _spinor_delta_bwd_kernel(
    q_ptr, k_ptr, v_ptr, b_ptr, g_ptr, m_hist_ptr, go_ptr,
    gq_ptr, gk_ptr, gv_ptr, gb_ptr, gg_ptr,
    T, d_k,
    s_qb, s_qt, s_qh,
    s_vb, s_vt, s_vh,
    s_bb, s_bt, s_bh,
    s_mb, s_mt, s_mh,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < d_k

    # Adjoint matrix bar_M [d_k, 3] in 3 register vectors!
    bm0 = tl.zeros((BLOCK_K,), dtype=tl.float32)
    bm1 = tl.zeros((BLOCK_K,), dtype=tl.float32)
    bm2 = tl.zeros((BLOCK_K,), dtype=tl.float32)

    q_base = b * s_qb + h * s_qh
    v_base = b * s_vb + h * s_vh
    bg_base = b * s_bb + h * s_bh
    m_base = b * s_mb + h * s_mh

    for step in range(0, T):
        t = T - 1 - step
        qoff = q_base + t * s_qt
        voff = v_base + t * s_vt
        bgoff = bg_base + t * s_bt
        moff = m_base + t * s_mt

        # Load M_{t-1}
        mp0 = tl.load(m_hist_ptr + moff + 0 * BLOCK_K + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        mp1 = tl.load(m_hist_ptr + moff + 1 * BLOCK_K + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        mp2 = tl.load(m_hist_ptr + moff + 2 * BLOCK_K + k_offs, mask=k_mask, other=0.0).to(tl.float32)

        kt = tl.load(k_ptr + qoff + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        qt = tl.load(q_ptr + qoff + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        v0 = tl.load(v_ptr + voff + 0).to(tl.float32)
        v1 = tl.load(v_ptr + voff + 1).to(tl.float32)
        v2 = tl.load(v_ptr + voff + 2).to(tl.float32)
        bt = tl.load(b_ptr + bgoff).to(tl.float32)
        gt = tl.load(g_ptr + bgoff).to(tl.float32)

        go0 = tl.load(go_ptr + voff + 0).to(tl.float32)
        go1 = tl.load(go_ptr + voff + 1).to(tl.float32)
        go2 = tl.load(go_ptr + voff + 2).to(tl.float32)

        # Recompute err_t and M_t
        e0 = v0 - tl.sum(mp0 * kt, axis=0)
        e1 = v1 - tl.sum(mp1 * kt, axis=0)
        e2 = v2 - tl.sum(mp2 * kt, axis=0)
        mt0 = gt * mp0 + (bt * e0) * kt
        mt1 = gt * mp1 + (bt * e1) * kt
        mt2 = gt * mp2 + (bt * e2) * kt

        # grad_q_t = M_t @ go_t
        gq = mt0 * go0 + mt1 * go1 + mt2 * go2
        tl.store(gq_ptr + qoff + k_offs, gq, mask=k_mask)

        # bar_M_t = bar_M_next + q_t @ go_t^T
        bm0 = bm0 + qt * go0
        bm1 = bm1 + qt * go1
        bm2 = bm2 + qt * go2

        # u_t = bar_M_t^T @ k_t
        u0 = tl.sum(bm0 * kt, axis=0)
        u1 = tl.sum(bm1 * kt, axis=0)
        u2 = tl.sum(bm2 * kt, axis=0)

        tl.store(gv_ptr + voff + 0, bt * u0)
        tl.store(gv_ptr + voff + 1, bt * u1)
        tl.store(gv_ptr + voff + 2, bt * u2)
        tl.store(gb_ptr + bgoff, u0 * e0 + u1 * e1 + u2 * e2)
        tl.store(gg_ptr + bgoff, tl.sum(bm0 * mp0 + bm1 * mp1 + bm2 * mp2, axis=0))

        # grad_k_t = b_t * (bar_M_t @ err_t - M_{t-1} @ u_t)
        gk = bt * ((bm0 * e0 + bm1 * e1 + bm2 * e2) - (mp0 * u0 + mp1 * u1 + mp2 * u2))
        tl.store(gk_ptr + qoff + k_offs, gk, mask=k_mask)

        # Propagate adjoint to M_{t-1}: bar_M_{t-1} = g_t * bar_M_t - b_t * k_t @ u_t^T
        bm0 = gt * bm0 - (bt * u0) * kt
        bm1 = gt * bm1 - (bt * u1) * kt
        bm2 = gt * bm2 - (bt * u2) * kt


class _TritonSpinorDeltaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor):
        B, T, H, d_k = k.shape
        assert v.shape[-1] == 3, f"triton_spinor_delta_scan specialized for d_v=3, got {v.shape[-1]}"
        BLOCK_K = triton.next_power_of_2(d_k)
        assert BLOCK_K <= 64, f"d_k={d_k} > 64 not supported in register-resident scan"

        q_c = q.float().contiguous()
        k_c = k.float().contiguous()
        v_c = v.float().contiguous()
        b_c = beta.float().contiguous()
        g_c = gamma.float().contiguous()
        out = torch.empty((B, T, H, 3), device=q.device, dtype=torch.float32)

        need_bwd = any(x.requires_grad for x in (q, k, v, beta, gamma))
        if need_bwd:
            m_hist = torch.empty((B, T, H, 3 * BLOCK_K), device=q.device, dtype=torch.float32)
        else:
            m_hist = torch.empty((1,), device=q.device, dtype=torch.float32)

        grid = (B, H)
        _spinor_delta_fwd_kernel[grid](
            q_c, k_c, v_c, b_c, g_c,
            out, m_hist,
            T, d_k,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            v_c.stride(0), v_c.stride(1), v_c.stride(2),
            b_c.stride(0), b_c.stride(1), b_c.stride(2),
            m_hist.stride(0) if need_bwd else 0,
            m_hist.stride(1) if need_bwd else 0,
            m_hist.stride(2) if need_bwd else 0,
            SAVE_M=need_bwd, BLOCK_K=BLOCK_K,
        )
        if need_bwd:
            ctx.save_for_backward(q_c, k_c, v_c, b_c, g_c, m_hist)
        ctx.meta = (d_k, BLOCK_K, q.dtype)
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_c, k_c, v_c, b_c, g_c, m_hist = ctx.saved_tensors
        d_k, BLOCK_K, orig_dtype = ctx.meta
        B, T, H, _ = k_c.shape
        go_c = grad_out.float().contiguous()

        gq = torch.empty_like(q_c)
        gk = torch.empty_like(k_c)
        gv = torch.empty_like(v_c)
        gb = torch.empty_like(b_c)
        gg = torch.empty_like(g_c)

        grid = (B, H)
        _spinor_delta_bwd_kernel[grid](
            q_c, k_c, v_c, b_c, g_c, m_hist, go_c,
            gq, gk, gv, gb, gg,
            T, d_k,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            v_c.stride(0), v_c.stride(1), v_c.stride(2),
            b_c.stride(0), b_c.stride(1), b_c.stride(2),
            m_hist.stride(0), m_hist.stride(1), m_hist.stride(2),
            BLOCK_K=BLOCK_K,
        )
        return gq.to(orig_dtype), gk.to(orig_dtype), gv.to(orig_dtype), gb.to(orig_dtype), gg.to(orig_dtype)


def triton_spinor_delta_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    return _TritonSpinorDeltaFn.apply(q, k, v, beta, gamma)


# =============================================================================
# P2c: V-Tiled Checkpointed (S^2)^g Cluster-Delta Scan (d_k <= 64, arbitrary d_v)
#      Supports g=4 (16x12), g=8 (32x24), g=12 (48x36), g=16 (64x48), and 64x64!
#      Grid = (B, Nc, cdiv(d_v, 16)), BLOCK_V = 16 -> max 64x16 = 4 KB register tile
#      (ZERO spill on SM 8.9!), CK = 16 checkpointed m_ck -> 16x less backward VRAM!
# =============================================================================

@triton.jit
def _cluster_delta_fwd_kernel(
    q_ptr, k_ptr, v_ptr, b_ptr, g_ptr,
    out_ptr, m_ck_ptr,
    T, d_k, d_v,
    s_qb, s_qt, s_qh,
    s_vb, s_vt, s_vh,
    s_bb, s_bt, s_bh,
    s_mcb, s_mcc, s_mch,
    SAVE_M: tl.constexpr,
    CK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    vt = tl.program_id(2)

    k_offs = tl.arange(0, BLOCK_K)
    v_offs = vt * BLOCK_V + tl.arange(0, BLOCK_V)
    k_mask = k_offs < d_k
    v_mask = v_offs < d_v
    mv_mask = k_mask[:, None] & v_mask[None, :]
    mv_offs = k_offs[:, None] * d_v + v_offs[None, :]

    M = tl.zeros((BLOCK_K, BLOCK_V), dtype=tl.float32)

    q_base = b * s_qb + h * s_qh
    v_base = b * s_vb + h * s_vh
    bg_base = b * s_bb + h * s_bh
    mc_base = b * s_mcb + h * s_mch

    for t in range(0, T):
        if SAVE_M:
            if (t % CK) == 0:
                c = t // CK
                tl.store(m_ck_ptr + mc_base + c * s_mcc + mv_offs, M, mask=mv_mask)

        qoff = q_base + t * s_qt
        voff = v_base + t * s_vt
        bgoff = bg_base + t * s_bt

        kt = tl.load(k_ptr + qoff + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        qt = tl.load(q_ptr + qoff + k_offs, mask=k_mask, other=0.0).to(tl.float32)
        v_val = tl.load(v_ptr + voff + v_offs, mask=v_mask, other=0.0).to(tl.float32)
        bt = tl.load(b_ptr + bgoff).to(tl.float32)
        gt = tl.load(g_ptr + bgoff).to(tl.float32)

        pred = tl.sum(M * kt[:, None], axis=0)
        err = tl.where(v_mask, v_val - pred, 0.0)
        M = gt * M + (bt * kt[:, None]) * err[None, :]
        out = tl.sum(M * qt[:, None], axis=0)
        tl.store(out_ptr + voff + v_offs, out, mask=v_mask)


@triton.jit
def _cluster_delta_bwd_kernel(
    q_ptr, k_ptr, v_ptr, b_ptr, g_ptr, m_ck_ptr, m_scr_ptr, go_ptr,
    gq_part_ptr, gk_part_ptr, gv_ptr, gb_part_ptr, gg_part_ptr,
    T, n_ck, d_k, d_v,
    s_qb, s_qt, s_qh,
    s_vb, s_vt, s_vh,
    s_bb, s_bt, s_bh,
    s_mcb, s_mcc, s_mch,
    s_sb, s_sh, s_sr,
    s_gqv, s_gbv,
    CK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    vt = tl.program_id(2)

    k_offs = tl.arange(0, BLOCK_K)
    v_offs = vt * BLOCK_V + tl.arange(0, BLOCK_V)
    k_mask = k_offs < d_k
    v_mask = v_offs < d_v
    mv_mask = k_mask[:, None] & v_mask[None, :]
    mv_offs = k_offs[:, None] * d_v + v_offs[None, :]

    bM = tl.zeros((BLOCK_K, BLOCK_V), dtype=tl.float32)

    q_base = b * s_qb + h * s_qh
    v_base = b * s_vb + h * s_vh
    bg_base = b * s_bb + h * s_bh
    mc_base = b * s_mcb + h * s_mch
    sc_base = b * s_sb + h * s_sh
    gq_base = vt * s_gqv + q_base
    gb_base = vt * s_gbv + bg_base

    for c_rev in range(0, n_ck):
        c = n_ck - 1 - c_rev
        t0 = c * CK

        # 1. Micro-forward replay inside chunk [t0, min(t0 + CK, T)) -> L2-resident scratch
        M_re = tl.load(m_ck_ptr + mc_base + c * s_mcc + mv_offs, mask=mv_mask, other=0.0).to(tl.float32)
        for r in range(0, CK):
            t = t0 + r
            if t < T:
                tl.store(m_scr_ptr + sc_base + r * s_sr + mv_offs, M_re, mask=mv_mask)
                qoff = q_base + t * s_qt
                voff = v_base + t * s_vt
                bgoff = bg_base + t * s_bt
                kt = tl.load(k_ptr + qoff + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                v_val = tl.load(v_ptr + voff + v_offs, mask=v_mask, other=0.0).to(tl.float32)
                bt = tl.load(b_ptr + bgoff).to(tl.float32)
                gt = tl.load(g_ptr + bgoff).to(tl.float32)
                pred = tl.sum(M_re * kt[:, None], axis=0)
                err = tl.where(v_mask, v_val - pred, 0.0)
                M_re = gt * M_re + (bt * kt[:, None]) * err[None, :]

        # 2. Exact reverse adjoint pass inside chunk
        for r_rev in range(0, CK):
            r = CK - 1 - r_rev
            t = t0 + r
            if t < T:
                qoff = q_base + t * s_qt
                voff = v_base + t * s_vt
                bgoff = bg_base + t * s_bt
                gqoff = gq_base + t * s_qt
                gboff = gb_base + t * s_bt

                Mp = tl.load(m_scr_ptr + sc_base + r * s_sr + mv_offs, mask=mv_mask, other=0.0).to(tl.float32)
                kt = tl.load(k_ptr + qoff + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                qt = tl.load(q_ptr + qoff + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                v_val = tl.load(v_ptr + voff + v_offs, mask=v_mask, other=0.0).to(tl.float32)
                bt = tl.load(b_ptr + bgoff).to(tl.float32)
                gt = tl.load(g_ptr + bgoff).to(tl.float32)
                got = tl.load(go_ptr + voff + v_offs, mask=v_mask, other=0.0).to(tl.float32)

                err = tl.where(v_mask, v_val - tl.sum(Mp * kt[:, None], axis=0), 0.0)
                Mt = gt * Mp + (bt * kt[:, None]) * err[None, :]

                gq = tl.sum(Mt * got[None, :], axis=1)
                tl.store(gq_part_ptr + gqoff + k_offs, gq, mask=k_mask)

                bM = bM + qt[:, None] * got[None, :]
                u = tl.where(v_mask, tl.sum(bM * kt[:, None], axis=0), 0.0)

                tl.store(gv_ptr + voff + v_offs, bt * u, mask=v_mask)
                tl.store(gb_part_ptr + gboff, tl.sum(u * err, axis=0))
                tl.store(gg_part_ptr + gboff, tl.sum(bM * Mp))

                gk = bt * (tl.sum(bM * err[None, :], axis=1) - tl.sum(Mp * u[None, :], axis=1))
                tl.store(gk_part_ptr + gqoff + k_offs, gk, mask=k_mask)

                bM = gt * bM - (bt * kt[:, None]) * u[None, :]


class _TritonClusterDeltaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor):
        B, T, H, d_k = k.shape
        d_v = v.shape[-1]
        BLOCK_K = max(16, triton.next_power_of_2(d_k))
        BLOCK_V = 16
        CK = 16
        assert BLOCK_K <= 64, f"V-tiled Cluster-Delta supports d_k <= 64; got d_k={d_k}"
        n_vt = triton.cdiv(d_v, BLOCK_V)
        n_ck = triton.cdiv(T, CK)
        num_warps = 2 if BLOCK_K <= 16 else 4

        q_c = q.float().contiguous()
        k_c = k.float().contiguous()
        v_c = v.float().contiguous()
        b_c = beta.float().contiguous()
        g_c = gamma.float().contiguous()
        out = torch.empty((B, T, H, d_v), device=q.device, dtype=torch.float32)

        need_bwd = any(x.requires_grad for x in (q, k, v, beta, gamma))
        if need_bwd:
            m_ck = torch.empty((B, n_ck, H, d_k, d_v), device=q.device, dtype=torch.float32)
        else:
            m_ck = torch.empty((1,), device=q.device, dtype=torch.float32)

        grid = (B, H, n_vt)
        _cluster_delta_fwd_kernel[grid](
            q_c, k_c, v_c, b_c, g_c,
            out, m_ck,
            T, d_k, d_v,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            v_c.stride(0), v_c.stride(1), v_c.stride(2),
            b_c.stride(0), b_c.stride(1), b_c.stride(2),
            m_ck.stride(0) if need_bwd else 0,
            m_ck.stride(1) if need_bwd else 0,
            m_ck.stride(2) if need_bwd else 0,
            SAVE_M=need_bwd, CK=CK, BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V,
            num_warps=num_warps,
        )
        if need_bwd:
            ctx.save_for_backward(q_c, k_c, v_c, b_c, g_c, m_ck)
        ctx.meta = (d_k, d_v, BLOCK_K, BLOCK_V, CK, n_vt, n_ck, num_warps, q.dtype)
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_c, k_c, v_c, b_c, g_c, m_ck = ctx.saved_tensors
        d_k, d_v, BLOCK_K, BLOCK_V, CK, n_vt, n_ck, num_warps, orig_dtype = ctx.meta
        B, T, H, _ = k_c.shape
        go_c = grad_out.float().contiguous()

        # Temporary L2-friendly chunk replay scratch (freed immediately on return!)
        m_scr = torch.empty((B, H, CK, d_k, d_v), device=q_c.device, dtype=torch.float32)
        gq_part = torch.empty((n_vt, B, T, H, d_k), device=q_c.device, dtype=torch.float32)
        gk_part = torch.empty((n_vt, B, T, H, d_k), device=q_c.device, dtype=torch.float32)
        gv = torch.empty_like(v_c)
        gb_part = torch.empty((n_vt, B, T, H), device=q_c.device, dtype=torch.float32)
        gg_part = torch.empty((n_vt, B, T, H), device=q_c.device, dtype=torch.float32)

        grid = (B, H, n_vt)
        _cluster_delta_bwd_kernel[grid](
            q_c, k_c, v_c, b_c, g_c, m_ck, m_scr, go_c,
            gq_part, gk_part, gv, gb_part, gg_part,
            T, n_ck, d_k, d_v,
            q_c.stride(0), q_c.stride(1), q_c.stride(2),
            v_c.stride(0), v_c.stride(1), v_c.stride(2),
            b_c.stride(0), b_c.stride(1), b_c.stride(2),
            m_ck.stride(0), m_ck.stride(1), m_ck.stride(2),
            m_scr.stride(0), m_scr.stride(1), m_scr.stride(2),
            gq_part.stride(0), gb_part.stride(0),
            CK=CK, BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V,
            num_warps=num_warps,
        )
        del m_scr
        if n_vt == 1:
            gq, gk, gb, gg = gq_part[0], gk_part[0], gb_part[0], gg_part[0]
        else:
            gq = gq_part.sum(dim=0)
            gk = gk_part.sum(dim=0)
            gb = gb_part.sum(dim=0)
            gg = gg_part.sum(dim=0)
        return gq.to(orig_dtype), gk.to(orig_dtype), gv.to(orig_dtype), gb.to(orig_dtype), gg.to(orig_dtype)


def triton_cluster_delta_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    return _TritonClusterDeltaFn.apply(q, k, v, beta, gamma)
