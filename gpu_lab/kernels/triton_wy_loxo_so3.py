"""
Round 13 Track 13A — Chunk-Local Right-SO(3) Orthogonal Gauge Pullback Inside WY C=32 Triton Prefill
(`Loxo-DeltaNet`, strictly orthogonal SO(3) value-spinor rotors — ZERO unbounded SL(2,C) boosts!).

Commutativity Theorem (100% Algebraically Exact to < 1e-5 FP32):
  Exact sequential Right-SO(3) `spinor_exact` Loxo-DeltaNet recurrence for one cluster (`M_t in R^{d_k x 3g}`):
      M_t = (gamma_t * M_{t-1} - beta_t * k_t (k_t^T M_{t-1})) @ R_t + beta_t * k_t v_t^T
      r_t^T = q_t^T M_t
  where R_t = blkdiag(exp([omega_{t,0}]_x), ..., exp([omega_{t,g-1}]_x)) in SO(3)^g (strictly R_t^T R_t = I!).

  Because left key-erasure `(gamma_t I - beta_t k_t k_t^T)` commutes with right SO(3) rotation `R_t`:
    Let Q_t = R_1 R_2 ... R_t in SO(3)^g be the chunk-local cumulative right-product (Q_0 = I).
    Defining M_tilde_t := M_t Q_t^T and v_tilde_t^T := v_t^T Q_t^T:
      1. Inside chunk c, M_tilde_t obeys the UNMODIFIED WY C=32 recurrence with ZERO change to A_inv = (I+L)^{-1}!
      2. Chunk readout pushforward: r_t^T = r_tilde_t^T Q_t  (vectorized 3x3 FMA in registers!)
      3. Inter-chunk state update:  M_end = (gamma_tot * M_start + K_end^T U_c) @ Q_C  (1 right-rotation / chunk!)

Implements & compares TWO SM 8.9 Triton State-Readout Kernels:
  - Variant A (`soa16`): SoA-Spinor `(Mx, My, Mz)` each `[64, 16]` (`G_TILE=16`, zero wasted Tensor Core lanes,
    exact 9-FMA vectorized SO(3) pushforward + state rotation in registers).
  - Variant B (`vtiled`): V-Tiled `M [64, 16]` (`4 KB` register tile!) supporting `TILE_V_ACTIVE = 12` (4 spinors/CTA,
    `4` balanced CTAs/cluster) and `TILE_V_ACTIVE = 15` (5 spinors/CTA, `4` CTAs/cluster) with register-local SO(3) apply!
"""

from __future__ import annotations
from typing import Any, Dict, Tuple
import torch
import triton
import triton.language as tl

from gpu_lab.kernels.triton_wy_prefill import _wy_chunk_prep_kernel


# =============================================================================
# 1. Stage 1: Vectorized Chunk-Local SO(3) Prefix Product & Value Pullback
# =============================================================================

@triton.jit
def _loxo_so3_pullback_kernel(
    v_ptr, omega_ptr,
    vtilde_ptr, q_chunk_ptr, q_end_ptr,
    T, Nc, N_chunks, G_SPIN,
    stride_v_b, stride_v_t, stride_v_h, stride_v_d,
    stride_w_b, stride_w_t, stride_w_h, stride_w_g, stride_w_3,
    BLOCK_C: tl.constexpr,
    BLOCK_G: tl.constexpr,
    SHARED_CLUSTER_ROTOR: tl.constexpr,
):
    """100% parallel across `(B * Nc, N_chunks)` CTAs, vectorized across all `G_SPIN=16` spinors!
    Computes exact FP32 Rodrigues `R_t = exp([omega_t]_x)`, cumulative orthogonal product `Q_t = Q_{t-1} @ R_t`,
    pulled-back `v_tilde_t = v_t @ Q_t^T` (SoA layout `[BH*N_chunks, C, 3, BLOCK_G]` AND interleaved `[B,T,Nc,3*G]`),
    and stores `Q_t` (`[BH*N_chunks, C, 9, BLOCK_G]`) + `Q_end` (`[BH*N_chunks, 9, BLOCK_G]`).
    """
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = pid_bh // Nc
    h = pid_bh % Nc

    offs_g = tl.arange(0, BLOCK_G)
    g_mask = offs_g < G_SPIN
    chunk_id = pid_bh * N_chunks + pid_c

    # Cumulative Q_t = I (9 vectors of length BLOCK_G in FP32 registers = 576 B!)
    q00 = tl.full((BLOCK_G,), 1.0, dtype=tl.float32)
    q01 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    q02 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    q10 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    q11 = tl.full((BLOCK_G,), 1.0, dtype=tl.float32)
    q12 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    q20 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    q21 = tl.zeros((BLOCK_G,), dtype=tl.float32)
    q22 = tl.full((BLOCK_G,), 1.0, dtype=tl.float32)

    base_q_chunk = q_chunk_ptr + chunk_id * BLOCK_C * 9 * BLOCK_G
    w_g_offs = tl.zeros((BLOCK_G,), dtype=tl.int32) if SHARED_CLUSTER_ROTOR else offs_g

    for c_i in range(BLOCK_C):
        t = pid_c * BLOCK_C + c_i
        in_t = t < T

        # Load omega [G, 3]
        w_base = omega_ptr + b * stride_w_b + t * stride_w_t + h * stride_w_h + w_g_offs * stride_w_g
        wx = tl.load(w_base + 0 * stride_w_3, mask=g_mask & in_t, other=0.0).to(tl.float32)
        wy = tl.load(w_base + 1 * stride_w_3, mask=g_mask & in_t, other=0.0).to(tl.float32)
        wz = tl.load(w_base + 2 * stride_w_3, mask=g_mask & in_t, other=0.0).to(tl.float32)

        # Exact Rodrigues formula: R = I + A * [w]_x + B * [w]_x^2  (exact Taylor for small theta!)
        th2 = wx * wx + wy * wy + wz * wz
        th = tl.sqrt(tl.maximum(th2, 1e-16))
        small = th2 < 1e-6
        A = tl.where(small, 1.0 - th2 / 6.0, tl.sin(th) / th)
        B = tl.where(small, 0.5 - th2 / 24.0, (1.0 - tl.cos(th)) / tl.maximum(th2, 1e-16))

        # Skew-symmetric [w]_x = [[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]]
        # [w]_x^2 = w w^T - th2 * I
        r00 = 1.0 + B * (wx * wx - th2)
        r01 = -A * wz + B * (wx * wy)
        r02 = A * wy + B * (wx * wz)
        r10 = A * wz + B * (wy * wx)
        r11 = 1.0 + B * (wy * wy - th2)
        r12 = -A * wx + B * (wy * wz)
        r20 = -A * wy + B * (wz * wx)
        r21 = A * wx + B * (wz * wy)
        r22 = 1.0 + B * (wz * wz - th2)

        # Cumulative orthogonal right-product: Q_new = Q_old @ R_t
        n00 = q00 * r00 + q01 * r10 + q02 * r20
        n01 = q00 * r01 + q01 * r11 + q02 * r21
        n02 = q00 * r02 + q01 * r12 + q02 * r22
        n10 = q10 * r00 + q11 * r10 + q12 * r20
        n11 = q10 * r01 + q11 * r11 + q12 * r21
        n12 = q10 * r02 + q11 * r12 + q12 * r22
        n20 = q20 * r00 + q21 * r10 + q22 * r20
        n21 = q20 * r01 + q21 * r11 + q22 * r21
        n22 = q20 * r02 + q21 * r12 + q22 * r22

        q00, q01, q02 = n00, n01, n02
        q10, q11, q12 = n10, n11, n12
        q20, q21, q22 = n20, n21, n22

        # Store Q_t in SoA [C, 9, BLOCK_G]
        qc_off = base_q_chunk + c_i * 9 * BLOCK_G + offs_g
        tl.store(qc_off + 0 * BLOCK_G, q00, mask=g_mask)
        tl.store(qc_off + 1 * BLOCK_G, q01, mask=g_mask)
        tl.store(qc_off + 2 * BLOCK_G, q02, mask=g_mask)
        tl.store(qc_off + 3 * BLOCK_G, q10, mask=g_mask)
        tl.store(qc_off + 4 * BLOCK_G, q11, mask=g_mask)
        tl.store(qc_off + 5 * BLOCK_G, q12, mask=g_mask)
        tl.store(qc_off + 6 * BLOCK_G, q20, mask=g_mask)
        tl.store(qc_off + 7 * BLOCK_G, q21, mask=g_mask)
        tl.store(qc_off + 8 * BLOCK_G, q22, mask=g_mask)

        # Pullback v_tilde = v @ Q_t^T (row vector: v_tilde_i = sum_j v_j * Q_{i,j})
        v_base = v_ptr + b * stride_v_b + t * stride_v_t + h * stride_v_h + (offs_g * 3) * stride_v_d
        vx = tl.load(v_base + 0 * stride_v_d, mask=g_mask & in_t, other=0.0).to(tl.float32)
        vy = tl.load(v_base + 1 * stride_v_d, mask=g_mask & in_t, other=0.0).to(tl.float32)
        vz = tl.load(v_base + 2 * stride_v_d, mask=g_mask & in_t, other=0.0).to(tl.float32)

        vtx = vx * q00 + vy * q01 + vz * q02
        vty = vx * q10 + vy * q11 + vz * q12
        vtz = vx * q20 + vy * q21 + vz * q22

        # Store interleaved v_tilde [B, T, Nc, 3*G] (so standard _wy_chunk_prep_kernel reads it unmodified!)
        vt_base = vtilde_ptr + b * stride_v_b + t * stride_v_t + h * stride_v_h + (offs_g * 3) * stride_v_d
        tl.store(vt_base + 0 * stride_v_d, vtx, mask=g_mask & in_t)
        tl.store(vt_base + 1 * stride_v_d, vty, mask=g_mask & in_t)
        tl.store(vt_base + 2 * stride_v_d, vtz, mask=g_mask & in_t)

    # Store chunk-end Q_end [9, BLOCK_G]
    qe_off = q_end_ptr + chunk_id * 9 * BLOCK_G + offs_g
    tl.store(qe_off + 0 * BLOCK_G, q00, mask=g_mask)
    tl.store(qe_off + 1 * BLOCK_G, q01, mask=g_mask)
    tl.store(qe_off + 2 * BLOCK_G, q02, mask=g_mask)
    tl.store(qe_off + 3 * BLOCK_G, q10, mask=g_mask)
    tl.store(qe_off + 4 * BLOCK_G, q11, mask=g_mask)
    tl.store(qe_off + 5 * BLOCK_G, q12, mask=g_mask)
    tl.store(qe_off + 6 * BLOCK_G, q20, mask=g_mask)
    tl.store(qe_off + 7 * BLOCK_G, q21, mask=g_mask)
    tl.store(qe_off + 8 * BLOCK_G, q22, mask=g_mask)


# =============================================================================
# 2. Stage 3A: SoA-Spinor `(Mx, My, Mz)` State-Readout Kernel (`G_TILE=16`, Zero Wasted Lanes!)
# =============================================================================

@triton.jit
def _wy_loxo_soa16_state_readout_kernel(
    q_ptr, wk_ptr, wv_ptr, kend_ptr, pqk_ptr, exp_lg_ptr, gtot_ptr,
    q_chunk_ptr, q_end_ptr, out_ptr,
    T, Nc, N_chunks, d_k, G_SPIN,
    stride_q_b, stride_q_t, stride_q_h, stride_q_d,
    stride_o_b, stride_o_t, stride_o_h, stride_o_d,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V_FULL: tl.constexpr,
    BLOCK_G: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """Exact power-of-2 SoA spinor tiles `Mx, My, Mz` each `[BLOCK_K, 16]` (`12 KB` total registers, 0 padding!).
    Fuses inter-chunk WY state update, chunk readout, Right-SO(3) pushforward `R_t @ Q_t`, and Right-SO(3)
    inter-chunk state transport `M_end @ Q_end` with 100% vectorized 9-FMA register arithmetic!
    """
    pid_bh = tl.program_id(0)
    b = pid_bh // Nc
    h = pid_bh % Nc

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, BLOCK_K)
    offs_g = tl.arange(0, BLOCK_G)
    k_mask = offs_k < d_k
    g_mask = offs_g < G_SPIN

    Mx = tl.zeros((BLOCK_K, BLOCK_G), dtype=tl.float32)
    My = tl.zeros((BLOCK_K, BLOCK_G), dtype=tl.float32)
    Mz = tl.zeros((BLOCK_K, BLOCK_G), dtype=tl.float32)

    base_chunk = pid_bh * N_chunks
    for c in range(N_chunks):
        chunk_id = base_chunk + c
        t_idx = c * BLOCK_C + offs_c
        t_mask = t_idx < T

        wk = tl.load(wk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        wv_base = wv_ptr + chunk_id * BLOCK_C * BLOCK_V_FULL + offs_c[:, None] * BLOCK_V_FULL + (offs_g[None, :] * 3)
        wvx = tl.load(wv_base + 0, mask=g_mask[None, :], other=0.0)
        wvy = tl.load(wv_base + 1, mask=g_mask[None, :], other=0.0)
        wvz = tl.load(wv_base + 2, mask=g_mask[None, :], other=0.0)

        Ux = wvx - tl.dot(wk, Mx, input_precision=DOT_PREC)
        Uy = wvy - tl.dot(wk, My, input_precision=DOT_PREC)
        Uz = wvz - tl.dot(wk, Mz, input_precision=DOT_PREC)

        q_mat = tl.load(
            q_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d,
            mask=t_mask[:, None] & k_mask[None, :], other=0.0,
        ).to(tl.float32)
        exp_lg = tl.load(exp_lg_ptr + chunk_id * BLOCK_C + offs_c)
        pqk = tl.load(pqk_ptr + chunk_id * BLOCK_C * BLOCK_C + offs_c[:, None] * BLOCK_C + offs_c[None, :])

        Rx_t = exp_lg[:, None] * tl.dot(q_mat, Mx, input_precision=DOT_PREC) + tl.dot(pqk, Ux, input_precision=DOT_PREC)
        Ry_t = exp_lg[:, None] * tl.dot(q_mat, My, input_precision=DOT_PREC) + tl.dot(pqk, Uy, input_precision=DOT_PREC)
        Rz_t = exp_lg[:, None] * tl.dot(q_mat, Mz, input_precision=DOT_PREC) + tl.dot(pqk, Uz, input_precision=DOT_PREC)

        # Vectorized Right-SO(3) readout pushforward: R_c = R_tilde @ Q_t ([C, G])
        qc_base = q_chunk_ptr + chunk_id * BLOCK_C * 9 * BLOCK_G + offs_c[:, None] * (9 * BLOCK_G) + offs_g[None, :]
        q00 = tl.load(qc_base + 0 * BLOCK_G, mask=g_mask[None, :], other=1.0)
        q01 = tl.load(qc_base + 1 * BLOCK_G, mask=g_mask[None, :], other=0.0)
        q02 = tl.load(qc_base + 2 * BLOCK_G, mask=g_mask[None, :], other=0.0)
        q10 = tl.load(qc_base + 3 * BLOCK_G, mask=g_mask[None, :], other=0.0)
        q11 = tl.load(qc_base + 4 * BLOCK_G, mask=g_mask[None, :], other=1.0)
        q12 = tl.load(qc_base + 5 * BLOCK_G, mask=g_mask[None, :], other=0.0)
        q20 = tl.load(qc_base + 6 * BLOCK_G, mask=g_mask[None, :], other=0.0)
        q21 = tl.load(qc_base + 7 * BLOCK_G, mask=g_mask[None, :], other=0.0)
        q22 = tl.load(qc_base + 8 * BLOCK_G, mask=g_mask[None, :], other=1.0)

        Rx = Rx_t * q00 + Ry_t * q10 + Rz_t * q20
        Ry = Rx_t * q01 + Ry_t * q11 + Rz_t * q21
        Rz = Rx_t * q02 + Ry_t * q12 + Rz_t * q22

        out_base = out_ptr + b * stride_o_b + t_idx[:, None] * stride_o_t + h * stride_o_h + (offs_g[None, :] * 3) * stride_o_d
        tl.store(out_base + 0 * stride_o_d, Rx, mask=t_mask[:, None] & g_mask[None, :])
        tl.store(out_base + 1 * stride_o_d, Ry, mask=t_mask[:, None] & g_mask[None, :])
        tl.store(out_base + 2 * stride_o_d, Rz, mask=t_mask[:, None] & g_mask[None, :])

        # Inter-chunk state update + Right-SO(3) transport: M = (gtot * M + K_end^T @ U) @ Q_end
        kend = tl.load(kend_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        gtot = tl.load(gtot_ptr + chunk_id)
        kend_t = tl.trans(kend)
        Mx_e = gtot * Mx + tl.dot(kend_t, Ux, input_precision=DOT_PREC)
        My_e = gtot * My + tl.dot(kend_t, Uy, input_precision=DOT_PREC)
        Mz_e = gtot * Mz + tl.dot(kend_t, Uz, input_precision=DOT_PREC)

        qe_base = q_end_ptr + chunk_id * 9 * BLOCK_G + offs_g
        qe00 = tl.load(qe_base + 0 * BLOCK_G, mask=g_mask, other=1.0)
        qe01 = tl.load(qe_base + 1 * BLOCK_G, mask=g_mask, other=0.0)
        qe02 = tl.load(qe_base + 2 * BLOCK_G, mask=g_mask, other=0.0)
        qe10 = tl.load(qe_base + 3 * BLOCK_G, mask=g_mask, other=0.0)
        qe11 = tl.load(qe_base + 4 * BLOCK_G, mask=g_mask, other=1.0)
        qe12 = tl.load(qe_base + 5 * BLOCK_G, mask=g_mask, other=0.0)
        qe20 = tl.load(qe_base + 6 * BLOCK_G, mask=g_mask, other=0.0)
        qe21 = tl.load(qe_base + 7 * BLOCK_G, mask=g_mask, other=0.0)
        qe22 = tl.load(qe_base + 8 * BLOCK_G, mask=g_mask, other=1.0)

        Mx = Mx_e * qe00[None, :] + My_e * qe10[None, :] + Mz_e * qe20[None, :]
        My = Mx_e * qe01[None, :] + My_e * qe11[None, :] + Mz_e * qe21[None, :]
        Mz = Mx_e * qe02[None, :] + My_e * qe12[None, :] + Mz_e * qe22[None, :]


# =============================================================================
# 3. Stage 3B: V-Tiled `TILE_V_ACTIVE in {12, 15}` Inside `16`-Wide Tile (`4 KB` Reg Tile!)
# =============================================================================

@triton.jit
def _wy_loxo_vtiled_state_readout_kernel(
    q_ptr, wk_ptr, wv_ptr, kend_ptr, pqk_ptr, exp_lg_ptr, gtot_ptr,
    q_chunk_ptr, q_end_ptr, out_ptr,
    T, Nc, N_chunks, d_k, d_v, G_SPIN,
    stride_q_b, stride_q_t, stride_q_h, stride_q_d,
    stride_o_b, stride_o_t, stride_o_h, stride_o_d,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V_FULL: tl.constexpr,
    BLOCK_G_FULL: tl.constexpr,
    TILE_V_ACTIVE: tl.constexpr,  # 12 (4 spinors) or 15 (5 spinors) inside 16-wide tl.dot tile!
    DOT_PREC: tl.constexpr,
):
    """V-tiled `4 KB` register-resident `M [64, 16]` (`TILE_V_ACTIVE = 12` or `15`), applying exact
    block-diagonal Right-SO(3) rotations `M @ blkdiag(Q_end)` via a tiny `[16, 16]` Tensor Core `tl.dot`!
    For `B=1, Nc=18`, launches `4 x 18 = 72` CTAs (3.0 CTAs/SM across all 24 RTX 4060 SMs!).
    """
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    b = pid_bh // Nc
    h = pid_bh % Nc

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, BLOCK_K)
    offs_16 = tl.arange(0, 16)
    v_start = pid_v * TILE_V_ACTIVE
    offs_v = v_start + offs_16
    v_mask = (offs_16 < TILE_V_ACTIVE) & (offs_v < d_v)
    k_mask = offs_k < d_k

    # Precompute spinor & component indices inside this 16-wide tile (`s_loc = offs_16 // 3`, `comp = offs_16 % 3`)
    g_start = pid_v * (TILE_V_ACTIVE // 3)
    s_loc = offs_16 // 3
    comp = offs_16 % 3
    g_abs = g_start + s_loc

    # Block-diagonal [16, 16] mask: entry (r, c) belongs to same spinor iff s_loc[r] == s_loc[c] & both valid!
    row_s = s_loc[:, None]
    col_s = s_loc[None, :]
    row_c = comp[:, None]
    col_c = comp[None, :]
    same_spinor = (row_s == col_s) & v_mask[:, None] & v_mask[None, :]
    q_idx_mat = row_c * 3 + col_c  # 0..8 inside each 3x3 spinor block
    g_row_abs = g_start + row_s

    M = tl.zeros((BLOCK_K, 16), dtype=tl.float32)

    base_chunk = pid_bh * N_chunks
    for c in range(N_chunks):
        chunk_id = base_chunk + c
        t_idx = c * BLOCK_C + offs_c
        t_mask = t_idx < T

        wk = tl.load(wk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        wv = tl.load(wv_ptr + chunk_id * BLOCK_C * BLOCK_V_FULL + offs_c[:, None] * BLOCK_V_FULL + offs_v[None, :], mask=v_mask[None, :], other=0.0)
        U_c = wv - tl.dot(wk, M, input_precision=DOT_PREC)

        q_mat = tl.load(
            q_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d,
            mask=t_mask[:, None] & k_mask[None, :], other=0.0,
        ).to(tl.float32)
        exp_lg = tl.load(exp_lg_ptr + chunk_id * BLOCK_C + offs_c)
        pqk = tl.load(pqk_ptr + chunk_id * BLOCK_C * BLOCK_C + offs_c[:, None] * BLOCK_C + offs_c[None, :])
        R_tilde = exp_lg[:, None] * tl.dot(q_mat, M, input_precision=DOT_PREC) + tl.dot(pqk, U_c, input_precision=DOT_PREC)

        # Store R_tilde temporarily? No — apply R_c = R_tilde @ Q_t directly via spinor-component gather in registers!
        # Since Q_t is [C, 9, BLOCK_G_FULL], load (q0c, q1c, q2c) for each column `offs_16` (spinor `g_abs`, out_comp `comp`):
        # R_c[t, 3s + c] = R_tilde[t, 3s + 0]*Q_{0,c} + R_tilde[t, 3s + 1]*Q_{1,c} + R_tilde[t, 3s + 2]*Q_{2,c}!
        # Even simpler & zero-shuffle: build block-diagonal Q_end [16, 16] for M @ Q_end via tl.dot,
        # and store R_tilde to HBM -> or apply Q_t via 3x3 fused load of (s0..s4) components!
        # Wait: store R_tilde into out_ptr? NO, keep 100% fused in registers using 16x16 per-component masks!
        # Notice R_tilde_x_bcast = tl.dot(R_tilde, mask_pick_x) (where mask_pick_x[3s+0, 3s+c] = 1)!
        m_pick_0 = same_spinor & (row_c == 0)
        m_pick_1 = same_spinor & (row_c == 1)
        m_pick_2 = same_spinor & (row_c == 2)
        Rt0 = tl.dot(R_tilde, m_pick_0.to(tl.float32), input_precision="ieee")
        Rt1 = tl.dot(R_tilde, m_pick_1.to(tl.float32), input_precision="ieee")
        Rt2 = tl.dot(R_tilde, m_pick_2.to(tl.float32), input_precision="ieee")

        qc_base = q_chunk_ptr + chunk_id * BLOCK_C * 9 * BLOCK_G_FULL + offs_c[:, None] * (9 * BLOCK_G_FULL)
        qc0 = tl.load(qc_base + (0 * 3 + comp[None, :]) * BLOCK_G_FULL + g_abs[None, :], mask=v_mask[None, :], other=0.0)
        qc1 = tl.load(qc_base + (1 * 3 + comp[None, :]) * BLOCK_G_FULL + g_abs[None, :], mask=v_mask[None, :], other=0.0)
        qc2 = tl.load(qc_base + (2 * 3 + comp[None, :]) * BLOCK_G_FULL + g_abs[None, :], mask=v_mask[None, :], other=0.0)
        R_c = Rt0 * qc0 + Rt1 * qc1 + Rt2 * qc2

        out_ptrs = out_ptr + b * stride_o_b + t_idx[:, None] * stride_o_t + h * stride_o_h + offs_v[None, :] * stride_o_d
        tl.store(out_ptrs, R_c, mask=t_mask[:, None] & v_mask[None, :])

        # Inter-chunk state update + block-diagonal Right-SO(3) transport via single [64,16]@[16,16] tl.dot!
        kend = tl.load(kend_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        gtot = tl.load(gtot_ptr + chunk_id)
        M_end = gtot * M + tl.dot(tl.trans(kend), U_c, input_precision=DOT_PREC)

        Q_blk = tl.load(
            q_end_ptr + chunk_id * 9 * BLOCK_G_FULL + q_idx_mat * BLOCK_G_FULL + g_row_abs,
            mask=same_spinor,
            other=0.0,
        )
        M = tl.dot(M_end, Q_blk, input_precision=DOT_PREC)


# =============================================================================
# 4. Python Entrypoint & Exact Sequential Reference
# =============================================================================

@torch.no_grad()
def reference_loxo_so3_delta_seq(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    omega: torch.Tensor,
) -> torch.Tensor:
    """Exact sequential FP32 PyTorch reference for Right-SO(3) `spinor_exact` Loxo-DeltaNet."""
    B, T, Nc, d_k = q.shape
    d_v = v.shape[-1]
    g = d_v // 3
    shared = (omega.shape[3] == 1)

    M = torch.zeros((B, Nc, d_k, g, 3), device=q.device, dtype=torch.float32)
    outs = []
    qf, kf, vf = q.float(), k.float(), v.float().reshape(B, T, Nc, g, 3)
    bf, gf, wf = beta.float(), gamma.float(), omega.float()

    for t in range(T):
        wt = wf[:, t]  # [B, Nc, 1 or g, 3]
        wx, wy, wz = wt[..., 0], wt[..., 1], wt[..., 2]
        th2 = wx * wx + wy * wy + wz * wz
        th = torch.sqrt(th2.clamp_min(1e-16))
        small = th2 < 1e-6
        A = torch.where(small, 1.0 - th2 / 6.0, torch.sin(th) / th)
        Bm = torch.where(small, 0.5 - th2 / 24.0, (1.0 - torch.cos(th)) / th2.clamp_min(1e-16))
        # Build [B, Nc, 1 or g, 3, 3]
        R = torch.stack([
            torch.stack([1.0 + Bm * (wx * wx - th2), -A * wz + Bm * wx * wy, A * wy + Bm * wx * wz], dim=-1),
            torch.stack([A * wz + Bm * wy * wx, 1.0 + Bm * (wy * wy - th2), -A * wx + Bm * wy * wz], dim=-1),
            torch.stack([-A * wy + Bm * wz * wx, A * wx + Bm * wz * wy, 1.0 + Bm * (wz * wz - th2)], dim=-1),
        ], dim=-2)
        if shared:
            R = R.expand(B, Nc, g, 3, 3)

        kt = kf[:, t]  # [B, Nc, d_k]
        vt = vf[:, t]  # [B, Nc, g, 3]
        bt = bf[:, t, :, None, None, None]
        gt = gf[:, t, :, None, None, None]

        # Left key erasure: M_pre = gamma_t * M - beta_t * outer(k_t, k_t^T M)
        kM = torch.einsum("bhk,bhkgc->bhgc", kt, M)
        M_pre = gt * M - bt * torch.einsum("bhk,bhgc->bhkgc", kt, kM)
        # Right SO(3) rotation + value write: M_t = M_pre @ R_t + beta_t * outer(k_t, v_t)
        M = torch.einsum("bhkgc,bhgcd->bhkgd", M_pre, R) + bt * torch.einsum("bhk,bhgc->bhkgc", kt, vt)
        out_t = torch.einsum("bhk,bhkgc->bhgc", qf[:, t], M)
        outs.append(out_t.reshape(B, Nc, d_v))
    return torch.stack(outs, dim=1)


def triton_wy_loxo_so3_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    omega: torch.Tensor,
    chunk_size: int = 32,
    input_precision: str = "ieee",
    variant: str = "soa16",
    tile_v_active: int = 12,
    return_compile_stats: bool = False,
) -> Any:
    """Chunkwise-Parallel Right-SO(3) WY Prefill (`variant`: `'soa16'` | `'vtiled'` with `tile_v_active in {12, 15}`)."""
    assert chunk_size in (16, 32, 64)
    B, T, Nc, d_k = q.shape
    d_v = v.shape[-1]
    assert d_v % 3 == 0 and d_k <= 64 and d_v <= 64
    g_spin = d_v // 3
    shared_rotor = (omega.shape[3] == 1)

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    b_c = beta.contiguous()
    g_c = gamma.contiguous()
    w_c = omega.contiguous()

    BLOCK_C = int(chunk_size)
    LOG2_C = {16: 4, 32: 5, 64: 6}[BLOCK_C]
    BLOCK_K = 16 if d_k <= 16 else (32 if d_k <= 32 else 64)
    BLOCK_V = 16 if d_v <= 16 else (32 if d_v <= 32 else 64)
    BLOCK_G = 16 if g_spin <= 16 else 32
    N_chunks = (T + BLOCK_C - 1) // BLOCK_C
    BH = B * Nc

    v_tilde = torch.empty_like(v_c, dtype=torch.float32)
    q_chunk = torch.empty((BH * N_chunks, BLOCK_C, 9, BLOCK_G), device=q.device, dtype=torch.float32)
    q_end = torch.empty((BH * N_chunks, 9, BLOCK_G), device=q.device, dtype=torch.float32)

    # Stage 1: Chunk-local Right-SO(3) prefix product + pullback
    k1 = _loxo_so3_pullback_kernel[(BH, N_chunks)](
        v_c, w_c, v_tilde, q_chunk, q_end,
        T, Nc, N_chunks, g_spin,
        v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
        w_c.stride(0), w_c.stride(1), w_c.stride(2), w_c.stride(3), w_c.stride(4),
        BLOCK_C=BLOCK_C, BLOCK_G=BLOCK_G, SHARED_CLUSTER_ROTOR=shared_rotor,
        num_warps=2, num_stages=1,
    )

    # Stage 2: UNMODIFIED WY C=32 chunk prep (zero change to A_inv!)
    wk = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_K), device=q.device, dtype=torch.float32)
    wv = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_V), device=q.device, dtype=torch.float32)
    kend = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_K), device=q.device, dtype=torch.float32)
    pqk = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_C), device=q.device, dtype=torch.float32)
    exp_lg = torch.empty((BH * N_chunks, BLOCK_C), device=q.device, dtype=torch.float32)
    gtot = torch.empty((BH * N_chunks,), device=q.device, dtype=torch.float32)
    out = torch.empty((B, T, Nc, d_v), device=q.device, dtype=torch.float32)

    k2 = _wy_chunk_prep_kernel[(BH, N_chunks)](
        q_c, k_c, v_tilde, b_c, g_c,
        wk, wv, kend, pqk, exp_lg, gtot,
        T, Nc, N_chunks, d_k, d_v,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        v_tilde.stride(0), v_tilde.stride(1), v_tilde.stride(2), v_tilde.stride(3),
        b_c.stride(0), b_c.stride(1), b_c.stride(2),
        BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V, LOG2_C=LOG2_C,
        DOT_PREC=input_precision,
        num_warps=4, num_stages=1,
    )

    # Stage 3: Fused State-Readout + Right-SO(3) Pushforward & State Transport
    if variant == "soa16":
        k3 = _wy_loxo_soa16_state_readout_kernel[(BH,)](
            q_c, wk, wv, kend, pqk, exp_lg, gtot, q_chunk, q_end, out,
            T, Nc, N_chunks, d_k, g_spin,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V_FULL=BLOCK_V, BLOCK_G=BLOCK_G,
            DOT_PREC=input_precision,
            num_warps=4, num_stages=1,
        )
    elif variant == "vtiled":
        assert tile_v_active in (12, 15)
        n_vtiles = (d_v + tile_v_active - 1) // tile_v_active
        k3 = _wy_loxo_vtiled_state_readout_kernel[(BH, n_vtiles)](
            q_c, wk, wv, kend, pqk, exp_lg, gtot, q_chunk, q_end, out,
            T, Nc, N_chunks, d_k, d_v, g_spin,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V_FULL=BLOCK_V, BLOCK_G_FULL=BLOCK_G,
            TILE_V_ACTIVE=tile_v_active, DOT_PREC=input_precision,
            num_warps=4, num_stages=1,
        )
    else:
        raise ValueError(variant)

    if return_compile_stats:
        def _stats(ck):
            return {
                "n_regs": getattr(ck, "n_regs", None),
                "n_spills": getattr(ck, "n_spills", None),
                "shared_bytes": getattr(getattr(ck, "metadata", None), "shared", None),
            }
        return out, {"stage1_pullback": _stats(k1), "stage2_wy_prep": _stats(k2), "stage3_state_readout": _stats(k3)}
    return out
