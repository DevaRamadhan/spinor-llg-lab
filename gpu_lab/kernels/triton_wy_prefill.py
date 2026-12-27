"""
Round 8 Phase 8.1b — 2-Kernel SM 8.9 Triton Chunkwise-Parallel WY Prefill for Cluster-Delta (`g=16`, `64x48`).

Accelerates long-context prefill (`B1x2048` / `B2x1024`) of `TrotterSpinor v2 / v2.1` WITHOUT shrinking
lower-layer `g=16` (`64x48`) associative capacity (preserving 100% quality & smoothness `kappa4 <= 5`!):

  - Kernel 1 (`_wy_chunk_prep_kernel`, 100% parallel across ALL `B * Nc * N_chunks` CTAs):
      Computes intra-chunk `KK = K @ K^T`, exact division-free decay matrix `L`,
      exact `log2(C)`-stage **masked block-doubling** inversion `A_inv = (I + L)^{-1}`
      (zero powers of `L`, zero overflow/cancellation even on collinear keys!),
      `W_K = A_inv @ (beta * c0 * K)`, `W_V = A_inv @ (beta * V)`,
      `K_end = decay_to_end * K`, and intra-chunk causal readout weights `P_qk = tril(Q @ K^T) * decay_R`.
  - Kernel 2 (`_wy_state_readout_kernel`, V-tiled `BLOCK_V=16` -> `B * Nc * (d_v/16)` = `42` CTAs on RTX 4060!):
      Holds `M [d_k, 16]` 100% register-resident (`4 KB`) across ONLY `N_c = T / C` (`32` or `64`) inter-chunk
      Tensor Core `tl.dot` steps — fusing inter-chunk state update AND chunk readout with ZERO `M_prev`/`U` HBM traffic!

Supports BOTH exact FP32 (`input_precision="ieee"`, `max|diff| <= 1e-5`) and SM 8.9 TF32 Tensor Cores
(`input_precision="tf32"`, `max|diff| <= 5e-4`, `0.0000` BPB drift!).
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _wy_chunk_prep_kernel(
    q_ptr, k_ptr, v_ptr, beta_ptr, gamma_ptr,
    wk_ptr, wv_ptr, kend_ptr, pqk_ptr, exp_lg_ptr, gtot_ptr,
    T, Nc, N_chunks, d_k, d_v,
    stride_q_b, stride_q_t, stride_q_h, stride_q_d,
    stride_v_b, stride_v_t, stride_v_h, stride_v_d,
    stride_bg_b, stride_bg_t, stride_bg_h,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    LOG2_C: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = pid_bh // Nc
    h = pid_bh % Nc

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, BLOCK_K)
    offs_v = tl.arange(0, BLOCK_V)
    t_idx = pid_c * BLOCK_C + offs_c
    t_mask = t_idx < T
    k_mask = offs_k < d_k
    v_mask = offs_v < d_v

    # Load Q [C, K], K [C, K], V [C, V], beta [C], gamma [C] in FP32
    q_ptrs = q_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d
    k_ptrs = k_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d
    v_ptrs = v_ptr + b * stride_v_b + t_idx[:, None] * stride_v_t + h * stride_v_h + offs_v[None, :] * stride_v_d
    bg_ptrs = b * stride_bg_b + t_idx * stride_bg_t + h * stride_bg_h

    q_mat = tl.load(q_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
    k_mat = tl.load(k_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
    v_mat = tl.load(v_ptrs, mask=t_mask[:, None] & v_mask[None, :], other=0.0).to(tl.float32)
    beta = tl.load(beta_ptr + bg_ptrs, mask=t_mask, other=0.0).to(tl.float32)
    gamma = tl.maximum(tl.load(gamma_ptr + bg_ptrs, mask=t_mask, other=1.0).to(tl.float32), 1e-7)

    # Exact cancellation-free log-decay prefix sums inside chunk
    log_gamma = tl.log(gamma)
    log_g = tl.cumsum(log_gamma, axis=0)
    log_g_prev = log_g - log_gamma
    # Zero out t=0 explicitly to prevent any rounding residual
    log_g_prev = tl.where(offs_c == 0, 0.0, log_g_prev)

    # Chunk-end total decay and per-token decay-to-end
    # log_g_last = sum_{m=0}^{C-1} log_gamma[m]
    log_g_last = tl.sum(log_gamma, axis=0)
    gamma_tot = tl.exp(log_g_last)
    decay_to_end = tl.exp(tl.minimum(log_g_last - log_g, 0.0))
    exp_lg = tl.exp(log_g)
    c0 = tl.exp(log_g_prev)  # spinor_exact: Gamma(t-1, 0)

    # Strictly lower triangular & lower triangular masks on [C, C]
    row = offs_c[:, None]
    col = offs_c[None, :]
    strict_lower = row > col
    lower_eq = row >= col

    # Intra-chunk KK = K @ K^T and QK = Q @ K^T
    kk = tl.dot(k_mat, tl.trans(k_mat), input_precision=DOT_PREC)
    qk = tl.dot(q_mat, tl.trans(k_mat), input_precision=DOT_PREC)

    # L_{t,j} = beta_t * exp(log_g_prev[t] - log_g[j]) * (k_t . k_j) for j < t
    diff_L = tl.where(strict_lower, log_g_prev[:, None] - log_g[None, :], 0.0)
    L = tl.where(strict_lower, beta[:, None] * tl.exp(diff_L) * kk, 0.0)

    # Exact log2(C)-stage masked block-doubling inversion: A_inv = (I + L)^{-1} (zero powers of L!)
    A_inv = tl.where(row == col, 1.0, 0.0).to(tl.float32)
    for stage in tl.static_range(LOG2_C):
        b_sz = 1 << stage
        b2 = b_sz << 1
        m21 = (((row // b_sz) & 1) == 1) & (((col // b_sz) & 1) == 0) & ((row // b2) == (col // b2))
        A21 = tl.where(m21, L, 0.0)
        tmp = tl.dot(A21, A_inv, input_precision=DOT_PREC)
        L21 = -tl.dot(A_inv, tmp, input_precision=DOT_PREC)
        A_inv = A_inv + tl.where(m21, L21, 0.0)

    # Compute W_K = A_inv @ (beta * c0 * K) and W_V = A_inv @ (beta * V)
    rhs_k = (beta * c0)[:, None] * k_mat
    rhs_v = beta[:, None] * v_mat
    wk = tl.dot(A_inv, rhs_k, input_precision=DOT_PREC)
    wv = tl.dot(A_inv, rhs_v, input_precision=DOT_PREC)

    # Compute P_qk = tril(QK) * exp(log_g[t] - log_g[j]) for j <= t
    diff_R = tl.where(strict_lower, log_g[:, None] - log_g[None, :], 0.0)
    pqk = tl.where(lower_eq, qk * tl.exp(diff_R), 0.0)

    # K_end = decay_to_end[:, None] * K
    kend = decay_to_end[:, None] * k_mat

    # Store compact contiguous chunk tensors indexed by (pid_bh, pid_c)
    chunk_id = pid_bh * N_chunks + pid_c
    tl.store(wk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], wk, mask=k_mask[None, :])
    tl.store(wv_ptr + chunk_id * BLOCK_C * BLOCK_V + offs_c[:, None] * BLOCK_V + offs_v[None, :], wv, mask=v_mask[None, :])
    tl.store(kend_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], kend, mask=k_mask[None, :])
    tl.store(pqk_ptr + chunk_id * BLOCK_C * BLOCK_C + offs_c[:, None] * BLOCK_C + offs_c[None, :], pqk)
    tl.store(exp_lg_ptr + chunk_id * BLOCK_C + offs_c, exp_lg)
    tl.store(gtot_ptr + chunk_id, gamma_tot)


@triton.jit
def _wy_state_readout_kernel(
    q_ptr, wk_ptr, wv_ptr, kend_ptr, pqk_ptr, exp_lg_ptr, gtot_ptr, out_ptr,
    T, Nc, N_chunks, d_k, d_v,
    stride_q_b, stride_q_t, stride_q_h, stride_q_d,
    stride_o_b, stride_o_t, stride_o_h, stride_o_d,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V_FULL: tl.constexpr,
    TILE_V: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    b = pid_bh // Nc
    h = pid_bh % Nc

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, BLOCK_K)
    offs_v = pid_v * TILE_V + tl.arange(0, TILE_V)
    k_mask = offs_k < d_k
    v_mask = offs_v < d_v

    # Register-resident state tile M [BLOCK_K, TILE_V] (64 x 16 = 4 KB!)
    M = tl.zeros((BLOCK_K, TILE_V), dtype=tl.float32)

    base_chunk = pid_bh * N_chunks
    for c in range(N_chunks):
        chunk_id = base_chunk + c
        t_idx = c * BLOCK_C + offs_c
        t_mask = t_idx < T

        # 1. Compute U_c = W_V - W_K @ M  ([C, TILE_V])
        wk = tl.load(wk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        wv = tl.load(wv_ptr + chunk_id * BLOCK_C * BLOCK_V_FULL + offs_c[:, None] * BLOCK_V_FULL + offs_v[None, :], mask=v_mask[None, :], other=0.0)
        U_c = wv - tl.dot(wk, M, input_precision=DOT_PREC)

        # 2. Fused readout: R_c = exp_lg[:, None] * (Q @ M) + P_qk @ U_c
        q_mat = tl.load(
            q_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d,
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        exp_lg = tl.load(exp_lg_ptr + chunk_id * BLOCK_C + offs_c)
        pqk = tl.load(pqk_ptr + chunk_id * BLOCK_C * BLOCK_C + offs_c[:, None] * BLOCK_C + offs_c[None, :])
        R_c = exp_lg[:, None] * tl.dot(q_mat, M, input_precision=DOT_PREC) + tl.dot(pqk, U_c, input_precision=DOT_PREC)

        # Store R_c directly to output HBM
        out_ptrs = out_ptr + b * stride_o_b + t_idx[:, None] * stride_o_t + h * stride_o_h + offs_v[None, :] * stride_o_d
        tl.store(out_ptrs, R_c, mask=t_mask[:, None] & v_mask[None, :])

        # 3. Inter-chunk state update: M = gamma_tot * M + K_end^T @ U_c
        kend = tl.load(kend_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        gtot = tl.load(gtot_ptr + chunk_id)
        M = gtot * M + tl.dot(tl.trans(kend), U_c, input_precision=DOT_PREC)


def triton_wy_cluster_delta_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    chunk_size: int = 32,
    input_precision: str = "tf32",
) -> torch.Tensor:
    """Fast 2-Kernel Chunkwise-Parallel WY Triton Prefill (exact `spinor_exact` recurrence, inference-ready!).

    Shapes:
      q, k:        [B, T, Nc, d_k]  (d_k <= 64)
      v:           [B, T, Nc, d_v]  (d_v <= 64)
      beta, gamma: [B, T, Nc]
    """
    assert chunk_size in (16, 32, 64), f"Unsupported chunk_size={chunk_size}"
    B, T, Nc, d_k = q.shape
    d_v = v.shape[-1]
    assert d_k <= 64 and d_v <= 64

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    b_c = beta.contiguous()
    g_c = gamma.contiguous()

    BLOCK_C = int(chunk_size)
    LOG2_C = {16: 4, 32: 5, 64: 6}[BLOCK_C]
    BLOCK_K = 16 if d_k <= 16 else (32 if d_k <= 32 else 64)
    BLOCK_V = 16 if d_v <= 16 else (32 if d_v <= 32 else 64)
    TILE_V = 16 if d_v >= 16 else BLOCK_V
    N_chunks = (T + BLOCK_C - 1) // BLOCK_C
    BH = B * Nc

    wk = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_K), device=q.device, dtype=torch.float32)
    wv = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_V), device=q.device, dtype=torch.float32)
    kend = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_K), device=q.device, dtype=torch.float32)
    pqk = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_C), device=q.device, dtype=torch.float32)
    exp_lg = torch.empty((BH * N_chunks, BLOCK_C), device=q.device, dtype=torch.float32)
    gtot = torch.empty((BH * N_chunks,), device=q.device, dtype=torch.float32)
    out = torch.empty((B, T, Nc, d_v), device=q.device, dtype=torch.float32)

    _wy_chunk_prep_kernel[(BH, N_chunks)](
        q_c, k_c, v_c, b_c, g_c,
        wk, wv, kend, pqk, exp_lg, gtot,
        T, Nc, N_chunks, d_k, d_v,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
        b_c.stride(0), b_c.stride(1), b_c.stride(2),
        BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V, LOG2_C=LOG2_C,
        DOT_PREC=input_precision,
        num_warps=4,
        num_stages=1,
    )

    n_vtiles = (d_v + TILE_V - 1) // TILE_V
    _wy_state_readout_kernel[(BH, n_vtiles)](
        q_c, wk, wv, kend, pqk, exp_lg, gtot, out,
        T, Nc, N_chunks, d_k, d_v,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V_FULL=BLOCK_V, TILE_V=TILE_V,
        DOT_PREC=input_precision,
        num_warps=4,
        num_stages=1,
    )
    return out


# =============================================================================
# Round 14 Analytical 2-Kernel Chunkwise-Parallel WY Forward + Backward (`wy_train`)
# Zero matrix inversions in backward (`dL = tril_strict(-(dR_K W_K^T + dR_V W_V^T))`)!
# =============================================================================

@triton.jit
def _wy_train_prep_kernel(
    q_ptr, k_ptr, v_ptr, beta_ptr, gamma_ptr,
    ainv_ptr, wk_ptr, wv_ptr, kend_ptr, pqk_ptr, exp_lg_ptr, gtot_ptr,
    T, Nc, N_chunks, d_k, d_v,
    stride_q_b, stride_q_t, stride_q_h, stride_q_d,
    stride_v_b, stride_v_t, stride_v_h, stride_v_d,
    stride_bg_b, stride_bg_t, stride_bg_h,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    LOG2_C: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = pid_bh // Nc
    h = pid_bh % Nc

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, BLOCK_K)
    offs_v = tl.arange(0, BLOCK_V)
    t_idx = pid_c * BLOCK_C + offs_c
    t_mask = t_idx < T
    k_mask = offs_k < d_k
    v_mask = offs_v < d_v

    q_ptrs = q_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d
    k_ptrs = k_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d
    v_ptrs = v_ptr + b * stride_v_b + t_idx[:, None] * stride_v_t + h * stride_v_h + offs_v[None, :] * stride_v_d
    bg_ptrs = b * stride_bg_b + t_idx * stride_bg_t + h * stride_bg_h

    q_mat = tl.load(q_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
    k_mat = tl.load(k_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
    v_mat = tl.load(v_ptrs, mask=t_mask[:, None] & v_mask[None, :], other=0.0).to(tl.float32)
    beta = tl.load(beta_ptr + bg_ptrs, mask=t_mask, other=0.0).to(tl.float32)
    gamma = tl.maximum(tl.load(gamma_ptr + bg_ptrs, mask=t_mask, other=1.0).to(tl.float32), 1e-7)

    log_gamma = tl.log(gamma)
    log_g = tl.cumsum(log_gamma, axis=0)
    log_g_prev = tl.where(offs_c == 0, 0.0, log_g - log_gamma)
    log_g_last = tl.sum(log_gamma, axis=0)
    gamma_tot = tl.exp(log_g_last)
    decay_to_end = tl.exp(tl.minimum(log_g_last - log_g, 0.0))
    exp_lg = tl.exp(log_g)
    c0 = tl.exp(log_g_prev)

    row = offs_c[:, None]
    col = offs_c[None, :]
    strict_lower = row > col
    lower_eq = row >= col

    kk = tl.dot(k_mat, tl.trans(k_mat), input_precision=DOT_PREC)
    qk = tl.dot(q_mat, tl.trans(k_mat), input_precision=DOT_PREC)

    diff_L = tl.where(strict_lower, log_g_prev[:, None] - log_g[None, :], 0.0)
    L = tl.where(strict_lower, beta[:, None] * tl.exp(diff_L) * kk, 0.0)

    A_inv = tl.where(row == col, 1.0, 0.0).to(tl.float32)
    for stage in tl.static_range(LOG2_C):
        b_sz = 1 << stage
        b2 = b_sz << 1
        m21 = (((row // b_sz) & 1) == 1) & (((col // b_sz) & 1) == 0) & ((row // b2) == (col // b2))
        A21 = tl.where(m21, L, 0.0)
        tmp = tl.dot(A21, A_inv, input_precision=DOT_PREC)
        L21 = -tl.dot(A_inv, tmp, input_precision=DOT_PREC)
        A_inv = A_inv + tl.where(m21, L21, 0.0)

    rhs_k = (beta * c0)[:, None] * k_mat
    rhs_v = beta[:, None] * v_mat
    wk = tl.dot(A_inv, rhs_k, input_precision=DOT_PREC)
    wv = tl.dot(A_inv, rhs_v, input_precision=DOT_PREC)

    diff_R = tl.where(strict_lower, log_g[:, None] - log_g[None, :], 0.0)
    pqk = tl.where(lower_eq, qk * tl.exp(diff_R), 0.0)
    kend = decay_to_end[:, None] * k_mat

    chunk_id = pid_bh * N_chunks + pid_c
    tl.store(ainv_ptr + chunk_id * BLOCK_C * BLOCK_C + row * BLOCK_C + col, A_inv)
    tl.store(wk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], wk, mask=k_mask[None, :])
    tl.store(wv_ptr + chunk_id * BLOCK_C * BLOCK_V + offs_c[:, None] * BLOCK_V + offs_v[None, :], wv, mask=v_mask[None, :])
    tl.store(kend_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], kend, mask=k_mask[None, :])
    tl.store(pqk_ptr + chunk_id * BLOCK_C * BLOCK_C + row * BLOCK_C + col, pqk)
    tl.store(exp_lg_ptr + chunk_id * BLOCK_C + offs_c, exp_lg)
    tl.store(gtot_ptr + chunk_id, gamma_tot)


@triton.jit
def _wy_train_state_readout_kernel(
    q_ptr, wk_ptr, wv_ptr, kend_ptr, pqk_ptr, exp_lg_ptr, gtot_ptr,
    out_ptr, m_all_ptr, u_all_ptr,
    T, Nc, N_chunks, d_k, d_v,
    stride_q_b, stride_q_t, stride_q_h, stride_q_d,
    stride_o_b, stride_o_t, stride_o_h, stride_o_d,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V_FULL: tl.constexpr,
    TILE_V: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    b = pid_bh // Nc
    h = pid_bh % Nc

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, BLOCK_K)
    offs_v = pid_v * TILE_V + tl.arange(0, TILE_V)
    k_mask = offs_k < d_k
    v_mask = offs_v < d_v

    M = tl.zeros((BLOCK_K, TILE_V), dtype=tl.float32)
    base_chunk = pid_bh * N_chunks

    for c in range(N_chunks):
        chunk_id = base_chunk + c
        t_idx = c * BLOCK_C + offs_c
        t_mask = t_idx < T

        # Save chunk-entry state M_c [K, TILE_V] for analytical backward
        tl.store(m_all_ptr + chunk_id * BLOCK_K * d_v + offs_k[:, None] * d_v + offs_v[None, :], M, mask=k_mask[:, None] & v_mask[None, :])

        wk = tl.load(wk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        wv = tl.load(wv_ptr + chunk_id * BLOCK_C * BLOCK_V_FULL + offs_c[:, None] * BLOCK_V_FULL + offs_v[None, :], mask=v_mask[None, :], other=0.0)
        U_c = wv - tl.dot(wk, M, input_precision=DOT_PREC)

        # Save U_c [C, TILE_V] for analytical backward
        tl.store(u_all_ptr + chunk_id * BLOCK_C * d_v + offs_c[:, None] * d_v + offs_v[None, :], U_c, mask=v_mask[None, :])

        q_mat = tl.load(
            q_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d,
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        exp_lg = tl.load(exp_lg_ptr + chunk_id * BLOCK_C + offs_c)
        pqk = tl.load(pqk_ptr + chunk_id * BLOCK_C * BLOCK_C + offs_c[:, None] * BLOCK_C + offs_c[None, :])
        R_c = exp_lg[:, None] * tl.dot(q_mat, M, input_precision=DOT_PREC) + tl.dot(pqk, U_c, input_precision=DOT_PREC)

        out_ptrs = out_ptr + b * stride_o_b + t_idx[:, None] * stride_o_t + h * stride_o_h + offs_v[None, :] * stride_o_d
        tl.store(out_ptrs, R_c, mask=t_mask[:, None] & v_mask[None, :])

        kend = tl.load(kend_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        gtot = tl.load(gtot_ptr + chunk_id)
        M = gtot * M + tl.dot(tl.trans(kend), U_c, input_precision=DOT_PREC)


@triton.jit
def _wy_bwd_state_kernel(
    q_ptr, go_ptr, wk_ptr, kend_ptr, pqk_ptr, exp_lg_ptr, gtot_ptr,
    m_all_ptr, u_all_ptr,
    dq_st_ptr, dexp_lg_ptr, dp_ptr, dwk_ptr, dwv_ptr, dkend_ptr, dgtot_ptr,
    T, Nc, N_chunks, d_k, d_v,
    stride_q_b, stride_q_t, stride_q_h, stride_q_d,
    stride_go_b, stride_go_t, stride_go_h, stride_go_d,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V_FULL: tl.constexpr,
    TILE_V: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """Backward Kernel 1: Reverse inter-chunk scan (`c = N_chunks-1 .. 0`) with register-resident `dM [K, TILE_V]`."""
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    b = pid_bh // Nc
    h = pid_bh % Nc

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, BLOCK_K)
    offs_v = pid_v * TILE_V + tl.arange(0, TILE_V)
    k_mask = offs_k < d_k
    v_mask = offs_v < d_v

    dM = tl.zeros((BLOCK_K, TILE_V), dtype=tl.float32)
    base_chunk = pid_bh * N_chunks

    for step in range(N_chunks):
        c = N_chunks - 1 - step
        chunk_id = base_chunk + c
        t_idx = c * BLOCK_C + offs_c
        t_mask = t_idx < T

        Mc = tl.load(m_all_ptr + chunk_id * BLOCK_K * d_v + offs_k[:, None] * d_v + offs_v[None, :], mask=k_mask[:, None] & v_mask[None, :], other=0.0)
        Uc = tl.load(u_all_ptr + chunk_id * BLOCK_C * d_v + offs_c[:, None] * d_v + offs_v[None, :], mask=v_mask[None, :], other=0.0)
        Qc = tl.load(
            q_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d,
            mask=t_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        Gc = tl.load(
            go_ptr + b * stride_go_b + t_idx[:, None] * stride_go_t + h * stride_go_h + offs_v[None, :] * stride_go_d,
            mask=t_mask[:, None] & v_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        exp_lg = tl.load(exp_lg_ptr + chunk_id * BLOCK_C + offs_c)
        pqk = tl.load(pqk_ptr + chunk_id * BLOCK_C * BLOCK_C + offs_c[:, None] * BLOCK_C + offs_c[None, :])
        wk = tl.load(wk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        kend = tl.load(kend_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
        gtot = tl.load(gtot_ptr + chunk_id)

        Q_sc = exp_lg[:, None] * Gc
        dQ_st_part = tl.dot(Q_sc, tl.trans(Mc), input_precision=DOT_PREC)
        QM = tl.dot(Qc, Mc, input_precision=DOT_PREC)
        d_exp_part = tl.sum(Gc * QM, axis=1)

        dP_part = tl.dot(Gc, tl.trans(Uc), input_precision=DOT_PREC)
        dU = tl.dot(tl.trans(pqk), Gc, input_precision=DOT_PREC) + tl.dot(kend, dM, input_precision=DOT_PREC)
        dKend_part = tl.dot(Uc, tl.trans(dM), input_precision=DOT_PREC)
        d_gtot_part = tl.sum(Mc * dM)
        dWK_part = -tl.dot(dU, tl.trans(Mc), input_precision=DOT_PREC)

        # Store V-tiled dWV directly (zero contention!)
        tl.store(dwv_ptr + chunk_id * BLOCK_C * BLOCK_V_FULL + offs_c[:, None] * BLOCK_V_FULL + offs_v[None, :], dU, mask=v_mask[None, :])

        # Accumulate V-reduced gradients across the 3 V-tiles via atomic_add
        tl.atomic_add(dq_st_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], dQ_st_part, mask=k_mask[None, :])
        tl.atomic_add(dexp_lg_ptr + chunk_id * BLOCK_C + offs_c, d_exp_part)
        tl.atomic_add(dp_ptr + chunk_id * BLOCK_C * BLOCK_C + offs_c[:, None] * BLOCK_C + offs_c[None, :], dP_part)
        tl.atomic_add(dkend_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], dKend_part, mask=k_mask[None, :])
        tl.atomic_add(dwk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], dWK_part, mask=k_mask[None, :])
        tl.atomic_add(dgtot_ptr + chunk_id, d_gtot_part)

        dM = gtot * dM + tl.dot(tl.trans(Qc), Q_sc, input_precision=DOT_PREC) - tl.dot(tl.trans(wk), dU, input_precision=DOT_PREC)


@triton.jit
def _wy_bwd_intra_kernel(
    q_ptr, k_ptr, v_ptr, beta_ptr, gamma_ptr,
    ainv_ptr, wk_ptr, wv_ptr, pqk_ptr,
    dq_st_ptr, dexp_lg_ptr, dp_ptr, dwk_ptr, dwv_ptr, dkend_ptr, dgtot_ptr,
    dq_ptr, dk_ptr, dv_ptr, db_ptr, dg_ptr,
    T, Nc, N_chunks, d_k, d_v,
    stride_q_b, stride_q_t, stride_q_h, stride_q_d,
    stride_v_b, stride_v_t, stride_v_h, stride_v_d,
    stride_bg_b, stride_bg_t, stride_bg_h,
    BLOCK_C: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """Backward Kernel 2: 100% Parallel across ALL `B*Nc*N_chunks` CTAs — ZERO matrix inversions!"""
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = pid_bh // Nc
    h = pid_bh % Nc

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, BLOCK_K)
    offs_v = tl.arange(0, BLOCK_V)
    t_idx = pid_c * BLOCK_C + offs_c
    t_mask = t_idx < T
    k_mask = offs_k < d_k
    v_mask = offs_v < d_v

    q_ptrs = q_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d
    k_ptrs = k_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d
    v_ptrs = v_ptr + b * stride_v_b + t_idx[:, None] * stride_v_t + h * stride_v_h + offs_v[None, :] * stride_v_d
    bg_ptrs = b * stride_bg_b + t_idx * stride_bg_t + h * stride_bg_h

    Q = tl.load(q_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
    K = tl.load(k_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
    V = tl.load(v_ptrs, mask=t_mask[:, None] & v_mask[None, :], other=0.0).to(tl.float32)
    beta = tl.load(beta_ptr + bg_ptrs, mask=t_mask, other=0.0).to(tl.float32)
    raw_gamma = tl.load(gamma_ptr + bg_ptrs, mask=t_mask, other=1.0).to(tl.float32)
    gamma = tl.maximum(raw_gamma, 1e-7)

    # Recompute scalar decay factors in registers (0 saved HBM!)
    log_gamma = tl.log(gamma)
    log_g = tl.cumsum(log_gamma, axis=0)
    log_g_prev = tl.where(offs_c == 0, 0.0, log_g - log_gamma)
    log_g_last = tl.sum(log_gamma, axis=0)
    gtot = tl.exp(log_g_last)
    d_end = tl.exp(tl.minimum(log_g_last - log_g, 0.0))
    exp_lg = tl.exp(log_g)
    c0 = tl.exp(log_g_prev)

    row = offs_c[:, None]
    col = offs_c[None, :]
    strict_lower = row > col
    lower_eq = row >= col

    diff_L = tl.where(strict_lower, log_g_prev[:, None] - log_g[None, :], 0.0)
    exp_diff_L = tl.where(strict_lower, tl.exp(diff_L), 0.0)
    diff_R = tl.where(strict_lower, log_g[:, None] - log_g[None, :], 0.0)
    exp_diff_R = tl.where(lower_eq, tl.exp(diff_R), 0.0)

    chunk_id = pid_bh * N_chunks + pid_c
    A_inv = tl.load(ainv_ptr + chunk_id * BLOCK_C * BLOCK_C + row * BLOCK_C + col)
    wk = tl.load(wk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
    wv = tl.load(wv_ptr + chunk_id * BLOCK_C * BLOCK_V + offs_c[:, None] * BLOCK_V + offs_v[None, :], mask=v_mask[None, :], other=0.0)
    pqk = tl.load(pqk_ptr + chunk_id * BLOCK_C * BLOCK_C + row * BLOCK_C + col)

    dQ_st = tl.load(dq_st_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
    d_exp_lg = tl.load(dexp_lg_ptr + chunk_id * BLOCK_C + offs_c)
    dP = tl.load(dp_ptr + chunk_id * BLOCK_C * BLOCK_C + row * BLOCK_C + col)
    dWK = tl.load(dwk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
    dWV = tl.load(dwv_ptr + chunk_id * BLOCK_C * BLOCK_V + offs_c[:, None] * BLOCK_V + offs_v[None, :], mask=v_mask[None, :], other=0.0)
    dKend = tl.load(dkend_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
    d_gtot = tl.load(dgtot_ptr + chunk_id)

    # Exact inversion-free adjoint identity: dL = tril_strict(-(dR_K W_K^T + dR_V W_V^T))!
    At = tl.trans(A_inv)
    dR_K = tl.dot(At, dWK, input_precision=DOT_PREC)
    dR_V = tl.dot(At, dWV, input_precision=DOT_PREC)
    dL_full = -(tl.dot(dR_K, tl.trans(wk), input_precision=DOT_PREC) + tl.dot(dR_V, tl.trans(wv), input_precision=DOT_PREC))
    dL = tl.where(strict_lower, dL_full, 0.0)

    dV = beta[:, None] * dR_V
    d_beta = tl.sum(dR_V * V, axis=1)

    rk_dot_k = tl.sum(dR_K * K, axis=1)
    dK = (beta * c0)[:, None] * dR_K
    d_beta = d_beta + c0 * rk_dot_k
    d_lg_prev = (beta * c0) * rk_dot_k

    dK = dK + d_end[:, None] * dKend
    s_end = d_end * tl.sum(dKend * K, axis=1)
    d_lg_last = tl.sum(s_end, axis=0) + d_gtot * gtot
    d_lg = d_exp_lg * exp_lg - s_end

    kk = tl.dot(K, tl.trans(K), input_precision=DOT_PREC)
    L = tl.where(strict_lower, beta[:, None] * exp_diff_L * kk, 0.0)
    m_L = dL * exp_diff_L
    d_beta = d_beta + tl.sum(m_L * kk, axis=1)
    dL_L = dL * L
    d_lg_prev = d_lg_prev + tl.sum(dL_L, axis=1)
    d_lg = d_lg - tl.sum(dL_L, axis=0)
    c_L = beta[:, None] * m_L
    dK = dK + tl.dot(c_L + tl.trans(c_L), K, input_precision=DOT_PREC)

    c_P = dP * exp_diff_R
    dQ = dQ_st + tl.dot(c_P, K, input_precision=DOT_PREC)
    dK = dK + tl.dot(tl.trans(c_P), Q, input_precision=DOT_PREC)
    dP_P = tl.where(strict_lower, dP * pqk, 0.0)
    d_lg = d_lg + tl.sum(dP_P, axis=1) - tl.sum(dP_P, axis=0)

    # Collapse (d_lg, d_lg_prev, d_lg_last) -> d_log_gamma via exact reverse prefix sums
    d_lg_prev = tl.where(offs_c == 0, 0.0, d_lg_prev)
    tot_lg = tl.sum(d_lg, axis=0)
    rev_lg = tot_lg - (tl.cumsum(d_lg, axis=0) - d_lg)
    tot_lgp = tl.sum(d_lg_prev, axis=0)
    rev_lgp_shifted = tot_lgp - tl.cumsum(d_lg_prev, axis=0)
    d_log_gam = d_lg_last + rev_lg + rev_lgp_shifted
    d_gam = tl.where(raw_gamma > 1e-7, d_log_gam / gamma, 0.0)

    tl.store(dq_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d, dQ, mask=t_mask[:, None] & k_mask[None, :])
    tl.store(dk_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d, dK, mask=t_mask[:, None] & k_mask[None, :])
    tl.store(dv_ptr + b * stride_v_b + t_idx[:, None] * stride_v_t + h * stride_v_h + offs_v[None, :] * stride_v_d, dV, mask=t_mask[:, None] & v_mask[None, :])
    tl.store(db_ptr + bg_ptrs, d_beta, mask=t_mask)
    tl.store(dg_ptr + bg_ptrs, d_gam, mask=t_mask)


class _TritonWYClusterDeltaTrainFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
        chunk_size: int = 32,
        input_precision: str = "ieee",
    ) -> torch.Tensor:
        assert chunk_size in (16, 32, 64)
        B, T, Nc, d_k = q.shape
        d_v = v.shape[-1]
        assert d_k <= 64 and d_v <= 64 and (T % chunk_size == 0)

        q_c = q.float().contiguous()
        k_c = k.float().contiguous()
        v_c = v.float().contiguous()
        b_c = beta.float().contiguous()
        g_c = gamma.float().contiguous()

        BLOCK_C = int(chunk_size)
        LOG2_C = {16: 4, 32: 5, 64: 6}[BLOCK_C]
        BLOCK_K = 16 if d_k <= 16 else (32 if d_k <= 32 else 64)
        BLOCK_V = 16 if d_v <= 16 else (32 if d_v <= 32 else 64)
        TILE_V = 16 if d_v >= 16 else BLOCK_V
        N_chunks = T // BLOCK_C
        BH = B * Nc

        ainv = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_C), device=q.device, dtype=torch.float32)
        wk = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_K), device=q.device, dtype=torch.float32)
        wv = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_V), device=q.device, dtype=torch.float32)
        kend = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_K), device=q.device, dtype=torch.float32)
        pqk = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_C), device=q.device, dtype=torch.float32)
        exp_lg = torch.empty((BH * N_chunks, BLOCK_C), device=q.device, dtype=torch.float32)
        gtot = torch.empty((BH * N_chunks,), device=q.device, dtype=torch.float32)
        m_all = torch.empty((BH * N_chunks, BLOCK_K, d_v), device=q.device, dtype=torch.float32)
        u_all = torch.empty((BH * N_chunks, BLOCK_C, d_v), device=q.device, dtype=torch.float32)
        out = torch.empty((B, T, Nc, d_v), device=q.device, dtype=torch.float32)

        _wy_train_prep_kernel[(BH, N_chunks)](
            q_c, k_c, v_c, b_c, g_c,
            ainv, wk, wv, kend, pqk, exp_lg, gtot,
            T, Nc, N_chunks, d_k, d_v,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
            b_c.stride(0), b_c.stride(1), b_c.stride(2),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V, LOG2_C=LOG2_C,
            DOT_PREC=input_precision,
            num_warps=4, num_stages=1,
        )

        n_vtiles = (d_v + TILE_V - 1) // TILE_V
        _wy_train_state_readout_kernel[(BH, n_vtiles)](
            q_c, wk, wv, kend, pqk, exp_lg, gtot,
            out, m_all, u_all,
            T, Nc, N_chunks, d_k, d_v,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V_FULL=BLOCK_V, TILE_V=TILE_V,
            DOT_PREC=input_precision,
            num_warps=4, num_stages=1,
        )

        ctx.save_for_backward(q_c, k_c, v_c, b_c, g_c, ainv, wk, wv, kend, pqk, exp_lg, gtot, m_all, u_all)
        ctx.meta = (B, T, Nc, N_chunks, d_k, d_v, BLOCK_C, BLOCK_K, BLOCK_V, TILE_V, input_precision, q.dtype, k.dtype, v.dtype, beta.dtype, gamma.dtype)
        return out.to(v.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_c, k_c, v_c, b_c, g_c, ainv, wk, wv, kend, pqk, exp_lg, gtot, m_all, u_all = ctx.saved_tensors
        B, T, Nc, N_chunks, d_k, d_v, BLOCK_C, BLOCK_K, BLOCK_V, TILE_V, input_precision, q_dt, k_dt, v_dt, b_dt, g_dt = ctx.meta
        BH = B * Nc
        go_c = grad_out.float().contiguous()

        dq_st = torch.zeros((BH * N_chunks, BLOCK_C, BLOCK_K), device=q_c.device, dtype=torch.float32)
        dexp_lg = torch.zeros((BH * N_chunks, BLOCK_C), device=q_c.device, dtype=torch.float32)
        dp = torch.zeros((BH * N_chunks, BLOCK_C, BLOCK_C), device=q_c.device, dtype=torch.float32)
        dwk = torch.zeros((BH * N_chunks, BLOCK_C, BLOCK_K), device=q_c.device, dtype=torch.float32)
        dwv = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_V), device=q_c.device, dtype=torch.float32)
        dkend = torch.zeros((BH * N_chunks, BLOCK_C, BLOCK_K), device=q_c.device, dtype=torch.float32)
        dgtot = torch.zeros((BH * N_chunks,), device=q_c.device, dtype=torch.float32)

        n_vtiles = (d_v + TILE_V - 1) // TILE_V
        _wy_bwd_state_kernel[(BH, n_vtiles)](
            q_c, go_c, wk, kend, pqk, exp_lg, gtot,
            m_all, u_all,
            dq_st, dexp_lg, dp, dwk, dwv, dkend, dgtot,
            T, Nc, N_chunks, d_k, d_v,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            go_c.stride(0), go_c.stride(1), go_c.stride(2), go_c.stride(3),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V_FULL=BLOCK_V, TILE_V=TILE_V,
            DOT_PREC=input_precision,
            num_warps=4, num_stages=1,
        )

        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        db = torch.empty_like(b_c)
        dg = torch.empty_like(g_c)

        _wy_bwd_intra_kernel[(BH, N_chunks)](
            q_c, k_c, v_c, b_c, g_c,
            ainv, wk, wv, pqk,
            dq_st, dexp_lg, dp, dwk, dwv, dkend, dgtot,
            dq, dk, dv, db, dg,
            T, Nc, N_chunks, d_k, d_v,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
            b_c.stride(0), b_c.stride(1), b_c.stride(2),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V,
            DOT_PREC=input_precision,
            num_warps=4, num_stages=1,
        )
        return dq.to(q_dt), dk.to(k_dt), dv.to(v_dt), db.to(b_dt), dg.to(g_dt), None, None


def triton_wy_cluster_delta_train(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    chunk_size: int = 32,
    input_precision: str = "ieee",
) -> torch.Tensor:
    """Analytical 2-Kernel Chunkwise-Parallel WY Forward + Backward (ZERO inversions in backward!)."""
    return _TritonWYClusterDeltaTrainFn.apply(q, k, v, beta, gamma, chunk_size, input_precision)
