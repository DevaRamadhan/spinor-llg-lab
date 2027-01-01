"""
Hardened C — Exact Gated DeltaNet (Decay-First) Chunkwise WY Triton & PyTorch Kernels
=====================================================================================

Implements the exact non-expansive Gated DeltaNet / DeltaProduct recurrence:
    M_t = gamma_t * M_{t-1} + beta_t * k_t * (v_t - gamma_t * M_{t-1}^T k_t)^T
    out_t = M_t^T q_t    (row convention: q_t @ M_t, M in R^{d_k x d_v})

Key fixes over legacy `gpu_lab/kernels/triton_wy_prefill.py` (`spinor_exact`):
  1. Decay-first GDN update order (`c0 = exp(log_g)`, `diff_L = log_g[t] - log_g[j]`):
     Eigenvalue along unit key k_t is `gamma_t * (1 - beta_t) in (-1, 1)` for all
     `gamma in (0, 1]`, `beta in [0, 2)` — ZERO expansive eigenvalues (`0.0%` vs `24.9%`
     of the box under `gamma - beta`), while preserving negative reflections for S_3.
  2. Automatic forward-only dispatch under `torch.no_grad()` (C-Loop Audit Item 2):
     `triton_wy_gdn_train(...)` routes directly to `triton_wy_gdn_prefill(...)` whenever
     `not torch.is_grad_enabled()`, allocating ZERO backward buffers (`ainv, m_all, u_all`)
     during `r_pre` passes so peak VRAM at `r_pre = 5` matches `r_pre = 0`.
  3. Arbitrary sequence length `T` support (`N_chunks = ceil(T / chunk_size)` with exact
     zero-beta/unit-gamma padding on tail lanes) in both forward and analytical backward.
  4. Exact DeltaProduct-2 (`n_h = 2`) interleaving (`gamma_pair = [gamma_t, 1.0]`):
     Decays once per token, then runs both Householder steps on the decayed state,
     matching `cloop.blocks.ReferenceDP2` bit-for-bit in FP32/FP64.

Strictly inside `cloud_lab/colab/` (leaves `gpu_lab/` untouched).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 1. Exact PyTorch Sequential & Chunkwise Gated DeltaNet Reference + Streaming
# =============================================================================

def eager_gdn_scan(
    q: torch.Tensor,      # [B, T, Nc, dk]
    k: torch.Tensor,      # [B, T, Nc, dk]
    v: torch.Tensor,      # [B, T, Nc, dv]
    beta: torch.Tensor,   # [B, T, Nc]
    gamma: torch.Tensor,  # [B, T, Nc]
    M0: Optional[torch.Tensor] = None,  # [B, Nc, dk, dv]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential FP32/FP64 Gated DeltaNet recurrence (decay first, then Householder)."""
    wd = torch.promote_types(q.dtype, torch.float32)
    B, T, Nc, dk = q.shape
    dv = v.shape[-1]
    qf, kf, vf = q.to(wd), k.to(wd), v.to(wd)
    bf = beta.to(wd)
    gf = gamma.to(wd).clamp_min(1e-7)
    M = torch.zeros((B, Nc, dk, dv), device=q.device, dtype=wd) if M0 is None else M0.to(wd).clone()
    outs = []
    for t in range(T):
        # Decay first: M_tilde = gamma_t * M_{t-1}
        M = M * gf[:, t].unsqueeze(-1).unsqueeze(-1)
        kt = kf[:, t]  # [B, Nc, dk]
        vt = vf[:, t]  # [B, Nc, dv]
        bt = bf[:, t]  # [B, Nc]
        pred = torch.einsum("bhk,bhkv->bhv", kt, M)
        u = bt.unsqueeze(-1) * (vt - pred)
        M = M + torch.einsum("bhk,bhv->bhkv", kt, u)
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], M))
    return torch.stack(outs, dim=1).to(v.dtype), M


def eager_gdn_dp2_scan(
    q: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    b1: torch.Tensor,
    k2: Optional[torch.Tensor],
    v2: Optional[torch.Tensor],
    b2: Optional[torch.Tensor],
    gam: torch.Tensor,
    dp_steps: int = 2,
    M0: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential DP1/DP2 Gated DeltaNet scan: decay once per token, then n_h Householders."""
    wd = torch.promote_types(q.dtype, torch.float32)
    B, T, Nc, dk = q.shape
    dv = v1.shape[-1]
    M = torch.zeros((B, Nc, dk, dv), device=q.device, dtype=wd) if M0 is None else M0.to(wd).clone()
    qf = q.to(wd)
    k1f, v1f, b1f = k1.to(wd), v1.to(wd), b1.to(wd)
    gf = gam.to(wd).clamp_min(1e-7)
    if dp_steps == 2:
        assert k2 is not None and v2 is not None and b2 is not None
        k2f, v2f, b2f = k2.to(wd), v2.to(wd), b2.to(wd)
    outs = []
    for t in range(T):
        M = M * gf[:, t].unsqueeze(-1).unsqueeze(-1)
        pred1 = torch.einsum("bhk,bhkv->bhv", k1f[:, t], M)
        M = M + torch.einsum("bhk,bhv->bhkv", k1f[:, t], b1f[:, t].unsqueeze(-1) * (v1f[:, t] - pred1))
        if dp_steps == 2:
            pred2 = torch.einsum("bhk,bhkv->bhv", k2f[:, t], M)
            M = M + torch.einsum("bhk,bhv->bhkv", k2f[:, t], b2f[:, t].unsqueeze(-1) * (v2f[:, t] - pred2))
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], M))
    return torch.stack(outs, dim=1).to(v1.dtype), M


def wy_gdn_chunk_with_state(
    q: torch.Tensor,      # [B, C, Nc, dk]
    k: torch.Tensor,      # [B, C, Nc, dk]
    v: torch.Tensor,      # [B, C, Nc, dv]
    beta: torch.Tensor,   # [B, C, Nc]
    gamma: torch.Tensor,  # [B, C, Nc]
    M0: torch.Tensor,     # [B, Nc, dk, dv]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact chunkwise WY solution to decay-first Gated DeltaNet with arbitrary initial state M0.

    Matches `eager_gdn_scan` to ~1e-6 in FP32 for ANY initial state M0 and arbitrary chunk length C.
    """
    wd = torch.promote_types(q.dtype, torch.float32)
    B, C, Nc, dk = q.shape
    qf = q.to(wd).permute(0, 2, 1, 3)       # [B, Nc, C, dk]
    kf = k.to(wd).permute(0, 2, 1, 3)       # [B, Nc, C, dk]
    vf = v.to(wd).permute(0, 2, 1, 3)       # [B, Nc, C, dv]
    bf = beta.to(wd).permute(0, 2, 1)       # [B, Nc, C]
    gf = gamma.to(wd).permute(0, 2, 1).clamp_min(1e-7)  # [B, Nc, C]

    # Exact prefix log-decay products: cs[t] = sum_{m=0}^t log(gamma_m)
    log_g = torch.log(gf)
    cs = torch.cumsum(log_g, dim=-1)
    idx = torch.arange(C, device=q.device)
    strict_low = idx.unsqueeze(1) > idx.unsqueeze(0)
    low_eq = idx.unsqueeze(1) >= idx.unsqueeze(0)

    # Decay-first GDN: L_{t, j} = beta_t * exp(cs[t] - cs[j]) * (k_t . k_j) for j < t
    diff_L = torch.where(strict_low.view(1, 1, C, C), cs.unsqueeze(-1) - cs.unsqueeze(-2), -1e9)
    c_L = torch.where(strict_low.view(1, 1, C, C), torch.exp(diff_L), torch.zeros((), device=q.device, dtype=wd))
    kk = torch.matmul(kf, kf.transpose(-1, -2))
    L_mat = c_L * (bf.unsqueeze(-1) * kk)
    eye = torch.eye(C, device=q.device, dtype=wd).view(1, 1, C, C)
    A = eye + L_mat

    # Decay-first GDN: c0[t] = exp(cs[t]) (includes gamma_t!)
    exp_cs = torch.exp(cs)  # [B, Nc, C]
    k_M0 = torch.matmul(kf, M0.to(wd))  # [B, Nc, C, dv]
    rhs = bf.unsqueeze(-1) * (vf - exp_cs.unsqueeze(-1) * k_M0)
    U = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)

    # Readout: out_t = exp(cs[t]) * (q_t @ M0) + sum_{j<=t} exp(cs[t] - cs[j]) (q_t . k_j) U_j
    diff_R = torch.where(low_eq.view(1, 1, C, C), cs.unsqueeze(-1) - cs.unsqueeze(-2), -1e9)
    c_R = torch.where(low_eq.view(1, 1, C, C), torch.exp(diff_R), torch.zeros((), device=q.device, dtype=wd))
    qk = torch.matmul(qf, kf.transpose(-1, -2))
    r_intra = torch.matmul(c_R * qk, U)
    r_init = exp_cs.unsqueeze(-1) * torch.matmul(qf, M0.to(wd))
    out = (r_init + r_intra).permute(0, 2, 1, 3)  # [B, C, Nc, dv]

    # End state: M_end = exp(cs[-1]) * M0 + sum_{j=0}^{C-1} exp(cs[-1] - cs[j]) k_j U_j^T
    cs_last = cs[..., -1:]
    dec_end = torch.exp((cs_last - cs).clamp_max(0.0))  # [B, Nc, C]
    g_tot = torch.exp(cs_last).unsqueeze(-1)            # [B, Nc, 1, 1]
    M_end = g_tot * M0.to(wd) + torch.matmul((kf * dec_end.unsqueeze(-1)).transpose(-1, -2), U)
    return out.to(v.dtype), M_end


def stream_gdn_dp2_with_state(
    q: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    b1: torch.Tensor,
    k2: Optional[torch.Tensor],
    v2: Optional[torch.Tensor],
    b2: Optional[torch.Tensor],
    gam: torch.Tensor,
    M0: torch.Tensor,
    dp_steps: int = 2,
    chunk_tok: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact stateful chunked Gated DeltaNet DP1/DP2 evaluation for streaming & decode."""
    B, T, Nc, dk = q.shape
    eff_chunk = int(chunk_tok) if chunk_tok is not None else (16 if dp_steps == 2 else 32)
    M = M0.to(torch.promote_types(q.dtype, torch.float32))
    outs = []
    if dp_steps == 2:
        assert k2 is not None and v2 is not None and b2 is not None
        for s in range(0, T, eff_chunk):
            e = min(T, s + eff_chunk)
            L = e - s
            q2 = torch.stack([q[:, s:e], q[:, s:e]], dim=2).reshape(B, 2 * L, Nc, dk)
            k2c = torch.stack([k1[:, s:e], k2[:, s:e]], dim=2).reshape(B, 2 * L, Nc, dk)
            v2c = torch.stack([v1[:, s:e], v2[:, s:e]], dim=2).reshape(B, 2 * L, Nc, v1.shape[-1])
            b2c = torch.stack([b1[:, s:e], b2[:, s:e]], dim=2).reshape(B, 2 * L, Nc)
            g2c = torch.stack([gam[:, s:e], torch.ones_like(gam[:, s:e])], dim=2).reshape(B, 2 * L, Nc)
            oc, M = wy_gdn_chunk_with_state(q2, k2c, v2c, b2c, g2c, M)
            outs.append(oc[:, 1::2])
    else:
        for s in range(0, T, eff_chunk):
            e = min(T, s + eff_chunk)
            oc, M = wy_gdn_chunk_with_state(q[:, s:e], k1[:, s:e], v1[:, s:e], b1[:, s:e], gam[:, s:e], M)
            outs.append(oc)
    return torch.cat(outs, dim=1), M


def pytorch_wy_gdn_analytical_backward_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    grad_out: torch.Tensor,
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-to-1 PyTorch mirror of the Triton analytical forward + backward formulas (for CPU gradcheck!)."""
    B, T, Nc, d_k = q.shape
    d_v = v.shape[-1]
    C = int(chunk_size)
    N_chunks = (T + C - 1) // C
    T_pad = N_chunks * C
    pad = T_pad - T

    def _pad_t(x, val=0.0):
        if pad == 0:
            return x.float()
        shape = list(x.shape)
        shape[1] = pad
        return torch.cat([x.float(), torch.full(shape, val, device=x.device, dtype=torch.float32)], dim=1)

    qp = _pad_t(q, 0.0).view(B, N_chunks, C, Nc, d_k).permute(0, 3, 1, 2, 4)  # [B, Nc, N, C, K]
    kp = _pad_t(k, 0.0).view(B, N_chunks, C, Nc, d_k).permute(0, 3, 1, 2, 4)
    vp = _pad_t(v, 0.0).view(B, N_chunks, C, Nc, d_v).permute(0, 3, 1, 2, 4)
    bp = _pad_t(beta, 0.0).view(B, N_chunks, C, Nc).permute(0, 3, 1, 2)
    raw_gp = _pad_t(gamma, 1.0).view(B, N_chunks, C, Nc).permute(0, 3, 1, 2)
    gp = raw_gp.clamp_min(1e-7)
    gop = _pad_t(grad_out, 0.0).view(B, N_chunks, C, Nc, d_v).permute(0, 3, 1, 2, 4)

    idx = torch.arange(C, device=q.device)
    strict_lower = (idx[:, None] > idx[None, :])
    lower_eq = (idx[:, None] >= idx[None, :])

    log_gam = torch.log(gp)
    log_g = torch.cumsum(log_gam, dim=-1)
    log_g_last = log_gam.sum(dim=-1, keepdim=True)
    gtot = torch.exp(log_g_last.squeeze(-1))
    d_end = torch.exp((log_g_last - log_g).clamp_max(0.0))
    exp_lg = torch.exp(log_g)

    kk = torch.matmul(kp, kp.transpose(-1, -2))
    qk = torch.matmul(qp, kp.transpose(-1, -2))
    diff_L = torch.where(strict_lower, log_g.unsqueeze(-1) - log_g.unsqueeze(-2), torch.zeros((), device=q.device))
    exp_diff_L = torch.where(strict_lower, torch.exp(diff_L), torch.zeros((), device=q.device))
    L = torch.where(strict_lower, bp.unsqueeze(-1) * exp_diff_L * kk, torch.zeros((), device=q.device))
    eye = torch.eye(C, device=q.device, dtype=torch.float32)
    A_inv = torch.linalg.solve_triangular(eye + L, eye.expand_as(L), upper=False, unitriangular=True)

    rhs_k = (bp * exp_lg).unsqueeze(-1) * kp
    rhs_v = bp.unsqueeze(-1) * vp
    wk = torch.matmul(A_inv, rhs_k)
    wv = torch.matmul(A_inv, rhs_v)

    diff_R = torch.where(strict_lower, log_g.unsqueeze(-1) - log_g.unsqueeze(-2), torch.zeros((), device=q.device))
    exp_diff_R = torch.where(lower_eq, torch.exp(diff_R), torch.zeros((), device=q.device))
    pqk = torch.where(lower_eq, qk * exp_diff_R, torch.zeros((), device=q.device))
    kend = d_end.unsqueeze(-1) * kp

    # Forward inter-chunk scan
    M = torch.zeros((B, Nc, d_k, d_v), device=q.device, dtype=torch.float32)
    m_all, u_all, out_all = [], [], []
    for c in range(N_chunks):
        m_all.append(M)
        Uc = wv[:, :, c] - torch.matmul(wk[:, :, c], M)
        u_all.append(Uc)
        Rc = exp_lg[:, :, c].unsqueeze(-1) * torch.matmul(qp[:, :, c], M) + torch.matmul(pqk[:, :, c], Uc)
        out_all.append(Rc)
        M = gtot[:, :, c].unsqueeze(-1).unsqueeze(-1) * M + torch.matmul(kend[:, :, c].transpose(-1, -2), Uc)
    out = torch.stack(out_all, dim=2).permute(0, 2, 3, 1, 4).reshape(B, T_pad, Nc, d_v)[:, :T]

    # Backward Kernel 1 (reverse inter-chunk scan)
    dM = torch.zeros((B, Nc, d_k, d_v), device=q.device, dtype=torch.float32)
    dQ_st = [None] * N_chunks
    d_exp_lg = [None] * N_chunks
    dP = [None] * N_chunks
    dWK = [None] * N_chunks
    dWV = [None] * N_chunks
    dKend = [None] * N_chunks
    d_gtot = [None] * N_chunks
    for c in range(N_chunks - 1, -1, -1):
        Mc, Uc, Qc, Gc = m_all[c], u_all[c], qp[:, :, c], gop[:, :, c]
        Q_sc = exp_lg[:, :, c].unsqueeze(-1) * Gc
        dQ_st[c] = torch.matmul(Q_sc, Mc.transpose(-1, -2))
        QM = torch.matmul(Qc, Mc)
        d_exp_lg[c] = (Gc * QM).sum(dim=-1)
        dP[c] = torch.matmul(Gc, Uc.transpose(-1, -2))
        dU = torch.matmul(pqk[:, :, c].transpose(-1, -2), Gc) + torch.matmul(kend[:, :, c], dM)
        dKend[c] = torch.matmul(Uc, dM.transpose(-1, -2))
        d_gtot[c] = (Mc * dM).sum(dim=(-2, -1))
        dWK[c] = -torch.matmul(dU, Mc.transpose(-1, -2))
        dWV[c] = dU
        dM = gtot[:, :, c].unsqueeze(-1).unsqueeze(-1) * dM + torch.matmul(Qc.transpose(-1, -2), Q_sc) - torch.matmul(wk[:, :, c].transpose(-1, -2), dU)

    dQ_st_t = torch.stack(dQ_st, dim=2)
    d_exp_lg_t = torch.stack(d_exp_lg, dim=2)
    dP_t = torch.stack(dP, dim=2)
    dWK_t = torch.stack(dWK, dim=2)
    dWV_t = torch.stack(dWV, dim=2)
    dKend_t = torch.stack(dKend, dim=2)
    d_gtot_t = torch.stack(d_gtot, dim=2)

    # Backward Kernel 2 (intra-chunk parallel, ZERO log_g_prev!)
    At = A_inv.transpose(-1, -2)
    dR_K = torch.matmul(At, dWK_t)
    dR_V = torch.matmul(At, dWV_t)
    dL_full = -(torch.matmul(dR_K, wk.transpose(-1, -2)) + torch.matmul(dR_V, wv.transpose(-1, -2)))
    dL = torch.where(strict_lower, dL_full, torch.zeros((), device=q.device))

    dV = bp.unsqueeze(-1) * dR_V
    d_beta = (dR_V * vp).sum(dim=-1)

    rk_dot_k = (dR_K * kp).sum(dim=-1)
    dK = (bp * exp_lg).unsqueeze(-1) * dR_K
    d_beta = d_beta + exp_lg * rk_dot_k
    d_lg_rhsk = (bp * exp_lg) * rk_dot_k

    dK = dK + d_end.unsqueeze(-1) * dKend_t
    s_end = d_end * (dKend_t * kp).sum(dim=-1)
    d_lg_last = s_end.sum(dim=-1, keepdim=True) + (d_gtot_t * gtot).unsqueeze(-1)
    d_lg = d_exp_lg_t * exp_lg - s_end + d_lg_rhsk

    m_L = dL * exp_diff_L
    d_beta = d_beta + (m_L * kk).sum(dim=-1)
    dL_L = dL * L
    d_lg = d_lg + dL_L.sum(dim=-1) - dL_L.sum(dim=-2)
    c_L = bp.unsqueeze(-1) * m_L
    dK = dK + torch.matmul(c_L + c_L.transpose(-1, -2), kp)

    c_P = dP_t * exp_diff_R
    dQ = dQ_st_t + torch.matmul(c_P, kp)
    dK = dK + torch.matmul(c_P.transpose(-1, -2), qp)
    dP_P = torch.where(strict_lower, dP_t * pqk, torch.zeros((), device=q.device))
    d_lg = d_lg + dP_P.sum(dim=-1) - dP_P.sum(dim=-2)

    tot_lg = d_lg.sum(dim=-1, keepdim=True)
    rev_lg = tot_lg - (torch.cumsum(d_lg, dim=-1) - d_lg)
    d_log_gam = d_lg_last + rev_lg
    d_gam = torch.where(raw_gp > 1e-7, d_log_gam / gp, torch.zeros((), device=q.device))

    def _unpad(x):
        if x.ndim == 5:
            return x.permute(0, 2, 3, 1, 4).reshape(B, T_pad, Nc, x.shape[-1])[:, :T]
        return x.permute(0, 2, 3, 1).reshape(B, T_pad, Nc)[:, :T]

    return out, _unpad(dQ), _unpad(dK), _unpad(dV), _unpad(d_beta), _unpad(d_gam)


# =============================================================================
# 2. SM 8.0 / 8.9 Triton Gated DeltaNet Kernels (Prefill + Analytical Train)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _wy_gdn_prefill_prep_kernel(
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
        log_g_last = tl.sum(log_gamma, axis=0)
        gamma_tot = tl.exp(log_g_last)
        decay_to_end = tl.exp(tl.minimum(log_g_last - log_g, 0.0))
        exp_lg = tl.exp(log_g)  # GDN decay-first: c0 = exp(log_g)

        row = offs_c[:, None]
        col = offs_c[None, :]
        strict_lower = row > col
        lower_eq = row >= col

        kk = tl.dot(k_mat, tl.trans(k_mat), input_precision=DOT_PREC)
        qk = tl.dot(q_mat, tl.trans(k_mat), input_precision=DOT_PREC)

        # GDN decay-first: L_{t,j} = beta_t * exp(log_g[t] - log_g[j]) * (k_t . k_j)
        diff_L = tl.where(strict_lower, log_g[:, None] - log_g[None, :], 0.0)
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

        rhs_k = (beta * exp_lg)[:, None] * k_mat
        rhs_v = beta[:, None] * v_mat
        wk = tl.dot(A_inv, rhs_k, input_precision=DOT_PREC)
        wv = tl.dot(A_inv, rhs_v, input_precision=DOT_PREC)

        pqk = tl.where(lower_eq, qk * tl.exp(diff_L), 0.0)
        kend = decay_to_end[:, None] * k_mat

        chunk_id = pid_bh * N_chunks + pid_c
        tl.store(wk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], wk, mask=k_mask[None, :])
        tl.store(wv_ptr + chunk_id * BLOCK_C * BLOCK_V + offs_c[:, None] * BLOCK_V + offs_v[None, :], wv, mask=v_mask[None, :])
        tl.store(kend_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], kend, mask=k_mask[None, :])
        tl.store(pqk_ptr + chunk_id * BLOCK_C * BLOCK_C + row * BLOCK_C + col, pqk)
        tl.store(exp_lg_ptr + chunk_id * BLOCK_C + offs_c, exp_lg)
        tl.store(gtot_ptr + chunk_id, gamma_tot)

    @triton.jit
    def _wy_gdn_prefill_state_kernel(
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

        M = tl.zeros((BLOCK_K, TILE_V), dtype=tl.float32)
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
    def _wy_gdn_train_prep_kernel(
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
        log_g_last = tl.sum(log_gamma, axis=0)
        gamma_tot = tl.exp(log_g_last)
        decay_to_end = tl.exp(tl.minimum(log_g_last - log_g, 0.0))
        exp_lg = tl.exp(log_g)

        row = offs_c[:, None]
        col = offs_c[None, :]
        strict_lower = row > col
        lower_eq = row >= col

        kk = tl.dot(k_mat, tl.trans(k_mat), input_precision=DOT_PREC)
        qk = tl.dot(q_mat, tl.trans(k_mat), input_precision=DOT_PREC)

        diff_L = tl.where(strict_lower, log_g[:, None] - log_g[None, :], 0.0)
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

        rhs_k = (beta * exp_lg)[:, None] * k_mat
        rhs_v = beta[:, None] * v_mat
        wk = tl.dot(A_inv, rhs_k, input_precision=DOT_PREC)
        wv = tl.dot(A_inv, rhs_v, input_precision=DOT_PREC)

        pqk = tl.where(lower_eq, qk * tl.exp(diff_L), 0.0)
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
    def _wy_gdn_train_state_kernel(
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

            tl.store(m_all_ptr + chunk_id * BLOCK_K * d_v + offs_k[:, None] * d_v + offs_v[None, :], M, mask=k_mask[:, None] & v_mask[None, :])

            wk = tl.load(wk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], mask=k_mask[None, :], other=0.0)
            wv = tl.load(wv_ptr + chunk_id * BLOCK_C * BLOCK_V_FULL + offs_c[:, None] * BLOCK_V_FULL + offs_v[None, :], mask=v_mask[None, :], other=0.0)
            U_c = wv - tl.dot(wk, M, input_precision=DOT_PREC)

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
    def _wy_gdn_bwd_state_kernel(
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

            tl.store(dwv_ptr + chunk_id * BLOCK_C * BLOCK_V_FULL + offs_c[:, None] * BLOCK_V_FULL + offs_v[None, :], dU, mask=v_mask[None, :])

            tl.atomic_add(dq_st_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], dQ_st_part, mask=k_mask[None, :])
            tl.atomic_add(dexp_lg_ptr + chunk_id * BLOCK_C + offs_c, d_exp_part)
            tl.atomic_add(dp_ptr + chunk_id * BLOCK_C * BLOCK_C + offs_c[:, None] * BLOCK_C + offs_c[None, :], dP_part)
            tl.atomic_add(dkend_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], dKend_part, mask=k_mask[None, :])
            tl.atomic_add(dwk_ptr + chunk_id * BLOCK_C * BLOCK_K + offs_c[:, None] * BLOCK_K + offs_k[None, :], dWK_part, mask=k_mask[None, :])
            tl.atomic_add(dgtot_ptr + chunk_id, d_gtot_part)

            dM = gtot * dM + tl.dot(tl.trans(Qc), Q_sc, input_precision=DOT_PREC) - tl.dot(tl.trans(wk), dU, input_precision=DOT_PREC)

    @triton.jit
    def _wy_gdn_bwd_intra_kernel(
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
        """Decay-first GDN analytical intra-chunk backward (zero matrix inversions, zero log_g_prev)."""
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

        log_gamma = tl.log(gamma)
        log_g = tl.cumsum(log_gamma, axis=0)
        log_g_last = tl.sum(log_gamma, axis=0)
        gtot = tl.exp(log_g_last)
        d_end = tl.exp(tl.minimum(log_g_last - log_g, 0.0))
        exp_lg = tl.exp(log_g)

        row = offs_c[:, None]
        col = offs_c[None, :]
        strict_lower = row > col
        lower_eq = row >= col

        diff_L = tl.where(strict_lower, log_g[:, None] - log_g[None, :], 0.0)
        exp_diff_L = tl.where(strict_lower, tl.exp(diff_L), 0.0)
        exp_diff_R = tl.where(lower_eq, tl.exp(diff_L), 0.0)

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

        At = tl.trans(A_inv)
        dR_K = tl.dot(At, dWK, input_precision=DOT_PREC)
        dR_V = tl.dot(At, dWV, input_precision=DOT_PREC)
        dL_full = -(tl.dot(dR_K, tl.trans(wk), input_precision=DOT_PREC) + tl.dot(dR_V, tl.trans(wv), input_precision=DOT_PREC))
        dL = tl.where(strict_lower, dL_full, 0.0)

        dV = beta[:, None] * dR_V
        d_beta = tl.sum(dR_V * V, axis=1)

        rk_dot_k = tl.sum(dR_K * K, axis=1)
        dK = (beta * exp_lg)[:, None] * dR_K
        d_beta = d_beta + exp_lg * rk_dot_k
        d_lg_rhsk = (beta * exp_lg) * rk_dot_k

        dK = dK + d_end[:, None] * dKend
        s_end = d_end * tl.sum(dKend * K, axis=1)
        d_lg_last = tl.sum(s_end, axis=0) + d_gtot * gtot
        d_lg = d_exp_lg * exp_lg - s_end + d_lg_rhsk

        kk = tl.dot(K, tl.trans(K), input_precision=DOT_PREC)
        L = tl.where(strict_lower, beta[:, None] * exp_diff_L * kk, 0.0)
        m_L = dL * exp_diff_L
        d_beta = d_beta + tl.sum(m_L * kk, axis=1)
        dL_L = dL * L
        d_lg = d_lg + tl.sum(dL_L, axis=1) - tl.sum(dL_L, axis=0)
        c_L = beta[:, None] * m_L
        dK = dK + tl.dot(c_L + tl.trans(c_L), K, input_precision=DOT_PREC)

        c_P = dP * exp_diff_R
        dQ = dQ_st + tl.dot(c_P, K, input_precision=DOT_PREC)
        dK = dK + tl.dot(tl.trans(c_P), Q, input_precision=DOT_PREC)
        dP_P = tl.where(strict_lower, dP * pqk, 0.0)
        d_lg = d_lg + tl.sum(dP_P, axis=1) - tl.sum(dP_P, axis=0)

        tot_lg = tl.sum(d_lg, axis=0)
        rev_lg = tot_lg - (tl.cumsum(d_lg, axis=0) - d_lg)
        d_log_gam = d_lg_last + rev_lg
        d_gam = tl.where(raw_gamma > 1e-7, d_log_gam / gamma, 0.0)

        tl.store(dq_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d, dQ, mask=t_mask[:, None] & k_mask[None, :])
        tl.store(dk_ptr + b * stride_q_b + t_idx[:, None] * stride_q_t + h * stride_q_h + offs_k[None, :] * stride_q_d, dK, mask=t_mask[:, None] & k_mask[None, :])
        tl.store(dv_ptr + b * stride_v_b + t_idx[:, None] * stride_v_t + h * stride_v_h + offs_v[None, :] * stride_v_d, dV, mask=t_mask[:, None] & v_mask[None, :])
        tl.store(db_ptr + bg_ptrs, d_beta, mask=t_mask)
        tl.store(dg_ptr + bg_ptrs, d_gam, mask=t_mask)


def triton_wy_gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    chunk_size: int = 32,
    input_precision: str = "ieee",
) -> torch.Tensor:
    """Forward-only Gated DeltaNet Triton WY kernel (zero backward buffers; used under no_grad)."""
    if (not _HAS_TRITON) or (not q.is_cuda):
        B, T, Nc, dk = q.shape
        M0 = torch.zeros((B, Nc, dk, v.shape[-1]), device=q.device, dtype=torch.float32)
        outs = []
        M = M0
        for s in range(0, T, chunk_size):
            e = min(T, s + chunk_size)
            oc, M = wy_gdn_chunk_with_state(q[:, s:e], k[:, s:e], v[:, s:e], beta[:, s:e], gamma[:, s:e], M)
            outs.append(oc)
        return torch.cat(outs, dim=1)

    assert chunk_size in (16, 32, 64), f"Unsupported chunk_size={chunk_size}"
    B, T, Nc, d_k = q.shape
    d_v = v.shape[-1]
    assert d_k <= 64 and d_v <= 64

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
    N_chunks = (T + BLOCK_C - 1) // BLOCK_C
    BH = B * Nc

    wk = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_K), device=q.device, dtype=torch.float32)
    wv = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_V), device=q.device, dtype=torch.float32)
    kend = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_K), device=q.device, dtype=torch.float32)
    pqk = torch.empty((BH * N_chunks, BLOCK_C, BLOCK_C), device=q.device, dtype=torch.float32)
    exp_lg = torch.empty((BH * N_chunks, BLOCK_C), device=q.device, dtype=torch.float32)
    gtot = torch.empty((BH * N_chunks,), device=q.device, dtype=torch.float32)
    out = torch.empty((B, T, Nc, d_v), device=q.device, dtype=torch.float32)

    _wy_gdn_prefill_prep_kernel[(BH, N_chunks)](
        q_c, k_c, v_c, b_c, g_c,
        wk, wv, kend, pqk, exp_lg, gtot,
        T, Nc, N_chunks, d_k, d_v,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
        b_c.stride(0), b_c.stride(1), b_c.stride(2),
        BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V, LOG2_C=LOG2_C,
        DOT_PREC=input_precision, num_warps=4, num_stages=1,
    )
    n_vtiles = (d_v + TILE_V - 1) // TILE_V
    _wy_gdn_prefill_state_kernel[(BH, n_vtiles)](
        q_c, wk, wv, kend, pqk, exp_lg, gtot, out,
        T, Nc, N_chunks, d_k, d_v,
        q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V_FULL=BLOCK_V, TILE_V=TILE_V,
        DOT_PREC=input_precision, num_warps=4, num_stages=1,
    )
    return out.to(v.dtype)


class _TritonWYGdnTrainFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, beta, gamma, chunk_size: int = 32, input_precision: str = "ieee"):
        assert chunk_size in (16, 32, 64)
        B, T, Nc, d_k = q.shape
        d_v = v.shape[-1]
        assert d_k <= 64 and d_v <= 64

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
        N_chunks = (T + BLOCK_C - 1) // BLOCK_C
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

        _wy_gdn_train_prep_kernel[(BH, N_chunks)](
            q_c, k_c, v_c, b_c, g_c,
            ainv, wk, wv, kend, pqk, exp_lg, gtot,
            T, Nc, N_chunks, d_k, d_v,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
            b_c.stride(0), b_c.stride(1), b_c.stride(2),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V, LOG2_C=LOG2_C,
            DOT_PREC=input_precision, num_warps=4, num_stages=1,
        )
        n_vtiles = (d_v + TILE_V - 1) // TILE_V
        _wy_gdn_train_state_kernel[(BH, n_vtiles)](
            q_c, wk, wv, kend, pqk, exp_lg, gtot,
            out, m_all, u_all,
            T, Nc, N_chunks, d_k, d_v,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V_FULL=BLOCK_V, TILE_V=TILE_V,
            DOT_PREC=input_precision, num_warps=4, num_stages=1,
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
        _wy_gdn_bwd_state_kernel[(BH, n_vtiles)](
            q_c, go_c, wk, kend, pqk, exp_lg, gtot,
            m_all, u_all,
            dq_st, dexp_lg, dp, dwk, dwv, dkend, dgtot,
            T, Nc, N_chunks, d_k, d_v,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            go_c.stride(0), go_c.stride(1), go_c.stride(2), go_c.stride(3),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V_FULL=BLOCK_V, TILE_V=TILE_V,
            DOT_PREC=input_precision, num_warps=4, num_stages=1,
        )

        dq = torch.empty_like(q_c)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        db = torch.empty_like(b_c)
        dg = torch.empty_like(g_c)

        _wy_gdn_bwd_intra_kernel[(BH, N_chunks)](
            q_c, k_c, v_c, b_c, g_c,
            ainv, wk, wv, pqk,
            dq_st, dexp_lg, dp, dwk, dwv, dkend, dgtot,
            dq, dk, dv, db, dg,
            T, Nc, N_chunks, d_k, d_v,
            q_c.stride(0), q_c.stride(1), q_c.stride(2), q_c.stride(3),
            v_c.stride(0), v_c.stride(1), v_c.stride(2), v_c.stride(3),
            b_c.stride(0), b_c.stride(1), b_c.stride(2),
            BLOCK_C=BLOCK_C, BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V,
            DOT_PREC=input_precision, num_warps=4, num_stages=1,
        )
        return dq.to(q_dt), dk.to(k_dt), dv.to(v_dt), db.to(b_dt), dg.to(g_dt), None, None


def triton_wy_gdn_train(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    chunk_size: int = 32,
    input_precision: str = "ieee",
) -> torch.Tensor:
    """Analytical Gated DeltaNet WY Forward + Backward with automatic `no_grad` prefill dispatch."""
    if not torch.is_grad_enabled():
        return triton_wy_gdn_prefill(q, k, v, beta, gamma, chunk_size=chunk_size, input_precision=input_precision)
    if (not _HAS_TRITON) or (not q.is_cuda):
        B, T, Nc, dk = q.shape
        M = torch.zeros((B, Nc, dk, v.shape[-1]), device=q.device, dtype=torch.promote_types(q.dtype, torch.float32))
        outs = []
        for s in range(0, T, chunk_size):
            e = min(T, s + chunk_size)
            oc, M = wy_gdn_chunk_with_state(q[:, s:e], k[:, s:e], v[:, s:e], beta[:, s:e], gamma[:, s:e], M)
            outs.append(oc)
        return torch.cat(outs, dim=1)
    return _TritonWYGdnTrainFn.apply(q, k, v, beta, gamma, chunk_size, input_precision)


def compute_gdn_dp2(
    q: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    b1: torch.Tensor,
    k2: Optional[torch.Tensor],
    v2: Optional[torch.Tensor],
    b2: Optional[torch.Tensor],
    gam: torch.Tensor,
    dp_steps: int = 2,
    wy_mode: str = "wy_train",
    chunk_size: int = 32,
) -> torch.Tensor:
    """Unified Gated DeltaNet DP1/DP2 dispatcher (CUDA Triton WY or exact PyTorch WY/seq)."""
    B, T, Nc, dk = q.shape
    dv = v1.shape[-1]
    if wy_mode == "seq":
        out, _ = eager_gdn_dp2_scan(q, k1, v1, b1, k2, v2, b2, gam, dp_steps=dp_steps)
        return out
    prec = "tf32" if wy_mode == "wy_tf32" else "ieee"
    fn = triton_wy_gdn_train if (wy_mode == "wy_train" and torch.is_grad_enabled()) else triton_wy_gdn_prefill
    if dp_steps == 2:
        assert k2 is not None and v2 is not None and b2 is not None
        q2 = torch.stack([q, q], dim=2).reshape(B, 2 * T, Nc, dk)
        k2c = torch.stack([k1, k2], dim=2).reshape(B, 2 * T, Nc, dk)
        v2c = torch.stack([v1, v2], dim=2).reshape(B, 2 * T, Nc, dv)
        b2c = torch.stack([b1, b2], dim=2).reshape(B, 2 * T, Nc)
        g2c = torch.stack([gam, torch.ones_like(gam)], dim=2).reshape(B, 2 * T, Nc)
        return fn(q2, k2c, v2c, b2c, g2c, chunk_size=chunk_size, input_precision=prec)[:, 1::2]
    return fn(q, k1, v1, b1, gam, chunk_size=chunk_size, input_precision=prec)
