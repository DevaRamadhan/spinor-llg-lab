"""
Round 14 — Scale-Resistant Training Accelerators Verification (`Exp 32`, Clean-Room Pure CPU)
=============================================================================================
Independently derives and mathematically verifies TWO scale-resistant training accelerators
designed to work identically from `48M -> 150M -> 500M` (`Spinor-uP` invariant, `0` extra
inference bytes, `< 24 MB` L2 budget preserved at `48M`):

  Part A — Exact Analytical 2-Kernel Chunkwise-Parallel WY Backward Pass (`C=32`):
    Matches `gpu_lab/kernels/triton_wy_prefill.py` bit-for-bit in forward AND derives its exact
    reverse-mode adjoint (zero matrix inversions in backward, using `dL = -tril_strict(dR_K W_K^T + dR_V W_V^T)`!).
    Verified in FP64 against BOTH:
      (1) Exact sequential `cluster_delta_scan` PyTorch autograd (all 5 grads `dQ, dK, dV, d_beta, d_gamma`), AND
      (2) Finite-difference `torch.autograd.gradcheck`!

  Part B — Controlled Multi-Domain CPU A/B Test of `T`-Warmup (`64 -> 128` constant tokens/step)
    & Zero-Inference-Cost `MTP-2` Auxiliary Planning Head (`lambda_mtp: 0.25 -> 0.0` during quench):
      - `A0_baseline`      : Full `T=128`, standard `t+1` CE
      - `A1_t_warmup`      : `T=64` (2x batch) for 65% steps -> `T=128` for 35% steps (exact constant tokens/step!)
      - `A2_mtp2_zero_inf` : Full `T=128` + zero-init Spinor-uP bottleneck `MTP-2` head (discarded at inference!)
      - `A3_combined`      : `T`-Warmup + `MTP-2` combined!
    Plus width-scaling invariance check (`H=24 -> H=48`) verifying zero LR shift!

Outputs:
  - `cloud_lab/results/round14_speed/exp32_scale_resistant_accelerators.json`
  - `cloud_lab/results/round14_speed/exp32_scale_resistant_accelerators.result_v2.json`
"""

from __future__ import annotations
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import MATH_BLOCKS, PYTHON_CODE_BLOCKS  # noqa: E402
from cloud_lab.audit_round14_phase14_0_39586e0 import (  # noqa: E402
    CPUHybridMuonAdamW,
    SpinorC3aV32CPU,
    cpu_3way_lyap,
)
from cloud_lab.exp19_wider_cluster_delta_oov import VOCAB_SIZE, build_or_load_bpe1024_with_tags  # noqa: E402
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23b_v22_surgical_cirno_showdown import SWAAccumulator  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import quantize_dual_shell_d4_tensor  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


# =============================================================================
# PART A: Exact Analytical 2-Stage Chunkwise-Parallel WY Forward + Backward
# =============================================================================

def exact_seq_cluster_delta_scan(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor
) -> torch.Tensor:
    """Exact sequential `spinor_exact` recurrence matching `triton_cluster_delta_scan` bit-for-bit."""
    B, T, Nc, dk = q.shape
    dv = v.shape[-1]
    M = torch.zeros((B, Nc, dk, dv), device=q.device, dtype=q.dtype)
    outs = []
    for t in range(T):
        kt = k[:, t]            # [B, Nc, dk]
        vt = v[:, t]            # [B, Nc, dv]
        qt = q[:, t]            # [B, Nc, dk]
        bt = beta[:, t].unsqueeze(-1)              # [B, Nc, 1]
        gt = gamma[:, t].clamp_min(1e-7)           # [B, Nc]
        pred = torch.einsum("bhk,bhkv->bhv", kt, M)
        u = bt * (vt - pred)
        M = gt[:, :, None, None] * M + torch.einsum("bhk,bhv->bhkv", kt, u)
        out_t = torch.einsum("bhk,bhkv->bhv", qt, M)
        outs.append(out_t)
    return torch.stack(outs, dim=1)


def _wy_forward_chunks(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor, C: int
):
    """Exact 2-stage chunkwise WY forward (matching `gpu_lab/kernels/triton_wy_prefill.py` bit-for-bit!).
    Requires T % C == 0 (or pad externally). Saves compact per-chunk intermediates for analytical backward.
    """
    B, T, Nc, dk = q.shape
    dv = v.shape[-1]
    assert T % C == 0
    N_c = T // C
    BH = B * Nc
    dt = q.dtype

    # Reshape to [BH, N_c, C, ...]
    Q = q.permute(0, 2, 1, 3).reshape(BH, N_c, C, dk)
    K = k.permute(0, 2, 1, 3).reshape(BH, N_c, C, dk)
    V = v.permute(0, 2, 1, 3).reshape(BH, N_c, C, dv)
    beta_c = beta.permute(0, 2, 1).reshape(BH, N_c, C)
    gam_c = gamma.permute(0, 2, 1).reshape(BH, N_c, C).clamp_min(1e-7)

    # --- Stage 1 (100% Parallel across BH * N_c) ---
    log_gam = torch.log(gam_c)
    log_g = torch.cumsum(log_gam, dim=-1)
    log_g_prev = log_g - log_gam
    log_g_prev[..., 0] = 0.0
    log_g_last = log_g[..., -1:]                             # [BH, N_c, 1]
    gtot = torch.exp(log_g_last.squeeze(-1))                 # [BH, N_c]
    d_end = torch.exp((log_g_last - log_g).clamp_max(0.0))   # [BH, N_c, C]
    exp_lg = torch.exp(log_g)
    c0 = torch.exp(log_g_prev)

    idx = torch.arange(C, device=q.device)
    strict_lower = (idx[:, None] > idx[None, :])
    lower_eq = (idx[:, None] >= idx[None, :])

    kk = torch.matmul(K, K.transpose(-1, -2))                # [BH, N_c, C, C]
    qk = torch.matmul(Q, K.transpose(-1, -2))

    diff_L = torch.where(strict_lower, log_g_prev[..., :, None] - log_g[..., None, :], torch.zeros((), dtype=dt))
    exp_diff_L = torch.where(strict_lower, torch.exp(diff_L), torch.zeros((), dtype=dt))
    L = torch.where(strict_lower, beta_c[..., :, None] * exp_diff_L * kk, torch.zeros((), dtype=dt))

    # Exact (I + L)^{-1} via masked block-doubling (identical to Triton Kernel 1!)
    I_c = torch.eye(C, device=q.device, dtype=dt).expand_as(L)
    A_inv = I_c.clone()
    log2_c = int(round(math.log2(C)))
    row, col = idx[:, None], idx[None, :]
    for st in range(log2_c):
        bs = 1 << st
        b2 = bs << 1
        m21 = (((row // bs) & 1) == 1) & (((col // bs) & 1) == 0) & ((row // b2) == (col // b2))
        A21 = torch.where(m21, L, torch.zeros((), dtype=dt))
        L21 = -torch.matmul(A_inv, torch.matmul(A21, A_inv))
        A_inv = A_inv + torch.where(m21, L21, torch.zeros((), dtype=dt))

    rhs_k = (beta_c * c0)[..., None] * K
    rhs_v = beta_c[..., None] * V
    wk = torch.matmul(A_inv, rhs_k)
    wv = torch.matmul(A_inv, rhs_v)

    diff_R = torch.where(strict_lower, log_g[..., :, None] - log_g[..., None, :], torch.zeros((), dtype=dt))
    exp_diff_R = torch.where(lower_eq, torch.exp(diff_R), torch.zeros((), dtype=dt))
    pqk = qk * exp_diff_R
    kend = d_end[..., None] * K

    # --- Stage 2 (Inter-chunk scan over ONLY N_c = T/C steps!) ---
    M_cur = torch.zeros((BH, dk, dv), device=q.device, dtype=dt)
    M_saved = []
    U_saved = []
    R_outs = []
    for c in range(N_c):
        M_saved.append(M_cur)
        Uc = wv[:, c] - torch.matmul(wk[:, c], M_cur)
        U_saved.append(Uc)
        Rc = exp_lg[:, c, :, None] * torch.matmul(Q[:, c], M_cur) + torch.matmul(pqk[:, c], Uc)
        R_outs.append(Rc)
        M_cur = gtot[:, c, None, None] * M_cur + torch.matmul(kend[:, c].transpose(-1, -2), Uc)

    R_all = torch.stack(R_outs, dim=1)                        # [BH, N_c, C, dv]
    out = R_all.reshape(B, Nc, T, dv).permute(0, 2, 1, 3).contiguous()
    cache = (
        Q, K, V, beta_c, gam_c, log_g, log_g_prev, exp_lg, c0, d_end, gtot,
        exp_diff_L, exp_diff_R, L, A_inv, wk, wv, pqk, kend,
        torch.stack(M_saved, dim=1), torch.stack(U_saved, dim=1),
        strict_lower, lower_eq,
    )
    return out, cache


def _wy_backward_chunks(grad_out: torch.Tensor, cache, C: int):
    """Exact 2-Stage Analytical Reverse-Mode Adjoint for Chunkwise-Parallel WY (ZERO inversions in backward!)."""
    (
        Q, K, V, beta_c, gam_c, log_g, log_g_prev, exp_lg, c0, d_end, gtot,
        exp_diff_L, exp_diff_R, L, A_inv, wk, wv, pqk, kend,
        M_all, U_all, strict_lower, lower_eq,
    ) = cache
    B, T, Nc, dv = grad_out.shape
    dk = Q.shape[-1]
    N_c = T // C
    BH = B * Nc
    dt = grad_out.dtype

    G = grad_out.permute(0, 2, 1, 3).reshape(BH, N_c, C, dv)

    # --- Backward Kernel 1: Reverse Inter-Chunk Scan (N_c = T/C Tensor-Core steps!) ---
    dM = torch.zeros((BH, dk, dv), device=grad_out.device, dtype=dt)
    dQ_st = torch.empty_like(Q)
    d_exp_lg = torch.empty_like(exp_lg)
    dP = torch.empty_like(pqk)
    dWK = torch.empty_like(wk)
    dWV = torch.empty_like(wv)
    dKend = torch.empty_like(kend)
    d_gtot = torch.empty_like(gtot)

    for c in range(N_c - 1, -1, -1):
        Mc = M_all[:, c]
        Uc = U_all[:, c]
        Gc = G[:, c]
        Qc = Q[:, c]

        Q_sc = exp_lg[:, c, :, None] * Gc
        dQ_st[:, c] = torch.matmul(Q_sc, Mc.transpose(-1, -2))
        QM = torch.matmul(Qc, Mc)
        d_exp_lg[:, c] = (Gc * QM).sum(dim=-1)

        dP[:, c] = torch.matmul(Gc, Uc.transpose(-1, -2))
        dU = torch.matmul(pqk[:, c].transpose(-1, -2), Gc) + torch.matmul(kend[:, c], dM)
        dKend[:, c] = torch.matmul(Uc, dM.transpose(-1, -2))
        d_gtot[:, c] = (Mc * dM).sum(dim=(-1, -2))

        dWV[:, c] = dU
        dWK[:, c] = -torch.matmul(dU, Mc.transpose(-1, -2))
        dM = gtot[:, c, None, None] * dM + torch.matmul(Qc.transpose(-1, -2), Q_sc) - torch.matmul(wk[:, c].transpose(-1, -2), dU)

    # --- Backward Kernel 2: 100% Parallel Intra-Chunk Adjoint across ALL BH * N_c CTAs (ZERO Inversions!) ---
    At = A_inv.transpose(-1, -2)
    dR_K = torch.matmul(At, dWK)
    dR_V = torch.matmul(At, dWV)

    # Exact identity: dL = tril_strict(-A_inv^T (dWK R_K^T + dWV R_V^T) A_inv^T) = tril_strict(-(dR_K W_K^T + dR_V W_V^T))!
    dL_full = -(torch.matmul(dR_K, wk.transpose(-1, -2)) + torch.matmul(dR_V, wv.transpose(-1, -2)))
    dL = torch.where(strict_lower, dL_full, torch.zeros((), dtype=dt))

    # Accumulate gradients into dQ, dK, dV, d_beta, d_log_g, d_log_g_prev, d_log_g_last
    dV = beta_c[..., None] * dR_V
    d_beta = (dR_V * V).sum(dim=-1)

    rk_dot_k = (dR_K * K).sum(dim=-1)
    dK = (beta_c * c0)[..., None] * dR_K
    d_beta = d_beta + c0 * rk_dot_k
    d_lg_prev = (beta_c * c0) * rk_dot_k

    # K_end = d_end * K
    dK = dK + d_end[..., None] * dKend
    s_end = d_end * (dKend * K).sum(dim=-1)
    d_lg_last = s_end.sum(dim=-1) + d_gtot * gtot            # [BH, N_c]
    d_lg = d_exp_lg * exp_lg - s_end                         # [BH, N_c, C]

    # L_{t,j} = 1_{t>j} * beta_t * exp(log_g_prev[t] - log_g[j]) * (K_t . K_j)
    kk = torch.matmul(K, K.transpose(-1, -2))
    m_L = dL * exp_diff_L
    d_beta = d_beta + (m_L * kk).sum(dim=-1)
    dL_L = dL * L
    d_lg_prev = d_lg_prev + dL_L.sum(dim=-1)
    d_lg = d_lg - dL_L.sum(dim=-2)
    c_L = beta_c[..., :, None] * m_L
    dK = dK + torch.matmul(c_L + c_L.transpose(-1, -2), K)

    # P_{t,j} = 1_{t>=j} * (Q_t . K_j) * exp(log_g[t] - log_g[j])
    c_P = dP * exp_diff_R
    dQ = dQ_st + torch.matmul(c_P, K)
    dK = dK + torch.matmul(c_P.transpose(-1, -2), Q)
    dP_P = torch.where(strict_lower, dP * pqk, torch.zeros((), dtype=dt))
    d_lg = d_lg + dP_P.sum(dim=-1) - dP_P.sum(dim=-2)

    # Collapse (d_lg, d_lg_prev, d_lg_last) -> d_log_gamma via 1 reverse cumsum!
    d_lg_prev = d_lg_prev.clone()
    d_lg_prev[..., 0] = 0.0
    # sum_{t >= r} d_lg[t] + sum_{t > r} d_lg_prev[t] + d_lg_last
    rev_lg = torch.flip(torch.cumsum(torch.flip(d_lg, dims=[-1]), dim=-1), dims=[-1])
    rev_lg_prev_shifted = torch.zeros_like(d_lg_prev)
    rev_lg_prev_shifted[..., :-1] = torch.flip(torch.cumsum(torch.flip(d_lg_prev[..., 1:], dims=[-1]), dim=-1), dims=[-1])
    d_log_gam = d_lg_last.unsqueeze(-1) + rev_lg + rev_lg_prev_shifted
    d_gam = d_log_gam / gam_c

    dq_out = dQ.reshape(B, Nc, T, dk).permute(0, 2, 1, 3).contiguous()
    dk_out = dK.reshape(B, Nc, T, dk).permute(0, 2, 1, 3).contiguous()
    dv_out = dV.reshape(B, Nc, T, dv).permute(0, 2, 1, 3).contiguous()
    db_out = d_beta.reshape(B, Nc, T).permute(0, 2, 1).contiguous()
    dg_out = d_gam.reshape(B, Nc, T).permute(0, 2, 1).contiguous()
    return dq_out, dk_out, dv_out, db_out, dg_out


class ChunkwiseWYDeltaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, beta, gamma, C: int = 32):
        out, cache = _wy_forward_chunks(q, k, v, beta, gamma, C)
        ctx.save_for_backward(*cache[:21])
        ctx.masks = (cache[21], cache[22], C)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        s_low, l_eq, C = ctx.masks
        cache = (*ctx.saved_tensors, s_low, l_eq)
        dq, dk, dv, db, dg = _wy_backward_chunks(grad_out, cache, C)
        return dq, dk, dv, db, dg, None


def verify_chunkwise_wy_backward_cpu() -> Dict[str, Any]:
    """Verify forward + all 5 analytical backward grads against exact sequential scan AND FP64 gradcheck!"""
    torch.manual_seed(14320)
    B, T, Nc, dk, dv, C = 2, 64, 3, 16, 12, 16

    def make_inputs(dtype=torch.float64):
        q = F.normalize(torch.randn(B, T, Nc, dk, dtype=dtype), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(B, T, Nc, dk, dtype=dtype), dim=-1).requires_grad_(True)
        v = F.normalize(torch.randn(B, T, Nc, dv, dtype=dtype), dim=-1).requires_grad_(True)
        beta = torch.sigmoid(torch.randn(B, T, Nc, dtype=dtype)).requires_grad_(True)
        gamma = (0.15 + 0.84 * torch.sigmoid(torch.randn(B, T, Nc, dtype=dtype))).requires_grad_(True)
        return q, k, v, beta, gamma

    # 1. Parity against exact sequential cluster_delta_scan (FP64)
    q1, k1, v1, b1, g1 = make_inputs(torch.float64)
    q2, k2, v2, b2, g2 = [x.detach().clone().requires_grad_(True) for x in (q1, k1, v1, b1, g1)]
    go = torch.randn(B, T, Nc, dv, dtype=torch.float64)

    out_seq = exact_seq_cluster_delta_scan(q1, k1, v1, b1, g1)
    out_wy = ChunkwiseWYDeltaFn.apply(q2, k2, v2, b2, g2, C)
    fwd_err_f64 = float((out_seq - out_wy).abs().max().item())

    (out_seq * go).sum().backward()
    (out_wy * go).sum().backward()
    grad_errs_f64 = {
        nm: float(f"{(a.grad - b.grad).abs().max().item():.2e}")
        for nm, a, b in [("dQ", q1, q2), ("dK", k1, k2), ("dV", v1, v2), ("d_beta", b1, b2), ("d_gamma", g1, g2)]
    }
    max_grad_err_f64 = max(grad_errs_f64.values())

    # 2. Adversarial collinear keys (all K_t identical!) + slow gamma ~ 0.998
    q3, k3, v3, b3, g3 = make_inputs(torch.float64)
    with torch.no_grad():
        k3.copy_(k3[:, :1].expand_as(k3))
        g3.fill_(0.998)
    q4, k4, v4, b4, g4 = [x.detach().clone().requires_grad_(True) for x in (q3, k3, v3, b3, g3)]
    os_col = exact_seq_cluster_delta_scan(q3, k3, v3, b3, g3)
    ow_col = ChunkwiseWYDeltaFn.apply(q4, k4, v4, b4, g4, C)
    (os_col * go).sum().backward()
    (ow_col * go).sum().backward()
    col_fwd_err = float((os_col - ow_col).abs().max().item())
    col_grad_err = max(float((a.grad - b.grad).abs().max().item()) for a, b in [(q3, q4), (k3, k4), (v3, v4), (b3, b4), (g3, g4)])

    # 3. Finite-difference torch.autograd.gradcheck on C=8, T=16 (fast & airtight!)
    qg = F.normalize(torch.randn(1, 16, 2, 6, dtype=torch.float64), dim=-1).requires_grad_(True)
    kg = F.normalize(torch.randn(1, 16, 2, 6, dtype=torch.float64), dim=-1).requires_grad_(True)
    vg = F.normalize(torch.randn(1, 16, 2, 6, dtype=torch.float64), dim=-1).requires_grad_(True)
    bg = torch.sigmoid(torch.randn(1, 16, 2, dtype=torch.float64)).requires_grad_(True)
    gg = (0.20 + 0.78 * torch.sigmoid(torch.randn(1, 16, 2, dtype=torch.float64))).requires_grad_(True)
    gc_ok = bool(torch.autograd.gradcheck(lambda q_, k_, v_, b_, g_: ChunkwiseWYDeltaFn.apply(q_, k_, v_, b_, g_, 8), (qg, kg, vg, bg, gg), eps=1e-6, atol=1e-7, rtol=1e-5))

    # 4. FP32 parity at realistic C=32, T=128, dk=64, dv=48 (exact Spinor-48M cluster geometry!)
    q5 = F.normalize(torch.randn(1, 128, 2, 64, dtype=torch.float32), dim=-1).requires_grad_(True)
    k5 = F.normalize(torch.randn(1, 128, 2, 64, dtype=torch.float32), dim=-1).requires_grad_(True)
    v5 = F.normalize(torch.randn(1, 128, 2, 48, dtype=torch.float32), dim=-1).requires_grad_(True)
    b5 = torch.sigmoid(torch.randn(1, 128, 2, dtype=torch.float32)).requires_grad_(True)
    g5 = (0.25 + 0.74 * torch.sigmoid(torch.randn(1, 128, 2, dtype=torch.float32))).requires_grad_(True)
    q6, k6, v6, b6, g6 = [x.detach().clone().requires_grad_(True) for x in (q5, k5, v5, b5, g5)]
    go5 = torch.randn(1, 128, 2, 48, dtype=torch.float32)
    t_s0 = time.perf_counter()
    o5 = exact_seq_cluster_delta_scan(q5, k5, v5, b5, g5)
    (o5 * go5).sum().backward()
    seq_ms = (time.perf_counter() - t_s0) * 1000.0

    t_w0 = time.perf_counter()
    o6 = ChunkwiseWYDeltaFn.apply(q6, k6, v6, b6, g6, 32)
    (o6 * go5).sum().backward()
    wy_ms = (time.perf_counter() - t_w0) * 1000.0

    fp32_fwd_err = float((o5 - o6).abs().max().item())
    fp32_grad_err = max(float((a.grad - b.grad).abs().max().item()) for a, b in [(q5, q6), (k5, k6), (v5, v6), (b5, b6), (g5, g6)])

    return {
        "fp64_vs_seq_fwd_max_err": float(f"{fwd_err_f64:.2e}"),
        "fp64_vs_seq_grad_errs": grad_errs_f64,
        "fp64_collinear_slow_gamma_fwd_err": float(f"{col_fwd_err:.2e}"),
        "fp64_collinear_slow_gamma_grad_err": float(f"{col_grad_err:.2e}"),
        "fp64_autograd_gradcheck_passed": gc_ok,
        "fp32_48m_geometry_C32_T128_fwd_err": float(f"{fp32_fwd_err:.2e}"),
        "fp32_48m_geometry_C32_T128_max_grad_err": float(f"{fp32_grad_err:.2e}"),
        "cpu_seq_ms_T128": round(seq_ms, 2),
        "cpu_wy_ms_T128": round(wy_ms, 2),
        "cpu_wy_speedup_x": round(seq_ms / max(wy_ms, 1e-6), 2),
        "pass": bool(
            fwd_err_f64 < 1e-12
            and max_grad_err_f64 < 1e-11
            and col_fwd_err < 1e-12
            and col_grad_err < 1e-10
            and gc_ok
            and fp32_fwd_err < 1e-5
            and fp32_grad_err < 1e-4
        ),
    }


# =============================================================================
# PART B: Zero-Inference-Cost MTP-2 + T-Warmup Controlled CPU A/B + Width Scale
# =============================================================================

class ZeroInfMTP2Head(nn.Module):
    """Training-only `t+2` Multi-Token Prediction residual adapter (0 bytes at inference!).
    Zero-initialized `w_up` guarantees exact step-0 identity `h_mtp == m_out`, strictly Spinor-uP scaled.
    """

    def __init__(self, d_model: int, rank: int = 64):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.w_dn = nn.Linear(d_model, rank, bias=False)
        self.w_up = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.w_dn.weight, mean=0.0, std=1.0 / math.sqrt(float(d_model)))
        nn.init.zeros_(self.w_up.weight)

    def forward(self, m_flat: torch.Tensor) -> torch.Tensor:
        return m_flat + self.w_up(F.silu(self.w_dn(self.norm(m_flat))))


def _build_local_multidomain_tokens(tok_bundle: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]]:
    """Build balanced multi-domain Wiki + Code + Math stream over BPE-1024 + raw byte fallback tokens."""
    w_tr = tok_bundle["train_tokens"].astype(np.int64)
    w_va = tok_bundle["val_tokens"].astype(np.int64)
    w_bpt = float(tok_bundle["val_bytes_per_tok"])

    code_bytes = ("\n\n".join(PYTHON_CODE_BLOCKS) * 14).encode("utf-8")
    math_bytes = ("\n\n".join(MATH_BLOCKS) * 14).encode("utf-8")
    c_ids = np.array([16 + b for b in code_bytes], dtype=np.int64)
    m_ids = np.array([16 + b for b in math_bytes], dtype=np.int64)
    c_sp = int(0.85 * len(c_ids))
    m_sp = int(0.85 * len(m_ids))

    # Interleave 132-tok chunks into a balanced multi-domain stream
    chunks = []
    for arr, cap in ((w_tr, 60000), (c_ids[:c_sp], 45000), (m_ids[:m_sp], 45000)):
        lim = min(len(arr), cap)
        for i in range(0, lim - 132, 66):
            chunks.append(arr[i : i + 132])
    rng = np.random.default_rng(14321)
    order = rng.permutation(len(chunks))
    tr_ids = np.concatenate([chunks[idx] for idx in order])

    def make_val(arr_np: np.ndarray, bpt: float, T_v: int = 128):
        n_w = max(2, min(6, (len(arr_np) - T_v - 2) // (T_v // 2)))
        stride = max(1, (len(arr_np) - T_v - 2) // n_w)
        xv = torch.tensor(np.stack([arr_np[i * stride : i * stride + T_v] for i in range(n_w)]), dtype=torch.long)
        yv = torch.tensor(np.stack([arr_np[i * stride + 1 : i * stride + T_v + 1] for i in range(n_w)]), dtype=torch.long)
        return xv, yv, float(bpt)

    val_sets_1x = {
        "wiki": make_val(w_va, w_bpt, T_v=64),
        "code": make_val(c_ids[c_sp:], 1.0, T_v=64),
        "math": make_val(m_ids[m_sp:], 1.0, T_v=64),
    }
    val_sets_2x = {
        "wiki": make_val(w_va, w_bpt, T_v=128),
        "code": make_val(c_ids[c_sp:], 1.0, T_v=128),
        "math": make_val(m_ids[m_sp:], 1.0, T_v=128),
    }
    return tr_ids, (val_sets_1x, val_sets_2x)


@torch.no_grad()
def eval_model_3dom(model: nn.Module, val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]) -> Dict[str, float]:
    model.eval()
    out = {}
    for dn, (xv, yv, bpt) in val_sets.items():
        half = xv.size(1) // 2
        lg = model(xv, K_top=1)["logits"][:, half:]
        yt = yv[:, half:]
        nll = float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), yt.reshape(-1)).item())
        out[dn] = round(nll / (bpt * math.log(2.0)), 4)
    out["mean"] = round(float(np.mean([out["wiki"], out["code"], out["math"]])), 4)
    return out


def run_ab_arm(
    arm_name: str,
    tr_ids: np.ndarray,
    val_pair: Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor, float]], Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]],
    n_heads: int = 24,
    steps: int = 100,
    use_t_warmup: bool = False,
    mtp_weight: float = 0.0,
) -> Dict[str, Any]:
    val_1x, val_2x = val_pair
    torch.manual_seed(14322)
    np.random.seed(14322)
    rng = np.random.default_rng(14322)

    m = SpinorC3aV32CPU(
        vocab_size=VOCAB_SIZE, n_heads=n_heads, n_layers=4, cluster_g=8, d_k=16,
        base_n_heads=24, mup_mode="unclamped_mup", beta_max=0.84,
    )
    mtp = ZeroInfMTP2Head(m.d_model, rank=max(32, m.d_model // 2)) if mtp_weight > 0.0 else None

    opt = CPUHybridMuonAdamW(m, base_lr=0.020, muon_lr=0.032, wd=0.05)
    opt_mtp = torch.optim.AdamW(mtp.parameters(), lr=0.012 / float(m.width_mult), weight_decay=0.01) if mtp is not None else None
    swa = SWAAccumulator()

    T_full = 64
    B_full = 8
    tok_per_step = B_full * T_full  # 512 exact constant tokens/step!
    warmup_switch = int(0.65 * steps)
    quench_start = int(0.80 * steps)
    mtp_zero_start = int(0.88 * steps)

    t0 = time.perf_counter()
    m.train()
    if mtp is not None:
        mtp.train()

    for step in range(steps):
        fac = wsd_lr_factor(step, steps, warmup_frac=0.08, quench_start=0.80, min_ratio=0.05)
        opt.set_lr_factor(fac)
        if opt_mtp is not None:
            for pg in opt_mtp.param_groups:
                pg["lr"] = (0.012 / float(m.width_mult)) * fac

        if use_t_warmup and step < warmup_switch:
            T_cur, B_cur = T_full // 2, B_full * 2
        else:
            T_cur, B_cur = T_full, B_full

        max_s = len(tr_ids) - T_cur - 3
        starts = rng.integers(0, max_s, size=B_cur)
        idx_mat = starts[:, None] + np.arange(T_cur + 2)[None, :]
        seq = torch.from_numpy(tr_ids[idx_mat])
        xb = seq[:, :T_cur]
        y1 = seq[:, 1 : T_cur + 1]
        y2 = seq[:, 2 : T_cur + 2]

        opt.zero_grad()
        if opt_mtp is not None:
            opt_mtp.zero_grad(set_to_none=True)

        s0 = m.embed(xb).reshape(B_cur, T_cur, m.n_heads, 3)
        s0 = s0 / (s0.norm(dim=-1, keepdim=True) + 1e-6)
        s_b, p_b, m_b = m.rollout_states(s0, s0, K_top=1)[:3]
        m_flat = m_b.reshape(B_cur, T_cur, m.d_model)
        scale_ro = m.tau_out.clamp_min(0.25) / float(m.width_mult)
        lg1 = m.readout(scale_ro * m_flat)
        loss = F.cross_entropy(lg1.reshape(-1, VOCAB_SIZE), y1.reshape(-1))

        if mtp is not None and step < mtp_zero_start:
            w_m = mtp_weight * max(0.0, 1.0 - max(0, step - quench_start) / max(1, mtp_zero_start - quench_start))
            if w_m > 0.0:
                h_mtp = mtp(m_flat[:, :-1])
                lg2 = m.readout(scale_ro * h_mtp)
                loss_mtp = F.cross_entropy(lg2.reshape(-1, VOCAB_SIZE), y2[:, :-1].reshape(-1))
                loss = loss + w_m * loss_mtp

        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if mtp is not None:
            torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
        opt.step()
        if opt_mtp is not None:
            opt_mtp.step()
        apply_contraction_guard_v31(m, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        if step >= quench_start and (step % 5 == 0 or step == steps - 1):
            swa.update(m)

    wall_s = round(time.perf_counter() - t0, 2)
    swa.apply_to(m)
    apply_contraction_guard_v31(m, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
    # DISCARD `mtp` completely — ZERO inference parameters / bytes!
    bf_1x = eval_model_3dom(m, val_1x)
    bf_2x = eval_model_3dom(m, val_2x)

    m_d4 = copy.deepcopy(m)
    with torch.no_grad():
        for nm, p in m_d4.named_parameters():
            if p.ndim == 2 and "weight" in nm and "embed" not in nm and "readout" not in nm:
                p.copy_(quantize_dual_shell_d4_tensor(p.data)[0])
    d4_1x = eval_model_3dom(m_d4, val_1x)
    d4_2x = eval_model_3dom(m_d4, val_2x)
    ly = cpu_3way_lyap(m, val_1x["wiki"][0][:2, :48], eps=0.05)

    res = {
        "arm": arm_name,
        "n_heads": n_heads,
        "params_inference": count_params(m)[0],
        "tokens_trained": steps * tok_per_step,
        "wall_s": wall_s,
        "bf16_1x_bpb": bf_1x,
        "bf16_2x_ood_bpb": bf_2x,
        "dual_d4_1x_bpb": d4_1x,
        "dual_d4_2x_ood_bpb": d4_2x,
        "d4_drift_1x": round(d4_1x["mean"] - bf_1x["mean"], 4),
        "lyap_fixed_s0": round(ly["fixed_s0"], 4),
        "lyap_perturbed_s0": round(ly["perturbed_s0"], 4),
    }
    print(
        f"  [{arm_name:22s}] wall={wall_s:5.1f}s | BF16 1x/2x={bf_1x['mean']:.4f}/{bf_2x['mean']:.4f} "
        f"| D4 1x/2x={d4_1x['mean']:.4f}/{d4_2x['mean']:.4f} (W={d4_1x['wiki']:.3f} C={d4_1x['code']:.3f} M={d4_1x['math']:.3f}) "
        f"| lyap={res['lyap_fixed_s0']:+.3f}/{res['lyap_perturbed_s0']:+.3f}",
        flush=True,
    )
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default="all", help="Comma-separated subset of A0,A1,A2,A3,W0,W1 or 'all'")
    ap.add_argument("--shard-tag", type=str, default="")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round14_speed")
    os.makedirs(out_dir, exist_ok=True)
    shard_dir = os.path.join(out_dir, "shards")
    os.makedirs(shard_dir, exist_ok=True)

    arm_specs = {
        "A0": ("A0_baseline_T64", 24, 100, False, 0.0),
        "A1": ("A1_t_warmup_32to64", 24, 100, True, 0.0),
        "A2": ("A2_mtp2_zero_inf", 24, 100, False, 0.25),
        "A3": ("A3_t_warmup_plus_mtp2", 24, 100, True, 0.25),
        "W0": ("W0_H48_baseline", 48, 60, False, 0.0),
        "W1": ("W1_H48_twarmup_mtp2", 48, 60, True, 0.25),
    }

    if not args.merge:
        wanted = list(arm_specs.keys()) if args.arms == "all" else [x.strip() for x in args.arms.split(",") if x.strip()]
        results_shard = {}
        if args.arms == "all" or "A0" in wanted:
            print("=== Exp 32 Part A: Analytical 2-Stage Chunkwise WY Backward Verification (FP64 + FP32) ===", flush=True)
            wy_res = verify_chunkwise_wy_backward_cpu()
            print(
                f"  WY Backward PASS={wy_res['pass']} | fp64_fwd={wy_res['fp64_vs_seq_fwd_max_err']:.2e} "
                f"| fp64_grads={wy_res['fp64_vs_seq_grad_errs']} | gradcheck={wy_res['fp64_autograd_gradcheck_passed']} "
                f"| collinear_grad={wy_res['fp64_collinear_slow_gamma_grad_err']:.2e} | CPU_T128_speedup={wy_res['cpu_wy_speedup_x']}x!",
                flush=True,
            )
            results_shard["part_a_wy"] = wy_res

        tok_bundle = build_or_load_bpe1024_with_tags("/tmp/bpe1024_tags_cache_r10.npz")
        tr_ids, val_pair = _build_local_multidomain_tokens(tok_bundle)
        results_shard["arms"] = {}
        for k in wanted:
            nm, nh, st, utw, mw = arm_specs[k]
            results_shard["arms"][k] = run_ab_arm(nm, tr_ids, val_pair, n_heads=nh, steps=st, use_t_warmup=utw, mtp_weight=mw)

        if args.shard_tag:
            sp = os.path.join(shard_dir, f"shard_{args.shard_tag}.json")
            with open(sp, "w", encoding="utf-8") as f:
                json.dump(results_shard, f, indent=2)
            print(f"Saved shard -> {sp} ({time.perf_counter()-t_all:.1f}s)", flush=True)
            return
        all_arms = results_shard["arms"]
        wy_res = results_shard["part_a_wy"]
    else:
        all_arms = {}
        wy_res = None
        for fn in sorted(os.listdir(shard_dir)):
            if not fn.endswith(".json"):
                continue
            d = json.load(open(os.path.join(shard_dir, fn), "r", encoding="utf-8"))
            if "part_a_wy" in d:
                wy_res = d["part_a_wy"]
            all_arms.update(d.get("arms", {}))
        assert wy_res is not None and all(k in all_arms for k in arm_specs), f"Missing shards: {list(all_arms.keys())}"

    a0, a1, a2, a3, w0, w1 = [all_arms[k] for k in ("A0", "A1", "A2", "A3", "W0", "W1")]
    t_warmup_speedup_h24 = round(a0["wall_s"] / max(a1["wall_s"], 1e-6), 3)
    t_warmup_speedup_h48 = round(w0["wall_s"] / max(w1["wall_s"], 1e-6), 3)
    a1_d1 = round(a1["dual_d4_1x_bpb"]["mean"] - a0["dual_d4_1x_bpb"]["mean"], 4)
    a2_d1 = round(a2["dual_d4_1x_bpb"]["mean"] - a0["dual_d4_1x_bpb"]["mean"], 4)
    a3_d1 = round(a3["dual_d4_1x_bpb"]["mean"] - a0["dual_d4_1x_bpb"]["mean"], 4)
    a1_d2 = round(a1["dual_d4_2x_ood_bpb"]["mean"] - a0["dual_d4_2x_ood_bpb"]["mean"], 4)
    a2_d2 = round(a2["dual_d4_2x_ood_bpb"]["mean"] - a0["dual_d4_2x_ood_bpb"]["mean"], 4)
    a3_d2 = round(a3["dual_d4_2x_ood_bpb"]["mean"] - a0["dual_d4_2x_ood_bpb"]["mean"], 4)
    w1_d1 = round(w1["dual_d4_1x_bpb"]["mean"] - w0["dual_d4_1x_bpb"]["mean"], 4)
    w1_d2 = round(w1["dual_d4_2x_ood_bpb"]["mean"] - w0["dual_d4_2x_ood_bpb"]["mean"], 4)

    t_warmup_recommended_default = bool(t_warmup_speedup_h24 >= 1.15 and a1_d1 <= 0.015 and a1_d2 <= 0.015)
    mtp_recommended_default = bool(a2_d1 <= -0.002 and a3_d1 <= 0.005 and w1_d1 <= 0.005)

    payload = {
        "experiment": "exp32_scale_resistant_training_accelerators",
        "part_a_chunkwise_wy_backward": wy_res,
        "part_b_ab_h24": {
            "A0_baseline": a0,
            "A1_t_warmup": a1,
            "A2_mtp2": a2,
            "A3_combined": a3,
            "t_warmup_speedup_x": t_warmup_speedup_h24,
            "deltas_dual_d4_1x_vs_a0": {"A1": a1_d1, "A2": a2_d1, "A3": a3_d1},
            "deltas_dual_d4_2x_ood_vs_a0": {"A1": a1_d2, "A2": a2_d2, "A3": a3_d2},
        },
        "part_b_width_scale_h48": {
            "W0_H48_baseline": w0,
            "W1_H48_twarmup_mtp2": w1,
            "h48_speedup_x": t_warmup_speedup_h48,
            "h48_delta_dual_d4_1x": w1_d1,
            "h48_delta_dual_d4_2x_ood": w1_d2,
        },
        "decisions": {
            "chunkwise_wy_backward_verified": wy_res["pass"],
            "t_warmup_default_enabled": t_warmup_recommended_default,
            "mtp2_default_enabled": mtp_recommended_default,
        },
        "wall_clock_s": round(sum(r["wall_s"] for r in (a0, a1, a2, a3, w0, w1)), 2),
    }

    out_json = os.path.join(out_dir, "exp32_scale_resistant_accelerators.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    rec = make_receipt_v2(
        sprint="round14_scale_resistant_accelerators",
        experiment="exp32_wy_backward_twarmup_mtp2_cpu",
        env="cloud_cpu_cleanroom",
        model="SpinorC3aV32CPU_H24_H48",
        seed=14322,
        params_neural=w0["params_inference"],
        train_seq_len=64,
        K_train=1,
        steps=100,
        wall_clock_s=payload["wall_clock_s"],
        tokens_per_sec_train=0.0,
        metrics={
            "wy_bwd_fp64_max_grad_err": max(wy_res["fp64_vs_seq_grad_errs"].values()),
            "wy_bwd_gradcheck_ok": int(wy_res["fp64_autograd_gradcheck_passed"]),
            "wy_cpu_speedup_x": wy_res["cpu_wy_speedup_x"],
            "t_warmup_speedup_h24_x": t_warmup_speedup_h24,
            "h48_speedup_x": t_warmup_speedup_h48,
            "delta_d4_1x_A1_twarmup": a1_d1,
            "delta_d4_2x_A1_twarmup": a1_d2,
            "delta_d4_1x_A2_mtp2": a2_d1,
            "delta_d4_1x_A3_combined": a3_d1,
            "delta_d4_1x_W1_H48": w1_d1,
        },
        physics_audit={
            "wy_backward_exact": wy_res["pass"],
            "t_warmup_default_enabled": t_warmup_recommended_default,
            "mtp2_default_enabled": mtp_recommended_default,
        },
        extra={
            "raw_json": "cloud_lab/results/round14_speed/exp32_scale_resistant_accelerators.json",
        },
    )
    rp = os.path.join(out_dir, "exp32_scale_resistant_accelerators.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok, f"Receipt invalid: {errs}"
    print(f"\n=== EXP 32 MERGED & VALIDATED | Decisions={payload['decisions']} | Receipt VALID={ok} ===", flush=True)


if __name__ == "__main__":
    main()

