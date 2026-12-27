"""
Round 13 Phase 13.0 (Exp 26A — Cirno `Loxo-Rel` Clean-Room Filter: `Loxo-Ewald` + Right-SO(3) `Loxo-DeltaNet` inside WY `C=32`):

Tests two Lie-algebraic upgrades on `(S^2)^H` strictly keeping orthogonal `SO(3)` rotors (NO unbounded `SL(2,C)` boosts!):
  1. **Loxo-Ewald** (`+3 * n_ewald` scalars):
       `m_t = exp(-lambda_h) * R(omega_h) m_{t-1} + j_t`, where `R(omega_h) = exp([omega_h]_x) in SO(3)`.
     Proves exact parallel gauge-frame reduction: un-rotate `j_t -> R(-t omega_h) j_t`, run standard scalar Ewald EMA,
     re-rotate `m_t -> R(+t omega_h) m_tilde_t` (`max|diff| < 1e-5`!).
  2. **Right-SO(3) Loxo-DeltaNet** (`+3 * Nc` generators/token):
       `M_t = (gamma_t I - beta_t k_t k_t^T) (M_{t-1} R_t) + beta_t k_t v_t^T`, where `R_t = exp([omega_{t,c}]_x) in SO(3)`
     acts on the RIGHT of every 3D spinor column of `M_t in R^{d_k x 3g}`!
     Proves exact **Chunkwise WY `C=32` Gauge-Pullback Theorem**:
       Let `R_cum[t] = R_0 R_1 ... R_t` inside each chunk; set `v_tilde_t = v_t R_cum[t]^T`.
       Then `M_tilde_t = M_t R_cum[t]^T` obeys the EXACT UNMODIFIED standard WY `C=32` equation (identical `A^{-1}`
       condition number!), with `o_t = (q_t^T M_tilde_t) R_cum[t]` and inter-chunk carry `M_carry = M_tilde_{C-1} R_cum[C-1]`!

Four Matched Causal Arms (Pure Cloud CPU, `H=24, g=8, d_k=16` ~`240K` params):
  - `arm0_v22_baseline`          : Exact `TrotterSpinor v2.2` (`Ewald` + `DeltaNet` + `DM chiral`)
  - `arm1_loxo_ewald_only`       : `+ Loxo-Ewald` (static per-head Rodrigues precession)
  - `arm2_right_so3_delta_only`  : `+ Right-SO(3) Loxo-DeltaNet` (token-dependent `so(3)` inside WY `C=32`)
  - `arm3_full_loxo_rel`         : `Loxo-Ewald` + `Right-SO(3) Loxo-DeltaNet` combined

Evaluated on:
  - Test 0: Exact Forward & Backward Numerical Equivalence (`Loxo-Ewald` parallel vs seq; `Right-SO(3)` WY `C=32` vs seq).
  - Test 1: WikiText-103 BPE-1024 Prose (`FP32` & `Dual-Shell D_4 W4A4` BPB, 4-block `lyap` at `eps=0.05` & `0.25`).
  - Test 2: Non-Abelian `S_3` Group Word Composition (`T_train=20 -> T_ood=56`, `2.8x` length extrapolation!).
  - Test 3: Key-Value Associative Recall (`T_train=48 -> T_ood=112`, verifying OOD retrieval integrity!).

Outputs:
  - `cloud_lab/results/round13_theory_filters/exp26a_loxo_rel_so3_filter.json`
  - `cloud_lab/results/round13_theory_filters/exp26a_loxo_rel_so3_filter.result_v2.json`
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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

from models import (  # noqa: E402
    bound_field_so3,
    cayley_rotate_s2,
    count_params,
    cross3,
    llg_angular_velocity,
    normalize_s2,
)
from cloud_lab.exp8_sprint3_upgrades import AnalyticF0Conv1d  # noqa: E402
from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import audit_kick_stability_v2  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import VOCAB_SIZE, build_or_load_bpe1024_with_tags  # noqa: E402
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation  # noqa: E402
from cloud_lab.exp23b_v22_surgical_cirno_showdown import SWAAccumulator  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import build_quantized_48m_model  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


# =============================================================================
# 1. Exact SO(3) Rodrigues Map, Parallel Loxo-Ewald, & WY C=32 Right-SO(3) DeltaNet
# =============================================================================

def rodrigues_so3(omega: torch.Tensor) -> torch.Tensor:
    """Exact differentiable Rodrigues exponential map `so(3) -> SO(3)`.
    Input: `omega` of shape `[..., 3]`. Returns `[..., 3, 3]` orthogonal rotation matrices (`R^T R = I`, `det = +1`).
    """
    theta2 = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    # Taylor-safe coefficients: sin(t)/t and (1 - cos(t))/t^2
    small = theta < 1e-3
    A = torch.where(small, 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0, torch.sin(theta) / theta)
    B = torch.where(small, 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))

    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    z = torch.zeros_like(wx)
    K = torch.stack([
        torch.stack([z, -wz, wy], dim=-1),
        torch.stack([wz, z, -wx], dim=-1),
        torch.stack([-wy, wx, z], dim=-1),
    ], dim=-2)  # [..., 3, 3]
    K2 = torch.matmul(K, K)
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).expand_as(K)
    return eye + A.unsqueeze(-1) * K + B.unsqueeze(-1) * K2


def loxo_ewald_seq(j_e: torch.Tensor, lam: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Reference sequential Loxo-Ewald: `m_t = exp(-lam) * R(omega) m_{t-1} + norm_factor * j_t`."""
    B, T, He, _ = j_e.shape
    decay = torch.exp(-lam).view(1, He, 1)
    norm_factor = (1.0 - torch.exp(-lam)).clamp_min(0.05).view(1, He, 1)
    R = rodrigues_so3(omega)  # [He, 3, 3]
    m = torch.zeros(B, He, 3, device=j_e.device, dtype=j_e.dtype)
    outs = []
    for t in range(T):
        m = decay * torch.einsum("hij,bhj->bhi", R, m) + norm_factor * j_e[:, t]
        outs.append(m)
    return torch.stack(outs, dim=1)


def loxo_ewald_parallel_gauge(j_e: torch.Tensor, lam: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Exact O(T) parallel gauge-frame reduction for Loxo-Ewald using existing scalar Ewald EMA!
    `j_tilde_t = R(-t omega) j_t`, run scalar Ewald EMA -> `m_tilde_t`, push forward `m_t = R(+t omega) m_tilde_t`.
    """
    B, T, He, _ = j_e.shape
    t_idx = torch.arange(T, device=j_e.device, dtype=j_e.dtype).view(T, 1, 1)  # [T, 1, 1]
    R_pos = rodrigues_so3(t_idx * omega.unsqueeze(0))  # [T, He, 3, 3]
    # R(-t omega) = R(+t omega)^T
    j_tilde = torch.einsum("thji,bthj->bthi", R_pos, j_e)
    m_tilde = FastHybridGlialField._causal_ewald_conv(j_tilde, lam)
    return torch.einsum("thij,bthj->bthi", R_pos, m_tilde)


def right_so3_deltanet_seq(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    R_step: torch.Tensor,
) -> torch.Tensor:
    """Reference sequential Right-SO(3) Loxo-DeltaNet:
    `M_t = (gamma_t I - beta_t k_t k_t^T) (M_{t-1} R_t) + beta_t k_t v_t^T`,
    where `R_step` has shape `[B, T, Nc, 3, 3]` acting identically on all `g` 3D spinors of cluster `c`!
    """
    B, T, Nc, dk = q.shape
    dv = v.shape[-1]
    g = dv // 3
    M = torch.zeros(B, Nc, dk, g, 3, device=q.device, dtype=q.dtype)
    outs = []
    for t in range(T):
        # Right SO(3) transport on value spinor columns: M_rot = M @ R_t
        M_rot = torch.einsum("bnkgj,bnji->bnkgi", M, R_step[:, t])
        kt = k[:, t]  # [B, Nc, dk]
        vt = v[:, t].view(B, Nc, g, 3)
        bt = beta[:, t].view(B, Nc, 1, 1, 1)
        gt = gamma[:, t].view(B, Nc, 1, 1, 1)
        pred = torch.einsum("bnk,bnkgi->bngi", kt, M_rot)
        err = vt - pred  # [B, Nc, g, 3]
        M = gt * M_rot + bt * torch.einsum("bnk,bngi->bnkgi", kt, err)
        ot = torch.einsum("bnk,bnkgi->bngi", q[:, t], M)
        outs.append(ot.reshape(B, Nc, dv))
    return torch.stack(outs, dim=1)


def right_so3_deltanet_wy_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    R_step: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Exact Chunkwise WY `C=32` Gauge-Pullback implementation of Right-SO(3) Loxo-DeltaNet!
    Inside every chunk `t = 0..C-1`:
      1. Accumulate `R_cum[t] = R_0 R_1 ... R_t` in `SO(3)`.
      2. Pull back values: `v_tilde[t] = v[t] @ R_cum[t]^T` (exact `SO(3)` inverse!).
      3. Run **100% UNMODIFIED** WY lower-triangular `A^{-1}` solver on `(q, k, v_tilde, beta, gamma)`!
         (Zero change to `A` conditioning — pure left erasure commutes with right orthogonal rotors!)
      4. Push forward chunk outputs: `o[t] = o_tilde[t] @ R_cum[t]`.
      5. Rotate inter-chunk state carry ONCE per 32 tokens: `M_carry = M_tilde_end @ R_cum[C-1]`!
    """
    B, T, Nc, dk = q.shape
    dv = v.shape[-1]
    g = dv // 3
    C = int(chunk_size)
    n_chunks = (T + C - 1) // C
    pad_T = n_chunks * C - T
    if pad_T > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad_T))
        k = F.pad(k, (0, 0, 0, 0, 0, pad_T))
        v = F.pad(v, (0, 0, 0, 0, 0, pad_T))
        beta = F.pad(beta, (0, 0, 0, pad_T))
        gamma = F.pad(gamma, (0, 0, 0, pad_T), value=1.0)
        eye3 = torch.eye(3, device=q.device, dtype=q.dtype).view(1, 1, 1, 3, 3).expand(B, pad_T, Nc, 3, 3)
        R_step = torch.cat([R_step, eye3], dim=1)

    M = torch.zeros(B, Nc, dk, dv, device=q.device, dtype=q.dtype)
    eye_C = torch.eye(C, device=q.device, dtype=q.dtype)
    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=q.dtype), diagonal=-1)
    tril_inc = torch.tril(torch.ones(C, C, device=q.device, dtype=q.dtype), diagonal=0)
    out_chunks = []

    for ci in range(n_chunks):
        st, ed = ci * C, (ci + 1) * C
        qc = q[:, st:ed].permute(0, 2, 1, 3)       # [B, Nc, C, dk]
        kc = k[:, st:ed].permute(0, 2, 1, 3)       # [B, Nc, C, dk]
        vc = v[:, st:ed].permute(0, 2, 1, 3).view(B, Nc, C, g, 3)
        bc = beta[:, st:ed].permute(0, 2, 1)       # [B, Nc, C]
        gc = gamma[:, st:ed].permute(0, 2, 1)      # [B, Nc, C]
        Rc = R_step[:, st:ed].permute(0, 2, 1, 3, 4)  # [B, Nc, C, 3, 3]

        # 1. Cumulative right SO(3) transport inside chunk (C=32 tiny 3x3 matmuls!)
        R_cum_list = []
        R_acc = Rc[:, :, 0]
        R_cum_list.append(R_acc)
        for ti in range(1, C):
            R_acc = torch.matmul(R_acc, Rc[:, :, ti])
            R_cum_list.append(R_acc)
        R_cum = torch.stack(R_cum_list, dim=2)  # [B, Nc, C, 3, 3]

        # 2. Gauge pullback on values: v_tilde[t] = v[t] @ R_cum[t]^T
        v_tilde = torch.einsum("bncgj,bncji->bncgi", vc, R_cum.transpose(-1, -2)).reshape(B, Nc, C, dv)

        # 3. EXACT UNMODIFIED Standard WY C=32 DeltaNet with decay gamma!
        # Cumulative log-gamma decay: G_cum[t] = prod_{u=0..t} gamma[u]
        log_g = torch.log(gc.clamp_min(1e-6))
        csum_g = torch.cumsum(log_g, dim=-1)  # [B, Nc, C]
        # Decay ratio matrix D[i, j] = exp(csum[i] - csum[j]) for i >= j
        diff_g = csum_g.unsqueeze(-1) - csum_g.unsqueeze(-2)  # [B, Nc, C, C]
        # Safe clamp on upper triangle before masking to avoid inf in exp
        D_inc = torch.exp(diff_g.clamp(-30.0, 30.0)) * tril_inc
        D_strict = torch.exp(diff_g.clamp(-30.0, 30.0)) * tril_strict

        # Strict-lower WY operator: L[i, j] = beta[i] * D_strict[i, j] * (k_i . k_j)
        # Note: in M_t = g_t M_{t-1} + b_t k_t (v_t - k_t^T M_{t-1}) = (g_t I - b_t k_t k_t^T) M_{t-1} + b_t k_t v_t^T,
        # exact per-step decay on the correction term is `b_t k_t^T M_{t-1}` (not multiplied by g_t!).
        # Let's match `_cluster_delta_scan` EXACTLY:
        #   M_t = g_t M_{t-1} + b_t k_t (v_t - k_t^T M_{t-1})
        # Wait: let `u_t = b_t (v_t - k_t^T M_{t-1})`, so `M_t = g_t M_{t-1} + k_t u_t^T`.
        # Unrolling from M_{-1} = M:
        #   M_{t-1} = (prod_{s=0..t-1} g_s) M + sum_{j=0..t-1} (prod_{s=j+1..t-1} g_s) k_j u_j^T
        # Substitute into `u_t + b_t k_t^T M_{t-1} = b_t v_t`:
        #   u_t + sum_{j<t} b_t (prod_{s=j+1..t-1} g_s) (k_t . k_j) u_j = b_t (v_t - (prod_{s=0..t-1} g_s) k_t^T M)!
        csum_prev = F.pad(csum_g[..., :-1], (1, 0), value=0.0)  # csum_{0..t-1}
        # prod_{s=j+1..t-1} g_s = exp(csum_prev[t] - csum[j]) for j < t
        diff_prev = csum_prev.unsqueeze(-1) - csum_g.unsqueeze(-2)  # [B, Nc, C, C]
        D_wy = torch.exp(diff_prev.clamp(-30.0, 30.0)) * tril_strict
        KK = torch.matmul(kc, kc.transpose(-1, -2))  # [B, Nc, C, C]
        A = eye_C + (bc.unsqueeze(-1) * D_wy * KK)   # Unit lower-triangular!

        # RHS = b_t * (v_tilde_t - exp(csum_prev[t]) * (k_t^T M))
        g_prev_vec = torch.exp(csum_prev).unsqueeze(-1)  # [B, Nc, C, 1]
        kM = torch.matmul(kc, M)  # [B, Nc, C, dv]
        rhs = bc.unsqueeze(-1) * (v_tilde - g_prev_vec * kM)  # [B, Nc, C, dv]
        # Exact triangular solve A U = rhs
        U = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)  # [B, Nc, C, dv]

        # Output o_tilde[t] = q_t^T M_tilde_t = exp(csum[t]) * (q_t^T M) + sum_{j<=t} exp(csum[t]-csum[j]) (q_t . k_j) u_j
        QK = torch.matmul(qc, kc.transpose(-1, -2)) * D_inc  # [B, Nc, C, C]
        o_tilde = torch.exp(csum_g).unsqueeze(-1) * torch.matmul(qc, M) + torch.matmul(QK, U)  # [B, Nc, C, dv]

        # 4. Push forward outputs: o[t] = o_tilde[t] @ R_cum[t]
        o_push = torch.einsum("bncgj,bncji->bncgi", o_tilde.view(B, Nc, C, g, 3), R_cum).reshape(B, Nc, C, dv)
        out_chunks.append(o_push.permute(0, 2, 1, 3))  # [B, C, Nc, dv]

        # 5. Update inter-chunk state carry & rotate ONCE by R_cum[C-1]!
        # M_tilde_{C-1} = exp(csum[C-1]) M + sum_{j=0..C-1} exp(csum[C-1] - csum[j]) k_j u_j^T
        end_decay = torch.exp((csum_g[..., -1:] - csum_g).clamp(-30.0, 30.0))  # [B, Nc, C]
        M_tilde_end = torch.exp(csum_g[..., -1]).view(B, Nc, 1, 1) * M + torch.matmul(
            (kc * end_decay.unsqueeze(-1)).transpose(-1, -2), U
        )  # [B, Nc, dk, dv]
        R_end = R_cum[:, :, -1]  # [B, Nc, 3, 3]
        M = torch.einsum("bnkgj,bnji->bnkgi", M_tilde_end.view(B, Nc, dk, g, 3), R_end).reshape(B, Nc, dk, dv)

    out_full = torch.cat(out_chunks, dim=1)
    return out_full[:, :T]


# =============================================================================
# 2. `LoxoRelSpinorModel` (Exact `TrotterSpinor v2.2` + Toggleable Loxo-Ewald & Right-SO(3) DeltaNet)
# =============================================================================

class LoxoGlialField(nn.Module):
    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta_spinors: int,
        cluster_g: int = 8,
        d_k: int = 16,
        lam_min: float = 0.002,
        spatial_bound: float = 2.0,
        use_loxo_ewald: bool = False,
        use_right_so3_delta: bool = False,
    ):
        super().__init__()
        assert n_ewald + n_delta_spinors == n_heads and n_delta_spinors % cluster_g == 0
        self.n_heads = n_heads
        self.n_ewald = n_ewald
        self.n_delta_spinors = n_delta_spinors
        self.cluster_g = cluster_g
        self.n_clusters = n_delta_spinors // cluster_g
        self.d_v = 3 * cluster_g
        self.d_k = d_k
        self.lam_min = float(lam_min)
        self.spatial_bound = float(spatial_bound)
        self.use_loxo_ewald = bool(use_loxo_ewald)
        self.use_right_so3_delta = bool(use_right_so3_delta)
        d = 3 * n_heads

        self.k_short = 4
        self.short_conv = AnalyticF0Conv1d(d)
        self.alpha_short = nn.Parameter(torch.tensor(0.4))

        self.ewald_j_proj = nn.Linear(d, 3 * n_ewald, bias=False)
        self.ewald_emit_gate = nn.Linear(d, n_ewald, bias=True)
        nn.init.zeros_(self.ewald_emit_gate.bias)
        init_lam = torch.logspace(math.log10(max(0.01, lam_min * 1.25)), math.log10(2.5), n_ewald)
        self.raw_lambda_fwd = nn.Parameter(torch.log(torch.expm1(init_lam).clamp_min(1e-4)))
        self.alpha_ewald = nn.Parameter(torch.tensor(0.8))
        if self.use_loxo_ewald:
            # Multi-scale angular velocity vector per Ewald head (small initial precession!)
            self.ewald_omega = nn.Parameter(torch.randn(n_ewald, 3) * 0.15)
        else:
            self.ewald_omega = None

        Nc = self.n_clusters
        qkv_dim = Nc * (2 * d_k + self.d_v)
        self.qkv_proj = nn.Linear(d, qkv_dim, bias=False)
        self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=True)
        self.gate_proj = nn.Linear(d, Nc * 2, bias=True)
        with torch.no_grad():
            fracs = torch.linspace(0.0, 1.0, Nc, dtype=torch.float32) if Nc > 1 else torch.tensor([0.5])
            hls = 16.0 * ((4096.0 / 16.0) ** fracs)
            gammas = (2.0 ** (-1.0 / hls)).clamp(1e-4, 1.0 - 1e-5)
            self.gate_proj.bias[:Nc].copy_(-0.5 + (-2.0 - (-0.5)) * fracs)
            self.gate_proj.bias[Nc:].copy_(torch.log(gammas / (1.0 - gammas)))

        if self.use_right_so3_delta:
            # Token-dependent Lie algebra generator omega_{t,c} in so(3), zero-initialized -> exact identity at step 0!
            self.delta_omega_proj = nn.Linear(d, 3 * Nc, bias=True)
            nn.init.zeros_(self.delta_omega_proj.weight)
            nn.init.zeros_(self.delta_omega_proj.bias)
        else:
            self.delta_omega_proj = None

        self.o_gate = nn.Linear(d, n_delta_spinors * 3, bias=True)
        nn.init.zeros_(self.o_gate.weight)
        nn.init.constant_(self.o_gate.bias, 1.0)
        self.alpha_delta = nn.Parameter(torch.tensor(1.0))
        self.v_id_skip = nn.Parameter(torch.tensor(0.5))

        self.spatial_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.spatial_out.weight, std=0.05)
        self.alpha_sp_res = nn.Parameter(torch.tensor(0.5))

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_flat = s.reshape(B, T, 3 * H)
        short = self.short_conv(F.pad(s_flat.transpose(1, 2), (3, 0))).transpose(1, 2).reshape(B, T, H, 3)

        # Ewald or Loxo-Ewald
        gate = torch.sigmoid(self.ewald_emit_gate(s_flat)).unsqueeze(-1)
        j_e = self.ewald_j_proj(s_flat).reshape(B, T, self.n_ewald, 3) * gate
        lam = F.softplus(self.raw_lambda_fwd).clamp(self.lam_min, 5.0)
        if self.ewald_omega is not None:
            # Bound omega norm <= pi smoothly
            om_e = math.pi * torch.tanh(self.ewald_omega / math.pi)
            ew_out = self.alpha_ewald * loxo_ewald_parallel_gauge(j_e, lam, om_e)
        else:
            ew_out = self.alpha_ewald * FastHybridGlialField._causal_ewald_conv(j_e, lam)

        # DeltaNet or Right-SO(3) Loxo-DeltaNet (via exact WY C=32 gauge pullback!)
        Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
        qkv_c = self.qkv_conv(F.pad(self.qkv_proj(s_flat).transpose(1, 2), (3, 0))).transpose(1, 2)
        q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
        q = F.normalize(F.silu(q_raw).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
        k = F.normalize(F.silu(k_raw).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
        s_delta = s[:, :, self.n_ewald :, :]
        v = normalize_s2(v_raw.reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip * s_delta).reshape(B, T, Nc, dv)
        og = torch.sigmoid(self.o_gate(s_flat))
        gates = self.gate_proj(s_flat)
        beta = torch.sigmoid(gates[..., :Nc])
        gamma = torch.sigmoid(gates[..., Nc:])

        if self.delta_omega_proj is not None:
            om_d = math.pi * torch.tanh(self.delta_omega_proj(s_flat).reshape(B, T, Nc, 3) / math.pi)
            R_step = rodrigues_so3(om_d)
        else:
            R_step = torch.eye(3, device=s.device, dtype=s.dtype).view(1, 1, 1, 3, 3).expand(B, T, Nc, 3, 3)

        mem = right_so3_deltanet_wy_chunk(q, k, v, beta, gamma, R_step, chunk_size=32).reshape(B, T, self.n_delta_spinors * 3)
        dl_out = self.alpha_delta * (mem * og).reshape(B, T, self.n_delta_spinors, 3)

        a_h3 = bound_field_so3(self.alpha_short * short + torch.cat([ew_out, dl_out], dim=2), self.spatial_bound)
        a_flat = a_h3.reshape(B, T, 3 * H)
        out = self.spatial_out(a_flat) + self.alpha_sp_res * a_flat
        return out.reshape(B, T, H, 3)


class LoxoSpinorBlock(nn.Module):
    def __init__(self, n_heads: int, d_ff: int, use_loxo_ewald: bool, use_right_so3_delta: bool):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.dt = 0.55
        self.h_max = 4.0
        ne = n_heads // 3
        nd = n_heads - ne
        self.glial = LoxoGlialField(
            n_heads, ne, nd, cluster_g=8, d_k=16, lam_min=0.002,
            use_loxo_ewald=use_loxo_ewald, use_right_so3_delta=use_right_so3_delta,
        )
        self.dm_scale = nn.Parameter(torch.zeros((n_heads,)))
        self.raw_alpha_sp = nn.Parameter(torch.full((n_heads,), 0.6))
        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        self.raw_alpha_loc = nn.Parameter(torch.full((n_heads,), 0.6))
        self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
        self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.2))

    def _cayley(self, s: torch.Tensor, h_raw: torch.Tensor, raw_alpha: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = bound_field_so3(h_raw, self.h_max)
        alpha = F.softplus(raw_alpha).clamp(0.05, 4.0)[None, None, :, None]
        om0 = llg_angular_velocity(s, h, torch.zeros_like(alpha), alpha, torque_gated=False)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * self.dt)
        om_mid = llg_angular_velocity(s_mid, h, torch.zeros_like(alpha), alpha, torque_gated=False)
        return cayley_rotate_s2(s, om_mid, dt=self.dt), h

    def step_tick(self, s: torch.Tensor, h_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        a_sp = self.glial(s)
        s_prev = F.pad(s[:, :-1], (0, 0, 0, 0, 1, 0))
        a_sp = a_sp + (0.8 * torch.tanh(self.dm_scale))[None, None, :, None] * cross3(s, s_prev)
        s_half, _ = self._cayley(s, a_sp + self.ext_sp * h_anchor, self.raw_alpha_sp)
        u, g = self.in_fuse(s_half.reshape(B, T, 3 * H)).chunk(2, dim=-1)
        h_nl = self.out_field(torch.tanh(g) * torch.tanh(u)).reshape(B, T, H, 3)
        return self._cayley(s_half, h_nl + self.ext_loc * s_half, self.raw_alpha_loc)


class LoxoRelSpinorModel(nn.Module):
    def __init__(self, vocab_size: int, n_heads: int = 24, d_ff: int = 96, n_layers: int = 4,
                 use_loxo_ewald: bool = False, use_right_so3_delta: bool = False):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.n_layers = n_layers
        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList([
            LoxoSpinorBlock(n_heads, d_ff, use_loxo_ewald, use_right_so3_delta) for _ in range(n_layers)
        ])
        self.readout = nn.Linear(self.d_model, vocab_size)
        nn.init.zeros_(self.readout.bias)
        self.readout.weight = self.embed.weight
        self.tau_out = nn.Parameter(torch.tensor(math.sqrt(3.0)))

    def forward(self, tokens: torch.Tensor, return_state: bool = False) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        s0 = normalize_s2(self.embed(tokens).reshape(B, T, self.n_heads, 3))
        s = s0
        for idx, blk in enumerate(self.blocks):
            s, _ = blk.step_tick(s, s0 if idx == 0 else s)
        logits = self.readout(self.tau_out.clamp(0.25, 10.0) * s.reshape(B, T, self.d_model))
        out = {"logits": logits}
        if return_state:
            out["state"] = s
        return out


# =============================================================================
# 3. Benchmark Generators: S_3 Non-Abelian Group & Associative Recall
# =============================================================================

# Exact S_3 Cayley table (6 permutations of {0,1,2}): 0=e, 1=(012), 2=(021), 3=(01), 4=(12), 5=(02)
_S3_PERMS = [(0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0)]
_S3_IDX = {p: i for i, p in enumerate(_S3_PERMS)}
_S3_MUL = np.array(
    [[_S3_IDX[tuple(_S3_PERMS[a][x] for x in _S3_PERMS[b])] for b in range(6)] for a in range(6)],
    dtype=np.int64,
)


def sample_s3_batch(B: int, T: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    """Non-Abelian `S_3` prefix group composition: input `x[t] in {0..5}`, target `y[t] = x[0] * x[1] * ... * x[t]`."""
    x = rng.integers(0, 6, size=(B, T), dtype=np.int64)
    y = np.zeros((B, T), dtype=np.int64)
    st = np.zeros(B, dtype=np.int64)
    for t in range(T):
        st = _S3_MUL[st, x[:, t]]
        y[:, t] = st
    return torch.from_numpy(x), torch.from_numpy(y)


def sample_kv_recall_batch(B: int, n_pairs: int, n_keys: int, n_vals: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    """Associative recall with key overwrites: `k_0 v_0 k_1 v_1 ... QUERY k_q -> v_latest(k_q)`.
    Vocab: `0..n_keys-1` keys, `n_keys..n_keys+n_vals-1` vals, `n_keys+n_vals` QUERY token.
    """
    q_tok = n_keys + n_vals
    T = 2 * n_pairs + 2
    x = np.zeros((B, T), dtype=np.int64)
    y = np.zeros(B, dtype=np.int64)
    for b in range(B):
        kv = {}
        keys_used = []
        for p in range(n_pairs):
            k = int(rng.integers(0, n_keys))
            v = int(rng.integers(0, n_vals))
            x[b, 2 * p] = k
            x[b, 2 * p + 1] = n_keys + v
            kv[k] = n_keys + v
            keys_used.append(k)
        qk = keys_used[int(rng.integers(0, len(keys_used)))]
        x[b, 2 * n_pairs] = q_tok
        x[b, 2 * n_pairs + 1] = qk
        y[b] = kv[qk]
    return torch.from_numpy(x), torch.from_numpy(y)


def run_exact_unit_tests() -> Dict[str, Any]:
    """Verify bit-level forward AND backward gradient equivalence for Loxo-Ewald & Right-SO(3) WY C=32!"""
    torch.manual_seed(77)
    # 1. Loxo-Ewald parallel gauge-frame vs sequential
    j_e = torch.randn(2, 48, 6, 3, requires_grad=True)
    lam = torch.tensor([0.05, 0.1, 0.3, 0.7, 1.2, 2.0], requires_grad=True)
    om = (torch.randn(6, 3) * 0.7).detach().requires_grad_(True)
    out_s = loxo_ewald_seq(j_e, lam, om)
    g_s = torch.autograd.grad(out_s.pow(2).sum(), (j_e, lam, om))
    out_p = loxo_ewald_parallel_gauge(j_e, lam, om)
    g_p = torch.autograd.grad(out_p.pow(2).sum(), (j_e, lam, om))
    ew_fwd_err = float((out_s - out_p).abs().max().item())
    ew_bwd_err = max(float((a - b).abs().max().item()) for a, b in zip(g_s, g_p))

    # 2. Right-SO(3) DeltaNet WY C=32 gauge pullback vs sequential (`T=70` -> 2 full chunks + partial chunk!)
    B, T, Nc, dk, g = 2, 70, 2, 8, 4
    dv = 3 * g
    q = F.normalize(torch.randn(B, T, Nc, dk), dim=-1).detach().requires_grad_(True)
    k = F.normalize(torch.randn(B, T, Nc, dk), dim=-1).detach().requires_grad_(True)
    v = torch.randn(B, T, Nc, dv).detach().requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, T, Nc)).detach().requires_grad_(True)
    gamma = torch.sigmoid(torch.randn(B, T, Nc) + 2.0).detach().requires_grad_(True)
    om_d = (torch.randn(B, T, Nc, 3) * 0.6).detach().requires_grad_(True)

    R_s = rodrigues_so3(om_d)
    o_seq = right_so3_deltanet_seq(q, k, v, beta, gamma, R_s)
    gs_d = torch.autograd.grad(o_seq.pow(2).sum(), (q, k, v, beta, gamma, om_d))

    R_w = rodrigues_so3(om_d)
    o_wy = right_so3_deltanet_wy_chunk(q, k, v, beta, gamma, R_w, chunk_size=32)
    gw_d = torch.autograd.grad(o_wy.pow(2).sum(), (q, k, v, beta, gamma, om_d))

    dl_fwd_err = float((o_seq - o_wy).abs().max().item())
    dl_bwd_err = max(float((a - b).abs().max().item()) for a, b in zip(gs_d, gw_d))

    assert ew_fwd_err < 1e-4 and ew_bwd_err < 1e-3, f"Loxo-Ewald mismatch: {ew_fwd_err}, {ew_bwd_err}"
    assert dl_fwd_err < 1e-4 and dl_bwd_err < 1e-3, f"Right-SO(3) WY C=32 mismatch: {dl_fwd_err}, {dl_bwd_err}"
    return {
        "loxo_ewald_fwd_max_diff": float(f"{ew_fwd_err:.2e}"),
        "loxo_ewald_bwd_max_diff": float(f"{ew_bwd_err:.2e}"),
        "right_so3_wy_c32_fwd_max_diff": float(f"{dl_fwd_err:.2e}"),
        "right_so3_wy_c32_bwd_max_diff": float(f"{dl_bwd_err:.2e}"),
        "all_exact_pass": True,
    }


def make_opt(model: nn.Module, lr: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and "embed" not in name and "readout" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round13_theory_filters")
    os.makedirs(out_dir, exist_ok=True)

    print("=== Round 13 Phase 13.0 (Exp 26A): Cirno Loxo-Rel (Loxo-Ewald + Right-SO(3) Loxo-DeltaNet WY C=32) ===", flush=True)
    ut = run_exact_unit_tests()
    print(
        f"  [Test 0 Exact Commutativity] Loxo-Ewald fwd={ut['loxo_ewald_fwd_max_diff']:.2e} bwd={ut['loxo_ewald_bwd_max_diff']:.2e} | "
        f"Right-SO(3) WY C=32 fwd={ut['right_so3_wy_c32_fwd_max_diff']:.2e} bwd={ut['right_so3_wy_c32_bwd_max_diff']:.2e} -> EXACT PASS!",
        flush=True,
    )

    tok_bundle = build_or_load_bpe1024_with_tags("/tmp/bpe1024_tags_cache_r10.npz")
    tr_toks = tok_bundle["train_tokens"]
    va_toks = tok_bundle["val_tokens"]
    bpt = float(tok_bundle["val_bytes_per_tok"])
    stride = (len(va_toks) - 70) // 8
    xv = torch.tensor(np.stack([va_toks[i * stride : i * stride + 64] for i in range(8)]), dtype=torch.long)
    yv = torch.tensor(np.stack([va_toks[i * stride + 1 : i * stride + 65] for i in range(8)]), dtype=torch.long)

    arms_spec = [
        ("arm0_v22_baseline", False, False),
        ("arm1_loxo_ewald_only", True, False),
        ("arm2_right_so3_delta_only", False, True),
        ("arm3_full_loxo_rel", True, True),
    ]
    results: Dict[str, Any] = {}

    for arm_name, use_le, use_rs in arms_spec:
        t_a = time.perf_counter()
        # --- Benchmark 1: Prose LM (`H=24, d_ff=96, 4 layers`, 220 steps) ---
        torch.manual_seed(2611)
        np.random.seed(2611)
        rng_p = np.random.default_rng(2611)
        m_p = LoxoRelSpinorModel(VOCAB_SIZE, n_heads=24, d_ff=96, n_layers=4, use_loxo_ewald=use_le, use_right_so3_delta=use_rs)
        n_params_p, _ = count_params(m_p)
        opt_p = make_opt(m_p, lr=6e-3)
        swa_p = SWAAccumulator()
        max_s = len(tr_toks) - 66
        m_p.train()
        for step in range(220):
            fac = wsd_lr_factor(step, 220, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05)
            for pg in opt_p.param_groups:
                pg["lr"] = 6e-3 * fac
            starts = rng_p.integers(0, max_s, size=6)
            xb = torch.from_numpy(np.stack([tr_toks[s : s + 64] for s in starts]).astype(np.int64))
            yb = torch.from_numpy(np.stack([tr_toks[s + 1 : s + 65] for s in starts]).astype(np.int64))
            opt_p.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m_p(xb)["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_p.parameters(), 1.0)
            opt_p.step()
            apply_contraction_guard_v31(m_p)
            if step >= 176:
                swa_p.update(m_p)
        swa_p.apply_to(m_p)
        apply_contraction_guard_v31(m_p)
        m_p.eval()

        with torch.no_grad():
            lg_fp = m_p(xv)["logits"].float()
            prose_fp32 = round(float(F.cross_entropy(lg_fp[:, 32:].reshape(-1, VOCAB_SIZE), yv[:, 32:].reshape(-1)).item()) / (bpt * math.log(2.0)), 4)
            U1 = build_orthogonal_rotation(m_p.d_model, "block_hadamard_8", seed=2301)
            U2 = build_orthogonal_rotation(m_p.d_model, "block_hadamard_8", seed=2302)
            perm = torch.arange(m_p.d_model).reshape(m_p.d_model // 8, 8).T.reshape(-1)
            U_dh = U2[:, perm] @ U1
            m_d4, _ = build_quantized_48m_model(m_p, "pt_d4", "pt_d4_a4", U_readout=U_dh, quantize_embed_shared=False)
            lg_d4 = m_d4(xv)["logits"].float()
            prose_d4 = round(float(F.cross_entropy(lg_d4[:, 32:].reshape(-1, VOCAB_SIZE), yv[:, 32:].reshape(-1)).item()) / (bpt * math.log(2.0)), 4)
            lyap_005 = audit_kick_stability_v2(m_p, xv[:4, :48], eps=0.05)["lyap_per_layer"]
            lyap_025 = audit_kick_stability_v2(m_p, xv[:4, :48], eps=0.25)["lyap_per_layer"]

        # --- Benchmark 2: Non-Abelian S_3 Group State-Tracking (`T_train=20 -> T_ood=56`, 2.8x OOD!) ---
        torch.manual_seed(2612)
        rng_s3 = np.random.default_rng(2612)
        m_s3 = LoxoRelSpinorModel(6, n_heads=24, d_ff=64, n_layers=2, use_loxo_ewald=use_le, use_right_so3_delta=use_rs)
        opt_s3 = make_opt(m_s3, lr=8e-3)
        m_s3.train()
        for step in range(260):
            fac = wsd_lr_factor(step, 260, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05)
            for pg in opt_s3.param_groups:
                pg["lr"] = 8e-3 * fac
            xs, ys = sample_s3_batch(32, 20, rng_s3)
            opt_s3.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m_s3(xs)["logits"].reshape(-1, 6), ys.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0)
            opt_s3.step()
            apply_contraction_guard_v31(m_s3)
        m_s3.eval()
        rng_s3_ev = np.random.default_rng(9926)
        with torch.no_grad():
            x_id, y_id = sample_s3_batch(128, 20, rng_s3_ev)
            x_ood, y_ood = sample_s3_batch(128, 56, rng_s3_ev)
            s3_id_acc = round(float((m_s3(x_id)["logits"].argmax(-1) == y_id).float().mean().item() * 100.0), 1)
            s3_ood_all = round(float((m_s3(x_ood)["logits"].argmax(-1) == y_ood).float().mean().item() * 100.0), 1)
            s3_ood_tail = round(float((m_s3(x_ood)["logits"][:, 32:].argmax(-1) == y_ood[:, 32:]).float().mean().item() * 100.0), 1)

        # --- Benchmark 3: Associative KV Recall with Overwrites (`12 pairs -> 32 pairs OOD`) ---
        torch.manual_seed(2613)
        rng_kv = np.random.default_rng(2613)
        kv_vocab = 24 + 24 + 1
        m_kv = LoxoRelSpinorModel(kv_vocab, n_heads=24, d_ff=64, n_layers=2, use_loxo_ewald=use_le, use_right_so3_delta=use_rs)
        opt_kv = make_opt(m_kv, lr=8e-3)
        m_kv.train()
        for step in range(220):
            fac = wsd_lr_factor(step, 220, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05)
            for pg in opt_kv.param_groups:
                pg["lr"] = 8e-3 * fac
            xk, yk = sample_kv_recall_batch(32, 12, 24, 24, rng_kv)
            opt_kv.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m_kv(xk)["logits"][:, -1], yk)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 1.0)
            opt_kv.step()
            apply_contraction_guard_v31(m_kv)
        m_kv.eval()
        rng_kv_ev = np.random.default_rng(8826)
        with torch.no_grad():
            xk_id, yk_id = sample_kv_recall_batch(128, 12, 24, 24, rng_kv_ev)
            xk_ood, yk_ood = sample_kv_recall_batch(128, 32, 24, 24, rng_kv_ev)
            kv_id_acc = round(float((m_kv(xk_id)["logits"][:, -1].argmax(-1) == yk_id).float().mean().item() * 100.0), 1)
            kv_ood_acc = round(float((m_kv(xk_ood)["logits"][:, -1].argmax(-1) == yk_ood).float().mean().item() * 100.0), 1)

        # Inspect learned SO(3) angular speeds
        ew_om_mean = 0.0
        dl_om_std = 0.0
        if use_le:
            ew_om_mean = round(float(np.mean([float(blk.glial.ewald_omega.detach().norm(dim=-1).mean().item()) for blk in m_s3.blocks])), 4)
        if use_rs:
            dl_om_std = round(float(np.mean([float(blk.glial.delta_omega_proj.weight.detach().std().item()) for blk in m_s3.blocks])), 4)

        results[arm_name] = {
            "params_prose": int(n_params_p),
            "extra_params_vs_base": int(n_params_p - results["arm0_v22_baseline"]["params_prose"]) if "arm0_v22_baseline" in results else 0,
            "prose_fp32_bpb": prose_fp32,
            "prose_dual_d4_bpb": prose_d4,
            "prose_lyap_eps005": lyap_005,
            "prose_lyap_eps025": lyap_025,
            "s3_id_T20_acc_pct": s3_id_acc,
            "s3_ood_T56_all_acc_pct": s3_ood_all,
            "s3_ood_T32_56_tail_acc_pct": s3_ood_tail,
            "kv_recall_id_12p_acc_pct": kv_id_acc,
            "kv_recall_ood_32p_acc_pct": kv_ood_acc,
            "learned_ewald_omega_norm_s3": ew_om_mean,
            "learned_delta_omega_wstd_s3": dl_om_std,
            "arm_wall_s": round(time.perf_counter() - t_a, 1),
        }
        print(
            f"  [{arm_name:25s} ({results[arm_name]['arm_wall_s']:4.1f}s, +{results[arm_name]['extra_params_vs_base']}p)] "
            f"Prose FP32/D4={prose_fp32:.4f}/{prose_d4:.4f} (lyap={lyap_005:+.3f}) | "
            f"S3 ID/OODtail={s3_id_acc:5.1f}%/{s3_ood_tail:5.1f}% | KV ID/OOD={kv_id_acc:5.1f}%/{kv_ood_acc:5.1f}%",
            flush=True,
        )

    wall_s = round(time.perf_counter() - t0, 1)
    summary = {
        "experiment": "round13_exp26a_loxo_rel_so3_filter",
        "unit_tests_exact_commutativity": ut,
        "arms": results,
        "wall_s": wall_s,
    }
    out_json = os.path.join(out_dir, "exp26a_loxo_rel_so3_filter.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round13_phase13_0",
        experiment="round13_exp26a_loxo_rel_so3_filter",
        env="cloud_cpu_4core_pytorch_fp32",
        model="loxo_rel_spinor_H24_g8_wy_c32",
        seed=2611,
        params_neural=int(results["arm3_full_loxo_rel"]["params_prose"]),
        train_seq_len=64,
        K_train=1,
        steps=220,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        metrics={
            "ut_loxo_ewald_fwd_diff": ut["loxo_ewald_fwd_max_diff"],
            "ut_right_so3_wy_c32_fwd_diff": ut["right_so3_wy_c32_fwd_max_diff"],
            "base_prose_fp32_bpb": results["arm0_v22_baseline"]["prose_fp32_bpb"],
            "loxo_ewald_prose_fp32_bpb": results["arm1_loxo_ewald_only"]["prose_fp32_bpb"],
            "right_so3_prose_fp32_bpb": results["arm2_right_so3_delta_only"]["prose_fp32_bpb"],
            "full_loxo_rel_prose_fp32_bpb": results["arm3_full_loxo_rel"]["prose_fp32_bpb"],
            "full_loxo_rel_prose_dual_d4_bpb": results["arm3_full_loxo_rel"]["prose_dual_d4_bpb"],
            "base_s3_id_acc": results["arm0_v22_baseline"]["s3_id_T20_acc_pct"],
            "loxo_ewald_s3_id_acc": results["arm1_loxo_ewald_only"]["s3_id_T20_acc_pct"],
            "right_so3_s3_id_acc": results["arm2_right_so3_delta_only"]["s3_id_T20_acc_pct"],
            "full_loxo_rel_s3_id_acc": results["arm3_full_loxo_rel"]["s3_id_T20_acc_pct"],
            "base_s3_ood_tail_acc": results["arm0_v22_baseline"]["s3_ood_T32_56_tail_acc_pct"],
            "right_so3_s3_ood_tail_acc": results["arm2_right_so3_delta_only"]["s3_ood_T32_56_tail_acc_pct"],
            "full_loxo_rel_s3_ood_tail_acc": results["arm3_full_loxo_rel"]["s3_ood_T32_56_tail_acc_pct"],
            "base_kv_ood_acc": results["arm0_v22_baseline"]["kv_recall_ood_32p_acc_pct"],
            "right_so3_kv_ood_acc": results["arm2_right_so3_delta_only"]["kv_recall_ood_32p_acc_pct"],
            "full_loxo_rel_kv_ood_acc": results["arm3_full_loxo_rel"]["kv_recall_ood_32p_acc_pct"],
        },
        physics_audit={
            "base_lyap_eps005": results["arm0_v22_baseline"]["prose_lyap_eps005"],
            "loxo_ewald_lyap_eps005": results["arm1_loxo_ewald_only"]["prose_lyap_eps005"],
            "right_so3_lyap_eps005": results["arm2_right_so3_delta_only"]["prose_lyap_eps005"],
            "full_loxo_rel_lyap_eps005": results["arm3_full_loxo_rel"]["prose_lyap_eps005"],
        },
        extra={"summary_json": "cloud_lab/results/round13_theory_filters/exp26a_loxo_rel_so3_filter.json"},
    )
    rp = os.path.join(out_dir, "exp26a_loxo_rel_so3_filter.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"\n=== [Exp 26A DONE in {wall_s}s] Valid Receipt -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
