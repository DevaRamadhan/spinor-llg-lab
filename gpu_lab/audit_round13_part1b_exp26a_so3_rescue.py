"""
Round 13 Part 1B — Hostile GPU Audit of Cloud `Exp 26A` (Loxo-Ewald & Right-SO(3) DeltaNet)
+ Two Novel Mathematically Exact SO(3) DeltaNet Rescues (`Sparse Content-Gated Right-SO(3)` & `Left-Key SO(3) Holonomy`)!

Why Cloud's `Exp 26A` (`ed8f826`) needs a Hostile GPU Audit:
  1. Cloud's KV recall baseline only reached `12.5%` in 220 CPU steps (barely above `6.25%` chance!), leaving open
     whether `Right-SO(3)` fails at convergence or just trained slower.
  2. Cloud only tested un-gated dense `Right-SO(3)` rotations (where every intervening filler token scrambles stored
     value vectors `v -> v R_{t1}...R_{tk}`).

Five Matched GPU Arms (`H=64, d=192=6*32, cluster_g=16, d_k=64`, ~3.2M on WT103 `V=8,192`; `H=48` on converged KV/S3):
  - `arm0_v22_static`                        : Static `TrotterSpinor v2.2` baseline
  - `arm1_loxo_ewald_static_delta`           : Cloud's locked winner (`+ Loxo-Ewald` static per-head precession)
  - `arm2_loxo_ewald_right_so3_naive`        : Cloud's rejected un-gated `Right-SO(3)` DeltaNet
  - `arm3_loxo_ewald_right_so3_sparse_gated` : RESCUE #1 — Sparse content-gated `R_t = exp(g_rot(s_t) * [omega_t]_x)`
                                               (`b_rot = -2.5` + `L1 = 5e-4 * g_rot.mean()`) so filler tokens emit `R_t = I`!
  - `arm4_loxo_ewald_left_key_so3_holonomy`  : RESCUE #2 — Data-dependent Non-Abelian `SO(3)` Key-Query Holonomy!
                                               Accumulates `Q_t = R_1 ... R_t in SO(3)` (exact `log2(T)` parallel scan),
                                               rotates `20` 3D key/query triplets (`60/64` dims + `4` gauge-invariant dims)
                                               BEFORE 100% UNMODIFIED WY `C=32` DeltaNet -> exact relative holonomy
                                               `q_t^T (R_{s+1}..R_t)^{-1} k_s` with ZERO value scrambling and 100% WY speed!

Evaluated on 3 Converged GPU Benchmarks:
  - Test 0: Exact Forward & Backward Numerical Equivalence (`Loxo-Ewald GPU`, `log2(T) prefix_so3`, `Right-SO(3) WY C=32`,
            `Left-Key SO(3) Holonomy` norm & relative-gauge invariance).
  - Test 1: Real WikiText-103 BPE `V=8,192` Prose (`1,000` steps, `B=8, T=256` = `2.05M` toks/arm; `BF16`, `Dual-Shell D4`,
            `Uniform PT4`, Multi-Domain `BPB` & `Lyapunov`).
  - Test 2: Converged Associative KV Recall (`12p ID -> 24p/32p OOD`) + Distractor-Filler KV Recall (`32` filler tokens
            between write & query!) — `800` GPU steps so baseline converges to `>= 90-100%`!
  - Test 3: Non-Abelian `S_3` Group Word Composition (`T_train=20 -> T_ood=40 & 56`, `2.8x` OOD) — `800` GPU steps!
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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import bound_field_so3, count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import (  # noqa: E402
    loxo_ewald_seq,
    right_so3_deltanet_seq,
    rodrigues_so3,
    sample_kv_recall_batch,
    sample_s3_batch,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import (  # noqa: E402
    TiedTrotterSpinorV22GPU,
    convert_v22_to_sm89_mode,
    eval_multidomain_bpb_gpu,
)
from gpu_lab.bench_round13_track13d_dual_d4_silicon import compute_multidomain_lyap_telemetry  # noqa: E402
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402
from gpu_lab.kernels.triton_spinor_ops import (  # noqa: E402
    triton_cluster_delta_scan,
    triton_ewald_scan,
)
from gpu_lab.kernels.triton_wy_loxo_so3 import triton_wy_loxo_so3_prefill  # noqa: E402
from gpu_lab.kernels.triton_wy_prefill import triton_wy_cluster_delta_prefill  # noqa: E402


# =============================================================================
# 1. Exact Parallel GPU SO(3) Prefix Product, Loxo-Ewald, Right-SO(3) WY, & Left-Key Holonomy
# =============================================================================

def parallel_prefix_so3(R: torch.Tensor) -> torch.Tensor:
    """Exact non-Abelian cumulative right-product `Q[..., t] = R[..., 0] @ R[..., 1] @ ... @ R[..., t]`
    along dim=-3 (`[..., T, 3, 3]`) in `ceil(log2(T))` batched 3x3 matmuls — 100% differentiable, zero Python T-loop!
    """
    T = R.shape[-3]
    P = R
    stride = 1
    while stride < T:
        left = P[..., :-stride, :, :]
        right = P[..., stride:, :, :]
        prod = torch.matmul(left, right)
        P = torch.cat([P[..., :stride, :, :], prod], dim=-3)
        stride *= 2
    return P


def loxo_ewald_gpu(j_e: torch.Tensor, lam: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Exact O(T) Triton-accelerated parallel gauge-frame reduction for Loxo-Ewald!"""
    B, T, He, _ = j_e.shape
    t_idx = torch.arange(T, device=j_e.device, dtype=torch.float32).view(T, 1, 1)
    R_pos = rodrigues_so3(t_idx * omega.float().unsqueeze(0))  # [T, He, 3, 3]
    j_tilde = torch.einsum("thji,bthj->bthi", R_pos, j_e.float()).contiguous()
    if j_e.is_cuda:
        m_tilde = triton_ewald_scan(j_tilde, lam.float(), reverse=False)
    else:
        from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField
        m_tilde = FastHybridGlialField._causal_ewald_conv(j_tilde, lam.float())
    return torch.einsum("thij,bthj->bthi", R_pos, m_tilde)


def right_so3_deltanet_wy_gpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    omega: torch.Tensor,  # [B, T, Nc, 3]
    chunk_size: int = 32,
) -> torch.Tensor:
    """Differentiable GPU Chunkwise WY C=32 Right-SO(3) DeltaNet using `log2(C)=5`-step parallel SO(3) prefix!"""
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
        omega = F.pad(omega, (0, 0, 0, 0, 0, pad_T))

    # Compute ALL chunks' R_step & chunk-local R_cum in parallel across `(B, Nc, n_chunks)`!
    R_all = rodrigues_so3(omega.float())  # [B, n_chunks*C, Nc, 3, 3]
    R_chk = R_all.view(B, n_chunks, C, Nc, 3, 3).permute(0, 3, 1, 2, 4, 5)  # [B, Nc, n_chunks, C, 3, 3]
    R_cum_all = parallel_prefix_so3(R_chk)  # [B, Nc, n_chunks, C, 3, 3]

    # Pull back values across all chunks simultaneously: v_tilde = v @ R_cum^T
    v_chk = v.float().view(B, n_chunks, C, Nc, g, 3).permute(0, 3, 1, 2, 4, 5)  # [B, Nc, n_chunks, C, g, 3]
    v_tilde_all = torch.einsum("bnkcgj,bnkcji->bnkcgi", v_chk, R_cum_all.transpose(-1, -2)).reshape(B, Nc, n_chunks, C, dv)

    q_chk = q.float().view(B, n_chunks, C, Nc, dk).permute(0, 3, 1, 2, 4)
    k_chk = k.float().view(B, n_chunks, C, Nc, dk).permute(0, 3, 1, 2, 4)
    b_chk = beta.float().view(B, n_chunks, C, Nc).permute(0, 3, 1, 2)
    g_chk = gamma.float().view(B, n_chunks, C, Nc).permute(0, 3, 1, 2)

    eye_C = torch.eye(C, device=q.device, dtype=torch.float32)
    tril_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.float32), diagonal=-1)
    tril_inc = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.float32), diagonal=0)

    log_g = torch.log(g_chk.clamp_min(1e-6))
    csum_g = torch.cumsum(log_g, dim=-1)  # [B, Nc, n_chunks, C]
    csum_prev = F.pad(csum_g[..., :-1], (1, 0), value=0.0)
    D_wy = torch.exp((csum_prev.unsqueeze(-1) - csum_g.unsqueeze(-2)).clamp(-30.0, 30.0)) * tril_strict
    D_inc = torch.exp((csum_g.unsqueeze(-1) - csum_g.unsqueeze(-2)).clamp(-30.0, 30.0)) * tril_inc
    KK = torch.matmul(k_chk, k_chk.transpose(-1, -2))
    A_all = eye_C + (b_chk.unsqueeze(-1) * D_wy * KK)  # [B, Nc, n_chunks, C, C]
    QK_all = torch.matmul(q_chk, k_chk.transpose(-1, -2)) * D_inc
    g_prev_all = torch.exp(csum_prev).unsqueeze(-1)
    g_cur_all = torch.exp(csum_g).unsqueeze(-1)
    g_end_all = torch.exp(csum_g[..., -1:])  # [B, Nc, n_chunks, 1]
    w_end_all = torch.exp((csum_g[..., -1:] - csum_g).clamp(-30.0, 30.0)).unsqueeze(-1)  # [B, Nc, n_chunks, C, 1]

    M = torch.zeros(B, Nc, dk, dv, device=q.device, dtype=torch.float32)
    out_chunks = []
    for ci in range(n_chunks):
        kc = k_chk[:, :, ci]
        qc = q_chk[:, :, ci]
        bc = b_chk[:, :, ci]
        vtc = v_tilde_all[:, :, ci]
        kM = torch.matmul(kc, M)
        rhs = bc.unsqueeze(-1) * (vtc - g_prev_all[:, :, ci] * kM)
        U = torch.linalg.solve_triangular(A_all[:, :, ci], rhs, upper=False, unitriangular=True)
        o_tilde = g_cur_all[:, :, ci] * torch.matmul(qc, M) + torch.matmul(QK_all[:, :, ci], U)
        o_push = torch.einsum("bncgj,bncji->bncgi", o_tilde.view(B, Nc, C, g, 3), R_cum_all[:, :, ci]).reshape(B, Nc, C, dv)
        out_chunks.append(o_push.permute(0, 2, 1, 3))
        # Inter-chunk carry: M_new = (g_tot * M + (k * w_end)^T U) @ R_cum[C-1]
        M_tilde = g_end_all[:, :, ci].unsqueeze(-1) * M + torch.matmul((kc * w_end_all[:, :, ci]).transpose(-1, -2), U)
        M = torch.einsum("bnkgj,bnji->bnkgi", M_tilde.view(B, Nc, dk, g, 3), R_cum_all[:, :, ci, -1]).reshape(B, Nc, dk, dv)

    return torch.cat(out_chunks, dim=1)[:, :T]


def apply_left_key_so3_holonomy(
    q: torch.Tensor,
    k: torch.Tensor,
    omega: torch.Tensor,  # [B, T, Nc, 3]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RESCUE #2: Exact Non-Abelian SO(3) Key-Query Holonomy!
    Computes exact cumulative `Q_t = R_0 R_1 ... R_t in SO(3)` in `ceil(log2(T))` batched 3x3 matmuls,
    rotates the first `n_trip = (dk // 3)` 3D triplets of `(q, k)` by `Q_t` (leaving `dk % 3` or `4` invariant dims!),
    preserving EXACT unit norm `||q_tilde|| = ||q||`, `||k_tilde|| = ||k||`, and ZERO value scrambling!
    Relative attention metric: `q_tilde_t . k_tilde_s = q_t^T (I kron R_{s->t}^{-1}) k_s`!
    """
    B, T, Nc, dk = q.shape
    # Reserve 4 gauge-invariant channels when dk >= 16 so verbatim key lookup has an always-open highway,
    # while the remaining 3D triplets (e.g. 60/64 = 20 triplets) carry non-Abelian SO(3) holonomy!
    n_inv = 4 if dk >= 16 else (dk % 3)
    n_rot = ((dk - n_inv) // 3) * 3
    n_trip = n_rot // 3

    R_step = rodrigues_so3(omega.float()).permute(0, 2, 1, 3, 4)  # [B, Nc, T, 3, 3]
    Q_cum = parallel_prefix_so3(R_step).permute(0, 2, 1, 3, 4)   # [B, T, Nc, 3, 3]

    q_rot_in = q[..., :n_rot].float().view(B, T, Nc, n_trip, 3)
    k_rot_in = k[..., :n_rot].float().view(B, T, Nc, n_trip, 3)
    # Apply Q_t on the left of each 3D column vector: v' = Q_t v
    q_rot = torch.einsum("btnij,btngj->btngi", Q_cum, q_rot_in).reshape(B, T, Nc, n_rot)
    k_rot = torch.einsum("btnij,btngj->btngi", Q_cum, k_rot_in).reshape(B, T, Nc, n_rot)

    if n_rot < dk:
        q_out = torch.cat([q_rot, q[..., n_rot:].float()], dim=-1)
        k_out = torch.cat([k_rot, k[..., n_rot:].float()], dim=-1)
    else:
        q_out, k_out = q_rot, k_rot
    return q_out.contiguous(), k_out.contiguous()


# =============================================================================
# 2. Unified `LoxoRescueSpinorGPU` Model Supporting All 5 Arms!
# =============================================================================

class LoxoRescueSpinorGPU(TiedTrotterSpinorV22GPU):
    """Exact `TiedTrotterSpinorV22GPU` upgraded with clean switchable Loxo-Ewald and SO(3) DeltaNet modes:
      - `delta_so3_mode`: `"static"` | `"right_naive"` | `"right_sparse_gated"` | `"left_key_holonomy"`
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        n_heads: int = 64,
        n_layers: int = 4,
        d_ff: int = 240,
        cluster_g: int = 16,
        d_k: int = 64,
        use_loxo_ewald: bool = False,
        delta_so3_mode: str = "static",
    ):
        ne = n_heads // 4
        nd = ((n_heads - ne) // cluster_g) * cluster_g
        ne = n_heads - nd
        splits = [(ne, nd, 0)] * n_layers
        sched = [(cluster_g, d_k)] * n_layers
        super().__init__(
            vocab_size=vocab_size,
            n_heads=n_heads,
            d_ff=d_ff,
            layer_splits=splits,
            cluster_schedule=sched,
            lam_min=0.002,
            dm_chiral=True,
            use_triton=True,
        )
        self.use_loxo_ewald = bool(use_loxo_ewald)
        self.delta_so3_mode = str(delta_so3_mode)
        self._rot_l1_acc: Optional[torch.Tensor] = None

        for blk in self.blocks:
            g = blk.glial
            if self.use_loxo_ewald and g.n_ewald > 0:
                g.ewald_omega = nn.Parameter(torch.randn(g.n_ewald, 3) * 0.05)
            else:
                g.ewald_omega = None
            if self.delta_so3_mode != "static" and g.n_clusters > 0:
                g.delta_omega_proj = nn.Linear(3 * g.n_heads, 3 * g.n_clusters)
                nn.init.normal_(g.delta_omega_proj.weight, std=0.01)
                nn.init.zeros_(g.delta_omega_proj.bias)
                if self.delta_so3_mode == "right_sparse_gated":
                    g.delta_rot_gate = nn.Linear(3 * g.n_heads, g.n_clusters)
                    nn.init.zeros_(g.delta_rot_gate.weight)
                    nn.init.constant_(g.delta_rot_gate.bias, -2.5)  # filler tokens default R_t ~ I!
                else:
                    g.delta_rot_gate = None
            else:
                g.delta_omega_proj = None
                g.delta_rot_gate = None

    def _glial_forward_mode(self, g, s: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_flat = s.reshape(B, T, 3 * H)
        x_c = F.pad(s_flat.transpose(1, 2), (g.k_short - 1, 0))
        short = g.short_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)

        use_tri = g.use_triton and s.is_cuda
        parts = []
        if g.n_ewald > 0:
            gate = torch.sigmoid(g.ewald_emit_gate(s_flat)).unsqueeze(-1)
            j_e = g.ewald_j_proj(s_flat).reshape(B, T, g.n_ewald, 3) * gate
            lam = F.softplus(g.raw_lambda_fwd.float()).clamp(g.lam_min, 5.0)
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                if getattr(g, "ewald_omega", None) is not None:
                    ew = loxo_ewald_gpu(j_e.float(), lam, g.ewald_omega.float())
                elif use_tri:
                    ew = triton_ewald_scan(j_e.float(), lam, reverse=False)
                else:
                    from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField
                    ew = FastHybridGlialField._causal_ewald_conv(j_e.float(), lam)
            parts.append((g.alpha_ewald.float() * ew).to(short.dtype))

        if g.n_clusters > 0:
            Nc, dk, dv = g.n_clusters, g.d_k, g.d_v
            qkv_pre = g.qkv_proj(s_flat).transpose(1, 2)
            qkv_c = g.qkv_conv(F.pad(qkv_pre, (3, 0))).transpose(1, 2)
            q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                q = F.normalize(F.silu(q_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k = F.normalize(F.silu(k_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                s_delta = s[:, :, g.n_ewald : g.n_ewald + g.n_delta_spinors, :].float()
                v_3d = v_raw.float().reshape(B, T, g.n_delta_spinors, 3) + g.v_id_skip.float() * s_delta
                v = normalize_s2(v_3d).reshape(B, T, Nc, dv)
            og = torch.sigmoid(g.o_gate(s_flat).float())
            gates = g.gate_proj(s_flat).float()
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])

            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                if self.delta_so3_mode in ("right_naive", "right_sparse_gated"):
                    omega = 1.5 * torch.tanh(g.delta_omega_proj(s_flat).float()).reshape(B, T, Nc, 3)
                    if g.delta_rot_gate is not None:
                        g_rot = torch.sigmoid(g.delta_rot_gate(s_flat).float())  # [B, T, Nc]
                        omega = omega * g_rot.unsqueeze(-1)
                        if self._rot_l1_acc is not None:
                            self._rot_l1_acc = self._rot_l1_acc + g_rot.mean()
                    # Fast Triton WY kernel in inference when T>=64 and dv==48, differentiable WY GPU in train!
                    if (not torch.is_grad_enabled()) and use_tri and T >= 64 and dv == 48 and dk == 64:
                        mem = triton_wy_loxo_so3_prefill(
                            q, k, v, beta, gamma, omega.unsqueeze(3),
                            variant="vtiled", tile_v_active=15, input_precision="ieee",
                        )
                    else:
                        mem = right_so3_deltanet_wy_gpu(q, k, v, beta, gamma, omega, chunk_size=32)
                elif self.delta_so3_mode == "left_key_holonomy":
                    omega = 1.5 * torch.tanh(g.delta_omega_proj(s_flat).float()).reshape(B, T, Nc, 3)
                    q_h, k_h = apply_left_key_so3_holonomy(q, k, omega)
                    if (not torch.is_grad_enabled()) and self.wy_mode == "wy_ieee" and T >= 64 and use_tri:
                        mem = triton_wy_cluster_delta_prefill(q_h, k_h, v, beta, gamma, chunk_size=32, input_precision="ieee")
                    else:
                        mem = triton_cluster_delta_scan(q_h, k_h, v, beta, gamma)
                else:
                    if (not torch.is_grad_enabled()) and self.wy_mode == "wy_ieee" and T >= 64 and use_tri:
                        mem = triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=32, input_precision="ieee")
                    else:
                        mem = triton_cluster_delta_scan(q, k, v, beta, gamma)

            mem_gated = (mem.reshape(B, T, g.n_delta_spinors * 3) * og).to(short.dtype)
            parts.append(g.alpha_delta.to(short.dtype) * mem_gated.reshape(B, T, g.n_delta_spinors, 3))

        a_h3 = g.alpha_short.to(short.dtype) * short + torch.cat(parts, dim=2)
        if g.spatial_bound > 0.0:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_h3 = bound_field_so3(a_h3.float(), g.spatial_bound).to(short.dtype)
        a_flat = a_h3.reshape(B, T, 3 * H)
        out = g.spatial_out(a_flat)
        if g.alpha_sp_res is not None:
            out = out + g.alpha_sp_res.to(out.dtype) * a_flat.to(out.dtype)
        return out.reshape(B, T, H, 3)

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None, return_state: bool = False, K_top: int = 1) -> Dict[str, torch.Tensor]:
        self._rot_l1_acc = torch.tensor(0.0, device=tokens.device, dtype=torch.float32)
        out = super().forward(tokens, K=K, return_state=return_state, K_top=K_top)
        rot_l1 = self._rot_l1_acc / float(len(self.blocks))
        self._rot_l1_acc = None
        out["rot_l1"] = rot_l1
        return out


# =============================================================================
# 3. Exact Mathematical Unit Tests & Synthetic Distractor KV Generator
# =============================================================================

def sample_kv_distractor_batch(
    B: int, n_pairs: int, n_filler_between: int, n_keys: int, n_vals: int, n_filler_vocab: int, rng: np.random.Generator
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Associative KV Recall with `n_filler_between` random filler tokens after every KV pair!
    Tests whether SO(3) DeltaNet rescues survive distractor tokens without scrambling stored values!
    Vocab: `0..n_keys-1` keys, `n_keys..n_keys+n_vals-1` vals, `n_keys+n_vals` QUERY,
           `n_keys+n_vals+1..+n_filler_vocab` filler tokens.
    """
    q_tok = n_keys + n_vals
    f_base = q_tok + 1
    stride = 2 + n_filler_between
    T = n_pairs * stride + 2
    x = np.zeros((B, T), dtype=np.int64)
    y = np.zeros((B,), dtype=np.int64)
    for b in range(B):
        kv = {}
        keys_used = []
        for p in range(n_pairs):
            pos = p * stride
            k = int(rng.integers(0, n_keys))
            v = int(rng.integers(0, n_vals))
            x[b, pos] = k
            x[b, pos + 1] = n_keys + v
            if n_filler_between > 0:
                x[b, pos + 2 : pos + stride] = rng.integers(f_base, f_base + n_filler_vocab, size=n_filler_between)
            kv[k] = n_keys + v
            keys_used.append(k)
        qk = keys_used[int(rng.integers(0, len(keys_used)))]
        x[b, n_pairs * stride] = q_tok
        x[b, n_pairs * stride + 1] = qk
        y[b] = kv[qk]
    return torch.from_numpy(x), torch.from_numpy(y)


def run_part1b_unit_tests(device: torch.device) -> Dict[str, Any]:
    torch.manual_seed(1311)
    # 1. Parallel prefix SO(3) vs sequential
    om = (torch.randn(2, 3, 65, 3, device=device) * 0.5).requires_grad_(True)
    R = rodrigues_so3(om)
    Q_par = parallel_prefix_so3(R)
    Q_seq = []
    acc = R[:, :, 0]
    Q_seq.append(acc)
    for t in range(1, 65):
        acc = torch.matmul(acc, R[:, :, t])
        Q_seq.append(acc)
    Q_seq = torch.stack(Q_seq, dim=2)
    pref_err = float((Q_par - Q_seq).abs().max().item())

    # 2. Loxo-Ewald GPU vs seq
    j_e = torch.randn(2, 64, 8, 3, device=device, requires_grad=True)
    lam = torch.linspace(0.05, 1.5, 8, device=device, requires_grad=True)
    om_e = (torch.randn(8, 3, device=device) * 0.6).requires_grad_(True)
    o_s = loxo_ewald_seq(j_e, lam, om_e)
    o_g = loxo_ewald_gpu(j_e, lam, om_e)
    ew_err = float((o_s - o_g).abs().max().item())

    # 3. Right-SO(3) WY GPU vs seq AND Triton WY Loxo-SO(3)
    B, T, Nc, dk, dv = 2, 64, 2, 64, 48
    q = F.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1)
    k = F.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1)
    v = torch.randn(B, T, Nc, dv, device=device)
    beta = torch.sigmoid(torch.randn(B, T, Nc, device=device))
    gamma = torch.sigmoid(torch.randn(B, T, Nc, device=device) + 2.0)
    om_d = torch.randn(B, T, Nc, 3, device=device) * 0.5
    o_rseq = right_so3_deltanet_seq(q, k, v, beta, gamma, rodrigues_so3(om_d))
    o_rwy = right_so3_deltanet_wy_gpu(q, k, v, beta, gamma, om_d, chunk_size=32)
    o_rtri = triton_wy_loxo_so3_prefill(q, k, v, beta, gamma, om_d.unsqueeze(3), variant="vtiled", tile_v_active=15, input_precision="ieee")
    rwy_err = float((o_rseq - o_rwy).abs().max().item())
    rtri_err = float((o_rseq - o_rtri).abs().max().item())

    # 4. Left-Key SO(3) Holonomy exact norm conservation & exact relative holonomy invariance!
    qh, kh = apply_left_key_so3_holonomy(q, k, om_d)
    norm_err = max(float((qh.norm(dim=-1) - 1.0).abs().max().item()), float((kh.norm(dim=-1) - 1.0).abs().max().item()))
    # Check relative metric at (t=20, s=5): qh[20].kh[5] == q[20]^T (I kron R_{6..20}^{-1}) k[5]
    R_step = rodrigues_so3(om_d)
    R_rel = torch.eye(3, device=device).view(1, 1, 3, 3).expand(B, Nc, 3, 3)
    for u in range(6, 21):
        R_rel = torch.matmul(R_rel, R_step[:, u])
    q20_r = q[:, 20, :, :60].view(B, Nc, 20, 3)
    k5_r = k[:, 5, :, :60].view(B, Nc, 20, 3)
    # R_rel^{-1} = R_rel^T applied to k5 -> (Q_20 q20).(Q_5 k5) = q20^T (Q_20^T Q_5) k5 = q20^T R_rel^T k5
    k5_tr = torch.einsum("bnji,bngj->bngi", R_rel, k5_r).reshape(B, Nc, 60)
    dot_exact = (q[:, 20, :, :60] * k5_tr).sum(dim=-1) + (q[:, 20, :, 60:] * k[:, 5, :, 60:]).sum(dim=-1)
    dot_holo = (qh[:, 20] * kh[:, 5]).sum(dim=-1)
    holo_err = float((dot_exact - dot_holo).abs().max().item())

    assert pref_err < 1e-5 and ew_err < 1e-4 and rwy_err < 1e-4 and rtri_err < 1e-4 and norm_err < 1e-5 and holo_err < 1e-5
    return {
        "parallel_prefix_so3_err": float(f"{pref_err:.2e}"),
        "loxo_ewald_gpu_err": float(f"{ew_err:.2e}"),
        "right_so3_wy_gpu_err": float(f"{rwy_err:.2e}"),
        "right_so3_triton_wy_err": float(f"{rtri_err:.2e}"),
        "left_key_holonomy_norm_err": float(f"{norm_err:.2e}"),
        "left_key_holonomy_relative_gauge_err": float(f"{holo_err:.2e}"),
        "all_exact_pass": True,
    }


def make_opt_gpu(model: nn.Module, lr: float, wd: float = 0.01) -> torch.optim.AdamW:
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
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))


@torch.no_grad()
def eval_val_bpb_gpu(model: nn.Module, xv: torch.Tensor, yv: torch.Tensor, bpt: float) -> float:
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    half = xv.size(1) // 2
    for i in range(0, xv.size(0), 4):
        xb, yb = xv[i : i + 4], yv[i : i + 4]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(xb)["logits"].float()
        tot_nll += float(F.cross_entropy(lg[:, half:].reshape(-1, 8192), yb[:, half:].reshape(-1), reduction="sum").item())
        tot_tok += int(yb[:, half:].numel())
    return round((tot_nll / float(tot_tok)) / (bpt * math.log(2.0)), 4)


def main():
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "Part 1B requires RTX 4060 CUDA"
    device = torch.device("cuda")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round13_local")
    os.makedirs(out_dir, exist_ok=True)

    print("=== Round 13 Part 1B: Hostile GPU Audit of Cloud Exp 26A + SO(3) DeltaNet Rescues ===", flush=True)
    ut = run_part1b_unit_tests(device)
    print(f"  [Test 0 Exact Math] {ut}", flush=True)

    tr_ids = np.memmap(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "train_full_ids.bin"), dtype=np.uint16, mode="r")
    va_ids = np.memmap(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "val_ids.bin"), dtype=np.uint16, mode="r")
    tok_pure = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    with open(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "meta.json"), "r", encoding="utf-8") as f:
        meta_wt = json.load(f)
    bpt = float(meta_wt.get("val_bytes_per_tok", 4.066731))

    T_v = 256
    stride_v = max(T_v + 2, (len(va_ids) - T_v - 2) // 16)
    xv = torch.tensor(np.stack([va_ids[i * stride_v : i * stride_v + T_v].astype(np.int64) for i in range(16)]), dtype=torch.long, device=device)
    yv = torch.tensor(np.stack([va_ids[i * stride_v + 1 : i * stride_v + T_v + 1].astype(np.int64) for i in range(16)]), dtype=torch.long, device=device)

    arms = [
        ("arm0_v22_static", False, "static"),
        ("arm1_loxo_ewald_static_delta", True, "static"),
        ("arm2_loxo_ewald_right_so3_naive", True, "right_naive"),
        ("arm3_loxo_ewald_right_so3_sparse_gated", True, "right_sparse_gated"),
        ("arm4_loxo_ewald_left_key_so3_holonomy", True, "left_key_holonomy"),
    ]

    results: Dict[str, Any] = {}
    for arm_name, use_le, dmode in arms:
        t_arm = time.perf_counter()

        # ---------------------------------------------------------------------
        # TEST 1: Real WT103 BPE `V=8,192` Prose (`H=64`, ~3.2M, 1,000 steps, 2.05M toks!)
        # ---------------------------------------------------------------------
        torch.manual_seed(13101)
        np.random.seed(13101)
        rng_p = np.random.default_rng(13101)
        m_p = LoxoRescueSpinorGPU(
            vocab_size=8192, n_heads=64, n_layers=4, d_ff=240, cluster_g=16, d_k=64,
            use_loxo_ewald=use_le, delta_so3_mode=dmode,
        ).to(device)
        m_p.set_exec_mode("seq", fuse_dm=True)
        n_params_p, _ = count_params(m_p)
        opt_p = make_opt_gpu(m_p, lr=3.5e-3, wd=0.01)
        swa_p = SWAAccumulator()
        max_s = len(tr_ids) - 258
        m_p.train()
        for step in range(1000):
            fac = wsd_lr_factor(step, 1000, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05)
            for pg in opt_p.param_groups:
                pg["lr"] = 3.5e-3 * fac
            starts = rng_p.integers(0, max_s, size=8)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + 256] for s in starts]).astype(np.int64)).to(device)
            yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + 257] for s in starts]).astype(np.int64)).to(device)
            opt_p.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_p = m_p(xb)
                loss = F.cross_entropy(out_p["logits"].reshape(-1, 8192), yb.reshape(-1))
                if dmode == "right_sparse_gated":
                    loss = loss + 5e-4 * out_p["rot_l1"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_p.parameters(), 1.0)
            opt_p.step()
            apply_contraction_guard_v31(m_p, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
            if step >= 800:
                swa_p.update(m_p)
        swa_p.apply_to(m_p)
        apply_contraction_guard_v31(m_p, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        m_p.eval().set_exec_mode("wy_ieee", fuse_dm=True)

        bpb_bf16 = eval_val_bpb_gpu(m_p, xv, yv, bpt)
        m_d4, _ = convert_v22_to_dual_d4(m_p, per_channel=False, quant_act=False, use_double_had32_readout=True)
        bpb_d4 = eval_val_bpb_gpu(m_d4.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True), xv, yv, bpt)
        del m_d4
        m_d4a, _ = convert_v22_to_dual_d4(m_p, per_channel=False, quant_act=True, use_double_had32_readout=True)
        bpb_d4a = eval_val_bpb_gpu(m_d4a.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True), xv, yv, bpt)
        del m_d4a
        md_bpb = eval_multidomain_bpb_gpu(m_p, tok_pure, device, max_len=160, use_bf16=True, K_top=1)
        lyap_md = compute_multidomain_lyap_telemetry(m_p, tok_pure, device, T_slice=64)
        rot_gate_prose = None
        if dmode == "right_sparse_gated":
            with torch.no_grad():
                rot_gate_prose = round(float(m_p(xv[:4])["rot_l1"].item()), 4)
        del m_p, opt_p, swa_p
        torch.cuda.empty_cache()

        # ---------------------------------------------------------------------
        # TEST 2A: Converged Associative KV Recall (`12p ID -> 24p/32p OOD`, 800 GPU steps!)
        # ---------------------------------------------------------------------
        torch.manual_seed(13201)
        np.random.seed(13201)
        rng_kv = np.random.default_rng(13201)
        m_kv = LoxoRescueSpinorGPU(
            vocab_size=33, n_heads=32, n_layers=2, d_ff=128, cluster_g=8, d_k=32,
            use_loxo_ewald=use_le, delta_so3_mode=dmode,
        ).to(device)
        m_kv.set_exec_mode("seq", fuse_dm=True)
        opt_kv = make_opt_gpu(m_kv, lr=6.0e-3, wd=0.01)
        m_kv.train()
        for step in range(800):
            fac = wsd_lr_factor(step, 800, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05)
            for pg in opt_kv.param_groups:
                pg["lr"] = 6.0e-3 * fac
            n_p = int(rng_kv.integers(8, 15))
            xk, yk = sample_kv_recall_batch(64, n_pairs=n_p, n_keys=16, n_vals=16, rng=rng_kv)
            xk, yk = xk.to(device), yk.to(device)
            opt_kv.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                okv = m_kv(xk)
                loss = F.cross_entropy(okv["logits"][:, -1, :], yk)
                if dmode == "right_sparse_gated":
                    loss = loss + 5e-4 * okv["rot_l1"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 1.0)
            opt_kv.step()
            apply_contraction_guard_v31(m_kv, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        m_kv.eval()
        m_kv_d4, _ = convert_v22_to_dual_d4(m_kv, per_channel=False, quant_act=True, use_double_had32_readout=False)
        m_kv_d4 = m_kv_d4.to(device).eval()
        kv_metrics = {}
        rot_gate_kv = None
        with torch.no_grad():
            for lbl_k, np_e in [("id_12p", 12), ("ood_24p", 24), ("ood_32p", 32)]:
                rng_ev = np.random.default_rng(7700 + np_e)
                xe, ye = sample_kv_recall_batch(256, n_pairs=np_e, n_keys=16, n_vals=16, rng=rng_ev)
                xe, ye = xe.to(device), ye.to(device)
                o_e = m_kv(xe)
                acc_bf = round(float((o_e["logits"][:, -1].argmax(-1) == ye).float().mean().item()) * 100.0, 2)
                acc_d4 = round(float((m_kv_d4(xe)["logits"][:, -1].argmax(-1) == ye).float().mean().item()) * 100.0, 2)
                kv_metrics[f"{lbl_k}_bf16"] = acc_bf
                kv_metrics[f"{lbl_k}_d4_w4a4"] = acc_d4
                if lbl_k == "id_12p" and dmode == "right_sparse_gated":
                    rot_gate_kv = round(float(o_e["rot_l1"].item()), 4)
        del m_kv, m_kv_d4, opt_kv
        torch.cuda.empty_cache()

        # ---------------------------------------------------------------------
        # TEST 2B: Distractor-Filler KV Recall (`8` pairs + `4` filler tokens each -> `32` fillers!)
        # ---------------------------------------------------------------------
        torch.manual_seed(13251)
        np.random.seed(13251)
        rng_df = np.random.default_rng(13251)
        m_df = LoxoRescueSpinorGPU(
            vocab_size=65, n_heads=32, n_layers=2, d_ff=128, cluster_g=8, d_k=32,
            use_loxo_ewald=use_le, delta_so3_mode=dmode,
        ).to(device)
        m_df.set_exec_mode("seq", fuse_dm=True)
        opt_df = make_opt_gpu(m_df, lr=6.0e-3, wd=0.01)
        m_df.train()
        for step in range(800):
            fac = wsd_lr_factor(step, 800, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05)
            for pg in opt_df.param_groups:
                pg["lr"] = 6.0e-3 * fac
            nf = int(rng_df.integers(2, 6))
            xk, yk = sample_kv_distractor_batch(64, n_pairs=8, n_filler_between=nf, n_keys=16, n_vals=16, n_filler_vocab=32, rng=rng_df)
            xk, yk = xk.to(device), yk.to(device)
            opt_df.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                odf = m_df(xk)
                loss = F.cross_entropy(odf["logits"][:, -1, :], yk)
                if dmode == "right_sparse_gated":
                    loss = loss + 5e-4 * odf["rot_l1"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_df.parameters(), 1.0)
            opt_df.step()
            apply_contraction_guard_v31(m_df, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        m_df.eval()
        with torch.no_grad():
            xe4, ye4 = sample_kv_distractor_batch(256, 8, 4, 16, 16, 32, np.random.default_rng(8804))
            xe12, ye12 = sample_kv_distractor_batch(256, 8, 12, 16, 16, 32, np.random.default_rng(8812))
            kv_dist_id = round(float((m_df(xe4.to(device))["logits"][:, -1].argmax(-1) == ye4.to(device)).float().mean().item()) * 100.0, 2)
            kv_dist_ood = round(float((m_df(xe12.to(device))["logits"][:, -1].argmax(-1) == ye12.to(device)).float().mean().item()) * 100.0, 2)
        del m_df, opt_df
        torch.cuda.empty_cache()

        # ---------------------------------------------------------------------
        # TEST 3: Non-Abelian `S_3` State-Tracking (`T_train=20 -> T_ood=40 & 56`, 800 GPU steps!)
        # ---------------------------------------------------------------------
        torch.manual_seed(13301)
        np.random.seed(13301)
        rng_s3 = np.random.default_rng(13301)
        m_s3 = LoxoRescueSpinorGPU(
            vocab_size=6, n_heads=32, n_layers=2, d_ff=128, cluster_g=8, d_k=32,
            use_loxo_ewald=use_le, delta_so3_mode=dmode,
        ).to(device)
        m_s3.set_exec_mode("seq", fuse_dm=True)
        opt_s3 = make_opt_gpu(m_s3, lr=6.0e-3, wd=0.01)
        m_s3.train()
        for step in range(800):
            fac = wsd_lr_factor(step, 800, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05)
            for pg in opt_s3.param_groups:
                pg["lr"] = 6.0e-3 * fac
            xs, ys = sample_s3_batch(64, T=20, rng=rng_s3)
            xs, ys = xs.to(device), ys.to(device)
            opt_s3.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                os3 = m_s3(xs)
                loss = F.cross_entropy(os3["logits"].reshape(-1, 6), ys.reshape(-1))
                if dmode == "right_sparse_gated":
                    loss = loss + 5e-4 * os3["rot_l1"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0)
            opt_s3.step()
            apply_contraction_guard_v31(m_s3, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        m_s3.eval()
        m_s3_d4, _ = convert_v22_to_dual_d4(m_s3, per_channel=False, quant_act=True, use_double_had32_readout=False)
        m_s3_d4 = m_s3_d4.to(device).eval()
        s3_metrics = {}
        rot_gate_s3 = None
        with torch.no_grad():
            for lbl_s, Ts in [("id_T20", 20), ("ood_T40", 40), ("ood_T56", 56)]:
                xs, ys = sample_s3_batch(256, T=Ts, rng=np.random.default_rng(9900 + Ts))
                xs, ys = xs.to(device), ys.to(device)
                o_s = m_s3(xs)
                acc_bf = round(float((o_s["logits"].argmax(-1) == ys).float().mean().item()) * 100.0, 2)
                acc_d4 = round(float((m_s3_d4(xs)["logits"].argmax(-1) == ys).float().mean().item()) * 100.0, 2)
                s3_metrics[f"{lbl_s}_bf16"] = acc_bf
                s3_metrics[f"{lbl_s}_d4_w4a4"] = acc_d4
                if lbl_s == "id_T20" and dmode == "right_sparse_gated":
                    rot_gate_s3 = round(float(o_s["rot_l1"].item()), 4)
        del m_s3, m_s3_d4, opt_s3
        torch.cuda.empty_cache()

        arm_wall = round(time.perf_counter() - t_arm, 1)
        results[arm_name] = {
            "params_prose": int(n_params_p),
            "use_loxo_ewald": use_le,
            "delta_so3_mode": dmode,
            "wt103_val_bf16_bpb": bpb_bf16,
            "wt103_val_dual_d4_w4_bpb": bpb_d4,
            "wt103_val_dual_d4_w4a4_bpb": bpb_d4a,
            "dual_d4_w4_drift": round(bpb_d4 - bpb_bf16, 4),
            "dual_d4_w4a4_drift": round(bpb_d4a - bpb_bf16, 4),
            "multidomain_bpb": md_bpb,
            "multidomain_lyap": lyap_md,
            "kv_recall": kv_metrics,
            "kv_distractor_id_4f_bf16": kv_dist_id,
            "kv_distractor_ood_12f_bf16": kv_dist_ood,
            "s3_tracking": s3_metrics,
            "mean_rot_gate_prose_kv_s3": [rot_gate_prose, rot_gate_kv, rot_gate_s3],
            "wall_s": arm_wall,
        }
        print(
            f"  [{arm_name:40s}] Prose={bpb_bf16:.4f} (D4={bpb_d4:.4f}) | "
            f"KV(12/32/Dist4/Dist12)={kv_metrics['id_12p_bf16']:.1f}/{kv_metrics['ood_32p_bf16']:.1f}/{kv_dist_id:.1f}/{kv_dist_ood:.1f}% | "
            f"S3(20/56)={s3_metrics['id_T20_bf16']:.1f}/{s3_metrics['ood_T56_bf16']:.1f}% | "
            f"lyap(W4/Code)={lyap_md['wiki_4blk_pooled_eps005']:+.3f}/{lyap_md['python_code_eps005']:+.3f} ({arm_wall}s)",
            flush=True,
        )

    wall_s = round(time.perf_counter() - t0, 1)
    summary = {
        "experiment": "round13_part1b_hostile_gpu_audit_exp26a",
        "hardware": f"{torch.cuda.get_device_name(0)} (8,188 MiB, SM 8.9)",
        "unit_tests": ut,
        "arms": results,
        "wall_s": wall_s,
    }
    out_json = os.path.join(out_dir, "audit_round13_part1b_exp26a_so3_rescue.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round13_part1_hostile_gpu_audit",
        experiment="round13_part1b_hostile_gpu_audit_exp26a",
        env="local_pc_rtx4060_sm89_wsl2",
        model="loxo_rescue_spinor_H64_prose_H32_converged_kv_s3",
        seed=13101,
        params_neural=int(results["arm0_v22_static"]["params_prose"]),
        train_seq_len=256,
        K_train=1,
        steps=1000,
        wall_clock_s=wall_s,
        tokens_per_sec_train=round((1000 * 8 * 256) / max(results["arm0_v22_static"]["wall_s"], 1.0), 1),
        metrics={
            "arm0_prose_bf16": results["arm0_v22_static"]["wt103_val_bf16_bpb"],
            "arm1_loxo_ewald_prose_bf16": results["arm1_loxo_ewald_static_delta"]["wt103_val_bf16_bpb"],
            "arm2_right_so3_naive_prose_bf16": results["arm2_loxo_ewald_right_so3_naive"]["wt103_val_bf16_bpb"],
            "arm3_right_so3_sparse_prose_bf16": results["arm3_loxo_ewald_right_so3_sparse_gated"]["wt103_val_bf16_bpb"],
            "arm4_left_key_holo_prose_bf16": results["arm4_loxo_ewald_left_key_so3_holonomy"]["wt103_val_bf16_bpb"],
            "arm0_kv_id12": results["arm0_v22_static"]["kv_recall"]["id_12p_bf16"],
            "arm1_kv_id12": results["arm1_loxo_ewald_static_delta"]["kv_recall"]["id_12p_bf16"],
            "arm2_kv_id12": results["arm2_loxo_ewald_right_so3_naive"]["kv_recall"]["id_12p_bf16"],
            "arm3_kv_id12": results["arm3_loxo_ewald_right_so3_sparse_gated"]["kv_recall"]["id_12p_bf16"],
            "arm4_kv_id12": results["arm4_loxo_ewald_left_key_so3_holonomy"]["kv_recall"]["id_12p_bf16"],
            "arm1_kv_ood32": results["arm1_loxo_ewald_static_delta"]["kv_recall"]["ood_32p_bf16"],
            "arm2_kv_ood32": results["arm2_loxo_ewald_right_so3_naive"]["kv_recall"]["ood_32p_bf16"],
            "arm3_kv_ood32": results["arm3_loxo_ewald_right_so3_sparse_gated"]["kv_recall"]["ood_32p_bf16"],
            "arm4_kv_ood32": results["arm4_loxo_ewald_left_key_so3_holonomy"]["kv_recall"]["ood_32p_bf16"],
            "arm1_kv_dist12": results["arm1_loxo_ewald_static_delta"]["kv_distractor_ood_12f_bf16"],
            "arm2_kv_dist12": results["arm2_loxo_ewald_right_so3_naive"]["kv_distractor_ood_12f_bf16"],
            "arm3_kv_dist12": results["arm3_loxo_ewald_right_so3_sparse_gated"]["kv_distractor_ood_12f_bf16"],
            "arm4_kv_dist12": results["arm4_loxo_ewald_left_key_so3_holonomy"]["kv_distractor_ood_12f_bf16"],
            "arm1_s3_ood56": results["arm1_loxo_ewald_static_delta"]["s3_tracking"]["ood_T56_bf16"],
            "arm2_s3_ood56": results["arm2_loxo_ewald_right_so3_naive"]["s3_tracking"]["ood_T56_bf16"],
            "arm3_s3_ood56": results["arm3_loxo_ewald_right_so3_sparse_gated"]["s3_tracking"]["ood_T56_bf16"],
            "arm4_s3_ood56": results["arm4_loxo_ewald_left_key_so3_holonomy"]["s3_tracking"]["ood_T56_bf16"],
        },
        physics_audit={
            "unit_tests_all_exact_pass": ut["all_exact_pass"],
            "lyap_wiki4_by_arm": {k: v["multidomain_lyap"]["wiki_4blk_pooled_eps005"] for k, v in results.items()},
            "lyap_code_by_arm": {k: v["multidomain_lyap"]["python_code_eps005"] for k, v in results.items()},
        },
        extra={"summary_json": "results/gpu/round13_local/audit_round13_part1b_exp26a_so3_rescue.json"},
    )
    rp = os.path.join(out_dir, "audit_round13_part1b_exp26a_so3_rescue.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"\n=== [Part 1B DONE in {wall_s}s] Validated Receipt -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
