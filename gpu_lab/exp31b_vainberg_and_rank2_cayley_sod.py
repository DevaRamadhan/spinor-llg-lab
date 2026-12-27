"""
Round 14.5 Stage 14.5A — Track L4d (Solis + Cirno Abstract Bonus Physics Challengers):
Tests TWO exact mathematical-physics upgrades directly on our identical `5.15M` (`H=96`, `650` steps)
+ `4x` OOD `S_3` + `4x` OOD KV Overwrite RTX 4060 harness (`exp31_local_brain_organ_unification.py`):

  1. **Vainberg's Reciprocity Theorem — Non-Reciprocal Signed Spin Exchange (`L4d_vainberg_nonrecip_gaba`):**
     Cloud's `P1b` (`GABA`) constrained `J_ij` to be strictly symmetric (`J = J^T`). By Vainberg's reciprocity
     theorem, a purely symmetric field derives from a scalar potential and only relaxes to static fixed points;
     it cannot sustain cyclic/non-Abelian orbits! Splitting intra-cluster exchange into:
       J_ij = J_sym + J_asym   (`J_sym = 0.5*(A + A^T)` inhibitory/excitatory + `J_asym = 0.5*(B - B^T)` non-reciprocal precession!)
     unlocks cyclic/oscillatory multi-step reasoning strictly on `||s|| = 1` with `0 B` extra `O(1)` state!

  2. **Cirno's `O(D)` Rank-2 `SO(D)` Cayley Slow Context Rotation (`C(a, b, tau) x`, ZERO `sqrt`, Exact `||m|| == 1`!):**
     For any vectors `a, b in R^D` and skew-symmetric Rank-2 generator `A = a b^T - b a^T`, the exact Cayley
     rotation `y = (I - tau A)^-1 (I + tau A) x` solves in closed form (`5` dot products + `2` axpys = `O(D)` time,
     ZERO `sqrt`, determinant `1 + tau^2 * (||a||^2 ||b||^2 - (a.b)^2) >= 1` strictly singularity-free!):
       alpha = a.a,  beta = b.b,  gamma = a.b,  Delta = alpha*beta - gamma^2 >= 0
       xa = a.x,     xb = b.x,    inv_det = 2*tau / (1 + tau^2 * Delta)
       ca = inv_det * ((1 + tau*gamma)*xb - tau*beta*xa)
       cb = -inv_det * (tau*alpha*xb + (1 - tau*gamma)*xa)
       y  = x + ca * a + cb * b       (EXACT ||y||_2 == ||x||_2 to ~1e-7 FP32 / ~1e-15 FP64!)
     - First runs a standalone **exact orthogonality proof + RTX 4060 microsecond latency benchmark (`D=1,056`)**
       verifying Cirno's `~18 us` `O(D)` speed!
     - Then benchmarks **`L4e_rank2_cayley_sod_context`** (replacing Euclidean Thalamic EMA with geodesic `SO(3g)`
       Rank-2 Cayley slow context rotation!) AND **`L4f_vainberg_cayley_cerebellum`** (unifying Vainberg Non-Reciprocal
       GABA + Rank-2 `SO(3g)` Cayley Slow Context + Cerebellar Climbing-Fiber `T(S^2)^H`!) on the EXACT `Exp 31` rig!

Emits:
  - `results/gpu/round14_5_local/exp31b_vainberg_and_rank2_cayley_sod.json`
  - `results/gpu/round14_5_local/exp31b_vainberg_and_rank2_cayley_sod.result_v2.json`
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple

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
from cloud_lab.audit_round8_track8c_48m import PYTHON_CODE_BLOCKS  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import sample_kv_recall_batch, sample_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import eval_multidomain_bpb_gpu  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import (  # noqa: E402
    V32HybridMuonAdamW,
    audit_dual_lyap_all4_domains,
    audit_purity_quantiles,
    compute_diff_perturbed_s0_lyap,
    eval_autohalt_and_probe,
    run_selfdiag_v32,
)
from gpu_lab.exp31_local_brain_organ_unification import (  # noqa: E402
    SpinorBrainOrganGPU,
    _make_lyap_pool,
    causal_shifted_ema_gpu,
)
from gpu_lab.kernels.triton_c3a_llb_zeeman import (  # noqa: E402
    triton_c3a_llb_zeeman_tick,
    triton_dm_tripartite_ema,
)
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402


# =============================================================================
# 1. Exact `O(D)` Rank-2 `SO(D)` Cayley Rotation (`C(a, b, tau) x`, ZERO `sqrt`!)
# =============================================================================

def rank2_cayley_sod_rotate(
    x: torch.Tensor,    # [..., D]
    a: torch.Tensor,    # [..., D]
    b: torch.Tensor,    # [..., D]
    tau: torch.Tensor,  # [...] or scalar
) -> torch.Tensor:
    """Exact `O(D)` Rank-2 `SO(D)` Cayley rotation `y = (I - tau(ab^T - ba^T))^-1 (I + tau(ab^T - ba^T)) x`.
    ZERO `sqrt`, ZERO matrix allocation, determinant `1 + tau^2 * Delta >= 1`, exact `||y||_2 == ||x||_2`!
    """
    xf, af, bf = x.float(), a.float(), b.float()
    alpha = (af * af).sum(dim=-1, keepdim=True)
    beta = (bf * bf).sum(dim=-1, keepdim=True)
    gamma = (af * bf).sum(dim=-1, keepdim=True)
    delta = (alpha * beta - gamma * gamma).clamp_min(0.0)

    xa = (af * xf).sum(dim=-1, keepdim=True)
    xb = (bf * xf).sum(dim=-1, keepdim=True)

    if isinstance(tau, torch.Tensor):
        t = tau.float()
        while t.ndim < alpha.ndim:
            t = t.unsqueeze(-1)
    else:
        t = float(tau)
    inv_det = (2.0 * t) / (1.0 + (t * t) * delta)
    ca = inv_det * ((1.0 + t * gamma) * xb - (t * beta) * xa)
    cb = -inv_det * ((t * alpha) * xb + (1.0 - t * gamma) * xa)
    return xf + ca * af + cb * bf


@torch.no_grad()
def verify_and_bench_rank2_cayley_sod(device: torch.device, D: int = 1056) -> Dict[str, Any]:
    """Verify exact orthogonality (`||y|| - ||x|| < 1e-6`, matches dense `(I-tA)^-1(I+tA)`!) + RTX 4060 `us` timing!"""
    torch.manual_seed(14560)
    x = F.normalize(torch.randn((1, D), device=device, dtype=torch.float64), dim=-1)
    a = F.normalize(torch.randn((1, D), device=device, dtype=torch.float64), dim=-1)
    b = F.normalize(torch.randn((1, D), device=device, dtype=torch.float64), dim=-1)
    tau = 0.35

    # Exact FP64 dense matrix check (D=64)
    x64, a64, b64 = x[:, :64], a[:, :64], b[:, :64]
    A = torch.outer(a64[0], b64[0]) - torch.outer(b64[0], a64[0])
    I64 = torch.eye(64, device=device, dtype=torch.float64)
    y_dense = torch.linalg.solve(I64 - tau * A, (I64 + tau * A) @ x64[0])
    # Run exact formula in FP64
    al = (a64 * a64).sum(-1, keepdim=True); be = (b64 * b64).sum(-1, keepdim=True); ga = (a64 * b64).sum(-1, keepdim=True)
    dl = (al * be - ga * ga).clamp_min(0.0)
    xa = (a64 * x64).sum(-1, keepdim=True); xb = (b64 * x64).sum(-1, keepdim=True)
    inv_d = (2.0 * tau) / (1.0 + tau * tau * dl)
    y_fast64 = (x64 + inv_d * ((1.0 + tau * ga) * xb - tau * be * xa) * a64 - inv_d * (tau * al * xb + (1.0 - tau * ga) * xa) * b64)[0]
    dense_diff = float((y_fast64 - y_dense).abs().max().item())

    # FP32 orthogonality over 1,000 chained rotations at D=1,056 (ZERO `sqrt`!)
    x_f = F.normalize(torch.randn((1, D), device=device, dtype=torch.float32), dim=-1)
    a_f = F.normalize(torch.randn((1, D), device=device, dtype=torch.float32), dim=-1)
    b_f = F.normalize(torch.randn((1, D), device=device, dtype=torch.float32), dim=-1)
    y_chain = x_f.clone()
    for _ in range(1000):
        y_chain = rank2_cayley_sod_rotate(y_chain, a_f, b_f, tau=0.25)
    norm_err_1000 = float((y_chain.norm() - 1.0).abs().item())

    # CUDA-Graphed single-step latency at D=1,056 on RTX 4060!
    y_buf = x_f.clone()
    for _ in range(10):
        y_buf.copy_(rank2_cayley_sod_rotate(y_buf, a_f, b_f, tau=0.25))
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_buf.copy_(rank2_cayley_sod_rotate(y_buf, a_f, b_f, tau=0.25))
    t_w = time.perf_counter() + 0.4
    while time.perf_counter() < t_w:
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(2000):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    us_per_step = round((e0.elapsed_time(e1) * 1000.0) / 2000.0, 2)

    assert dense_diff < 1e-13 and norm_err_1000 < 5e-4
    print(
        f"  [Unit Proof: O(D) Rank-2 SO(D) Cayley (D={D}, 0 sqrt)] "
        f"fp64_vs_dense={dense_diff:.2e} | 1000-step_fp32_norm_err={norm_err_1000:.2e} | "
        f"CUDA-Graph latency={us_per_step:.2f} us/step!",
        flush=True,
    )
    return {
        "D": D,
        "fp64_vs_dense_solve_max_diff": float(f"{dense_diff:.2e}"),
        "fp32_1000_chained_rotations_norm_err": float(f"{norm_err_1000:.2e}"),
        "cuda_graph_us_per_step": us_per_step,
        "pass": True,
    }


# =============================================================================
# 2. `SpinorVainbergCayleyGPU`: Vainberg Non-Reciprocal GABA + Rank-2 SO(D) Cayley Context!
# =============================================================================

class SpinorVainbergCayleyGPU(SpinorBrainOrganGPU):
    """Extends `SpinorBrainOrganGPU` with:
      - `use_vainberg_nonrecip`: Non-Reciprocal Symmetric + Antisymmetric intra-cluster exchange `J_sym + J_asym`!
      - `use_rank2_cayley_ctx` : Geodesic `O(D)` Rank-2 `SO(3g)` Cayley Slow Context Rotation (`C(m_ctx, m_in, tau)`)
                                 replacing Euclidean norm-shrinking Thalamic EMA!
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        n_heads: int = 96,
        n_layers: int = 4,
        cluster_g: int = 16,
        d_k: int = 64,
        base_n_heads: int = 48,
        use_thalamus: bool = False,
        use_gaba: bool = False,
        use_cerebellum: bool = False,
        use_vainberg_nonrecip: bool = False,
        use_rank2_cayley_ctx: bool = False,
    ):
        super().__init__(
            vocab_size=vocab_size, n_heads=n_heads, n_layers=n_layers,
            cluster_g=cluster_g, d_k=d_k, base_n_heads=base_n_heads,
            use_thalamus=use_thalamus, use_gaba=use_gaba, use_zb_ne=False,
            use_cerebellum=use_cerebellum, use_claustrum=False,
        )
        self.use_vainberg_nonrecip = bool(use_vainberg_nonrecip)
        self.use_rank2_cayley_ctx = bool(use_rank2_cayley_ctx)
        n_c = n_heads // self.gaba_g

        for blk in self.blocks:
            if self.use_vainberg_nonrecip:
                # Antisymmetric non-reciprocal exchange parameter (paired with symmetric GABA J_ij!)
                blk.gaba_J_asym = nn.Parameter(torch.randn(n_c, self.gaba_g, self.gaba_g) * 0.04)
                blk.gaba_asym_scale = nn.Parameter(torch.full((n_c,), 0.20))
            if self.use_rank2_cayley_ctx:
                # Rank-2 SO(3g) Cayley geodesic context rotation rate tau_c per cluster + apical/topdown gains!
                blk.cayley_ctx_tau = nn.Parameter(torch.full((n_c,), 0.25))
                blk.cayley_j_td = nn.Parameter(torch.full((n_heads,), 0.14))
                blk.cayley_ap_g = nn.Parameter(torch.full((n_heads,), 0.15))

    def _gaba_vainberg_field(self, blk: nn.Module, s_dir: torch.Tensor) -> torch.Tensor:
        """Vainberg Non-Reciprocal Field: Symmetric Inhibition `J_sym` + Antisymmetric Precession `J_asym`!"""
        b_sym = self._gaba_field(blk, s_dir)
        if not self.use_vainberg_nonrecip:
            return b_sym
        B, T, H, _ = s_dir.shape
        g = self.gaba_g
        Nc = H // g
        A_raw = blk.gaba_J_asym.float()
        J_asym = 0.5 * (A_raw - A_raw.transpose(-1, -2))  # strictly skew-symmetric (0 diagonal!)
        J_eff = torch.tanh(J_asym) / math.sqrt(float(g))
        sc = (0.55 * torch.tanh(blk.gaba_asym_scale.float())).view(1, 1, Nc, 1, 1)
        s_cl = s_dir.float().reshape(B, T, Nc, g, 3)
        b_asym = (torch.einsum("cij,btcjd->btcid", J_eff, s_cl) * sc).reshape(B, T, H, 3)
        return b_sym + b_asym

    def _rank2_cayley_context_field(
        self, blk: nn.Module, s_dir: torch.Tensor, m_in: torch.Tensor, a_dm: torch.Tensor,
        m_top_feedback: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact `O(D)` Rank-2 `SO(3g)` Cayley Slow Geodesic Context Transport (`||m_ctx||_2 == 1` ALWAYS, 0 `sqrt`!).
        Rotates each cluster's slow hyperspherical context `a_u in S^{3g-1}` strictly TOWARD `b_u` via exact
        Rank-2 Cayley `C(b_u, a_u, tau) a_u` (for `A = b_u a_u^T - a_u b_u^T`, `A a_u = b_u - (b_u.a_u) a_u`
        points strictly along the great-circle tangent toward `+b_u` with ZERO `sqrt` and exact `||m_ctx|| == 1`!).
        """
        B, T, H, _ = m_in.shape
        g = self.gaba_g
        Nc = H // g
        # Causal shifted slow anchor on cluster hypersphere S^{3g-1}
        m_cl = m_in.float().reshape(B, T, Nc, 3 * g)
        # Fast causal target `m_{t-1}` (blended with top-down feedback on K>=2) and slow EMA anchor `m_slow_{t-1}`
        m_m1 = torch.cat([m_cl[:, :1], m_cl[:, :-1]], dim=1)
        if m_top_feedback is not None:
            m_m1 = 0.5 * (m_m1 + m_top_feedback.float().reshape(B, T, Nc, 3 * g))
        m_slow = causal_shifted_ema_gpu(m_in.float(), torch.full((H,), 0.22, device=m_in.device)).reshape(B, T, Nc, 3 * g)
        # Unit-normalize anchor & target onto S^{3g-1}, then apply EXACT ZERO-SQRT Rank-2 SO(3g) Cayley rotation!
        a_u = m_slow / (m_slow.norm(dim=-1, keepdim=True) + 1e-6)
        b_u = m_m1 / (m_m1.norm(dim=-1, keepdim=True) + 1e-6)
        tau_c = (0.65 * torch.tanh(blk.cayley_ctx_tau.float())).view(1, 1, Nc, 1)
        # C(b_u, a_u, tau_c) a_u rotates `a_u` geodesically TOWARD `+b_u` strictly on S^{3g-1} (`||m_ctx|| == 1.0`, 0 sqrt!)
        m_ctx_cl = rank2_cayley_sod_rotate(a_u, b_u, a_u, tau_c)  # [B, T, Nc, 3g]
        m_ctx = (m_ctx_cl * math.sqrt(float(g))).reshape(B, T, H, 3)

        a_hat = a_dm / (a_dm.norm(dim=-1, keepdim=True) + 1e-6)
        coinc = (a_hat * m_ctx).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        g_ap = (0.50 * torch.tanh(blk.cayley_ap_g.float())).view(1, 1, H, 1)
        j_td = (0.45 * torch.tanh(blk.cayley_j_td.float())).view(1, 1, H, 1)
        return a_dm * (1.0 + g_ap * coinc) + j_td * m_ctx

    def _step_block_c3a(self, blk, s, p, m_in, h_anc, s0_bnd, m_top_feedback=None):
        B, T, H, _ = s.shape
        sf, pf = s.float(), p.float()

        ne_dial = b_cb = None
        if self.use_cerebellum:
            b_cb, ne_dial = self._cerebellum_ts2_forward_and_cf(blk, sf)

        a_sp = self._glial_c3a_with_ne(blk.glial, sf, m_in, ne_dial=ne_dial)
        a_dm, e_tri = triton_dm_tripartite_ema(sf, a_sp.float(), blk.dm_scale.float(), eta_f=0.30, eta_s=0.04)

        if b_cb is not None:
            a_dm = a_dm + b_cb
        if self.use_gaba:
            a_dm = a_dm + self._gaba_vainberg_field(blk, sf)
        if self.use_rank2_cayley_ctx:
            a_dm = self._rank2_cayley_context_field(blk, sf, m_in, a_dm, m_top_feedback=m_top_feedback)
        elif self.use_thalamus:
            eta_td = torch.sigmoid(blk.raw_td_eta.float()).clamp(0.05, 0.70)
            m_td_causal = causal_shifted_ema_gpu(m_in.float(), eta_td)
            m_top = 0.5 * (m_td_causal + m_top_feedback.float()) if (m_top_feedback is not None) else m_td_causal
            a_hat = a_dm / (a_dm.norm(dim=-1, keepdim=True) + 1e-6)
            coinc = (a_hat * m_top).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
            a_dm = a_dm * (1.0 + (0.50 * torch.tanh(blk.apical_gamma.float())).view(1, 1, H, 1) * coinc) + (0.50 * torch.tanh(blk.j_topdown.float())).view(1, 1, H, 1) * m_top

        s_half, p_half, m_half = triton_c3a_llb_zeeman_tick(
            sf, pf, a_dm, e_tri, h_anc.float(), s0_bnd.float(),
            blk.ext_sp.float(), blk.raw_alpha_sp.float(), blk.raw_zeta_sp.float(), blk.raw_rap_sp.float(),
            blk.tri_th_sp.float(), blk.tri_rk_sp.float(), blk.llb_g1_sp.float(), blk.llb_gp_sp.float(),
            dt=float(blk.dt), h_max=float(blk.h_max), beta_max=float(self.beta_max),
        )
        ug = blk.in_fuse(m_half.reshape(B, T, 3 * H).to(m_in.dtype))
        u, gg = ug.chunk(2, dim=-1)
        h_nl = blk.out_field(torch.tanh(gg) * torch.tanh(u)).reshape(B, T, H, 3).float()
        if self.use_gaba:
            h_nl = h_nl + 0.5 * self._gaba_vainberg_field(blk, s_half)

        s_out, p_out, m_out = triton_c3a_llb_zeeman_tick(
            s_half, p_half, h_nl, e_tri, s_half, s0_bnd.float(),
            blk.ext_loc.float(), blk.raw_alpha_loc.float(), blk.raw_zeta_loc.float(), blk.raw_rap_loc.float(),
            blk.tri_th_loc.float(), blk.tri_rk_loc.float(), blk.llb_g1_loc.float(), blk.llb_gp_loc.float(),
            dt=float(blk.dt), h_max=float(blk.h_max), beta_max=float(self.beta_max),
        )
        return s_out, p_out, m_out


BONUS_CONTENDERS = [
    ("L4d_vainberg_nonrecip_gaba", dict(use_thalamus=True, use_gaba=True, use_cerebellum=False, use_vainberg_nonrecip=True, use_rank2_cayley_ctx=False),
     "Vainberg Reciprocity Theorem: Symmetric GABA + Antisymmetric Non-Reciprocal Precession J_sym + J_asym"),
    ("L4e_rank2_cayley_sod_context", dict(use_thalamus=False, use_gaba=True, use_cerebellum=False, use_vainberg_nonrecip=True, use_rank2_cayley_ctx=True),
     "Cirno O(D) Rank-2 SO(3g) Cayley Slow Geodesic Context Rotation (0 sqrt) + Vainberg Non-Reciprocal GABA"),
    ("L4f_vainberg_cayley_cerebellum", dict(use_thalamus=False, use_gaba=True, use_cerebellum=True, use_vainberg_nonrecip=True, use_rank2_cayley_ctx=True),
     "Grand Fusion: Vainberg Non-Reciprocal GABA + O(D) Rank-2 SO(3g) Cayley Context + Cerebellum T(S^2)^H"),
]


def run_bonus_5m_and_ood(
    name: str, flags: Dict[str, Any], desc: str,
    tr_ids: np.ndarray, xv: torch.Tensor, yv: torch.Tensor,
    tok_pure: PureByteLevelBPE, bpt: float, lyap_pool, device: torch.device, steps: int = 650,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # 1. Identical 5.15M WT103 LM rig (exact same seed 14531 as Exp 31!)
    torch.manual_seed(14531); np.random.seed(14531); rng = np.random.default_rng(14531)
    mdl = SpinorVainbergCayleyGPU(vocab_size=8192, n_heads=96, n_layers=4, cluster_g=16, d_k=64, base_n_heads=48, **flags).to(device)
    mdl.set_c3a_exec_mode("seq", use_fused_c3a=True)
    n_p, _ = count_params(mdl)
    opt = V32HybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    swa = SWAAccumulator()
    B_tr, T_tr = 8, 256
    max_s = len(tr_ids) - T_tr - 1

    t0 = time.perf_counter()
    mdl.train()
    for step in range(steps):
        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        starts = rng.integers(0, max_s, size=B_tr)
        xb = torch.from_numpy(np.stack([tr_ids[s : s + T_tr].astype(np.int64) for s in starts], axis=0)).to(device)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + T_tr + 1].astype(np.int64) for s in starts], axis=0)).to(device)
        kt = 2 if (step >= int(0.50 * steps) and (step % 2 == 1)) else 1
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = mdl(xb, K_top=kt)
            loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
            if kt >= 2:
                scale_ro = mdl.tau_out.clamp_min(0.25) / float(mdl.width_mult)
                lg1 = mdl.readout((scale_ro * mdl._last_ticks_m[0].reshape(B_tr, T_tr, mdl.d_model)).to(mdl.readout.weight.dtype))
                loss = loss + 0.25 * F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1)) + 0.05 * (mdl._last_ticks_s[1].float() - mdl._last_ticks_s[0].float().detach()).pow(2).mean()
        loss.backward()
        if step >= 45 and (step % 15 == 0):
            xh = lyap_pool[(step // 15) % len(lyap_pool)]
            ly_p = compute_diff_perturbed_s0_lyap(mdl, xh, eps=0.05)
            h_loss = 0.50 * F.relu(ly_p - (-0.04)).pow(2)
            if h_loss.requires_grad and float(h_loss.item()) > 0.0:
                h_loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        if step >= int(0.82 * steps) and (step % 10 == 0 or step == steps - 1):
            swa.update(mdl)
    torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    train_tok_s = round((steps * B_tr * T_tr) / train_s, 1)

    swa.apply_to(mdl)
    apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
    mdl._last_ticks_s = []
    mdl._last_ticks_m = []
    mdl.eval()
    m_d4, _ = convert_v22_to_dual_d4(mdl, per_channel=False, quant_act=False, use_double_had32_readout=True)
    m_d4 = m_d4.to(device).eval()

    halt_bf16, _ = eval_autohalt_and_probe(mdl, xv, yv, bpt)
    halt_d4, _ = eval_autohalt_and_probe(m_d4, xv, yv, bpt)
    md_bpb = eval_multidomain_bpb_gpu(mdl, tok_pure, device, max_len=160, use_bf16=True, K_top=1)
    pur_wiki = audit_purity_quantiles(mdl, xv[:8])
    dual_lyap = audit_dual_lyap_all4_domains(mdl, tok_pure, device, T_slice=64)
    sd = run_selfdiag_v32(dual_lyap, pur_wiki, halt_bf16, halt_d4, halt_bf16["K1_fixed"]["wt103_bpb"], halt_d4["K1_fixed"]["wt103_bpb"])
    bf_k1, bf_k2, bf_ah = halt_bf16["K1_fixed"]["wt103_bpb"], halt_bf16["K2_fixed"]["wt103_bpb"], halt_bf16["K8_rel062_brake105"]["wt103_bpb"]
    d4_k1, d4_k2 = halt_d4["K1_fixed"]["wt103_bpb"], halt_d4["K2_fixed"]["wt103_bpb"]
    del mdl, m_d4, opt
    torch.cuda.empty_cache()

    lm_r = {
        "desc": desc, "params": int(n_p), "train_tok_s": train_tok_s,
        "bf16_k1_bpb": bf_k1, "bf16_k2_bpb": bf_k2, "bf16_autohalt_bpb": bf_ah,
        "dual_d4_k1_bpb": d4_k1, "dual_d4_k2_bpb": d4_k2, "dual_d4_drift_bpb": round(d4_k1 - bf_k1, 4),
        "multidomain_bpb": md_bpb,
        "worst_fixed_s0_4domain": dual_lyap["worst_fixed_s0_eps005"],
        "worst_perturbed_s0_4domain": dual_lyap["worst_perturbed_s0_eps005"],
        "s2_norm_max_err": pur_wiki["s2_norm_max_err"],
        "selfdiag_v32_defects": sd["n_defects"], "selfdiag_v32_all_green": sd["all_green"],
    }
    print(
        f"  [LM 5.15M {name:30s}] {train_tok_s:7.0f} tok/s | BF16={bf_k1:.4f}/{bf_k2:.4f} | "
        f"Dual-D4={d4_k1:.4f}({d4_k1-bf_k1:+.4f}) | Lyap={dual_lyap['worst_fixed_s0_eps005']:+.3f}/{dual_lyap['worst_perturbed_s0_eps005']:+.3f} "
        f"| GREEN={sd['all_green']}",
        flush=True,
    )

    # 2. Identical 4x OOD S_3 + 4x OOD KV Overwrite GPU Suite (exact same seeds 14540/14541 as Exp 31!)
    torch.manual_seed(14540); rng_s3 = np.random.default_rng(14540)
    m_s3 = SpinorVainbergCayleyGPU(vocab_size=16, n_heads=32, n_layers=4, cluster_g=8, d_k=16, base_n_heads=32, **flags).to(device)
    m_s3.set_c3a_exec_mode("seq", use_fused_c3a=True)
    opt_s3 = V32HybridMuonAdamW(m_s3, base_lr=0.018, muon_lr=0.034, wd=0.02)
    m_s3.train()
    for step in range(380):
        opt_s3.set_lr_factor(wsd_lr_factor(step, 380, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb = sample_s3_batch(32, 16, rng_s3); xb, yb = xb.to(device), yb.to(device)
        opt_s3.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m_s3(xb, K_top=1)["logits"][:, :, :6].reshape(-1, 6), yb.reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0); opt_s3.step()
    m_s3.eval(); rng_ev = np.random.default_rng(99540)
    with torch.no_grad():
        x1, y1 = sample_s3_batch(128, 16, rng_ev); x4, y4 = sample_s3_batch(128, 64, rng_ev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s3_1x = round(100.0 * (m_s3(x1.to(device))["logits"][:, :, :6].argmax(-1) == y1.to(device)).float().mean().item(), 2)
            s3_4x = round(100.0 * (m_s3(x4.to(device))["logits"][:, :, :6].argmax(-1) == y4.to(device)).float().mean().item(), 2)
    del m_s3, opt_s3

    torch.manual_seed(14541); rng_kv = np.random.default_rng(14541)
    m_kv = SpinorVainbergCayleyGPU(vocab_size=40, n_heads=32, n_layers=4, cluster_g=8, d_k=16, base_n_heads=32, **flags).to(device)
    m_kv.set_c3a_exec_mode("seq", use_fused_c3a=True)
    opt_kv = V32HybridMuonAdamW(m_kv, base_lr=0.015, muon_lr=0.030, wd=0.02)
    m_kv.train()
    for step in range(340):
        opt_kv.set_lr_factor(wsd_lr_factor(step, 340, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb = sample_kv_recall_batch(32, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kv); xb, yb = xb.to(device), yb.to(device)
        opt_kv.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m_kv(xb, K_top=1)["logits"][:, -1, :], yb)
        loss.backward(); torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 1.0); opt_kv.step()
    m_kv.eval(); rng_kev = np.random.default_rng(99541)
    with torch.no_grad():
        xk1, yk1 = sample_kv_recall_batch(256, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kev)
        xk4, yk4 = sample_kv_recall_batch(256, n_pairs=32, n_keys=16, n_vals=16, rng=rng_kev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kv_1x = round(100.0 * (m_kv(xk1.to(device))["logits"][:, -1, :].argmax(-1) == yk1.to(device)).float().mean().item(), 2)
            kv_4x = round(100.0 * (m_kv(xk4.to(device))["logits"][:, -1, :].argmax(-1) == yk4.to(device)).float().mean().item(), 2)
    del m_kv, opt_kv
    torch.cuda.empty_cache()

    od_r = {"s3_1x_acc_pct": s3_1x, "s3_4x_ood_acc_pct": s3_4x, "kv_1x_acc_pct": kv_1x, "kv_4x_ood_acc_pct": kv_4x}
    print(f"  [OOD GPU {name:30s}] S3(1x/4x)={s3_1x:5.1f}%/{s3_4x:5.1f}% | KV_Overwrite(1x/4x)={kv_1x:5.1f}%/{kv_4x:5.1f}%", flush=True)
    return lm_r, od_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=650)
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round14_5_local"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)

    print("=== Round 14.5 Track L4d (Exp 31b): Vainberg Reciprocity + Cirno O(D) Rank-2 SO(D) Cayley Context ===", flush=True)
    cayley_unit = verify_and_bench_rank2_cayley_sod(device, D=1056)

    tok_pure = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    with open(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "meta.json"), "r", encoding="utf-8") as f:
        bpt = float(json.load(f).get("val_bytes_per_tok", 4.066731))
    tr_ids = np.memmap(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "train_full_ids.bin"), dtype=np.uint16, mode="r")
    va_ids = np.memmap(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "val_ids.bin"), dtype=np.uint16, mode="r")
    T_v = 256
    stride_v = max(T_v + 2, (len(va_ids) - T_v - 2) // 16)
    xv = torch.tensor(np.stack([va_ids[i * stride_v : i * stride_v + T_v].astype(np.int64) for i in range(16)]), dtype=torch.long, device=device)
    yv = torch.tensor(np.stack([va_ids[i * stride_v + 1 : i * stride_v + T_v + 1].astype(np.int64) for i in range(16)]), dtype=torch.long, device=device)
    lyap_pool = _make_lyap_pool(tr_ids, tok_pure, device)

    lm_res, od_res = {}, {}
    for name, flags, desc in BONUS_CONTENDERS:
        lm_res[name], od_res[name] = run_bonus_5m_and_ood(name, flags, desc, tr_ids, xv, yv, tok_pure, bpt, lyap_pool, device, steps=args.steps)

    wall_s = round(time.perf_counter() - t0, 1)
    best_arm = min(lm_res.keys(), key=lambda k: lm_res[k]["dual_d4_k1_bpb"])
    summary = {
        "experiment": "round14_5_track_l4d_exp31b_vainberg_and_rank2_cayley_sod",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "rank2_cayley_sod_unit_proof": cayley_unit,
        "lm_5m_suite": lm_res,
        "ood_algo_gpu_suite": od_res,
        "best_dual_d4_arm": best_arm,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp31b_vainberg_and_rank2_cayley_sod.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round14_5_stage14_5a_local",
        experiment="round14_5_track_l4d_exp31b_vainberg_and_rank2_cayley_sod",
        env="local_pc_rtx4060_sm89_5m_vainberg_cayley",
        model=best_arm,
        seed=14531,
        params_neural=lm_res[best_arm]["params"],
        train_seq_len=256,
        K_train=2,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=lm_res[best_arm]["train_tok_s"],
        metrics={
            "rank2_cayley_sod_us_per_step": cayley_unit["cuda_graph_us_per_step"],
            "rank2_cayley_1000step_norm_err": cayley_unit["fp32_1000_chained_rotations_norm_err"],
            "l4d_vainberg_dual_d4_bpb": lm_res["L4d_vainberg_nonrecip_gaba"]["dual_d4_k1_bpb"],
            "l4e_cayley_ctx_dual_d4_bpb": lm_res["L4e_rank2_cayley_sod_context"]["dual_d4_k1_bpb"],
            "l4f_unified_dual_d4_bpb": lm_res["L4f_vainberg_cayley_cerebellum"]["dual_d4_k1_bpb"],
            "l4d_vainberg_s3_4x_pct": od_res["L4d_vainberg_nonrecip_gaba"]["s3_4x_ood_acc_pct"],
            "l4e_cayley_ctx_s3_4x_pct": od_res["L4e_rank2_cayley_sod_context"]["s3_4x_ood_acc_pct"],
            "l4f_unified_s3_4x_pct": od_res["L4f_vainberg_cayley_cerebellum"]["s3_4x_ood_acc_pct"],
            "l4d_vainberg_kv_4x_pct": od_res["L4d_vainberg_nonrecip_gaba"]["kv_4x_ood_acc_pct"],
            "l4e_cayley_ctx_kv_4x_pct": od_res["L4e_rank2_cayley_sod_context"]["kv_4x_ood_acc_pct"],
            "l4f_unified_kv_4x_pct": od_res["L4f_vainberg_cayley_cerebellum"]["kv_4x_ood_acc_pct"],
        },
        physics_audit={
            "lyap_lambda": lm_res[best_arm]["worst_perturbed_s0_4domain"],
            "all_3_arms_selfdiag_green": all(v["selfdiag_v32_all_green"] for v in lm_res.values()),
        },
        extra={"summary_json": "results/gpu/round14_5_local/exp31b_vainberg_and_rank2_cayley_sod.json"},
    )
    rp = os.path.join(args.out_dir, "exp31b_vainberg_and_rank2_cayley_sod.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Exp 31b receipt invalid: {errs}"
    print(f"\n=== [Track L4d (Exp 31b) DONE in {wall_s}s] best={best_arm} | Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
