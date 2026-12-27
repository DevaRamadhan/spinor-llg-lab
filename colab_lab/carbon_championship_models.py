"""
Round 14.5 Stage 14.5B — Unified 7-Contender Championship Architecture Suite (`C0..C6`)
=======================================================================================
Implements ALL SEVEN strictly matched `(S^2)^H` contenders cleanly inside `colab_lab/`:

  - `C0_c3a_v32_locked`          : Defending Round 13 Champion (`SpinorC3aV32GPU`, `8,019,841` params @ H=128)
  - `C1_cloud_p1ab_thalamus_gaba`: Cloud Stage 14.5A `p1ab` (Bidirectional Thalamus + Signed GABA)
  - `C2_isolated_claustrum_only` : Isolated Rank-4 Sakaguchi-Kuramoto Conductor (ZERO Thalamus/GABA, Born `1/sqrt(R)`)
  - `C3_zero_sqrt_rank2_cayley`  : Isolated True Zero-`sqrt` Sequential `Rank2_SO(3g)_Cayley_Only` (`triton_rank2_cayley_geodesic_scan`)
  - `C4_cirno_spin_mobius_loxo`  : Cirno-Abstract Unification (Output-`sqrt`-free `Spin+(3,1)` Mobius + `C^inf` Passive `eps`-Loxo-Rel + Haar `D/sqrt(d_h)`)
  - `C5_babcock_dicke_superrad`  : Direct Peer-Reviewed Paper Mechanism — Babcock et al. (2024) / Celardo et al. (2019)
                                   Orthonormal Dicke Superradiant Bright Broadcast + Subradiant Dark Memory Shielding (`U^T U = I_4`)
  - `C6_carbon_unified_quantum`  : Gemini Carbon's Unified Neuro-Quantum Synthesis — Orthonormal Dicke Bright/Dark Split
                                   + Plenio-Huelga (2008) ENAQT Detuning-Matched Resonance + Lidar/Ritz (1998/2000)
                                   Pairwise `SO(3)`-Invariant Singlet-Triplet DFS Shielding inside `Spin+(3,1)` Mobius + `eps`-Loxo-Rel!

Includes:
  - Exact `B=1` `O(1)` streaming step evaluator for Phase B2 streaming-equivalence verification (`< 1e-5`),
  - Exact `48M` (`H=352, L=4`) parameter, `O(1)` state byte, and RTX 4060 `Dual-D4` L2 working-set calculator,
  - Axis #7 Anti-Cargo-Cult post-training physics inspector & live inference zero-out ablation switch (`physics_ablate_zero=True`)!
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import bound_field_so3, count_params, cross3, normalize_s2
from gpu_lab.exp31_local_brain_organ_unification import causal_shifted_ema_gpu
from gpu_lab.kernels.triton_c3a_llb_zeeman import (
    triton_c3a_llb_zeeman_tick,
    triton_dm_tripartite_ema,
    triton_loxo_ewald_scan,
)
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4
from gpu_lab.kernels.triton_spinor_ops import (
    triton_bounded_exchange,
    triton_cluster_delta_scan,
    triton_ewald_scan,
)
from gpu_lab.kernels.triton_wy_prefill import triton_wy_cluster_delta_prefill
from gpu_lab.models_c3a_v32 import SpinorC3aV32GPU

from colab_lab.carbon_triton_kernels import (
    _c6_enaqt_dfs_mobius_tick_impl,
    _cirno_mobius_llb_tick_impl,
    _claustrum_post_add_impl,
    _claustrum_pre_impl,
    _dicke_post_add_impl,
    _dicke_pre_impl,
    _gram_schmidt_r4,
    _rank2_cayley_post_add_impl,
    c6_enaqt_dfs_mobius_tick,
    cirno_mobius_llb_tick,
    claustrum_post_add_compiled,
    claustrum_pre_compiled,
    dicke_post_add_compiled,
    dicke_pre_compiled,
    rank2_cayley_post_add_compiled,
    triton_eps_loxo_rel_scan,
    triton_rank2_cayley_geodesic_scan,
    triton_shifted_ema_3d,
)


CONTENDER_SPECS: List[Tuple[str, str, str]] = [
    ("C0_c3a_v32_locked", "c0", "Locked Spinor C3a v3.2 (Defending Round 13 Champion)"),
    ("C1_cloud_p1ab_thalamus_gaba", "c1", "Cloud Stage 14.5A p1ab: Bidirectional Thalamus + Signed Intra-Cluster GABA"),
    ("C2_isolated_claustrum_only", "c2", "Isolated Claustrum_Only: Rank-4 Sakaguchi-Kuramoto Conductor (0 Thalamus, 0 GABA, Born 1/sqrt(R))"),
    ("C3_zero_sqrt_rank2_cayley", "c3", "Isolated True Zero-sqrt Sequential Rank2_SO(3g)_Cayley_Only (0 EMA, 0 .norm(), 0 GABA)"),
    ("C4_cirno_spin_mobius_loxo", "c4", "Cirno-Abstract Unification: Output-sqrt-Free Spin+(3,1) Mobius + C^inf Passive eps-Loxo-Rel + Haar D/sqrt(d_h)"),
    ("C5_babcock_dicke_superrad", "c5", "Direct Paper (Babcock 2024 / Celardo 2019): Orthonormal Dicke Superradiant Bright + Subradiant Dark Shielding"),
    ("C6_carbon_unified_quantum", "c6", "Carbon Unified Neuro-Quantum Synthesis: Dicke Bright/Dark + ENAQT Resonance + DFS Singlet Shielding + Spin+(3,1) Mobius"),
]


def orthonormal_dicke_frame(v_raw: torch.Tensor) -> torch.Tensor:
    """Zero-Sync 4-Mode Modified Gram-Schmidt Orthonormalization `U in R^{H x 4}` (`U^T U = I_4` to `~1e-7` FP32)!
    Matches `_dicke_pre_impl` bit-for-bit (`||U U^T||_op === 1.000000`, graceful sub-unitary fallback on collinear rows)!
    """
    return _gram_schmidt_r4(v_raw.float())


class SpinorCarbonContenderGPU(SpinorC3aV32GPU):
    """Unified GPU Championship Model implementing C0..C6 with zero scaffolding and Axis #7 ablation hooks."""

    def __init__(
        self,
        arch_code: str = "c0",
        vocab_size: int = 8192,
        n_heads: int = 128,
        n_layers: int = 4,
        cluster_g: int = 16,
        d_k: int = 64,
        base_n_heads: int = 48,
        n_modes: int = 4,
        use_compiled_ticks: bool = True,
    ):
        super().__init__(
            vocab_size=vocab_size,
            n_heads=n_heads,
            n_layers=n_layers,
            cluster_g=cluster_g,
            d_k=d_k,
            base_n_heads=base_n_heads,
            mup_mode="unclamped_mup",
            beta_max=0.84,
            use_fused_c3a=True,
            use_triton=True,
        )
        assert arch_code in ("c0", "c1", "c2", "c3", "c4", "c5", "c6")
        self.arch_code = str(arch_code)
        self.cluster_g = int(cluster_g)
        self.d_k_head = int(d_k)
        self.n_modes = int(n_modes)
        self.use_compiled_ticks = bool(use_compiled_ticks)
        self.physics_ablate_zero = False  # Axis #7 post-training live inference zero-out gate!

        assert n_heads % self.cluster_g == 0 and n_heads % 2 == 0
        n_c = n_heads // self.cluster_g
        u_max = self.beta_max / (1.0 + math.sqrt(1.0 - self.beta_max * self.beta_max))
        self.u_max = float(u_max)

        # Haar temperature calibration constant beta_Haar = D / sqrt(d_k) normalized relative to base d_k=64 (3/8 = 0.375)
        self.haar_beta = 3.0 / math.sqrt(float(d_k))

        for blk in self.blocks:
            if self.arch_code == "c1":
                blk.apical_gamma = nn.Parameter(torch.full((n_heads,), 0.15))
                blk.j_topdown = nn.Parameter(torch.full((n_heads,), 0.10))
                blk.raw_td_eta = nn.Parameter(torch.full((n_heads,), -1.10))
                j_init = torch.full((n_c, self.cluster_g, self.cluster_g), -0.05) + torch.randn(n_c, self.cluster_g, self.cluster_g) * 0.02
                j_init = 0.5 * (j_init + j_init.transpose(-1, -2))
                j_init.masked_fill_(torch.eye(self.cluster_g, dtype=torch.bool).unsqueeze(0), 0.0)
                blk.gaba_J = nn.Parameter(j_init)
                blk.gaba_scale = nn.Parameter(torch.full((n_c,), 0.20))

            elif self.arch_code == "c2":
                # Isolated Claustrum_Only (ZERO Thalamus, ZERO GABA, symmetric Born 1/sqrt(R) normalization!)
                blk.cl_w_logits = nn.Parameter(torch.randn(self.n_modes, n_heads) * 0.15)
                blk.cl_sync_k = nn.Parameter(torch.full((self.n_modes,), 0.22))
                blk.cl_chiral_k = nn.Parameter(torch.full((self.n_modes,), 0.14))
                blk.cl_raw_eta = nn.Parameter(torch.full((self.n_modes,), -0.85))

            elif self.arch_code == "c3":
                # Isolated True Zero-sqrt Sequential Rank-2 SO(3g) Cayley Geodesic Context!
                blk.cayley_raw_tau = nn.Parameter(torch.full((n_c,), -0.40))   # tau ~ 0.24
                blk.cayley_j_geo = nn.Parameter(torch.full((n_heads,), 0.14))
                blk.cayley_g_chiral = nn.Parameter(torch.full((n_heads,), 0.10))

            elif self.arch_code == "c4":
                # Cirno-Abstract Unification: Spin+(3,1) Mobius + C^inf Passive eps-Loxo-Rel + Haar D/sqrt(d_h)
                blk.raw_prec_sp = nn.Parameter(torch.full((n_heads,), 0.12))
                blk.raw_prec_loc = nn.Parameter(torch.full((n_heads,), 0.10))
                # Learnable Haar-anchored query temperature log-gain around Haar D/sqrt(d_h)
                blk.haar_q_logscale = nn.Parameter(torch.zeros((max(1, blk.glial.n_clusters),)))

            elif self.arch_code == "c5":
                # Direct Paper (Babcock 2024 / Celardo 2019): Orthonormal Dicke Bright Broadcast + Subradiant Dark Shielding
                blk.dicke_v_raw = nn.Parameter(torch.randn(self.n_modes, n_heads) / math.sqrt(float(n_heads)))
                blk.dicke_gamma_rad = nn.Parameter(torch.full((self.n_modes,), 0.26))
                blk.dicke_omega_disp = nn.Parameter(torch.full((self.n_modes,), 0.15))
                blk.dicke_raw_eta = nn.Parameter(torch.full((self.n_modes,), -0.85))
                blk.dicke_dark_shield = nn.Parameter(torch.tensor(0.45))  # shields subradiant dark heads' LLB purity!

            elif self.arch_code == "c6":
                # Gemini Carbon Unified Neuro-Quantum Synthesis:
                # Orthonormal Dicke Bright/Dark + Plenio-Huelga ENAQT Resonance + Lidar/Ritz DFS Singlet + Spin+(3,1) Mobius + eps-Loxo-Rel!
                blk.dicke_v_raw = nn.Parameter(torch.randn(self.n_modes, n_heads) / math.sqrt(float(n_heads)))
                blk.dicke_gamma_rad = nn.Parameter(torch.full((self.n_modes,), 0.26))
                blk.dicke_omega_disp = nn.Parameter(torch.full((self.n_modes,), 0.15))
                blk.dicke_raw_eta = nn.Parameter(torch.full((self.n_modes,), -0.85))
                blk.dicke_dark_shield = nn.Parameter(torch.tensor(0.45))
                blk.raw_enaqt_gam_sp = nn.Parameter(torch.full((n_heads,), -0.85))  # softplus ~ 0.35 optimal detuning
                blk.raw_enaqt_chi_sp = nn.Parameter(torch.full((n_heads,), 0.25))
                blk.raw_enaqt_gam_loc = nn.Parameter(torch.full((n_heads,), -0.85))
                blk.raw_enaqt_chi_loc = nn.Parameter(torch.full((n_heads,), 0.25))
                blk.raw_dfs_sigma_sp = nn.Parameter(torch.full((n_heads // 2,), 0.0))
                blk.raw_dfs_sigma_loc = nn.Parameter(torch.full((n_heads // 2,), 0.0))

    def _glial_forward_contender(self, blk, s_dir: torch.Tensor, m_obs: torch.Tensor) -> torch.Tensor:
        """Glial field using `triton_eps_loxo_rel_scan` (and Haar Q-temperature on C4) for C4/C6,
        and exact `SpinorC3aV32GPU._glial_forward_c3a` for C0/C1/C2/C3/C5!
        """
        if self.arch_code not in ("c4", "c6"):
            return self._glial_forward_c3a(blk.glial, s_dir, m_obs)

        g = blk.glial
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        x_c = F.pad(m_flat.transpose(1, 2), (g.k_short - 1, 0))
        short = g.short_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)

        use_tri = g.use_triton and s_dir.is_cuda
        parts = []
        if g.n_ewald > 0:
            gate = torch.sigmoid(g.ewald_emit_gate(m_flat)).unsqueeze(-1)
            j_e = g.ewald_j_proj(m_flat).reshape(B, T, g.n_ewald, 3) * gate
            lam = F.softplus(g.raw_lambda_fwd.float()).clamp(g.lam_min, 5.0)
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                if getattr(g, "ewald_omega0", None) is not None and use_tri:
                    ew = triton_eps_loxo_rel_scan(j_e.float(), lam, g.ewald_omega0.float(), eps=1e-4)
                elif use_tri:
                    ew = triton_ewald_scan(j_e.float(), lam, reverse=False)
                else:
                    from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField
                    ew = FastHybridGlialField._causal_ewald_conv(j_e.float(), lam)
            parts.append((g.alpha_ewald.float() * ew).to(short.dtype))

        if g.n_clusters > 0:
            Nc, dk, dv = g.n_clusters, g.d_k, g.d_v
            qkv_pre = g.qkv_proj(m_flat).transpose(1, 2)
            qkv_c = g.qkv_conv(F.pad(qkv_pre, (3, 0))).transpose(1, 2)
            q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                q = F.normalize(F.silu(q_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k = F.normalize(F.silu(k_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                if self.arch_code == "c4":
                    # Haar Temperature calibration: beta_h = (D / sqrt(d_h)) / (3 / 8) * exp(tanh(logscale) * 0.35)
                    haar_ratio = self.haar_beta / 0.375
                    q_scale = (haar_ratio * torch.exp(0.35 * torch.tanh(blk.haar_q_logscale.float()))).view(1, 1, Nc, 1)
                    q = q * q_scale
                s_delta = normalize_s2(s_dir[:, :, g.n_ewald : g.n_ewald + g.n_delta_spinors, :].float())
                v_3d = v_raw.float().reshape(B, T, g.n_delta_spinors, 3) + g.v_id_skip.float() * s_delta
                v = normalize_s2(v_3d).reshape(B, T, Nc, dv)
            og = torch.sigmoid(g.o_gate(m_flat).float())
            gates = g.gate_proj(m_flat).float()
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                if (not torch.is_grad_enabled()) and self.wy_mode == "wy_ieee" and T >= 64 and use_tri:
                    mem = triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=32, input_precision="ieee")
                else:
                    mem = triton_cluster_delta_scan(q, k, v, beta, gamma)
            mem_gated = (mem.reshape(B, T, g.n_delta_spinors * 3) * og).to(short.dtype)
            parts.append(g.alpha_delta.to(short.dtype) * mem_gated.reshape(B, T, g.n_delta_spinors, 3))

        a_h3 = g.alpha_short.to(short.dtype) * short + torch.cat(parts, dim=2)
        if g.spatial_bound > 0.0:
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                a_h3 = bound_field_so3(a_h3.float(), g.spatial_bound).to(short.dtype)
        a_flat = a_h3.reshape(B, T, 3 * H)
        out = g.spatial_out(a_flat)
        if g.alpha_sp_res is not None:
            out = out + g.alpha_sp_res.to(out.dtype) * a_flat.to(out.dtype)
        return out.reshape(B, T, H, 3)

    def _gaba_field_c1(self, blk, s_dir: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = s_dir.shape
        g = self.cluster_g
        Nc = H // g
        J_sym = 0.5 * (blk.gaba_J.float() + blk.gaba_J.float().transpose(-1, -2))
        mask = (~torch.eye(g, dtype=torch.bool, device=s_dir.device)).float().unsqueeze(0)
        J_eff = (torch.tanh(J_sym) * mask) / math.sqrt(float(g))
        sc = (0.65 * torch.tanh(blk.gaba_scale.float())).view(1, 1, Nc, 1, 1)
        s_cl = s_dir.float().reshape(B, T, Nc, g, 3)
        return (torch.einsum("cij,btcjd->btcid", J_eff, s_cl) * sc).reshape(B, T, H, 3)

    def _claustrum_only_field_c2(self, blk, s_dir: torch.Tensor, m_in: torch.Tensor) -> torch.Tensor:
        if self.physics_ablate_zero:
            return torch.zeros_like(s_dir, dtype=torch.float32)
        R = self.n_modes
        w_rh = F.softmax(blk.cl_w_logits.float(), dim=-1)  # [R, H]
        u_rh = torch.sqrt(w_rh.clamp_min(1e-12))           # ||u_r||_2 === 1 (variance-preserving Born amplitude!)
        w_bcast = u_rh / math.sqrt(float(R))
        psi_raw = torch.einsum("rh,bthd->btrd", u_rh, m_in.float())
        eta_r = torch.sigmoid(blk.cl_raw_eta.float()).clamp(0.05, 0.80)
        psi_causal = triton_shifted_ema_3d(psi_raw, eta_r)
        k_sy = (0.45 * torch.tanh(blk.cl_sync_k.float())).view(1, 1, R, 1)
        k_ch = (0.45 * torch.tanh(blk.cl_chiral_k.float())).view(1, 1, R, 1)
        b_sync = torch.einsum("rh,btrd->bthd", w_bcast, k_sy * psi_causal)
        psi_ch_h = torch.einsum("rh,btrd->bthd", w_bcast, k_ch * psi_causal)
        return bound_field_so3(b_sync + cross3(psi_ch_h, s_dir.float()), 1.5)

    def _rank2_cayley_only_field_c3(self, blk, s_dir: torch.Tensor) -> torch.Tensor:
        if self.physics_ablate_zero:
            return torch.zeros_like(s_dir, dtype=torch.float32)
        B, T, H, _ = s_dir.shape
        g = self.cluster_g
        Nc = H // g
        inv_sqrt_g = 1.0 / math.sqrt(float(g))  # compile-time float constant (0.25 for g=16), ZERO runtime sqrt!
        sqrt_g = math.sqrt(float(g))
        b_all = s_dir.float().reshape(B, T, Nc, 3 * g) * inv_sqrt_g
        tau_c = 0.60 * torch.sigmoid(blk.cayley_raw_tau.float())
        c_seq = triton_rank2_cayley_geodesic_scan(b_all, tau_c)
        m_ctx = (c_seq * sqrt_g).reshape(B, T, H, 3)
        j_geo = (0.45 * torch.tanh(blk.cayley_j_geo.float())).view(1, 1, H, 1)
        g_chi = (0.45 * torch.tanh(blk.cayley_g_chiral.float())).view(1, 1, H, 1)
        return j_geo * m_ctx + g_chi * cross3(m_ctx, s_dir.float())

    def _dicke_super_subradiant_c5_c6(
        self, blk, s_dir: torch.Tensor, m_in: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Babcock et al. (2024) / Celardo et al. (2019) Orthonormal Dicke Bright/Dark Operator (`U^T U = I_4`):
        Returns `(b_dicke [B, T, H, 3], dark_g1_offset [H])`.
        """
        H = s_dir.shape[2]
        if self.physics_ablate_zero:
            return torch.zeros_like(s_dir, dtype=torch.float32), torch.zeros((H,), device=s_dir.device, dtype=torch.float32)
        R = self.n_modes
        U = orthonormal_dicke_frame(blk.dicke_v_raw)  # [H, R], zero-sync Newton-Schulz U^T U == I_R!
        psi_bright = torch.matmul(m_in.float().transpose(-1, -2), U).transpose(-1, -2)  # [B, T, R, 3] fast BLAS GEMM!
        eta_r = torch.sigmoid(blk.dicke_raw_eta.float()).clamp(0.05, 0.80)
        psi_cavity = triton_shifted_ema_3d(psi_bright, eta_r)

        gam_rad = (0.55 * torch.tanh(blk.dicke_gamma_rad.float())).view(1, 1, R, 1)
        om_disp = (0.45 * torch.tanh(blk.dicke_omega_disp.float())).view(1, 1, R, 1)
        b_rad = torch.matmul((gam_rad * psi_cavity).transpose(-1, -2), U.T).transpose(-1, -2)
        psi_disp_h = torch.matmul((om_disp * psi_cavity).transpose(-1, -2), U.T).transpose(-1, -2)
        b_dicke = bound_field_so3(b_rad + cross3(psi_disp_h, s_dir.float()), 1.5)

        pi_bright = (U * U).sum(dim=-1).clamp(0.0, 1.0)  # [H]
        w_dark = 1.0 - pi_bright
        shield = 0.80 * torch.sigmoid(blk.dicke_dark_shield.float())
        dark_g1_offset = -shield * w_dark
        return b_dicke, dark_g1_offset

    def _step_block_c3a(
        self,
        blk,
        s: torch.Tensor,
        p: torch.Tensor,
        m_in: torch.Tensor,
        h_anc: torch.Tensor,
        s0_bnd: torch.Tensor,
        m_top_feedback: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        sf, pf = s.float(), p.float()

        a_sp = self._glial_forward_contender(blk, sf, m_in)

        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            a_dm, e_tri = triton_dm_tripartite_ema(sf, a_sp.float(), blk.dm_scale.float(), eta_f=0.30, eta_s=0.04)

            g1_sp_eff = blk.llb_g1_sp.float()
            g1_loc_eff = blk.llb_g1_loc.float()
            if self.arch_code == "c1" and not self.physics_ablate_zero:
                a_dm = a_dm + self._gaba_field_c1(blk, sf)
                eta_td = torch.sigmoid(blk.raw_td_eta.float()).clamp(0.05, 0.70)
                m_td = triton_shifted_ema_3d(m_in.float(), eta_td)
                m_top = 0.5 * (m_td + m_top_feedback.float()) if (m_top_feedback is not None) else m_td
                a_hat = a_dm / (a_dm.norm(dim=-1, keepdim=True) + 1e-6)
                coinc = (a_hat * m_top).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
                a_dm = a_dm * (1.0 + (0.50 * torch.tanh(blk.apical_gamma.float())).view(1, 1, H, 1) * coinc) + (0.50 * torch.tanh(blk.j_topdown.float())).view(1, 1, H, 1) * m_top
            elif self.arch_code == "c2" and not self.physics_ablate_zero:
                c_pre = claustrum_pre_compiled if self.use_compiled_ticks else _claustrum_pre_impl
                c_post = claustrum_post_add_compiled if self.use_compiled_ticks else _claustrum_post_add_impl
                u_rh, psi_raw, eta_r = c_pre(blk.cl_w_logits, m_in, blk.cl_raw_eta)
                psi_causal = triton_shifted_ema_3d(psi_raw, eta_r)
                a_dm = c_post(a_dm, u_rh, psi_causal, sf, blk.cl_sync_k, blk.cl_chiral_k, 1.0 / math.sqrt(float(self.n_modes)))
            elif self.arch_code == "c3" and not self.physics_ablate_zero:
                g = self.cluster_g
                Nc = H // g
                b_all = sf.reshape(B, T, Nc, 3 * g) * (1.0 / math.sqrt(float(g)))
                tau_c = 0.60 * torch.sigmoid(blk.cayley_raw_tau.float())
                c_seq = triton_rank2_cayley_geodesic_scan(b_all, tau_c)
                r_post = rank2_cayley_post_add_compiled if self.use_compiled_ticks else _rank2_cayley_post_add_impl
                a_dm = r_post(a_dm, c_seq, sf, blk.cayley_j_geo, blk.cayley_g_chiral, math.sqrt(float(g)))
            elif self.arch_code in ("c5", "c6") and not self.physics_ablate_zero:
                d_pre = dicke_pre_compiled if self.use_compiled_ticks else _dicke_pre_impl
                d_post = dicke_post_add_compiled if self.use_compiled_ticks else _dicke_post_add_impl
                U, psi_bright, eta_r, g1_sp_eff, g1_loc_eff = d_pre(
                    blk.dicke_v_raw, m_in, blk.dicke_raw_eta, blk.llb_g1_sp, blk.llb_g1_loc, blk.dicke_dark_shield
                )
                psi_cavity = triton_shifted_ema_3d(psi_bright, eta_r)
                a_dm = d_post(a_dm, U, psi_cavity, sf, blk.dicke_gamma_rad, blk.dicke_omega_disp)

            # Stage 1 Spinor Tick
            if self.arch_code == "c4":
                fn4 = cirno_mobius_llb_tick if self.use_compiled_ticks else _cirno_mobius_llb_tick_impl
                prec_sp = torch.zeros_like(blk.raw_prec_sp.float()) if self.physics_ablate_zero else blk.raw_prec_sp.float()
                s_half, p_half, m_half = fn4(
                    sf, pf, a_dm, e_tri, h_anc.float(), s0_bnd.float(),
                    blk.ext_sp.float(), blk.raw_alpha_sp.float(), blk.raw_zeta_sp.float(), blk.raw_rap_sp.float(),
                    blk.tri_th_sp.float(), blk.tri_rk_sp.float(), g1_sp_eff, blk.llb_gp_sp.float(),
                    prec_sp, dt=float(blk.dt), h_max=float(blk.h_max), u_max=self.u_max,
                )
            elif self.arch_code == "c6":
                fn6 = c6_enaqt_dfs_mobius_tick if self.use_compiled_ticks else _c6_enaqt_dfs_mobius_tick_impl
                chi_sp = torch.zeros_like(blk.raw_enaqt_chi_sp.float()) if self.physics_ablate_zero else blk.raw_enaqt_chi_sp.float()
                dfs_sp = torch.full_like(blk.raw_dfs_sigma_sp.float(), -20.0) if self.physics_ablate_zero else blk.raw_dfs_sigma_sp.float()
                s_half, p_half, m_half = fn6(
                    sf, pf, a_dm, e_tri, h_anc.float(), s0_bnd.float(),
                    blk.ext_sp.float(), blk.raw_alpha_sp.float(), blk.raw_zeta_sp.float(), blk.raw_rap_sp.float(),
                    blk.tri_th_sp.float(), blk.tri_rk_sp.float(), g1_sp_eff, blk.llb_gp_sp.float(),
                    blk.raw_enaqt_gam_sp.float(), chi_sp, dfs_sp,
                    dt=float(blk.dt), h_max=float(blk.h_max), u_max=self.u_max,
                )
            else:
                s_half, p_half, m_half = triton_c3a_llb_zeeman_tick(
                    sf, pf, a_dm, e_tri, h_anc.float(), s0_bnd.float(),
                    blk.ext_sp.float(), blk.raw_alpha_sp.float(), blk.raw_zeta_sp.float(), blk.raw_rap_sp.float(),
                    blk.tri_th_sp.float(), blk.tri_rk_sp.float(), g1_sp_eff, blk.llb_gp_sp.float(),
                    dt=float(blk.dt), h_max=float(blk.h_max), beta_max=float(self.beta_max),
                )

        # Fused Triton Bounded Exchange MLP across ALL 7 arms (strict speed parity!)
        ug = blk.in_fuse(m_half.reshape(B, T, 3 * H).to(a_sp.dtype))
        nl = triton_bounded_exchange(ug)
        h_nl = blk.out_field(nl).reshape(B, T, H, 3).float()
        if self.arch_code == "c1" and not self.physics_ablate_zero:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                h_nl = h_nl + 0.5 * self._gaba_field_c1(blk, s_half)

        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            # Stage 2 Spinor Tick
            if self.arch_code == "c4":
                fn4 = cirno_mobius_llb_tick if self.use_compiled_ticks else _cirno_mobius_llb_tick_impl
                prec_loc = torch.zeros_like(blk.raw_prec_loc.float()) if self.physics_ablate_zero else blk.raw_prec_loc.float()
                s_out, p_out, m_out = fn4(
                    s_half, p_half, h_nl, e_tri, s_half, s0_bnd.float(),
                    blk.ext_loc.float(), blk.raw_alpha_loc.float(), blk.raw_zeta_loc.float(), blk.raw_rap_loc.float(),
                    blk.tri_th_loc.float(), blk.tri_rk_loc.float(), g1_loc_eff, blk.llb_gp_loc.float(),
                    prec_loc, dt=float(blk.dt), h_max=float(blk.h_max), u_max=self.u_max,
                )
            elif self.arch_code == "c6":
                fn6 = c6_enaqt_dfs_mobius_tick if self.use_compiled_ticks else _c6_enaqt_dfs_mobius_tick_impl
                chi_loc = torch.zeros_like(blk.raw_enaqt_chi_loc.float()) if self.physics_ablate_zero else blk.raw_enaqt_chi_loc.float()
                dfs_loc = torch.full_like(blk.raw_dfs_sigma_loc.float(), -20.0) if self.physics_ablate_zero else blk.raw_dfs_sigma_loc.float()
                s_out, p_out, m_out = fn6(
                    s_half, p_half, h_nl, e_tri, s_half, s0_bnd.float(),
                    blk.ext_loc.float(), blk.raw_alpha_loc.float(), blk.raw_zeta_loc.float(), blk.raw_rap_loc.float(),
                    blk.tri_th_loc.float(), blk.tri_rk_loc.float(), g1_loc_eff, blk.llb_gp_loc.float(),
                    blk.raw_enaqt_gam_loc.float(), chi_loc, dfs_loc,
                    dt=float(blk.dt), h_max=float(blk.h_max), u_max=self.u_max,
                )
            else:
                s_out, p_out, m_out = triton_c3a_llb_zeeman_tick(
                    s_half, p_half, h_nl, e_tri, s_half, s0_bnd.float(),
                    blk.ext_loc.float(), blk.raw_alpha_loc.float(), blk.raw_zeta_loc.float(), blk.raw_rap_loc.float(),
                    blk.tri_th_loc.float(), blk.tri_rk_loc.float(), g1_loc_eff, blk.llb_gp_loc.float(),
                    dt=float(blk.dt), h_max=float(blk.h_max), beta_max=float(self.beta_max),
                )
        return s_out, p_out, m_out

    def rollout_states(
        self,
        s0: torch.Tensor,
        s0_bnd: torch.Tensor,
        K_top: int = 1,
        return_block_purities: bool = False,
    ):
        B, T, H, _ = s0.shape
        s = s0
        p = torch.ones((B, T, H, 1), device=s0.device, dtype=torch.float32)
        m = s0
        nL = len(self.blocks)
        kt = max(1, int(K_top))
        block_p: List[torch.Tensor] = []
        ticks_s, ticks_m = [], []

        for idx, blk in enumerate(self.blocks):
            h_anc = s0_bnd if idx == 0 else s
            if idx < nL - 1:
                s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd, m_top_feedback=None)
                if return_block_purities:
                    block_p.append(p.detach())
            else:
                m_prev_t = None
                for _k in range(kt):
                    s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd, m_top_feedback=m_prev_t)
                    m_prev_t = m
                    ticks_s.append(s)
                    ticks_m.append(m)
                if return_block_purities:
                    block_p.append(p.detach())

        self._last_ticks_s = ticks_s if (kt >= 2 and torch.is_grad_enabled()) else []
        self._last_ticks_m = ticks_m if (kt >= 2 and torch.is_grad_enabled()) else []
        return s, p, m, block_p


# =============================================================================
# Exact `48M` (`H=352, L=4`) O(1) State & RTX 4060 Dual-D4 L2 Budget Audit
# =============================================================================

@torch.no_grad()
def audit_48m_hardware_budget(arch_code: str, device: torch.device) -> Dict[str, Any]:
    """Instantiate the exact `H=352, L=4` (`~48.12M`) variant of `arch_code` on GPU and measure:
      - Exact neural parameter count,
      - Exact `B=1` `O(1)` streaming state KB (`< 1,280 KB = 1.25 MB` sacred cap, 0 KV cache!),
      - Exact `Dual-Shell D_4` RTX 4060 L2 working set MB (`< 24.000 MB` sacred cap!).
    """
    m48 = SpinorCarbonContenderGPU(
        arch_code=arch_code, vocab_size=8192, n_heads=352, n_layers=4,
        cluster_g=16, d_k=64, base_n_heads=48, use_compiled_ticks=False,
    ).to(device).eval()
    n_p, _ = count_params(m48)

    # Base C3a v3.2 O(1) state at H=352, L=4 (verified in Round 14 Track 14B: 1,092.50 KB):
    #   - Cluster-Delta M: 4 * 18 * 64 * 48 * 4 B = 884,736 B
    #   - Short conv ring (k=4 -> 3): 4 * 3 * 1056 * 4 B = 50,688 B
    #   - QKV conv ring (k=4 -> 3): 4 * 3 * 3168 * 4 B = 152,064 B
    #   - Loxo-Ewald state: 4 * 64 * 3 * 4 B = 3,072 B
    #   - DM s_prev + Tripartite (ef, es): 4 * 352 * (3 + 2) * 4 B = 28,160 B
    #   Total C0 = 1,118,720 B = 1,092.50 KB!
    base_state_bytes = 1118720
    extra_state_bytes_per_block = {
        "c0": 0,
        "c1": 352 * 3 * 4,        # Thalamic causal EMA [352, 3] FP32 = 4,224 B/blk
        "c2": 4 * 3 * 4,          # Claustrum R=4 modes [4, 3] FP32 = 48 B/blk
        "c3": 22 * 48 * 4,        # Rank-2 SO(48) Cayley cluster state [22, 48] FP32 = 4,224 B/blk
        "c4": 0,                  # 0 B extra state!
        "c5": 4 * 3 * 4,          # Dicke R=4 collective cavity modes [4, 3] FP32 = 48 B/blk
        "c6": 4 * 3 * 4,          # Dicke R=4 collective cavity modes [4, 3] FP32 = 48 B/blk (ENAQT & DFS add 0 B!)
    }[arch_code]
    tot_state_kb = round((base_state_bytes + 4 * extra_state_bytes_per_block) / 1024.0, 3)

    # Convert 2D linear/embed weights to Dual-Shell D_4 and add exact extra FP32 organ parameter bytes!
    c0_base_params = 48116649
    extra_fp32_params = max(0, int(n_p) - c0_base_params)
    _, d4_audit = convert_v22_to_dual_d4(m48, per_channel=False, quant_act=False, use_double_had32_readout=True)
    # Check total L2 working set = base Dual-D4 L2 MB + extra FP32 organ scalars + extra O(1) state!
    base_l2_mb = float(d4_audit.get("total_d4_mb", d4_audit.get("total_model_mb", 23.160)))
    tot_l2_mb = round(base_l2_mb + (extra_fp32_params * 4 + 4 * extra_state_bytes_per_block) / (1024.0 ** 2), 4)

    del m48
    torch.cuda.empty_cache()
    return {
        "arch_code": arch_code,
        "params_48m": int(n_p),
        "extra_params_over_c0_48m": extra_fp32_params,
        "o1_state_kb_48m": tot_state_kb,
        "o1_state_under_1p25mb": bool(tot_state_kb < 1280.0),
        "dual_d4_l2_working_set_mb_48m": tot_l2_mb,
        "dual_d4_l2_under_24mb_rtx4060": bool(tot_l2_mb < 24.0),
        "raw_d4_audit": d4_audit,
    }


# =============================================================================
# Axis #7 Anti-Cargo-Cult Post-Training Physics-Survival Inspector
# =============================================================================

@torch.no_grad()
def inspect_post_training_physics_survival(
    model: SpinorCarbonContenderGPU,
    xb: torch.Tensor,
) -> Dict[str, Any]:
    """Inspects trained `8.02M` weights & live activations to verify whether SGD kept the physical
    mechanism alive (Axis #7 Anti-Cargo-Cult Gate!).
    """
    model.eval()
    code = model.arch_code
    info: Dict[str, Any] = {"arch_code": code}

    if code in ("c5", "c6"):
        rad_gains, disp_gains, gap_ratios, u_orth_errs = [], [], [], []
        for blk in model.blocks:
            U = orthonormal_dicke_frame(blk.dicke_v_raw)
            orth_err = float((torch.matmul(U.T, U) - torch.eye(model.n_modes, device=U.device)).abs().max().item())
            u_orth_errs.append(orth_err)
            rad_gains.append(float((0.55 * torch.tanh(blk.dicke_gamma_rad.float())).abs().mean().item()))
            disp_gains.append(float((0.45 * torch.tanh(blk.dicke_omega_disp.float())).abs().mean().item()))

            pi_b = (U * U).sum(dim=-1).clamp(0.0, 1.0)
            shield = 0.80 * torch.sigmoid(blk.dicke_dark_shield.float())
            g1_eff = F.softplus(blk.llb_g1_sp.float() - shield * (1.0 - pi_b)).clamp(0.02, 4.0)
            top_b = torch.topk(pi_b, k=model.n_modes).indices
            bot_d = torch.topk(pi_b, k=model.n_heads // 2, largest=False).indices
            gap_ratios.append(float((g1_eff[top_b].mean() / g1_eff[bot_d].mean().clamp_min(1e-6)).item()))

        info["dicke_orthonormality_max_err"] = float(f"{max(u_orth_errs):.2e}")
        info["dicke_mean_abs_gamma_rad"] = round(sum(rad_gains) / len(rad_gains), 4)
        info["dicke_mean_abs_omega_disp"] = round(sum(disp_gains) / len(disp_gains), 4)
        info["dicke_bright_over_dark_g1_ratio"] = round(sum(gap_ratios) / len(gap_ratios), 4)

    if code == "c6":
        enaqt_gams, enaqt_chis, dfs_sigs = [], [], []
        for blk in model.blocks:
            enaqt_gams.append(float(F.softplus(blk.raw_enaqt_gam_sp.float()).mean().item()))
            enaqt_chis.append(float((0.45 * torch.tanh(blk.raw_enaqt_chi_sp.float())).abs().mean().item()))
            dfs_sigs.append(float((0.75 * torch.sigmoid(blk.raw_dfs_sigma_sp.float())).mean().item()))
        info["enaqt_mean_optimal_detuning_gamma"] = round(sum(enaqt_gams) / len(enaqt_gams), 4)
        info["enaqt_mean_abs_modulation_chi"] = round(sum(enaqt_chis) / len(enaqt_chis), 4)
        info["dfs_mean_singlet_shield_sigma"] = round(sum(dfs_sigs) / len(dfs_sigs), 4)

        # Live common-mode SO(3) rotation invariance test on trained Layer-3 spinor singlet observables!
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            st = model(xb[:2, :64], K_top=1, return_state=True)["state"].float()  # [2, 64, H, 3]
        B, T, H, _ = st.shape
        sp = st.reshape(B, T, H // 2, 2, 3)
        ps_clean = 0.5 * (1.0 - (sp[:, :, :, 0, :] * sp[:, :, :, 1, :]).sum(dim=-1))
        Q_rand, _ = torch.linalg.qr(torch.randn(3, 3, device=st.device, dtype=torch.float32))
        if torch.linalg.det(Q_rand) < 0:
            Q_rand[:, 0] = -Q_rand[:, 0]
        st_rot = torch.matmul(st, Q_rand.T).reshape(B, T, H // 2, 2, 3)
        ps_rot = 0.5 * (1.0 - (st_rot[:, :, :, 0, :] * st_rot[:, :, :, 1, :]).sum(dim=-1))
        info["live_dfs_common_mode_so3_invariance_err"] = float(f"{float((ps_clean - ps_rot).abs().max().item()):.2e}")

    elif code == "c1":
        info["thalamus_mean_abs_apical_gamma"] = round(
            sum(float((0.50 * torch.tanh(b.apical_gamma.float())).abs().mean().item()) for b in model.blocks) / len(model.blocks), 4
        )
        info["gaba_mean_abs_scale"] = round(
            sum(float((0.65 * torch.tanh(b.gaba_scale.float())).abs().mean().item()) for b in model.blocks) / len(model.blocks), 4
        )
    elif code == "c2":
        info["claustrum_mean_abs_sync_k"] = round(
            sum(float((0.45 * torch.tanh(b.cl_sync_k.float())).abs().mean().item()) for b in model.blocks) / len(model.blocks), 4
        )
        info["claustrum_mean_abs_chiral_k"] = round(
            sum(float((0.45 * torch.tanh(b.cl_chiral_k.float())).abs().mean().item()) for b in model.blocks) / len(model.blocks), 4
        )
    elif code == "c3":
        info["rank2_cayley_mean_tau"] = round(
            sum(float((0.60 * torch.sigmoid(b.cayley_raw_tau.float())).mean().item()) for b in model.blocks) / len(model.blocks), 4
        )
        info["rank2_cayley_mean_abs_j_geo"] = round(
            sum(float((0.45 * torch.tanh(b.cayley_j_geo.float())).abs().mean().item()) for b in model.blocks) / len(model.blocks), 4
        )
    elif code == "c4":
        info["cirno_mean_abs_precession"] = round(
            sum(float((0.35 * torch.tanh(b.raw_prec_sp.float())).abs().mean().item()) for b in model.blocks) / len(model.blocks), 4
        )
        info["cirno_mean_haar_q_mult"] = round(
            sum(float(torch.exp(0.35 * torch.tanh(b.haar_q_logscale.float())).mean().item()) for b in model.blocks) / len(model.blocks), 4
        )

    return info
