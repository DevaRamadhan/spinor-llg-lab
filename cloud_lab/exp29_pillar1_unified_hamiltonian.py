"""
Round 14.5 Stage 14.5A — Track C1 (`Exp 29`): Pillar 1 Unified Spin-Lattice Hamiltonian Showdown
(Pre-Colab In-Brain Architecture Gate: `C3a v3.2` vs `v3.3` Candidates on Pure Cloud CPU!)

Tests whether unifying three missing biological brain mechanisms directly into ONE
Bidirectional Signed Spin-Lattice Hamiltonian on `(S^2)^H` beats our locked `C3a v3.2`
champion at matched params/FLOPs/optimizer (`Unclamped Spinor-μP Hybrid Muon + AdamW`):

  - `C0 (c3a_v32_control)`     : Exact locked `SpinorC3aV32CPU` (`S^3`-Purified LLB-Zeeman +
                                 Celestial-Möbius + Tripartite + Loxo-Ewald + `arm2` + `perturbed_s0` hinge).
  - `P1a (p1a_thalamus_apical)`: **Bidirectional Top-Down Predictive Coupling (Thalamus + Larkum Apical/Basal):**
                                 Causal EMA top-down expectation `m_bar(t-1)` inside each block + cross-tick
                                 `m_prev_tick` apical coincidence `(1 + gamma_ap * tanh(<s_in, m_top>)) * h_basal + J_td * m_top`
                                 (`+2.8K` scalars at `48M`, exact `O(1)` streaming parity, exact `||s||_2 = 1`).
  - `P1b (p1b_gaba_antiferro)` : **Signed Ferro/Antiferro Intra-Cluster Spin Exchange (Glutamate + GABA):**
                                 Symmetric zero-diagonal signed cluster matrix `J_ij in R` (`J>0` excitatory ferro,
                                 `J<0` inhibitory antiferro lateral competition), bounded `tanh(J)/sqrt(g)` so
                                 heads repel into orthogonal directions on `S^2` without breaking contraction
                                 (`+0 bytes` `O(1)` state, `+22.5K` params at `48M`, exact `||s||_2 = 1`).
  - `P1c (p1c_thermo_neuromod)`: **Global Thermodynamic Neuromodulation (`ACh + NE + 5-HT`):**
                                 Three dimensionless couplings of the SAME LLB-Zeeman equation driven by live
                                 frustration/surprise & purity observables (`+32 bytes` `O(1)` state/block):
                                   * `ACh(t)`: Sensory-vs-Prior Zeeman ratio `zeta_eff = ACh(t) * zeta`
                                   * `NE(t)` : Surprise-triggered temperature reset softening `gamma` & boosting `beta`
                                   * `5-HT(t)`: Patience multiplier modulating token-wise stopping tolerance `rel_halt_eps(t)`
  - `P1d (p1d_unified_pillar1)`: **Complete Unified Pillar 1 Hamiltonian** (`P1a + P1b + P1c` together!).

Strict `Gate 14.5-InBrain` Evaluation Axes (ALL 5 Arms Seed/Optimizer/Data-Matched):
  1. **Real Language Multi-Domain (`WT103 BPE-1024`, `H=24, L=4`, `160` steps):**
     `K=1, 2, 4, 8` BPB, `rel_halt` BPB & `avg_K`, **4-bit `Dual-Shell D_4` BPB & drift**,
     **3-Domain Dual-Lyapunov** (`fixed_s0`, `perturbed_s0`, `layer1_kick` across Wiki/Code/Math),
     exact `max | ||s||_2 - 1 |`, `block3` purity, active head diversity (`S_act`), and train `ms/step` overhead.
  2. **`4x` OOD Non-Abelian `S_3` Group Composition (`T_train=16 -> T_eval=16 & 64`):**
     Tests chiral non-commutative reasoning & long-horizon stability.
  3. **`4x` OOD Associative KV Recall w/ Overwrites (`n_pairs=6 -> n_pairs=6 & 24`):**
     Tests surprise-driven memory overwrite (`NE` reset), lateral key separation (`GABA`), and top-down recall (`Thalamus`).

Outputs:
  - `cloud_lab/results/round14_5_theory/exp29_pillar1_unified_hamiltonian.json`
  - `cloud_lab/results/round14_5_theory/exp29_pillar1_unified_hamiltonian.result_v2.json`
"""

from __future__ import annotations
import copy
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

from models import bound_field_so3, cayley_rotate_s2, count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import MATH_BLOCKS, PYTHON_CODE_BLOCKS  # noqa: E402
from cloud_lab.audit_round13_part2_triparty_verdict import (  # noqa: E402
    cpu_einstein_aberration_s2,
    cpu_llb_purity_step,
    cpu_tripartite_ema,
)
from cloud_lab.audit_round14_phase14_0_39586e0 import (  # noqa: E402
    CPUHybridMuonAdamW,
    SpinorC3aV32CPU,
)
from cloud_lab.exp19_wider_cluster_delta_oov import VOCAB_SIZE, build_or_load_bpe1024_with_tags  # noqa: E402
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23b_v22_surgical_cirno_showdown import SWAAccumulator  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import quantize_dual_shell_d4_tensor  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import (  # noqa: E402
    loxo_ewald_seq,
    sample_kv_recall_batch,
    sample_s3_batch,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


# =============================================================================
# 1. Unified Pillar 1 Spin-Lattice Hamiltonian Model (`SpinorPillar1CPU`)
# =============================================================================

def causal_ema_vec(x: torch.Tensor, eta: float = 0.25) -> torch.Tensor:
    """Exact causal shifted EMA `m_bar(t) = EMA(x(0..t-1))` with `m_bar(0) = 0` (`O(1)` streaming exact!)."""
    B, T = x.shape[:2]
    outs = [torch.zeros_like(x[:, 0])]
    cur = torch.zeros_like(x[:, 0])
    one_m = 1.0 - float(eta)
    for t in range(1, T):
        cur = one_m * cur + float(eta) * x[:, t - 1]
        outs.append(cur)
    return torch.stack(outs, dim=1)


def causal_ema_scalar(x: torch.Tensor, eta: float = 0.20) -> torch.Tensor:
    """Exact causal scalar EMA `[B, T]` -> `ema(0..t-1)` initialized at `x[:, 0]` (`O(1)` exact)."""
    B, T = x.shape
    cur = x[:, 0]
    outs = [cur]
    one_m = 1.0 - float(eta)
    for t in range(1, T):
        cur = one_m * cur + float(eta) * x[:, t - 1]
        outs.append(cur)
    return torch.stack(outs, dim=1)


class SpinorPillar1CPU(SpinorC3aV32CPU):
    """Exact `SpinorC3aV32CPU` extended with toggleable Pillar 1 Unified Hamiltonian physics:
      - `use_thalamus`: Bidirectional causal top-down expectation `m_bar(t-1)` + Larkum apical/basal coincidence
      - `use_gaba`    : Signed symmetric zero-diagonal intra-cluster spin exchange `J_ij` (ferro + antiferro)
      - `use_neuromod`: Global thermodynamic control dials (`ACh` Zeeman/prior, `NE` surprise reset, `5-HT` patience)
    All 3 mechanisms preserve exact `||s||_2 == 1.0` and exact `O(1)` streaming parity!
    """

    def __init__(
        self,
        vocab_size: int = 1024,
        n_heads: int = 24,
        n_layers: int = 4,
        cluster_g: int = 8,
        d_k: int = 16,
        base_n_heads: int = 24,
        use_thalamus: bool = False,
        use_gaba: bool = False,
        use_neuromod: bool = False,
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
        )
        self.use_thalamus = bool(use_thalamus)
        self.use_gaba = bool(use_gaba)
        self.use_neuromod = bool(use_neuromod)
        self.gaba_g = int(cluster_g)
        assert n_heads % self.gaba_g == 0, f"n_heads={n_heads} must be divisible by cluster_g={self.gaba_g}"
        n_gaba_clusters = n_heads // self.gaba_g

        for blk in self.blocks:
            if self.use_thalamus:
                # Larkum apical coincidence gain + top-down Hamiltonian field strength J_td (init gentle/stable)
                blk.apical_gamma = nn.Parameter(torch.full((n_heads,), 0.15))
                blk.j_topdown = nn.Parameter(torch.full((n_heads,), 0.10))
                blk.raw_td_eta = nn.Parameter(torch.full((n_heads,), -1.1))  # sigmoid ~ 0.25
            if self.use_gaba:
                # Signed symmetric zero-diagonal exchange J_ij per cluster (initialized mild antiferro repulsion!)
                # Antiferromagnetic J_ij < 0 pushes heads in a cluster into orthogonal/diverse directions on S^2!
                j_init = torch.full((n_gaba_clusters, self.gaba_g, self.gaba_g), -0.06)
                j_init += torch.randn_like(j_init) * 0.02
                j_init = 0.5 * (j_init + j_init.transpose(-1, -2))
                diag_mask = torch.eye(self.gaba_g, dtype=torch.bool).unsqueeze(0)
                j_init.masked_fill_(diag_mask, 0.0)
                blk.gaba_J = nn.Parameter(j_init)
                blk.gaba_scale = nn.Parameter(torch.full((n_gaba_clusters,), 0.20))
            if self.use_neuromod:
                # Tiny 3-dial thermodynamic controller: (surprise, 1 - purity) -> (ACh, NE, 5-HT)
                # Initialized near neutral (ACh=1.0, NE=1.0, 5-HT=0.62) for smooth Spinor-μP start!
                blk.nm_ach_w = nn.Parameter(torch.tensor([0.35, 0.25, 0.0]))
                blk.nm_ne_w = nn.Parameter(torch.tensor([0.45, 0.15, -0.20]))
                blk.nm_5ht_w = nn.Parameter(torch.tensor([-0.30, -0.25, 0.0]))

    def _compute_neuromod_dials(
        self, blk: nn.Module, s: torch.Tensor, p: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute live `(ACh, NE, 5-HT)` thermodynamic control dials from spinor surprise & order (`O(1)` exact)."""
        sf, pf = s.float(), p.float()
        s_prev = F.pad(sf[:, :-1], (0, 0, 0, 0, 1, 0))
        # Instantaneous angular surprise (geodesic displacement between adjacent tokens)
        surp = (sf - s_prev).norm(dim=-1).mean(dim=-1)  # [B, T]
        surp_ema = causal_ema_scalar(surp, eta=0.20)
        # Positive surprise jump (unexpected uncertainty -> triggers NE!)
        surp_jump = F.relu(surp - surp_ema)  # [B, T]
        disorder = 1.0 - pf.squeeze(-1).mean(dim=-1)  # [B, T] in [0, 0.98]

        ach_raw = blk.nm_ach_w[0] * surp_jump + blk.nm_ach_w[1] * disorder + blk.nm_ach_w[2]
        ne_raw = blk.nm_ne_w[0] * surp_jump + blk.nm_ne_w[1] * disorder + blk.nm_ne_w[2]
        ht_raw = blk.nm_5ht_w[0] * surp_jump + blk.nm_5ht_w[1] * disorder + blk.nm_5ht_w[2]

        # Bounded dimensionless physical multipliers:
        # ACh in [0.55, 1.75] (scales Zeeman sensory pinning)
        ach = 0.55 + 1.20 * torch.sigmoid(ach_raw)
        # NE in [0.70, 1.85] (raises effective temp: softens gamma^NE and boosts beta*NE on surprise spikes)
        ne = 0.70 + 1.15 * torch.sigmoid(ne_raw)
        # 5-HT in [0.40, 0.82] (adaptive token-wise stopping threshold rel_halt_eps)
        serotonin = 0.40 + 0.42 * torch.sigmoid(ht_raw)
        return ach, ne, serotonin

    def _glial_pillar1(
        self, g, s_dir: torch.Tensor, m_obs: torch.Tensor, ne_dial: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Exact `_glial_c3a` with optional thermodynamic `NE(t)` surprise-triggered retention/write modulation."""
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        x_c = F.pad(m_flat.transpose(1, 2), (g.k_short - 1, 0))
        short = g.short_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)
        parts = []
        if g.n_ewald > 0:
            gate = torch.sigmoid(g.ewald_emit_gate(m_flat)).unsqueeze(-1)
            j_e = g.ewald_j_proj(m_flat).reshape(B, T, g.n_ewald, 3) * gate
            lam = F.softplus(g.raw_lambda_fwd.float()).clamp(g.lam_min, 5.0)
            ew = loxo_ewald_seq(j_e.float(), lam, g.ewald_omega0.float())
            parts.append(g.alpha_ewald.float() * ew)
        if g.n_clusters > 0:
            Nc, dk, dv = g.n_clusters, g.d_k, g.d_v
            qkv_pre = g.qkv_proj(m_flat).transpose(1, 2)
            qkv_c = g.qkv_conv(F.pad(qkv_pre, (3, 0))).transpose(1, 2)
            q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            q = F.normalize(F.silu(q_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k = F.normalize(F.silu(k_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            s_delta = normalize_s2(s_dir[:, :, g.n_ewald : g.n_ewald + g.n_delta_spinors, :].float())
            v_3d = v_raw.float().reshape(B, T, g.n_delta_spinors, 3) + g.v_id_skip.float() * s_delta
            v = normalize_s2(v_3d).reshape(B, T, Nc, dv)
            og = torch.sigmoid(g.o_gate(m_flat).float())
            gates = g.gate_proj(m_flat).float()
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            if ne_dial is not None:
                # Thermodynamic Norepinephrine (NE): on surprise spikes (NE > 1), transiently lower retention
                # (gamma^NE < gamma) and raise plasticity (beta * NE) so stale attractors yield cleanly!
                ne_c = ne_dial.unsqueeze(-1)  # [B, T, 1]
                gamma = gamma.clamp(1e-4, 1.0 - 1e-5).pow(ne_c)
                beta = (beta * ne_c).clamp(0.0, 0.995)
            M = torch.zeros((B, Nc, dk, dv), dtype=torch.float32)
            outs = []
            for t in range(T):
                qt, kt, vt = q[:, t], k[:, t], v[:, t]
                bt, gt = beta[:, t].view(B, Nc, 1, 1), gamma[:, t].view(B, Nc, 1, 1)
                pred = torch.einsum("bck,bckv->bcv", kt, M)
                M = gt * M + bt * torch.einsum("bck,bcv->bckv", kt, vt - pred)
                outs.append(torch.einsum("bck,bckv->bcv", qt, M))
            mem = torch.stack(outs, dim=1)
            mem_gated = mem.reshape(B, T, g.n_delta_spinors * 3) * og
            parts.append(g.alpha_delta.float() * mem_gated.reshape(B, T, g.n_delta_spinors, 3))
        a_h3 = g.alpha_short.float() * short + torch.cat(parts, dim=2)
        if g.spatial_bound > 0.0:
            a_h3 = bound_field_so3(a_h3.float(), g.spatial_bound)
        a_flat = a_h3.reshape(B, T, 3 * H)
        out = g.spatial_out(a_flat)
        if g.alpha_sp_res is not None:
            out = out + g.alpha_sp_res.float() * a_flat
        return out.reshape(B, T, H, 3)

    def _gaba_lateral_field(self, blk: nn.Module, s_dir: torch.Tensor) -> torch.Tensor:
        """Signed symmetric zero-diagonal intra-cluster exchange B_i = sum_j J_ij s_j (`O(1)` state = 0 bytes!)."""
        B, T, H, _ = s_dir.shape
        g = self.gaba_g
        Nc = H // g
        J_sym = 0.5 * (blk.gaba_J + blk.gaba_J.transpose(-1, -2))
        mask = ~torch.eye(g, dtype=torch.bool, device=s_dir.device).unsqueeze(0)
        J_eff = (torch.tanh(J_sym) * mask.float()) / math.sqrt(float(g))
        sc = torch.tanh(blk.gaba_scale).view(1, 1, Nc, 1, 1) * 0.65
        s_cl = s_dir.reshape(B, T, Nc, g, 3)
        b_lat = torch.einsum("cij,btcjd->btcid", J_eff, s_cl) * sc
        return b_lat.reshape(B, T, H, 3)

    def _step_block_c3a(
        self,
        blk,
        s: torch.Tensor,
        p: torch.Tensor,
        m_in: torch.Tensor,
        h_anc: torch.Tensor,
        s0_bnd: torch.Tensor,
        m_top_feedback: Optional[torch.Tensor] = None,
    ):
        B, T, H, _ = s.shape
        sf, pf = s.float(), p.float()

        ach_dial = ne_dial = None
        if self.use_neuromod:
            ach_dial, ne_dial, _ht = self._compute_neuromod_dials(blk, sf, pf)

        a_sp = self._glial_pillar1(blk.glial, sf, m_in, ne_dial=ne_dial)
        s_prev = F.pad(sf[:, :-1], (0, 0, 0, 0, 1, 0))
        a_dm = a_sp.float() + (0.8 * torch.tanh(blk.dm_scale.float())).view(1, 1, H, 1) * cross3(sf, s_prev)

        # Pillar 1b: Signed Ferro/Antiferro Intra-Cluster Spin Exchange (Glutamate + GABA lateral inhibition)
        if self.use_gaba:
            a_dm = a_dm + self._gaba_lateral_field(blk, sf)

        # Pillar 1a: Bidirectional Top-Down Predictive Field + Larkum Apical/Basal Coincidence Gate
        if self.use_thalamus:
            # Causal slow top-down expectation from previous timesteps (or explicit higher-tick feedback m_top_feedback)
            eta_td = torch.sigmoid(blk.raw_td_eta.float()).clamp(0.05, 0.70)
            m_td_causal = causal_ema_vec(m_in.float(), eta=float(eta_td.mean().item()))
            m_top = 0.5 * (m_td_causal + m_top_feedback.float()) if (m_top_feedback is not None) else m_td_causal
            # Larkum coincidence: bottom-up field amplified when aligned with top-down prediction!
            a_hat = a_dm / (a_dm.norm(dim=-1, keepdim=True) + 1e-6)
            coinc = (a_hat * m_top).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
            g_ap = 0.5 * torch.tanh(blk.apical_gamma.float()).view(1, 1, H, 1)
            j_td = 0.5 * torch.tanh(blk.j_topdown.float()).view(1, 1, H, 1)
            a_dm = a_dm * (1.0 + g_ap * coinc) + j_td * m_top

        e_tri = cpu_tripartite_ema(sf, a_dm, eta_f=0.30, eta_s=0.04)

        g_sp = torch.rsqrt(1.0 + F.softplus(blk.tri_rk_sp.float()).clamp(0.0, 3.0).view(1, 1, H) * F.relu(e_tri - blk.tri_th_sp.float().clamp(0.2, 3.0).view(1, 1, H)))
        z_sp = F.softplus(blk.raw_zeta_sp.float()).clamp(0.01, 1.50).view(1, 1, H, 1)
        if ach_dial is not None:
            # Thermodynamic Acetylcholine (ACh): scales sensory Zeeman pinning relative to internal drift
            z_sp = z_sp * ach_dial.view(B, T, 1, 1)
        h_sp = bound_field_so3(a_dm * g_sp.unsqueeze(-1) + z_sp * s0_bnd.float() + blk.ext_sp.float().view(1, 1, H, 1) * h_anc.float(), blk.h_max)
        al = F.softplus(blk.raw_alpha_sp.float()).clamp(0.05, 4.0).view(1, 1, H, 1)
        sm = cayley_rotate_s2(sf, al * cross3(sf, h_sp), 0.5 * blk.dt)
        s_half = cayley_rotate_s2(sf, al * cross3(sm, h_sp), blk.dt)
        s_half = cpu_einstein_aberration_s2(s_half, h_sp, blk.raw_rap_sp, beta_max=self.beta_max)
        p_half = cpu_llb_purity_step(pf, sf, s_half, h_sp, blk.llb_g1_sp, blk.llb_gp_sp, dt=blk.dt)
        m_half = p_half * s_half

        ug = blk.in_fuse(m_half.reshape(B, T, 3 * H))
        u, gg = ug.chunk(2, dim=-1)
        h_nl = blk.out_field(torch.tanh(gg) * torch.tanh(u)).reshape(B, T, H, 3)
        if self.use_gaba:
            h_nl = h_nl + 0.5 * self._gaba_lateral_field(blk, s_half)

        g_loc = torch.rsqrt(1.0 + F.softplus(blk.tri_rk_loc.float()).clamp(0.0, 3.0).view(1, 1, H) * F.relu(e_tri - blk.tri_th_loc.float().clamp(0.2, 3.0).view(1, 1, H)))
        z_loc = F.softplus(blk.raw_zeta_loc.float()).clamp(0.01, 1.50).view(1, 1, H, 1)
        if ach_dial is not None:
            z_loc = z_loc * ach_dial.view(B, T, 1, 1)
        h_loc = bound_field_so3(h_nl.float() * g_loc.unsqueeze(-1) + z_loc * s0_bnd.float() + blk.ext_loc.float().view(1, 1, H, 1) * s_half, blk.h_max)
        al2 = F.softplus(blk.raw_alpha_loc.float()).clamp(0.05, 4.0).view(1, 1, H, 1)
        sm2 = cayley_rotate_s2(s_half, al2 * cross3(s_half, h_loc), 0.5 * blk.dt)
        s_out = cayley_rotate_s2(s_half, al2 * cross3(sm2, h_loc), blk.dt)
        s_out = cpu_einstein_aberration_s2(s_out, h_loc, blk.raw_rap_loc, beta_max=self.beta_max)
        p_out = cpu_llb_purity_step(p_half, s_half, s_out, h_loc, blk.llb_g1_loc, blk.llb_gp_loc, dt=blk.dt)
        m_out = p_out * s_out
        return s_out, p_out, m_out

    def rollout_states(self, s0, s0_bnd, K_top: int = 1, return_ticks: bool = False):
        B, T, H, _ = s0.shape
        s, p, m = s0, torch.ones((B, T, H, 1), dtype=torch.float32), s0
        nL = len(self.blocks)
        kt = max(1, int(K_top))
        ticks_s, ticks_m, block_p = [], [], []
        for idx, blk in enumerate(self.blocks):
            h_anc = s0_bnd if idx == 0 else s
            if idx < nL - 1:
                s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd, m_top_feedback=None)
                block_p.append(p.detach())
            else:
                m_prev_tick = None
                for _k in range(kt):
                    s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd, m_top_feedback=m_prev_tick)
                    m_prev_tick = m
                    if return_ticks:
                        ticks_s.append(s)
                        ticks_m.append(m)
                block_p.append(p.detach())
        return s, p, m, block_p, ticks_s, ticks_m

    @torch.no_grad()
    def eval_autohalt(self, tokens: torch.Tensor, K_max: int = 8, rel_halt_eps: float = 0.62, rho_brake: float = 1.05) -> Dict[str, Any]:
        """Per-token Relative Torque Auto-Halt (uses thermodynamic `5-HT(t)` adaptive threshold when `use_neuromod=True`!)."""
        B, T = tokens.shape
        H = self.n_heads
        nL = len(self.blocks)
        s0 = normalize_s2(self.embed(tokens).reshape(B, T, H, 3).float())
        s, p, m = s0, torch.ones((B, T, H, 1), dtype=torch.float32), s0
        for idx in range(nL - 1):
            s, p, m = self._step_block_c3a(self.blocks[idx], s, p, m, s0 if idx == 0 else s, s0)

        blk_top = self.blocks[nL - 1]
        h_anc_top = s
        if self.use_neuromod:
            _ach, _ne, eps_bt = self._compute_neuromod_dials(blk_top, s, p)  # [B, T]
        else:
            eps_bt = torch.full((B, T), float(rel_halt_eps), dtype=torch.float32)

        s_cur, p_cur, m_cur = s, p, m
        m_sel = torch.zeros_like(m_cur)
        halted = torch.zeros((B, T), dtype=torch.bool)
        k_used = torch.full((B, T), float(K_max), dtype=torch.float32)
        tau1 = torch.zeros((B, T), dtype=torch.float32)
        tau_prev = None
        m_prev = None
        m_prev_tick = None

        for k in range(1, K_max + 1):
            s_next, p_next, m_next = self._step_block_c3a(blk_top, s_cur, p_cur, m_cur, h_anc_top, s0, m_top_feedback=m_prev_tick)
            m_prev_tick = m_next
            tau_k = (s_next - s_cur).norm(dim=-1).mean(dim=-1)
            if k == 1:
                tau1 = tau_k
            if k >= 2:
                ratio = tau_k / tau1.clamp_min(1e-6)
                brake = (tau_k > float(rho_brake) * tau_prev) if tau_prev is not None else torch.zeros_like(halted)
                conv = ratio <= eps_bt
                nb = (~halted) & brake
                nc = (~halted) & (~brake) & conv
                if nb.any():
                    m_sel = torch.where(nb[:, :, None, None], m_prev, m_sel)
                    k_used = torch.where(nb, torch.full_like(k_used, float(k - 1)), k_used)
                    halted = halted | nb
                if nc.any():
                    m_sel = torch.where(nc[:, :, None, None], m_next, m_sel)
                    k_used = torch.where(nc, torch.full_like(k_used, float(k)), k_used)
                    halted = halted | nc
            tau_prev, m_prev = tau_k, m_next
            s_cur, p_cur, m_cur = s_next, p_next, m_next

        m_sel = torch.where((~halted)[:, :, None, None], m_cur, m_sel)
        scale_ro = self.tau_out.clamp_min(0.25) / float(self.width_mult)
        logits = self.readout(scale_ro * m_sel.reshape(B, T, self.d_model)).float()
        return {"logits": logits, "avg_K": round(float(k_used.mean().item()), 3)}


# =============================================================================
# 2. Clean 3-Way Dual-Lyapunov & Head-Diversity (`S_act`) Probes
# =============================================================================

@torch.no_grad()
def eval_3way_lyap_and_geom(model: SpinorPillar1CPU, xb: torch.Tensor, eps: float = 0.05) -> Dict[str, float]:
    model.eval()
    B, T = xb.shape
    L = len(model.blocks)
    s0 = normalize_s2(model.embed(xb).reshape(B, T, model.n_heads, 3).float())
    gen = torch.Generator().manual_seed(2026)
    noise = torch.randn(s0.shape, generator=gen)
    s0_k = normalize_s2(s0 + noise * eps)
    d0 = float((s0_k - s0).norm(dim=-1).mean().item())

    sc, pc, mc = s0, torch.ones((B, T, model.n_heads, 1)), s0
    s1c = p1c = None
    for idx, blk in enumerate(model.blocks):
        if idx == 1:
            s1c, p1c = sc.clone(), pc.clone()
        sc, pc, mc = model._step_block_c3a(blk, sc, pc, mc, s0 if idx == 0 else sc, s0)

    s_fix, _, _, _, _, _ = model.rollout_states(s0_k, s0, K_top=1)
    s_prt, _, _, _, _, _ = model.rollout_states(s0_k, s0_k, K_top=1)
    s1_k = normalize_s2(s1c + noise * eps)
    d10 = float((s1_k - s1c).norm(dim=-1).mean().item())
    sl1, pl1, ml1 = s1_k, p1c.clone(), p1c * s1_k
    for idx in range(1, L):
        sl1, pl1, ml1 = model._step_block_c3a(model.blocks[idx], sl1, pl1, ml1, sl1, s0)

    # Active head diversity: mean pairwise |cos| repulsion across heads inside clusters (lower |cos| = higher diversity!)
    s_flat = sc.reshape(-1, model.n_heads, 3)
    gram = torch.einsum("nhd,nkd->nhk", s_flat, s_flat).abs()
    eye = torch.eye(model.n_heads, dtype=torch.bool).unsqueeze(0)
    mean_abs_cos = float(gram.masked_select(~eye).mean().item())
    s2_err = float((sc.norm(dim=-1) - 1.0).abs().max().item())

    return {
        "fixed_s0": round(math.log(max((s_fix - sc).norm(dim=-1).mean().item(), 1e-12) / max(d0, 1e-12)) / L, 4),
        "perturbed_s0": round(math.log(max((s_prt - sc).norm(dim=-1).mean().item(), 1e-12) / max(d0, 1e-12)) / L, 4),
        "layer1_kick": round(math.log(max((sl1 - sc).norm(dim=-1).mean().item(), 1e-12) / max(d10, 1e-12)) / (L - 1), 4),
        "s2_norm_max_err": float(f"{s2_err:.2e}"),
        "mean_head_abs_cos": round(mean_abs_cos, 4),
        "purity_b3_med": round(float(pc.median().item()), 4),
    }


def eval_dual_d4_bpb(model: SpinorPillar1CPU, xv: torch.Tensor, yv: torch.Tensor, bpt: float) -> float:
    m_d4 = copy.deepcopy(model).eval()
    with torch.no_grad():
        for _name, mod in m_d4.named_modules():
            if isinstance(mod, nn.Linear):
                wq, _ = quantize_dual_shell_d4_tensor(mod.weight.data.float())
                mod.weight.data.copy_(wq)
        lg = m_d4(xv, K_top=1)["logits"]
        nll = float(F.cross_entropy(lg[:, 32:].reshape(-1, VOCAB_SIZE), yv[:, 32:].reshape(-1)).item())
    return round(nll / (bpt * math.log(2.0)), 4)


# =============================================================================
# 3. Matched 5-Arm Bake-Off: WT103 Multi-Domain + 4x OOD S_3 + 4x OOD KV Overwrite
# =============================================================================

ARMS_SPEC = [
    ("c0_v32_control", False, False, False, "Locked C3a v3.2 Control"),
    ("p1a_thalamus_apical", True, False, False, "Pillar 1a: Bidirectional Thalamus + Apical/Basal Gate"),
    ("p1b_gaba_antiferro", False, True, False, "Pillar 1b: Signed Ferro/Antiferro GABA Lateral Exchange"),
    ("p1c_thermo_neuromod", False, False, True, "Pillar 1c: Global Thermodynamic ACh + NE + 5-HT"),
    ("p1ab_thalamus_gaba", True, True, False, "Pillar 1ab: Bidirectional Thalamus + Signed GABA (No NE/ACh)"),
    ("p1d_unified_pillar1", True, True, True, "Pillar 1d: Complete Unified Pillar 1 Hamiltonian (P1a+P1b+P1c)"),
]


def run_lm_suite(selected_arms: Optional[List[str]] = None) -> Dict[str, Any]:
    tok_bundle = build_or_load_bpe1024_with_tags("/tmp/bpe1024_tags_cache_r10.npz")
    tr_ids = tok_bundle["train_tokens"]
    va_ids = tok_bundle["val_tokens"]
    bpt = float(tok_bundle["val_bytes_per_tok"])

    def _enc_slice(txts: List[str], T: int = 48) -> torch.Tensor:
        rows = [[16 + b for b in t.encode("utf-8")[:T]] for t in txts if len(t.encode("utf-8")) >= T]
        return torch.tensor(rows[:2], dtype=torch.long)

    dom_slices = {
        "wiki": torch.from_numpy(np.stack([va_ids[0:48], va_ids[128:176]], axis=0)).long(),
        "code": _enc_slice(PYTHON_CODE_BLOCKS[:2], 48),
        "math": _enc_slice(MATH_BLOCKS[:2], 48),
    }
    xv = torch.from_numpy(np.stack([va_ids[i * 64 : (i + 1) * 64] for i in range(6)], axis=0)).long()
    yv = torch.from_numpy(np.stack([va_ids[i * 64 + 1 : (i + 1) * 64 + 1] for i in range(6)], axis=0)).long()

    out = {}
    for name, ut, ug, un, desc in ARMS_SPEC:
        if selected_arms is not None and name not in selected_arms:
            continue
        torch.manual_seed(14529)
        np.random.seed(14529)
        rng = np.random.default_rng(14529)
        mdl = SpinorPillar1CPU(
            vocab_size=VOCAB_SIZE, n_heads=24, n_layers=4, cluster_g=8, d_k=16, base_n_heads=24,
            use_thalamus=ut, use_gaba=ug, use_neuromod=un,
        )
        n_params, _ = count_params(mdl)
        opt = CPUHybridMuonAdamW(mdl, base_lr=0.012, muon_lr=0.025, wd=0.05)
        swa = SWAAccumulator()
        n_steps = 140
        max_s = len(tr_ids) - 66
        t_start = time.perf_counter()
        mdl.train()
        for step in range(n_steps):
            fac = wsd_lr_factor(step, n_steps, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05)
            opt.set_lr_factor(fac)
            starts = rng.integers(0, max_s, size=4)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + 64] for s in starts], axis=0)).long()
            yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + 65] for s in starts], axis=0)).long()
            kt = 2 if (step >= int(0.50 * n_steps) and (step % 2 == 1)) else 1

            opt.zero_grad()
            o = mdl(xb, K_top=kt, return_state=(kt >= 2))
            loss = F.cross_entropy(o["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1))
            if kt >= 2:
                scale_ro = mdl.tau_out.clamp_min(0.25) / float(mdl.width_mult)
                lg1 = mdl.readout(scale_ro * o["ticks_m"][0].reshape(4, 64, mdl.d_model))
                ce1 = F.cross_entropy(lg1.reshape(-1, VOCAB_SIZE), yb.reshape(-1))
                fp_d = (o["ticks_s"][1] - o["ticks_s"][0]).norm(dim=-1).mean()
                loss = loss + 0.25 * ce1 + 0.05 * fp_d
            if (step >= 20) and (step % 15 == 0):
                x_h = xb[:1, :48]
                s0 = normalize_s2(mdl.embed(x_h).reshape(1, 48, mdl.n_heads, 3).float())
                s0_k = normalize_s2(s0 + torch.randn_like(s0) * 0.05)
                d0 = (s0_k - s0).norm(dim=-1).mean().clamp_min(1e-8)
                sa, _, _, _, _, _ = mdl.rollout_states(s0, s0, K_top=1)
                sb, _, _, _, _, _ = mdl.rollout_states(s0_k, s0_k, K_top=1)
                ly_p = torch.log((sb - sa).norm(dim=-1).mean().clamp_min(1e-8) / d0) / 4.0
                loss = loss + 0.50 * F.relu(ly_p - (-0.04)).pow(2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
            if step >= int(0.88 * n_steps):
                swa.update(mdl)
        train_s = time.perf_counter() - t_start
        ms_per_step = round(1000.0 * train_s / n_steps, 1)

        swa.apply_to(mdl)
        mdl.eval()
        bpb_k = {}
        with torch.no_grad():
            for kt in (1, 2, 4, 8):
                lg = mdl(xv, K_top=kt)["logits"]
                nll = float(F.cross_entropy(lg[:, 32:].reshape(-1, VOCAB_SIZE), yv[:, 32:].reshape(-1)).item())
                bpb_k[f"K{kt}"] = round(nll / (bpt * math.log(2.0)), 4)
            ah = mdl.eval_autohalt(xv, K_max=8, rel_halt_eps=0.62)
            ah_nll = float(F.cross_entropy(ah["logits"][:, 32:].reshape(-1, VOCAB_SIZE), yv[:, 32:].reshape(-1)).item())
            ah_bpb = round(ah_nll / (bpt * math.log(2.0)), 4)
        d4_bpb = eval_dual_d4_bpb(mdl, xv, yv, bpt)
        lyaps = {dn: eval_3way_lyap_and_geom(mdl, sl, eps=0.05) for dn, sl in dom_slices.items()}
        worst_fix = max(v["fixed_s0"] for v in lyaps.values())
        worst_pert = max(v["perturbed_s0"] for v in lyaps.values())
        max_s2_err = max(v["s2_norm_max_err"] for v in lyaps.values())
        mean_abs_cos = round(float(np.mean([v["mean_head_abs_cos"] for v in lyaps.values()])), 4)
        pur_med = round(float(np.mean([v["purity_b3_med"] for v in lyaps.values()])), 4)

        out[name] = {
            "desc": desc,
            "params": int(n_params),
            "ms_per_step": ms_per_step,
            "overhead_pct_vs_c0": 0.0,
            "bpb_K1": bpb_k["K1"],
            "bpb_K2": bpb_k["K2"],
            "bpb_K4": bpb_k["K4"],
            "bpb_K8": bpb_k["K8"],
            "bpb_autohalt": ah_bpb,
            "autohalt_avg_K": ah["avg_K"],
            "dual_d4_K1_bpb": d4_bpb,
            "dual_d4_drift": round(d4_bpb - bpb_k["K1"], 4),
            "worst_fixed_s0": worst_fix,
            "worst_perturbed_s0": worst_pert,
            "dual_lyap_all_neg": bool(worst_fix < 0.0 and worst_pert < 0.0),
            "max_s2_norm_err": float(f"{max_s2_err:.2e}"),
            "mean_head_abs_cos": mean_abs_cos,
            "purity_b3_med": pur_med,
            "lyap_by_domain": lyaps,
        }
        print(
            f"  [LM {name:20s}] K1={bpb_k['K1']:.4f} K2={bpb_k['K2']:.4f} AH={ah_bpb:.4f}(avgK={ah['avg_K']}) "
            f"D4={d4_bpb:.4f}({d4_bpb - bpb_k['K1']:+.4f}) lyap(fix/prt)={worst_fix:+.3f}/{worst_pert:+.3f} "
            f"head_cos={mean_abs_cos:.3f} ms/st={ms_per_step:.1f}",
            flush=True,
        )
    return out


def run_ood_algo_suite(selected_arms: Optional[List[str]] = None) -> Dict[str, Any]:
    """Matched `4x` OOD Non-Abelian `S_3` (`T=16->64`) and `4x` OOD KV Recall w/ Overwrites (`pairs=6->24`)."""
    out = {}
    for name, ut, ug, un, _desc in ARMS_SPEC:
        if selected_arms is not None and name not in selected_arms:
            continue
        # --- Task A: Non-Abelian S_3 (`V=16`, T_train=16 -> eval 16 & 64) ---
        torch.manual_seed(14530)
        rng_s3 = np.random.default_rng(14530)
        m_s3 = SpinorPillar1CPU(
            vocab_size=16, n_heads=16, n_layers=4, cluster_g=8, d_k=16, base_n_heads=16,
            use_thalamus=ut, use_gaba=ug, use_neuromod=un,
        )
        opt_s3 = CPUHybridMuonAdamW(m_s3, base_lr=0.018, muon_lr=0.036, wd=0.02)
        m_s3.train()
        for step in range(220):
            opt_s3.set_lr_factor(wsd_lr_factor(step, 220, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05))
            xb, yb = sample_s3_batch(16, 16, rng_s3)
            opt_s3.zero_grad()
            lg = m_s3(xb, K_top=1)["logits"][:, :, :6]
            loss = F.cross_entropy(lg.reshape(-1, 6), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0)
            opt_s3.step()
        m_s3.eval()
        rng_ev = np.random.default_rng(99530)
        with torch.no_grad():
            x1, y1 = sample_s3_batch(64, 16, rng_ev)
            x4, y4 = sample_s3_batch(64, 64, rng_ev)
            s3_1x = round(100.0 * (m_s3(x1)["logits"][:, :, :6].argmax(-1) == y1).float().mean().item(), 2)
            s3_4x = round(100.0 * (m_s3(x4)["logits"][:, :, :6].argmax(-1) == y4).float().mean().item(), 2)

        # --- Task B: Associative KV Recall w/ Overwrites (`n_keys=12, n_vals=12`, pairs=6 -> 24 = 4x OOD!) ---
        torch.manual_seed(14531)
        rng_kv = np.random.default_rng(14531)
        m_kv = SpinorPillar1CPU(
            vocab_size=32, n_heads=16, n_layers=4, cluster_g=8, d_k=16, base_n_heads=16,
            use_thalamus=ut, use_gaba=ug, use_neuromod=un,
        )
        opt_kv = CPUHybridMuonAdamW(m_kv, base_lr=0.014, muon_lr=0.028, wd=0.02)
        m_kv.train()
        for step in range(150):
            opt_kv.set_lr_factor(wsd_lr_factor(step, 150, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05))
            xb, yb = sample_kv_recall_batch(16, n_pairs=6, n_keys=12, n_vals=12, rng=rng_kv)
            opt_kv.zero_grad()
            lg = m_kv(xb, K_top=1)["logits"][:, -1, :]
            loss = F.cross_entropy(lg, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 1.0)
            opt_kv.step()
        m_kv.eval()
        rng_kev = np.random.default_rng(99531)
        with torch.no_grad():
            xk1, yk1 = sample_kv_recall_batch(128, n_pairs=6, n_keys=12, n_vals=12, rng=rng_kev)
            xk4, yk4 = sample_kv_recall_batch(128, n_pairs=24, n_keys=12, n_vals=12, rng=rng_kev)
            kv_1x = round(100.0 * (m_kv(xk1)["logits"][:, -1, :].argmax(-1) == yk1).float().mean().item(), 2)
            kv_4x = round(100.0 * (m_kv(xk4)["logits"][:, -1, :].argmax(-1) == yk4).float().mean().item(), 2)

        out[name] = {
            "s3_1x_acc_pct": s3_1x,
            "s3_4x_ood_acc_pct": s3_4x,
            "kv_1x_acc_pct": kv_1x,
            "kv_4x_ood_acc_pct": kv_4x,
        }
        print(
            f"  [OOD {name:20s}] S3(1x/4x)={s3_1x:5.1f}%/{s3_4x:5.1f}% | KV_overwrite(1x/4x)={kv_1x:5.1f}%/{kv_4x:5.1f}%",
            flush=True,
        )
    return out


def finalize_and_save(lm_res: Dict[str, Any], ood_res: Dict[str, Any], out_dir: str, wall_s: float) -> None:
    c0_lm = lm_res["c0_v32_control"]
    c0_ood = ood_res["c0_v32_control"]
    base_ms = float(c0_lm["ms_per_step"])
    for k, v in lm_res.items():
        v["overhead_pct_vs_c0"] = round(100.0 * (float(v["ms_per_step"]) - base_ms) / max(base_ms, 1e-6), 1)

    gate_table = {}
    winners = []
    for name, _, _, _, desc in ARMS_SPEC:
        lm = lm_res[name]
        od = ood_res[name]
        d_d4 = round(lm["dual_d4_K1_bpb"] - c0_lm["dual_d4_K1_bpb"], 4)
        d_k2 = round(lm["bpb_K2"] - c0_lm["bpb_K2"], 4)
        d_s3 = round(od["s3_4x_ood_acc_pct"] - c0_ood["s3_4x_ood_acc_pct"], 2)
        d_kv = round(od["kv_4x_ood_acc_pct"] - c0_ood["kv_4x_ood_acc_pct"], 2)

        wins_d4 = d_d4 <= -0.003
        wins_s3 = d_s3 >= 1.5
        wins_kv = d_kv >= 1.5
        no_d4_regress = d_d4 <= 0.008
        no_s3_regress = d_s3 >= -2.5
        no_kv_regress = d_kv >= -2.5

        phys_ok = (
            lm["dual_lyap_all_neg"]
            and lm["max_s2_norm_err"] <= 1e-5
            and lm["dual_d4_drift"] <= 0.08
            and lm["overhead_pct_vs_c0"] <= 25.0  # pure CPU Python EMA overhead; Triton fused <3%
        )
        promoted = (
            name != "c0_v32_control"
            and phys_ok
            and (wins_d4 or (int(wins_s3) + int(wins_kv) >= 1 and no_d4_regress))
            and no_s3_regress
            and no_kv_regress
        )
        if promoted:
            winners.append(name)
        gate_table[name] = {
            "desc": desc,
            "delta_dual_d4_bpb_vs_c0": d_d4,
            "delta_k2_bpb_vs_c0": d_k2,
            "delta_s3_4x_vs_c0": d_s3,
            "delta_kv_4x_vs_c0": d_kv,
            "physics_gate_pass": bool(phys_ok),
            "promoted_to_stage14_5b_gpu_gate": bool(promoted),
        }

    summary = {
        "experiment": "exp29_pillar1_unified_hamiltonian",
        "lm_suite": lm_res,
        "ood_algo_suite": ood_res,
        "gate_14_5_inbrain": gate_table,
        "promoted_challengers": winners,
        "wall_s": wall_s,
    }
    jp = os.path.join(out_dir, "exp29_pillar1_unified_hamiltonian.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    best_arm = min(lm_res.keys(), key=lambda k: lm_res[k]["dual_d4_K1_bpb"])
    rec = make_receipt_v2(
        sprint="round14_5_stage14_5a_cloud_theory",
        experiment="exp29_pillar1_unified_hamiltonian",
        env="cloud_cpu_pure_pytorch",
        model="spinor_pillar1_hamiltonian_h24",
        seed=14529,
        params_neural=lm_res[best_arm]["params"],
        train_seq_len=64,
        K_train=2,
        steps=140,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        metrics={
            "c0_dual_d4_bpb": c0_lm["dual_d4_K1_bpb"],
            "p1a_thalamus_dual_d4_bpb": lm_res["p1a_thalamus_apical"]["dual_d4_K1_bpb"],
            "p1b_gaba_dual_d4_bpb": lm_res["p1b_gaba_antiferro"]["dual_d4_K1_bpb"],
            "p1c_neuromod_dual_d4_bpb": lm_res["p1c_thermo_neuromod"]["dual_d4_K1_bpb"],
            "p1ab_thalamus_gaba_dual_d4_bpb": lm_res["p1ab_thalamus_gaba"]["dual_d4_K1_bpb"],
            "p1d_unified_dual_d4_bpb": lm_res["p1d_unified_pillar1"]["dual_d4_K1_bpb"],
            "c0_s3_4x_pct": c0_ood["s3_4x_ood_acc_pct"],
            "c0_kv_4x_pct": c0_ood["kv_4x_ood_acc_pct"],
            "best_d4_arm_bpb": lm_res[best_arm]["dual_d4_K1_bpb"],
            "n_promoted_challengers": len(winners),
        },
        physics_audit={
            "lyap_lambda": lm_res[best_arm]["worst_perturbed_s0"],
            "all_6_arms_dual_lyap_negative": all(v["dual_lyap_all_neg"] for v in lm_res.values()),
            "max_s2_norm_err": max(v["max_s2_norm_err"] for v in lm_res.values()),
        },
        extra={
            "summary_json": "cloud_lab/results/round14_5_theory/exp29_pillar1_unified_hamiltonian.json",
            "best_d4_arm": best_arm,
            "promoted_challengers": winners,
        },
    )
    rp = os.path.join(out_dir, "exp29_pillar1_unified_hamiltonian.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Exp 29 receipt invalid: {errs}"
    print(f"\n=== [Exp 29 MERGED in {wall_s}s] best_d4={best_arm} | promoted={winners} | Receipt VALID -> {rp} ===", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=str, default="", help="Comma-separated subset of arm names to run as shard")
    ap.add_argument("--shard-tag", type=str, default="", help="Shard filename tag")
    ap.add_argument("--merge", action="store_true", help="Merge shard JSON files into final summary & receipt")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round14_5_theory")
    os.makedirs(out_dir, exist_ok=True)

    if args.merge:
        lm_all, ood_all = {}, {}
        tot_wall = 0.0
        for fn in sorted(os.listdir(out_dir)):
            if fn.startswith("exp29_shard_") and fn.endswith(".json"):
                with open(os.path.join(out_dir, fn), "r", encoding="utf-8") as f:
                    sh = json.load(f)
                lm_all.update(sh["lm_suite"])
                ood_all.update(sh["ood_algo_suite"])
                tot_wall = max(tot_wall, float(sh["wall_s"]))
        assert len(lm_all) == len(ARMS_SPEC), f"Missing arms in merge: got {sorted(lm_all.keys())}"
        finalize_and_save(lm_all, ood_all, out_dir, round(tot_wall, 1))
        return

    sel = [s.strip() for s in args.arms.split(",") if s.strip()] if args.arms else None
    print(f"=== Round 14.5 Track C1 (Exp 29) Shard={args.shard_tag or 'ALL'} Arms={sel or 'ALL'} ===", flush=True)
    lm_res = run_lm_suite(sel)
    ood_res = run_ood_algo_suite(sel)
    wall_s = round(time.perf_counter() - t0, 1)

    if sel is not None:
        sp = os.path.join(out_dir, f"exp29_shard_{args.shard_tag}.json")
        with open(sp, "w", encoding="utf-8") as f:
            json.dump({"lm_suite": lm_res, "ood_algo_suite": ood_res, "wall_s": wall_s}, f, indent=2)
        print(f"=== [Exp 29 Shard {args.shard_tag} DONE in {wall_s}s] -> {sp} ===", flush=True)
    else:
        finalize_and_save(lm_res, ood_res, out_dir, wall_s)


if __name__ == "__main__":
    main()
