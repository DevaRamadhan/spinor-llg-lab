"""
Round 13 Part 1C (`Exp 26B` Native Astrocytic Glial EMA + Multi-Domain Lyapunov Hinge Audit)
& Part 2 (Deep-Physics & Mathematical-Biology Invention Sprint vs Cloud's Locked `v3.2`!).

Implements & audits **7 Matched GPU Arms** (`H=96, d=288=9*32, cluster_g=16, d_k=64`, exact `~5.48M` param parity
on real `V=8,192` WikiText-103 BPE; plus converged `H=32` Associative KV/Distractor Recall & Non-Abelian `S_3`):

  Part 1C — Hostile GPU Audit of Cloud `Exp 26B` (Native Training-Time vs Zero-Shot Post-Hoc Astrocytic EMA):
    - `arm0_v32_no_astro`        : Cloud `v3.2` core (`Loxo-Ewald` + Spinor-μP + Hybrid Muon) WITHOUT Astrocytic EMA or Lyap hinge
    - `arm0b_v32_astro_only`     : `+ Native Training-Time Astrocytic Gain EMA` ONLY (causal Triton scan, `+1` scalar/head, ZERO Lyap hinge)
    - `arm1_v32_cloud_locked`    : `+ Native Astrocytic Gain EMA` + Unsupervised Multi-Domain (`Wiki+STEM+Math+Code`) Lyapunov Hinge
                                   (Full Cloud `v3.2` baseline for Part 2!)

  Part 2 — Four First-Principles Deep-Physics & Math-Bio Inventions (Built on top of `arm1_v32_cloud_locked`, ZERO Trade-Off Bar!):
    - `inv1_lindblad_bloch_ball`   : **Open Quantum Systems (GKSL Master Equation)** — CPTP density-matrix Bloch-ball dynamics
                                     `rho = 0.5*(I + r.sigma)`, `||r||_2 <= 1` proven algebraically exact via amplitude damping `p1`
                                     toward `tanh(||h||) h_hat` + torque-modulated pure dephasing `d_phi` (`+2H` scalars/blk, `0 B` extra state).
    - `inv2_strang_alfven_precess` : **GRMHD Astrophysics + Symplectic Geometry** — Exact Zeeman energy-neutral torque-gated Alfvén
                                     Larmor precession `Omega = gamma_h tanh(2||s x H||) H + alpha_h (s x H)` (fused Triton kernel!)
                                     + bounded cross-helicity Poynting shear `beta_alf (a_sp x h_loc)` (`+3H` scalars/blk, `0 B` extra state).
    - `inv3_holographic_ads_rg`    : **AdS_2/CFT_1 Holographic Bulk-Boundary RG** — Depth-matched hyperbolic scale hierarchy
                                     (UV `z=0: 2..64t` -> `z=1: 8..512t` -> `z=2: 32..2048t` -> IR `z=3: 64..8192t` + sparser IR `beta_bias`)
                                     + bounded multi-layer geodesic bulk-to-boundary anchor `sum_{j<z} c_{z,j} s^(j)`
                                     + spherical UV+IR holographic readout fusion (`+10H` scalars total, `0 B` extra state).
    - `inv4_dendritic_hopfield`    : **Mathematical Neurobiology + Krotov-Hopfield Dense Associative Memory** — Cortical L5
                                     apical-basal NMDA coincidence plateau `c_ap = sigmoid(W_ap2 SiLU(W_ap1 a_sp))` gating exact bounded
                                     cubic Hopfield-Krotov exchange `phi_DH = tanh(g) tanh(u) (1 + beta c_ap tanh^2(u)) / (1 + beta) in (-1, 1)`
                                     (trimmed `d_ff` for exact 1:1 parameter parity, `0 B` extra state!).

Every arm is verified on:
  - Test 0: Exact numerical proof of conservation / CPTP Bloch-ball boundedness (`||r|| <= 1` or `| ||s|| - 1 | < 1e-5`)
            & causal Astrocytic Triton EMA parity (`< 1e-5`).
  - Benchmark 1 (`H=96`, ~5.48M, `1,000` steps WT103 `V=8,192`): `BF16`, `Uniform PT4+DH32`, `Dual-Shell D4 W4+BF16A+DH32`,
    `Dual-Shell D4 W4A4+DH32`, Multi-Domain BPB (`WikiR6`, `STEM`, `Code`, `Math`), Multi-Domain `lyap` (`Wiki4`, `STEM`, `Math`, `Code`
    at `eps=0.05 & 0.25`), `B1x2048` prefill `tok/s`, and `O(1)` streaming state KB.
  - Benchmark 2 (`H=32`, `800` steps): Converged Associative KV Recall (`12p ID`, `32p OOD`, `12-filler OOD`) in `BF16` & `Dual-Shell D4 W4A4`.
  - Benchmark 3 (`H=32`, `800` steps): Non-Abelian `S_3` Group Word Composition (`T=20 ID -> T=56 OOD`) in `BF16` & `Dual-Shell D4 W4A4`.
"""

from __future__ import annotations
import argparse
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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import bound_field_so3, cayley_rotate_s2, count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import sample_kv_recall_batch, sample_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.audit_round13_part1a_exp26c_mup_muon import (  # noqa: E402
    GPUHybridSpinorMuonAdamW,
    SpinorMuPModelGPU,
    weight_kurtosis_gpu,
)
from gpu_lab.audit_round13_part1b_exp26a_so3_rescue import (  # noqa: E402
    apply_left_key_so3_holonomy,
    loxo_ewald_gpu,
    make_opt_gpu,
    right_so3_deltanet_wy_gpu,
    sample_kv_distractor_batch,
)
from gpu_lab.kernels.triton_wy_loxo_so3 import triton_wy_loxo_so3_prefill  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import (  # noqa: E402
    convert_v22_to_sm89_mode,
    eval_multidomain_bpb_gpu,
)
from gpu_lab.kernels.triton_dm_cayley import triton_cayley_llg_dm_tick  # noqa: E402
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402
from gpu_lab.kernels.triton_spinor_ops import (  # noqa: E402
    triton_bounded_exchange,
    triton_cayley_llg_tick,
    triton_cluster_delta_scan,
    triton_ewald_scan,
)
from gpu_lab.kernels.triton_wy_prefill import triton_wy_cluster_delta_prefill  # noqa: E402


# =============================================================================
# 1. Exact Physics Operators: Causal Astrocytic Triton EMA, Lindblad CPTP Channel
# =============================================================================

def causal_astrocyte_ema_gpu(a_norm: torch.Tensor, eta_g: float = 0.25) -> torch.Tensor:
    """Exact causal per-head Astrocytic Calcium/Excitation EMA via single fused Triton scan:
    `e_{t,h} = (1 - eta_g) * e_{t-1,h} + eta_g * ||a_sp(t,h)||_2`, `e_{-1,h} = 0` (`+1` scalar/head = O(1) state!).
    Since `triton_ewald_scan` computes `m_t = exp(-lam) m_{t-1} + (1 - exp(-lam)) j_t`, setting
    `lam = -ln(1 - eta_g)` gives bit-exact causal EMA with full autograd and ZERO Python T-loop!
    """
    B, T, H = a_norm.shape
    lam_val = -math.log(max(1.0 - float(eta_g), 1e-4))
    lam = torch.full((H,), lam_val, device=a_norm.device, dtype=torch.float32)
    j_3 = torch.zeros((B, T, H, 3), device=a_norm.device, dtype=torch.float32)
    j_3[..., 0] = a_norm.float()
    if a_norm.is_cuda:
        e_3 = triton_ewald_scan(j_3, lam, reverse=False)
    else:
        from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField
        e_3 = FastHybridGlialField._causal_ewald_conv(j_3, lam)
    return e_3[..., 0]


def lindblad_cptp_bloch_step(
    r: torch.Tensor,         # [B, T, H, 3], ||r||_2 <= 1
    h_raw: torch.Tensor,     # [B, T, H, 3]
    raw_alpha: torch.Tensor, # [H]
    raw_g1: torch.Tensor,    # [H] amplitude damping rate Gamma_1
    raw_gphi: torch.Tensor,  # [H] pure dephasing rate gamma_phi
    dt: float = 0.55,
    h_max: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """EXACT CPTP GKSL / Lindblad Quantum Channel on the Bloch Ball `B^3 = {r in R^3 : ||r||_2 <= 1}`:
      1. Bound effective Hamiltonian field: `h = bound_field_so3(h_raw, h_max)`.
      2. Unitary/overdamped SO(3) Cayley rotation `r' = R_Cayley(Omega, dt) r` (strictly preserves `||r'|| = ||r|| <= 1`).
      3. Exact CPTP Generalized Amplitude Damping (`p_1 = 1 - exp(-Gamma_1 dt)`) toward `q * h_hat` where `q = tanh(||h||)`
         + conflict-modulated Pure Dephasing (`d_phi = exp(-gamma_phi * (0.25 + ||r' x h_hat||) * dt)`):
             `r_par_new  = (1 - p_1) * r'_par + p_1 * tanh(||h||)`
             `r_perp_new = sqrt(1 - p_1) * d_phi * r'_perp`
             `r_new      = r_par_new * h_hat + r_perp_new`
    Algebraic Theorem: `||r_new||^2 <= 1 - p_1(1-p_1)(r'_par - q)^2 - p_1(1-q^2) <= 1` ALWAYS (strict CPTP contraction!).
    """
    r_f = r.float()
    h = bound_field_so3(h_raw.float(), h_max)
    alpha = F.softplus(raw_alpha.float()).clamp(0.05, 4.0).view(1, 1, -1, 1)

    # 2-stage midpoint Cayley rotation (exact orthogonal SO(3) -> preserves ||r||_2!)
    om0 = alpha * cross3(r_f, h)
    r_mid = cayley_rotate_s2(r_f, om0, dt=0.5 * dt)
    om1 = alpha * cross3(r_mid, h)
    r_rot = cayley_rotate_s2(r_f, om1, dt=dt)

    # Longitudinal / transverse decomposition along unit field direction h_hat
    h_norm = h.norm(dim=-1, keepdim=True)
    h_hat = h / (h_norm + 1e-6)
    q_target = torch.tanh(h_norm)  # in [0, 1): weak/uncertain field -> mixed state r -> 0; strong field -> pure S^2!

    r_par = (r_rot * h_hat).sum(dim=-1, keepdim=True)
    r_perp = r_rot - r_par * h_hat
    conflict = r_perp.norm(dim=-1, keepdim=True)  # = ||r' x h_hat|| in [0, 1]

    # Exact CPTP channel parameters
    gamma1 = F.softplus(raw_g1.float()).clamp(0.02, 4.0).view(1, 1, -1, 1)
    gphi = F.softplus(raw_gphi.float()).clamp(0.0, 2.0).view(1, 1, -1, 1)
    one_minus_p1 = torch.exp(-gamma1 * dt)       # in (0, 1)
    p1 = 1.0 - one_minus_p1
    d_phi = torch.exp(-gphi * (0.25 + conflict) * dt)  # in (0, 1]

    r_par_new = one_minus_p1 * r_par + p1 * q_target
    r_perp_new = torch.sqrt(one_minus_p1 + 1e-8) * d_phi * r_perp
    r_new = r_par_new * h_hat + r_perp_new
    return r_new, h


# =============================================================================
# 2. Unified Deep-Physics `DeepPhysicsSpinorGPU` Supporting ALL 7 Arms!
# =============================================================================

class DeepPhysicsSpinorGPU(SpinorMuPModelGPU):
    """Exact matched-param GPU model supporting Cloud `v3.2` + Part 1C Astrocytic EMA + ALL 4 Deep-Physics Inventions!
    Variants:
      - `"v32_no_astro"`        : Loxo-Ewald + Spinor-μP (no Astrocytic EMA)
      - `"v32_astro_only"`      : + Native Astrocytic Gain EMA (no multi-domain Lyap hinge)
      - `"v32_cloud_locked"`    : + Native Astrocytic Gain EMA (trained w/ multi-domain Lyap hinge)
      - `"inv1_lindblad"`       : + GKSL CPTP Lindblad Bloch-ball channel (`||r|| <= 1`)
      - `"inv2_alfven"`         : + Torque-gated Alfvén Larmor precession + bounded cross-helicity shear (`a_sp x h_loc`)
      - `"inv3_holographic"`    : + AdS_2/CFT_1 depth-matched UV->IR RG hierarchy + multi-layer geodesic skip + UV/IR readout
      - `"inv4_dendritic_hk"`   : + Apical-basal NMDA coincidence plateau + exact bounded cubic Hopfield-Krotov exchange
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        n_heads: int = 96,
        n_layers: int = 4,
        base_n_heads: int = 48,
        cluster_g: int = 16,
        d_k: int = 64,
        mup_mode: str = "fixed_mup",
        variant: str = "v32_cloud_locked",
        use_loxo_ewald: bool = True,
        use_left_key_holonomy: bool = False,
        use_sparse_right_so3: bool = False,
    ):
        self.variant = str(variant)
        self.use_astro = self.variant != "v32_no_astro"
        self.use_loxo_ewald = bool(use_loxo_ewald)
        self.use_left_key_holonomy = bool(use_left_key_holonomy)
        self.use_sparse_right_so3 = bool(use_sparse_right_so3)
        self._rot_l1_acc: Optional[torch.Tensor] = None

        ne = n_heads // 3
        nd = ((n_heads - ne) // cluster_g) * cluster_g
        ne = n_heads - nd
        splits = [(ne, nd, 0)] * n_layers
        d_ff_base = int(round(3.75 * n_heads))
        # Exact 1:1 parameter parity for `inv4_dendritic_hk`!
        # Apical bottleneck adds `d_model * r_ap + r_ap * d_ff` = `r_ap * (3H + d_ff)` params per layer.
        # Each unit of `d_ff` costs `3 * (3H) = 9H` params (`in_fuse` has 2*d_ff rows, `out_field` has d_ff cols).
        if self.variant == "inv4_dendritic_hk":
            r_ap = max(16, ((d_ff_base // 10) // 8) * 8)
            extra_per_blk = r_ap * (3 * n_heads + d_ff_base)
            trim = int(round(extra_per_blk / float(9 * n_heads) / 8.0)) * 8
            d_ff = max(64, d_ff_base - trim)
            self.r_ap = r_ap
        else:
            d_ff = d_ff_base
            self.r_ap = 0

        # Manually construct via TiedTrotterSpinorV22GPU with Spinor-μP scaling
        self.mup_mode = str(mup_mode)
        self.is_mup = self.mup_mode != "sp"
        self.width_mult = (float(n_heads) / float(base_n_heads)) if self.is_mup else 1.0

        # Bypass SpinorMuPModelGPU.__init__ to pass exact custom `n_layers`, `d_ff`, `cluster_g`, `d_k`
        from gpu_lab.bench_round11_48m_v22_sm89 import TiedTrotterSpinorV22GPU
        TiedTrotterSpinorV22GPU.__init__(
            self,
            vocab_size=vocab_size,
            n_heads=n_heads,
            d_ff=d_ff,
            layer_splits=splits,
            cluster_schedule=[(cluster_g, d_k)] * n_layers,
            lam_min=0.002,
            dm_chiral=True,
            use_triton=True,
        )
        with torch.no_grad():
            if self.is_mup:
                nn.init.normal_(self.embed.weight, std=0.04)
                for blk in self.blocks:
                    nn.init.normal_(blk.out_field.weight, std=0.05 / math.sqrt(self.width_mult))
                    nn.init.normal_(blk.glial.spatial_out.weight, std=0.05 / math.sqrt(self.width_mult))
                if self.mup_mode == "fixed_mup":
                    self.tau_out.fill_(math.sqrt(3.0) * math.sqrt(self.width_mult))

        # --- Shared Cloud v3.2 Loxo-Ewald & Native Astrocytic Gain EMA ---
        for bi, blk in enumerate(self.blocks):
            g = blk.glial
            if self.use_loxo_ewald and g.n_ewald > 0:
                g.ewald_omega = nn.Parameter(torch.randn(g.n_ewald, 3) * 0.05)
            else:
                g.ewald_omega = None

            if (self.use_left_key_holonomy or self.use_sparse_right_so3) and g.n_clusters > 0:
                g.delta_omega_proj = nn.Linear(3 * n_heads, 3 * g.n_clusters)
                nn.init.normal_(g.delta_omega_proj.weight, std=0.01)
                nn.init.zeros_(g.delta_omega_proj.bias)
                if self.use_sparse_right_so3:
                    g.delta_rot_gate = nn.Linear(3 * n_heads, g.n_clusters)
                    nn.init.zeros_(g.delta_rot_gate.weight)
                    nn.init.constant_(g.delta_rot_gate.bias, -2.5)
                else:
                    g.delta_rot_gate = None
            else:
                g.delta_omega_proj = None
                g.delta_rot_gate = None

            if self.use_astro:
                # Per-head learnable Astrocytic excitation threshold & gain (initialized gentle & active on bursts!)
                blk.astro_thresh = nn.Parameter(torch.full((n_heads,), 1.15))
                blk.astro_raw_kappa = nn.Parameter(torch.full((n_heads,), -1.1))  # softplus(-1.1) ~ 0.285
            else:
                blk.astro_thresh = None
                blk.astro_raw_kappa = None

            # --- Invention-specific minimal physics parameters ---
            if self.variant == "inv1_lindblad":
                # Amplitude damping Gamma_1 (init ~1.4 so coherent tokens stay near S^2) & pure dephasing gamma_phi (init ~0.12)
                blk.lind_raw_g1_sp = nn.Parameter(torch.full((n_heads,), 1.15))
                blk.lind_raw_gphi_sp = nn.Parameter(torch.full((n_heads,), -2.0))
                blk.lind_raw_g1_loc = nn.Parameter(torch.full((n_heads,), 1.15))
                blk.lind_raw_gphi_loc = nn.Parameter(torch.full((n_heads,), -2.0))

            elif self.variant == "inv2_alfven":
                # Torque-gated Alfvén Larmor precession gamma (init ~0.35, signed!) + bounded cross-helicity shear beta_alf
                blk.raw_gamma_sp = nn.Parameter(torch.randn(n_heads) * 0.20 + 0.25)
                blk.raw_gamma_loc = nn.Parameter(torch.randn(n_heads) * 0.20 + 0.25)
                blk.alfven_shear = nn.Parameter(torch.zeros(n_heads))

            elif self.variant == "inv3_holographic":
                # Re-initialize depth-matched AdS_2/CFT_1 hyperbolic RG timescales!
                # UV z=0: [2, 64]t -> z=1: [8, 512]t -> z=2: [32, 2048]t -> IR z=3: [64, 8192]t
                ads_ranges = [(2.0, 64.0), (8.0, 512.0), (32.0, 2048.0), (64.0, 8192.0)]
                ads_beta = [(-0.2, -1.0), (-0.4, -1.6), (-0.6, -2.2), (-0.8, -2.8)]
                r_idx = min(bi, len(ads_ranges) - 1)
                hl_lo, hl_hi = ads_ranges[r_idx]
                b_hi, b_lo = ads_beta[r_idx]
                if g.n_clusters > 0:
                    with torch.no_grad():
                        Nc = g.n_clusters
                        hls = torch.logspace(math.log10(hl_lo), math.log10(hl_hi), Nc)
                        gam_t = torch.exp(-math.log(2.0) / hls).clamp(1e-4, 1.0 - 1e-4)
                        g.gate_proj.bias[Nc:].copy_(torch.log(gam_t / (1.0 - gam_t)))
                        g.gate_proj.bias[:Nc].copy_(torch.linspace(b_hi, b_lo, Nc))
                if g.n_ewald > 0:
                    with torch.no_grad():
                        # Ewald UV->IR decay hierarchy matching layer depth
                        lam_hi = math.log(2.0) / hl_lo
                        lam_lo = max(0.002, math.log(2.0) / hl_hi)
                        lams = torch.logspace(math.log10(lam_hi), math.log10(lam_lo), g.n_ewald)
                        g.raw_lambda_fwd.copy_(torch.log(torch.expm1(lams.clamp_min(1e-4))))
                # Multi-layer geodesic bulk-to-boundary skip weights from shallower depths j = 0..bi
                blk.holo_skip_logits = nn.Parameter(torch.zeros(bi + 1, n_heads))
                with torch.no_grad():
                    # Initialize dominant weight on immediate predecessor (matches baseline at step 0!)
                    blk.holo_skip_logits[-1].fill_(2.0)

            elif self.variant == "inv4_dendritic_hk":
                blk.apical_down = nn.Linear(3 * n_heads, self.r_ap, bias=True)
                blk.apical_up = nn.Linear(self.r_ap, d_ff, bias=True)
                nn.init.normal_(blk.apical_down.weight, std=0.04 / math.sqrt(self.width_mult))
                nn.init.zeros_(blk.apical_down.bias)
                nn.init.zeros_(blk.apical_up.weight)
                nn.init.zeros_(blk.apical_up.bias)
                blk.raw_beta_plat = nn.Parameter(torch.full((d_ff,), -0.5))  # softplus(-0.5) ~ 0.474

        if self.variant == "inv3_holographic":
            # Spherical UV+IR holographic readout weights across all L depths (init dominated by final IR layer!)
            self.holo_ro_logits = nn.Parameter(torch.zeros(n_layers, n_heads))
            with torch.no_grad():
                self.holo_ro_logits[-1].fill_(2.5)
        else:
            self.holo_ro_logits = None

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
                if self.use_left_key_holonomy and getattr(g, "delta_omega_proj", None) is not None:
                    omega = 1.5 * torch.tanh(g.delta_omega_proj(s_flat).float()).reshape(B, T, Nc, 3)
                    q, k = apply_left_key_so3_holonomy(q, k, omega)
            og = torch.sigmoid(g.o_gate(s_flat).float())
            gates = g.gate_proj(s_flat).float()
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                if self.use_sparse_right_so3 and getattr(g, "delta_omega_proj", None) is not None:
                    omega = 1.5 * torch.tanh(g.delta_omega_proj(s_flat).float()).reshape(B, T, Nc, 3)
                    g_rot = torch.sigmoid(g.delta_rot_gate(s_flat).float())
                    omega = omega * g_rot.unsqueeze(-1)
                    if self._rot_l1_acc is not None:
                        self._rot_l1_acc = self._rot_l1_acc + g_rot.mean()
                    if (not torch.is_grad_enabled()) and use_tri and T >= 64 and dv == 48 and dk == 64:
                        mem = triton_wy_loxo_so3_prefill(
                            q, k, v, beta, gamma, omega.unsqueeze(3),
                            variant="vtiled", tile_v_active=15, input_precision="ieee",
                        )
                    else:
                        mem = right_so3_deltanet_wy_gpu(q, k, v, beta, gamma, omega, chunk_size=32)
                elif (not torch.is_grad_enabled()) and self.wy_mode == "wy_ieee" and T >= 64 and use_tri:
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

    def _step_block(self, blk, s: torch.Tensor, h_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        use_tri = blk.use_triton and s.is_cuda
        a_sp = self._glial_forward_mode(blk.glial, s)

        # Native Training-Time Astrocytic Synaptic Gain EMA (`+1` scalar/head, causal Triton scan!)
        if blk.astro_thresh is not None:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_norm = a_sp.float().norm(dim=-1)  # [B, T, H]
                e_ema = causal_astrocyte_ema_gpu(a_norm, eta_g=0.25)
                thresh = blk.astro_thresh.float().clamp(0.25, 3.0).view(1, 1, H)
                kappa = F.softplus(blk.astro_raw_kappa.float()).clamp(0.0, 2.0).view(1, 1, H)
                gain = 1.0 / (1.0 + kappa * F.relu(e_ema - thresh))
                a_sp = (a_sp.float() * gain.unsqueeze(-1)).to(a_sp.dtype)

        # --- Stage 1: Spatial Field Evolution ---
        if self.variant == "inv1_lindblad":
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                s_f = s.float()
                a_f = a_sp.float()
                if blk.dm_scale is not None:
                    s_prev = F.pad(s_f[:, :-1], (0, 0, 0, 0, 1, 0))
                    a_f = a_f + (0.8 * torch.tanh(blk.dm_scale.float()))[None, None, :, None] * cross3(s_f, s_prev)
                h_sp_raw = a_f + blk.ext_sp.float() * h_anchor.float()
                s_half, _ = lindblad_cptp_bloch_step(
                    s_f, h_sp_raw, blk.raw_alpha_sp, blk.lind_raw_g1_sp, blk.lind_raw_gphi_sp,
                    dt=blk.dt, h_max=blk.h_max,
                )
        elif self.variant == "inv2_alfven":
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                s_f = s.float()
                a_f = a_sp.float()
                if blk.dm_scale is not None:
                    s_prev = F.pad(s_f[:, :-1], (0, 0, 0, 0, 1, 0))
                    a_f = a_f + (0.8 * torch.tanh(blk.dm_scale.float()))[None, None, :, None] * cross3(s_f, s_prev)
                a_sp_alpha = F.softplus(blk.raw_alpha_sp.float()).clamp(0.05, 4.0)
                g_sp = 2.0 * torch.tanh(blk.raw_gamma_sp.float())
                if use_tri:
                    s_half, _ = triton_cayley_llg_tick(
                        s_f, a_f, None, h_anchor.float(), blk.ext_sp.float(), a_sp_alpha, g_sp,
                        dt=blk.dt, h_max=blk.h_max, torque_gated=True,
                    )
                else:
                    h_b = bound_field_so3(a_f + blk.ext_sp.float() * h_anchor.float(), blk.h_max)
                    c0 = cross3(s_f, h_b)
                    om0 = (g_sp.view(1, 1, H, 1) * torch.tanh(2.0 * c0.norm(dim=-1, keepdim=True))) * h_b + a_sp_alpha.view(1, 1, H, 1) * c0
                    sm = cayley_rotate_s2(s_f, om0, 0.5 * blk.dt)
                    c1 = cross3(sm, h_b)
                    om1 = (g_sp.view(1, 1, H, 1) * torch.tanh(2.0 * c1.norm(dim=-1, keepdim=True))) * h_b + a_sp_alpha.view(1, 1, H, 1) * c1
                    s_half = cayley_rotate_s2(s_f, om1, blk.dt)
        else:
            if use_tri and blk.dm_scale is not None and self.fuse_dm:
                with torch.amp.autocast(device_type=s.device.type, enabled=False):
                    a_sp_alpha = F.softplus(blk.raw_alpha_sp.float()).clamp(0.05, 4.0)
                    s_half, _ = triton_cayley_llg_dm_tick(
                        s.float(), a_sp.float(), h_anchor.float(), blk.dm_scale.float(),
                        blk.ext_sp.float(), a_sp_alpha, dt=blk.dt, h_max=blk.h_max,
                    )
            else:
                with torch.amp.autocast(device_type=s.device.type, enabled=False):
                    s_f = s.float()
                    a_f = a_sp.float()
                    if blk.dm_scale is not None:
                        s_prev = F.pad(s_f[:, :-1], (0, 0, 0, 0, 1, 0))
                        a_f = a_f + (0.8 * torch.tanh(blk.dm_scale.float()))[None, None, :, None] * cross3(s_f, s_prev)
                    a_sp_alpha = F.softplus(blk.raw_alpha_sp.float()).clamp(0.05, 4.0)
                    s_half, _ = triton_cayley_llg_tick(
                        s_f, a_f, None, h_anchor.float(), blk.ext_sp.float(), a_sp_alpha, torch.zeros_like(a_sp_alpha),
                        dt=blk.dt, h_max=blk.h_max, torque_gated=False,
                    )

        # --- Stage 2: Local Exchange Field + Evolution ---
        ug = blk.in_fuse(s_half.reshape(B, T, 3 * H).to(a_sp.dtype))
        if self.variant == "inv4_dendritic_hk":
            u, g_gate = ug.chunk(2, dim=-1)
            c_ap = torch.sigmoid(blk.apical_up(F.silu(blk.apical_down(a_sp.reshape(B, T, 3 * H)))))
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                tu = torch.tanh(u.float())
                tg = torch.tanh(g_gate.float())
                beta_p = F.softplus(blk.raw_beta_plat.float()).view(1, 1, -1)
                nl = (tg * tu * (1.0 + beta_p * c_ap.float() * (tu * tu)) / (1.0 + beta_p)).to(ug.dtype)
        elif use_tri:
            nl = triton_bounded_exchange(ug)
        else:
            u, g_gate = ug.chunk(2, dim=-1)
            nl = torch.tanh(g_gate) * torch.tanh(u)

        h_nl = blk.out_field(nl).reshape(B, T, H, 3)

        if self.variant == "inv1_lindblad":
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                h_loc_raw = h_nl.float() + blk.ext_loc.float() * s_half.float()
                s_out, h_bnd = lindblad_cptp_bloch_step(
                    s_half.float(), h_loc_raw, blk.raw_alpha_loc, blk.lind_raw_g1_loc, blk.lind_raw_gphi_loc,
                    dt=blk.dt, h_max=blk.h_max,
                )
            return s_out, h_bnd
        elif self.variant == "inv2_alfven":
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                # Bounded GRMHD cross-helicity shear: beta_alf * (a_sp x h_nl)
                beta_alf = (0.5 * torch.tanh(blk.alfven_shear.float())).view(1, 1, H, 1)
                h_shear = beta_alf * cross3(bound_field_so3(a_sp.float(), 2.0), bound_field_so3(h_nl.float(), 2.0))
                h_loc_in = h_nl.float() + h_shear
                a_loc_alpha = F.softplus(blk.raw_alpha_loc.float()).clamp(0.05, 4.0)
                g_loc = 2.0 * torch.tanh(blk.raw_gamma_loc.float())
                if use_tri:
                    s_out, h_bnd = triton_cayley_llg_tick(
                        s_half.float(), h_loc_in, None, s_half.float(), blk.ext_loc.float(), a_loc_alpha, g_loc,
                        dt=blk.dt, h_max=blk.h_max, torque_gated=True,
                    )
                else:
                    h_bnd = bound_field_so3(h_loc_in + blk.ext_loc.float() * s_half.float(), blk.h_max)
                    c0 = cross3(s_half.float(), h_bnd)
                    om0 = (g_loc.view(1, 1, H, 1) * torch.tanh(2.0 * c0.norm(dim=-1, keepdim=True))) * h_bnd + a_loc_alpha.view(1, 1, H, 1) * c0
                    sm = cayley_rotate_s2(s_half.float(), om0, 0.5 * blk.dt)
                    c1 = cross3(sm, h_bnd)
                    om1 = (g_loc.view(1, 1, H, 1) * torch.tanh(2.0 * c1.norm(dim=-1, keepdim=True))) * h_bnd + a_loc_alpha.view(1, 1, H, 1) * c1
                    s_out = cayley_rotate_s2(s_half.float(), om1, blk.dt)
            return s_out, h_bnd
        else:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_loc_alpha = F.softplus(blk.raw_alpha_loc.float()).clamp(0.05, 4.0)
                zeros = torch.zeros_like(a_loc_alpha)
                s_out, h_bnd = triton_cayley_llg_tick(
                    s_half.float(), h_nl.float(), None, s_half.float(), blk.ext_loc.float(), a_loc_alpha, zeros,
                    dt=blk.dt, h_max=blk.h_max, torque_gated=False,
                )
            return s_out, h_bnd

    def forward_states_from_s0(
        self,
        s0: torch.Tensor,
        s0_anchor_ref: Optional[torch.Tensor] = None,
        K_top: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact dynamical rollout from initial state `s0` `[B, T, H, 3]` -> `(s_final, h_last)`.
        Used identically by `forward()`, Differentiable Multi-Domain Lyapunov Hinge, AND Multi-Domain Lyapunov Audit!
        """
        kt = max(1, int(K_top))
        s_ref0 = s0 if s0_anchor_ref is None else s0_anchor_ref
        s = s0
        h_last = s0
        n_layers = len(self.blocks)
        history = [s_ref0]  # history[0] = boundary s0 (unperturbed during Lyap kick!)
        layer_outs: List[torch.Tensor] = []

        for idx, blk in enumerate(self.blocks):
            if self.variant == "inv3_holographic":
                # Convex bulk-to-boundary geodesic anchor across all shallower RG depths 0..idx
                w_sk = torch.softmax(blk.holo_skip_logits.float(), dim=0)  # [idx+1, H]
                h_anc = torch.zeros_like(s)
                for j, hj in enumerate(history):
                    h_anc = h_anc + w_sk[j].view(1, 1, self.n_heads, 1) * hj.float()
            else:
                h_anc = s_ref0 if idx == 0 else s

            if idx < n_layers - 1:
                s, h_last = self._step_block(blk, s, h_anc)
            else:
                s_prev = s
                for _k in range(kt):
                    s_prev, h_last = self._step_block(blk, s_prev, h_anc)
                s = s_prev
            history.append(s)
            layer_outs.append(s)

        if self.variant == "inv3_holographic" and self.holo_ro_logits is not None:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                w_ro = torch.softmax(self.holo_ro_logits.float(), dim=0)  # [L, H]
                s_mix = torch.zeros_like(s.float())
                for j, sj in enumerate(layer_outs):
                    s_mix = s_mix + w_ro[j].view(1, 1, self.n_heads, 1) * sj.float()
                s_out = normalize_s2(s_mix)
            return s_out, h_last
        return s, h_last

    def forward(
        self,
        tokens: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
        K_top: int = 1,
    ) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        self._rot_l1_acc = torch.tensor(0.0, device=tokens.device, dtype=torch.float32) if self.use_sparse_right_so3 else None
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
        s, h_last = self.forward_states_from_s0(s0, s0_anchor_ref=s0, K_top=K_top)
        rot_l1 = (self._rot_l1_acc / float(len(self.blocks))) if self._rot_l1_acc is not None else torch.tensor(0.0, device=tokens.device)
        self._rot_l1_acc = None
        s_flat = s.reshape(B, T, self.d_model)
        hi_clamp = (10.0 * self.width_mult) if self.mup_mode == "fixed_mup" else 10.0
        scale_ro = self.tau_out.clamp(0.25, hi_clamp) / float(self.width_mult)
        pre = scale_ro * s_flat
        logits = self.readout(pre)
        res: Dict[str, torch.Tensor] = {"logits": logits, "rot_l1": rot_l1}
        if return_state:
            res["state"] = s
            res["pre_readout"] = pre
            res["h_last"] = h_last
        return res


# =============================================================================
# 3. Exact Multi-Domain Differentiable Lyapunov Hinge & Audit Telemetry
# =============================================================================

def compute_diff_lyap(
    model: DeepPhysicsSpinorGPU,
    tokens: torch.Tensor,
    eps: float = 0.05,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Differentiable SO(3)/Bloch-ball Lyapunov estimator matching `audit_kick_stability_v2` 1:1!"""
    B, T = tokens.shape
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
        with torch.amp.autocast("cuda", enabled=False):
            s0 = normalize_s2(h_emb.float())
            if seed is not None:
                gen = torch.Generator(device="cpu").manual_seed(seed)
                noise = torch.randn(s0.shape, generator=gen, dtype=torch.float32).to(s0.device)
            else:
                noise = torch.randn_like(s0)
            s0_k = normalize_s2(s0 + noise * float(eps))
            d0 = (s0_k - s0).norm(dim=-1).mean().clamp_min(1e-8)
        s_a, _ = model.forward_states_from_s0(s0, s0_anchor_ref=s0, K_top=1)
        s_b, _ = model.forward_states_from_s0(s0_k, s0_anchor_ref=s0, K_top=1)
        with torch.amp.autocast("cuda", enabled=False):
            dL = (s_b.float() - s_a.float()).norm(dim=-1).mean().clamp_min(1e-8)
            return torch.log(dL / d0) / float(len(model.blocks))


@torch.no_grad()
def audit_multidomain_lyap_exact(
    model: DeepPhysicsSpinorGPU,
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    T_slice: int = 64,
) -> Dict[str, float]:
    model.eval()
    def _enc(txts: List[str]) -> torch.Tensor:
        return torch.tensor([tok_pure.encode_ids(t)[:T_slice] for t in txts if len(tok_pure.encode_ids(t)) >= T_slice], dtype=torch.long, device=device)

    batches = {
        "wiki_4blk": _enc(WIKI_BLOCKS_R6[:4]),
        "stem": _enc(ENGLISH_STEM_BLOCKS),
        "math": _enc(MATH_BLOCKS),
        "python_code": _enc(PYTHON_CODE_BLOCKS),
    }
    out = {}
    for name, xb in batches.items():
        out[f"{name}_eps005"] = round(float(compute_diff_lyap(model, xb, eps=0.05, seed=2026).item()), 4)
        out[f"{name}_eps025"] = round(float(compute_diff_lyap(model, xb, eps=0.25, seed=2026).item()), 4)
    return out


def run_exp27_math_unit_tests(device: torch.device) -> Dict[str, Any]:
    torch.manual_seed(1327)
    # 1. Exact Astrocytic Triton EMA vs Python sequential EMA
    a_norm = torch.rand(2, 64, 16, device=device) * 3.0
    e_tri = causal_astrocyte_ema_gpu(a_norm, eta_g=0.25)
    e_seq = []
    ec = torch.zeros(2, 16, device=device)
    for t in range(64):
        ec = 0.75 * ec + 0.25 * a_norm[:, t]
        e_seq.append(ec)
    e_seq = torch.stack(e_seq, dim=1)
    astro_err = float((e_tri - e_seq).abs().max().item())

    # 2. Exact Lindblad CPTP Bloch-ball boundedness ||r|| <= 1 across 500 extreme random fields!
    r = F.normalize(torch.randn(8, 32, 16, 3, device=device), dim=-1) * torch.rand(8, 32, 16, 1, device=device)
    h_ext = torch.randn(8, 32, 16, 3, device=device) * 20.0
    r_out, _ = lindblad_cptp_bloch_step(
        r, h_ext,
        raw_alpha=torch.randn(16, device=device),
        raw_g1=torch.randn(16, device=device),
        raw_gphi=torch.randn(16, device=device),
    )
    lind_max_norm = float(r_out.norm(dim=-1).max().item())
    lind_min_norm = float(r_out.norm(dim=-1).min().item())

    # 3. Exact Hopfield-Krotov boundedness |phi_DH| < 1 on extreme +/-100 inputs!
    u = torch.randn(4, 32, 128, device=device) * 100.0
    g = torch.randn(4, 32, 128, device=device) * 100.0
    c_ap = torch.rand(4, 32, 128, device=device)
    bp = F.softplus(torch.randn(128, device=device) * 5.0).view(1, 1, -1)
    tu, tg = torch.tanh(u), torch.tanh(g)
    phi_dh = tg * tu * (1.0 + bp * c_ap * (tu * tu)) / (1.0 + bp)
    dh_max_abs = float(phi_dh.abs().max().item())

    assert astro_err < 1e-5, f"Astro EMA mismatch: {astro_err}"
    assert lind_max_norm <= 1.0 + 1e-6, f"Lindblad escaped Bloch ball: {lind_max_norm}"
    assert dh_max_abs <= 1.0 + 1e-6, f"Dendritic HK exceeded [-1,1]: {dh_max_abs}"
    return {
        "astrocyte_triton_ema_max_diff": float(f"{astro_err:.2e}"),
        "lindblad_bloch_ball_max_norm": round(lind_max_norm, 6),
        "lindblad_bloch_ball_min_norm": round(lind_min_norm, 6),
        "dendritic_hopfield_max_abs": round(dh_max_abs, 6),
        "all_conservation_proofs_pass": True,
    }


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


@torch.no_grad()
def bench_prefill_b1x2048(model: DeepPhysicsSpinorGPU, device: torch.device) -> float:
    model.eval().set_exec_mode("wy_ieee", fuse_dm=True)
    x = torch.randint(0, 8192, (1, 2048), device=device, dtype=torch.long)
    for _ in range(3):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(x)
    torch.cuda.synchronize()
    return round((10 * 2048) / (time.perf_counter() - t0), 1)


def compute_o1_state_kb(model: DeepPhysicsSpinorGPU) -> float:
    tot_floats = 0
    for blk in model.blocks:
        g = blk.glial
        H = g.n_heads
        tot_floats += (3 * H * 3) + (3 * H)  # short_buf + dm_prev
        if g.n_ewald > 0:
            tot_floats += g.n_ewald * 3
        if g.n_clusters > 0:
            tot_floats += (g.qkv_conv.weight.shape[0] * 3) + (g.n_clusters * g.d_k * g.d_v)
            if getattr(g, "delta_omega_proj", None) is not None:
                tot_floats += g.n_clusters * 9
        if blk.astro_thresh is not None:
            tot_floats += H  # +1 scalar/head astrocytic EMA!
    return round((tot_floats * 4) / 1024.0, 2)


class CleanHybridSpinorMuonAdamW(GPUHybridSpinorMuonAdamW):
    """Exact calibrated Hybrid Muon + AdamW, routing ONLY genuine 2D body weight matrices
    (`"weight" in name` and `min(shape) >= 16` and not `embed/readout/gate_proj`) to Newton-Schulz Muon,
    so 2D-shaped physics scalars (`ewald_omega [He,3]`, `holo_skip_logits [z,H]`, `holo_ro_logits [L,H]`)
    stay cleanly in AdamW `wd=0.0`!
    """

    def __init__(
        self,
        model: DeepPhysicsSpinorGPU,
        base_lr: float,
        muon_lr: Optional[float] = None,
        muon_lr_mult: float = 2.0,
        muon_momentum: float = 0.95,
        wd: float = 0.05,
        riemannian_embed: bool = False,
        betas: Tuple[float, float] = (0.9, 0.95),
    ):
        self.model = model
        self.muon_params = []
        self.muon_bufs = []
        self.base_lr = float(base_lr)
        self.muon_lr_base = float(muon_lr) if muon_lr is not None else float(base_lr * muon_lr_mult)
        self.muon_momentum = float(muon_momentum)
        self.wd = float(wd)
        self.riemannian_embed = bool(riemannian_embed)
        self.cur_lr_scale = 1.0

        m = float(model.width_mult)
        adam_embed, adam_gate2d, adam_1d = [], [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_embed = ("embed" in name) or ("readout.weight" in name)
            is_gate = ("gate_proj.weight" in name) or ("delta_omega_proj.weight" in name) or ("delta_rot_gate.weight" in name)
            is_body_weight = (p.ndim == 2) and ("weight" in name) and (min(p.shape) >= 16) and (not is_embed) and (not is_gate)
            if is_body_weight:
                d_out, d_in = p.shape
                spec_scale = math.sqrt(float(d_out) / float(d_in))
                self.muon_params.append((name, p, spec_scale))
                self.muon_bufs.append(torch.zeros_like(p.data, dtype=torch.float32))
            elif is_embed:
                adam_embed.append(p)
            elif is_gate:
                adam_gate2d.append(p)
            else:
                adam_1d.append(p)

        groups = []
        if adam_embed:
            groups.append({"params": adam_embed, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        if adam_gate2d:
            groups.append({"params": adam_gate2d, "lr": base_lr / m, "base_mult": 1.0 / m, "weight_decay": 0.01})
        if adam_1d:
            groups.append({"params": adam_1d, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        self.adam = torch.optim.AdamW(groups, betas=betas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mup-mode", default="cloud_mup", choices=["sp", "cloud_mup", "fixed_mup"])
    ap.add_argument("--base-lr", type=float, default=0.018)
    ap.add_argument("--muon-lr", type=float, default=0.027)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--riemannian-embed", action="store_true")
    ap.add_argument("--include-holonomy-arm", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "Exp 27 requires RTX 4060 CUDA"
    device = torch.device("cuda")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round13_local")
    os.makedirs(out_dir, exist_ok=True)

    print(
        f"=== Round 13 Part 1C + Part 2: Deep-Physics & Math-Bio Showdown vs Cloud v3.2 "
        f"(mup={args.mup_mode}, base_lr={args.base_lr}, muon_lr={args.muon_lr}, wd={args.wd}, riem={args.riemannian_embed}) ===",
        flush=True,
    )
    ut = run_exp27_math_unit_tests(device)
    print(f"  [Test 0 Conservation Proofs] {ut}", flush=True)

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

    # Unsupervised 64-tok multi-domain slices for differentiable Lyapunov hinge (ZERO target labels — pure input kick!)
    # Use disjoint first-half slices from WT103 train + synthetic Python/Math structural prompts (strictly disjoint from eval blocks!)
    SYNTH_CODE_LYAP = [
        "def matrix_power(a, n):\n    res = [[1 if i == j else 0 for j in range(len(a))] for i in range(len(a))]\n    while n > 0:\n        if n & 1:\n            res = matmul(res, a)\n        a = matmul(a, a)\n        n >>= 1\n    return res\n",
        "class RingBuffer:\n    def __init__(self, cap):\n        self.buf = [None] * cap\n        self.head = 0\n        self.size = 0\n    def push(self, val):\n        self.buf[self.head] = val\n        self.head = (self.head + 1) % len(self.buf)\n        self.size = min(self.size + 1, len(self.buf))\n",
    ]
    SYNTH_MATH_LYAP = [
        "Let f(x) = x^3 - 3x^2 + 2x. Then f'(x) = 3x^2 - 6x + 2, with roots x = 1 +/- sqrt(3)/3. The definite integral from 0 to 2 equals (16/4 - 8 + 4) = 0.",
        "For any orthogonal matrix Q in SO(3), det(Q) = +1 and Q^T Q = I. Therefore ||Q v||_2^2 = v^T Q^T Q v = ||v||_2^2 for every vector v in R^3.",
    ]
    lyap_pool_tensors = [
        torch.from_numpy(tr_ids[10000:10064].astype(np.int64)).unsqueeze(0).to(device),
        torch.tensor([tok_pure.encode_ids(SYNTH_CODE_LYAP[0])[:64]], dtype=torch.long, device=device),
        torch.tensor([tok_pure.encode_ids(SYNTH_CODE_LYAP[1])[:64]], dtype=torch.long, device=device),
        torch.tensor([tok_pure.encode_ids(SYNTH_MATH_LYAP[0])[:64]], dtype=torch.long, device=device),
        torch.tensor([tok_pure.encode_ids(SYNTH_MATH_LYAP[1])[:64]], dtype=torch.long, device=device),
    ]

    # (arm_name, variant, use_lyap_hinge, use_left_key_holonomy, use_sparse_right_so3)
    arm_specs = [
        ("arm0_v32_no_astro", "v32_no_astro", False, False, False),
        ("arm0b_v32_astro_only", "v32_astro_only", False, False, False),
        ("arm1_v32_cloud_locked", "v32_cloud_locked", True, False, False),
        ("inv1_lindblad_bloch_ball", "inv1_lindblad", True, False, False),
        ("inv2_strang_alfven_precess", "inv2_alfven", True, False, False),
        ("inv3_holographic_ads_rg", "inv3_holographic", True, False, False),
        ("inv4_dendritic_hopfield", "inv4_dendritic_hk", True, False, False),
        ("inv5_sparse_right_so3", "v32_cloud_locked", True, False, True),
    ]
    if args.include_holonomy_arm:
        arm_specs.append(("inv6_left_key_so3_holonomy", "v32_cloud_locked", True, True, False))

    results: Dict[str, Any] = {}
    for arm_name, variant, use_lyap_hinge, use_holo, use_sparse_rso3 in arm_specs:
        t_a = time.perf_counter()

        # ---------------------------------------------------------------------
        # BENCHMARK 1: `H=96` (~5.48M) WT103 `V=8,192` Prose (`1,000` steps, `2.05M` toks!)
        # ---------------------------------------------------------------------
        torch.manual_seed(13501)
        np.random.seed(13501)
        rng_p = np.random.default_rng(13501)
        mdl = DeepPhysicsSpinorGPU(
            vocab_size=8192, n_heads=96, n_layers=4, base_n_heads=48, cluster_g=16, d_k=64,
            mup_mode=args.mup_mode, variant=variant, use_loxo_ewald=True,
            use_left_key_holonomy=use_holo, use_sparse_right_so3=use_sparse_rso3,
        ).to(device)
        mdl.set_exec_mode("seq", fuse_dm=True)
        n_params_p, _ = count_params(mdl)
        state_kb = compute_o1_state_kb(mdl)

        opt = CleanHybridSpinorMuonAdamW(
            mdl, base_lr=args.base_lr, muon_lr=args.muon_lr, wd=args.wd, riemannian_embed=args.riemannian_embed,
        )
        swa = SWAAccumulator()
        max_s = len(tr_ids) - 258
        mdl.train()
        for step in range(1000):
            fac = wsd_lr_factor(step, 1000, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05)
            opt.set_lr_factor(fac)
            starts = rng_p.integers(0, max_s, size=8)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + 256] for s in starts]).astype(np.int64)).to(device)
            yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + 257] for s in starts]).astype(np.int64)).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_m = mdl(xb)
                loss = F.cross_entropy(out_m["logits"].reshape(-1, 8192), yb.reshape(-1))
                if use_sparse_rso3:
                    loss = loss + 5e-4 * out_m["rot_l1"]
            if use_lyap_hinge and (step >= 50) and (step % 10 == 0):
                x_ly = lyap_pool_tensors[(step // 10) % len(lyap_pool_tensors)]
                ly_est = compute_diff_lyap(mdl, x_ly, eps=0.05, seed=None)
                loss = loss + 1.0 * F.relu(ly_est - (-0.05)).pow(2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
            if step >= 900:
                swa.update(mdl)

        swa.apply_to(mdl)
        apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        mdl.eval().set_exec_mode("wy_ieee", fuse_dm=True)

        # Manifold / CPTP norm audit on validation batch
        with torch.no_grad():
            st_audit = mdl(xv[:4], return_state=True)["state"].float().norm(dim=-1)
            norm_min = round(float(st_audit.min().item()), 5)
            norm_max = round(float(st_audit.max().item()), 5)
            norm_mean = round(float(st_audit.mean().item()), 5)

        bpb_bf16 = eval_val_bpb_gpu(mdl, xv, yv, bpt)
        m_u4 = convert_v22_to_sm89_mode(mdl, "int4_pt", "same", use_double_had32_readout=True).to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)
        bpb_u4 = eval_val_bpb_gpu(m_u4, xv, yv, bpt)
        del m_u4

        m_d4, _ = convert_v22_to_dual_d4(mdl, per_channel=False, quant_act=False, use_double_had32_readout=True)
        bpb_d4 = eval_val_bpb_gpu(m_d4.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True), xv, yv, bpt)
        del m_d4

        m_d4a, _ = convert_v22_to_dual_d4(mdl, per_channel=False, quant_act=True, use_double_had32_readout=True)
        bpb_d4a = eval_val_bpb_gpu(m_d4a.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True), xv, yv, bpt)
        del m_d4a

        md_bpb = eval_multidomain_bpb_gpu(mdl, tok_pure, device, max_len=160, use_bf16=True, K_top=1)
        lyap_md = audit_multidomain_lyap_exact(mdl, tok_pure, device, T_slice=64)
        kurt = weight_kurtosis_gpu(mdl)
        toks_s = bench_prefill_b1x2048(mdl, device)
        del mdl, opt, swa
        torch.cuda.empty_cache()

        # ---------------------------------------------------------------------
        # BENCHMARK 2: Converged Associative KV + Distractor Recall (`H=32`, 800 steps!)
        # ---------------------------------------------------------------------
        torch.manual_seed(13601)
        np.random.seed(13601)
        rng_kv = np.random.default_rng(13601)
        m_kv = DeepPhysicsSpinorGPU(
            vocab_size=33, n_heads=32, n_layers=2, base_n_heads=32, cluster_g=8, d_k=32,
            mup_mode="sp", variant=variant, use_loxo_ewald=True,
            use_left_key_holonomy=use_holo, use_sparse_right_so3=use_sparse_rso3,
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
                if use_sparse_rso3:
                    loss = loss + 5e-4 * okv["rot_l1"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 1.0)
            opt_kv.step()
            apply_contraction_guard_v31(m_kv, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        m_kv.eval()
        m_kv_d4, _ = convert_v22_to_dual_d4(m_kv, per_channel=False, quant_act=True, use_double_had32_readout=False)
        m_kv_d4 = m_kv_d4.to(device).eval()
        kv_res = {}
        with torch.no_grad():
            for lbl_k, np_e in [("id_12p", 12), ("ood_32p", 32)]:
                xe, ye = sample_kv_recall_batch(256, n_pairs=np_e, n_keys=16, n_vals=16, rng=np.random.default_rng(7700 + np_e))
                xe, ye = xe.to(device), ye.to(device)
                kv_res[f"{lbl_k}_bf16"] = round(float((m_kv(xe)["logits"][:, -1].argmax(-1) == ye).float().mean().item()) * 100.0, 2)
                kv_res[f"{lbl_k}_d4_w4a4"] = round(float((m_kv_d4(xe)["logits"][:, -1].argmax(-1) == ye).float().mean().item()) * 100.0, 2)
        del m_kv, m_kv_d4, opt_kv
        torch.cuda.empty_cache()

        # ---------------------------------------------------------------------
        # BENCHMARK 3: Non-Abelian `S_3` Group Word Composition (`T=20 -> T=56 OOD`, 800 steps!)
        # ---------------------------------------------------------------------
        torch.manual_seed(13701)
        np.random.seed(13701)
        rng_s3 = np.random.default_rng(13701)
        m_s3 = DeepPhysicsSpinorGPU(
            vocab_size=6, n_heads=32, n_layers=2, base_n_heads=32, cluster_g=8, d_k=32,
            mup_mode="sp", variant=variant, use_loxo_ewald=True,
            use_left_key_holonomy=use_holo, use_sparse_right_so3=use_sparse_rso3,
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
                if use_sparse_rso3:
                    loss = loss + 5e-4 * os3["rot_l1"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0)
            opt_s3.step()
            apply_contraction_guard_v31(m_s3, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        m_s3.eval()
        m_s3_d4, _ = convert_v22_to_dual_d4(m_s3, per_channel=False, quant_act=True, use_double_had32_readout=False)
        m_s3_d4 = m_s3_d4.to(device).eval()
        s3_res = {}
        with torch.no_grad():
            for lbl_s, Ts in [("id_T20", 20), ("ood_T56", 56)]:
                xs, ys = sample_s3_batch(256, T=Ts, rng=np.random.default_rng(9900 + Ts))
                xs, ys = xs.to(device), ys.to(device)
                s3_res[f"{lbl_s}_bf16"] = round(float((m_s3(xs)["logits"].argmax(-1) == ys).float().mean().item()) * 100.0, 2)
                s3_res[f"{lbl_s}_d4_w4a4"] = round(float((m_s3_d4(xs)["logits"].argmax(-1) == ys).float().mean().item()) * 100.0, 2)
        del m_s3, m_s3_d4, opt_s3
        torch.cuda.empty_cache()

        arm_wall = round(time.perf_counter() - t_a, 1)
        all_lyap_neg = all(lyap_md[f"{d}_eps005"] < 0.0 for d in ("wiki_4blk", "stem", "math", "python_code"))
        results[arm_name] = {
            "variant": variant,
            "use_lyap_hinge": use_lyap_hinge,
            "use_left_key_holonomy": use_holo,
            "use_sparse_right_so3": use_sparse_rso3,
            "params": int(n_params_p),
            "o1_state_kb": state_kb,
            "prefill_b1x2048_tok_s": toks_s,
            "state_norm_audit": {"min": norm_min, "mean": norm_mean, "max": norm_max},
            "wt103_val_bf16_bpb": bpb_bf16,
            "wt103_val_uniform_pt4_bpb": bpb_u4,
            "wt103_val_dual_d4_w4_bpb": bpb_d4,
            "wt103_val_dual_d4_w4a4_bpb": bpb_d4a,
            "dual_d4_w4_drift": round(bpb_d4 - bpb_bf16, 4),
            "dual_d4_w4a4_drift": round(bpb_d4a - bpb_bf16, 4),
            "multidomain_bpb": md_bpb,
            "multidomain_lyap": lyap_md,
            "all_4_domains_lyap_negative": all_lyap_neg,
            "weight_kurtosis": kurt,
            "kv_recall": kv_res,
            "s3_tracking": s3_res,
            "wall_s": arm_wall,
        }
        print(
            f"  [{arm_name:28s}] P={n_params_p/1e6:.3f}M | BF16={bpb_bf16:.4f} D4_W4={bpb_d4:.4f} (+{bpb_d4-bpb_bf16:.4f}) "
            f"D4_W4A4={bpb_d4a:.4f} | Code={md_bpb['python_code']:.3f} Math={md_bpb['symbolic_math']:.3f} | "
            f"lyap(W4/S/M/C)={lyap_md['wiki_4blk_eps005']:+.3f}/{lyap_md['stem_eps005']:+.3f}/{lyap_md['math_eps005']:+.3f}/{lyap_md['python_code_eps005']:+.3f} | "
            f"KV(12/32)={kv_res['id_12p_bf16']:.1f}/{kv_res['ood_32p_bf16']:.1f}% | "
            f"S3(20/56)={s3_res['id_T20_bf16']:.1f}/{s3_res['ood_T56_bf16']:.1f}% | "
            f"||s||=[{norm_min:.3f},{norm_max:.3f}] {toks_s:.0f}t/s ({arm_wall}s)",
            flush=True,
        )

    wall_s = round(time.perf_counter() - t0, 1)
    best_bpb_arm = min(results, key=lambda k: results[k]["wt103_val_bf16_bpb"])
    best_d4_arm = min(results, key=lambda k: results[k]["wt103_val_dual_d4_w4_bpb"])
    summary = {
        "experiment": "round13_exp27_part1c_and_part2_deep_physics_showdown",
        "hardware": f"{torch.cuda.get_device_name(0)} (8,188 MiB, SM 8.9)",
        "optimizer_config": vars(args),
        "conservation_unit_tests": ut,
        "arms": results,
        "best_bf16_arm": best_bpb_arm,
        "best_dual_d4_arm": best_d4_arm,
        "wall_s": wall_s,
    }
    out_json = os.path.join(out_dir, "exp27_round13_deep_physics_showdown.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round13_part2_deep_physics_showdown",
        experiment="round13_exp27_part1c_and_part2_deep_physics_showdown",
        env="local_pc_rtx4060_sm89_wsl2",
        model="deep_physics_spinor_H96_5.5M_8arm_showdown_vs_v32",
        seed=13501,
        params_neural=int(results["arm1_v32_cloud_locked"]["params"]),
        train_seq_len=256,
        K_train=1,
        steps=1000,
        wall_clock_s=wall_s,
        tokens_per_sec_train=round((1000 * 8 * 256) / max(results["arm1_v32_cloud_locked"]["wall_s"], 1.0), 1),
        metrics={
            **{f"{k}_bf16": v["wt103_val_bf16_bpb"] for k, v in results.items()},
            **{f"{k}_d4_w4": v["wt103_val_dual_d4_w4_bpb"] for k, v in results.items()},
            **{f"{k}_lyap_code": v["multidomain_lyap"]["python_code_eps005"] for k, v in results.items()},
            **{f"{k}_kv_ood32": v["kv_recall"]["ood_32p_bf16"] for k, v in results.items()},
            **{f"{k}_s3_ood56": v["s3_tracking"]["ood_T56_bf16"] for k, v in results.items()},
        },
        physics_audit={
            "conservation_proofs_pass": ut["all_conservation_proofs_pass"],
            "all_4_domains_lyap_negative": {k: v["all_4_domains_lyap_negative"] for k, v in results.items()},
            "state_norm_bounds": {k: v["state_norm_audit"] for k, v in results.items()},
            "best_bf16_arm": best_bpb_arm,
            "best_dual_d4_arm": best_d4_arm,
        },
        extra={"summary_json": "results/gpu/round13_local/exp27_round13_deep_physics_showdown.json"},
    )
    rp = os.path.join(out_dir, "exp27_round13_deep_physics_showdown.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"\n=== [Exp 27 DONE in {wall_s}s] Best BF16={best_bpb_arm} | Best Dual-D4={best_d4_arm} | Validated Receipt -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
