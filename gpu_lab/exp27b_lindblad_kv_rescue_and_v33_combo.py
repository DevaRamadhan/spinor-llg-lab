"""
Round 13 Part 2B (`Exp 27B`) — Surgical GKSL Lindblad Bloch-Ball KV Rescue & `TrotterSpinor v3.3` Grand Fusion!

Motivation from `Exp 27`:
  - `inv1_lindblad_bloch_ball` SMASHED Cloud's locked `v3.2` (`1.7781`) by **`-0.0565 bpb`** (`1.7216` BF16 / `1.7303` Dual-D4),
    `-0.173 bpb` on Math (`3.644`), `+14.4 pts` on `S_3` OOD (`41.3%`), and `5x` stronger all-domain Lyapunov contraction
    (`-0.333 to -0.264/L`) — **but** collapsed KV Recall (`19.1% / 13.3%`) because aggressive step-0 `Gamma_1 = 1.43` (`p1 = 0.545`
    per half-step!) erased transverse DeltaNet signals (`||r|| -> 0.013`) before KV keys could align.
  - Meanwhile `inv3_holographic_ads_rg` (`1.7696`, `100/100%` KV, `+8.7 pts` S3) and `inv4_dendritic_hopfield` (`1.7717`,
    lowest Dual-D4 drift `+0.0069`, `100/99.6%` KV) BOTH beat `v3.2` with ZERO trade-offs!

Four Surgical Arms (Exact `5.155M` Parity, Same Seed `13501`, Same `cloud_mup + Muon 0.027 / wd 0.05` as `Exp 27`!):
  1. `inv1b_lindblad_gentle_init`    : Full 2-stage CPTP Lindblad with gentle init (`g1 = -1.5 -> p1 = 0.10`, `gphi = -2.5`)
                                       + normalized `s_delta` inside DeltaNet `v_id_skip` (zero radial attenuation of KV writes!).
  2. `inv1c_lindblad_loc_only`       : Pure unitary `S^2` Spatial Glial stage (`triton_cayley_llg_dm_tick` — zero spatial KV decay!)
                                       + exact CPTP GKSL Lindblad Bloch-ball channel ONLY on Stage-2 Local Exchange (`||r|| <= 1`).
  3. `inv1d_lindblad_annular_shell`  : Full 2-stage CPTP Lindblad with gentle init + purity floor `q_target = 0.35 + 0.65*tanh(||h||)`
                                       (algebraically exact `||r|| <= 1`, preventing collapse to `0.013`!).
  4. `v33_grand_fusion`              : **`inv1c` (CPTP Lindblad Local) + `inv3` (AdS_2/CFT_1 Holographic RG + Convex Density-Matrix
                                       Readout `rho_ro = sum_z w_z rho^(z)`, strictly `||r_ro|| <= 1` by Bloch-ball convexity!)
                                       + `inv4` (Apical-Basal NMDA + Bounded Cubic Hopfield-Krotov, trimmed `d_ff=336` for exact parity!)**

Evaluated on EVERY `Exp 27` metric PLUS **Distractor-Filler KV Recall (`4-filler ID` & `12-filler OOD`)** so ZERO KV weakness can hide!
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

from models import bound_field_so3, cayley_rotate_s2, count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import sample_kv_recall_batch, sample_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.audit_round13_part1a_exp26c_mup_muon import weight_kurtosis_gpu  # noqa: E402
from gpu_lab.audit_round13_part1b_exp26a_so3_rescue import (  # noqa: E402
    loxo_ewald_gpu,
    make_opt_gpu,
    sample_kv_distractor_batch,
)
from gpu_lab.bench_round11_48m_v22_sm89 import (  # noqa: E402
    TiedTrotterSpinorV22GPU,
    convert_v22_to_sm89_mode,
    eval_multidomain_bpb_gpu,
)
from gpu_lab.exp27_round13_deep_physics_showdown import (  # noqa: E402
    CleanHybridSpinorMuonAdamW,
    DeepPhysicsSpinorGPU,
    audit_multidomain_lyap_exact,
    bench_prefill_b1x2048,
    causal_astrocyte_ema_gpu,
    compute_diff_lyap,
    compute_o1_state_kb,
    eval_val_bpb_gpu,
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


def lindblad_cptp_bloch_step_v2(
    r: torch.Tensor,
    h_raw: torch.Tensor,
    raw_alpha: torch.Tensor,
    raw_g1: torch.Tensor,
    raw_gphi: torch.Tensor,
    dt: float = 0.55,
    h_max: float = 4.0,
    q_min: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """EXACT CPTP GKSL Lindblad Bloch-Ball channel with optional purity floor `q_min in [0, 1)`:
      `q_target = q_min + (1 - q_min) * tanh(||h||) in [q_min, 1)` -> still algebraically guaranteed `||r_new|| <= 1`!
    """
    r_f = r.float()
    h = bound_field_so3(h_raw.float(), h_max)
    alpha = F.softplus(raw_alpha.float()).clamp(0.05, 4.0).view(1, 1, -1, 1)

    om0 = alpha * cross3(r_f, h)
    r_mid = cayley_rotate_s2(r_f, om0, dt=0.5 * dt)
    om1 = alpha * cross3(r_mid, h)
    r_rot = cayley_rotate_s2(r_f, om1, dt=dt)

    h_norm = h.norm(dim=-1, keepdim=True)
    h_hat = h / (h_norm + 1e-6)
    q_target = float(q_min) + (1.0 - float(q_min)) * torch.tanh(h_norm)

    r_par = (r_rot * h_hat).sum(dim=-1, keepdim=True)
    r_perp = r_rot - r_par * h_hat
    conflict = r_perp.norm(dim=-1, keepdim=True)

    gamma1 = F.softplus(raw_g1.float()).clamp(0.01, 4.0).view(1, 1, -1, 1)
    gphi = F.softplus(raw_gphi.float()).clamp(0.0, 2.0).view(1, 1, -1, 1)
    one_minus_p1 = torch.exp(-gamma1 * dt)
    p1 = 1.0 - one_minus_p1
    d_phi = torch.exp(-gphi * (0.25 + conflict) * dt)

    r_par_new = one_minus_p1 * r_par + p1 * q_target
    r_perp_new = torch.sqrt(one_minus_p1 + 1e-8) * d_phi * r_perp
    r_new = r_par_new * h_hat + r_perp_new
    return r_new, h


class LindbladV33SpinorGPU(DeepPhysicsSpinorGPU):
    """Surgical Lindblad KV-Rescue & `TrotterSpinor v3.3` Grand-Fusion Model!
    Modes:
      - `"inv1b_gentle"`   : 2-stage CPTP Lindblad, gentle init (`g1=-1.5`, `gphi=-2.5`), normalized `s_delta` in DeltaNet.
      - `"inv1c_loc_only"` : Pure unitary `S^2` spatial stage (`triton_cayley_llg_dm_tick`) + CPTP Lindblad local stage!
      - `"inv1d_annular"`  : 2-stage CPTP Lindblad, gentle init + purity floor `q_min = 0.35`, normalized `s_delta`.
      - `"v33_fusion"`     : `inv1c_loc_only` + `inv3_holographic_ads_rg` (convex Bloch-ball density-matrix readout!)
                             + `inv4_dendritic_hopfield` (NMDA + bounded cubic Hopfield-Krotov, trimmed `d_ff` for parity!).
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        n_heads: int = 96,
        n_layers: int = 4,
        base_n_heads: int = 48,
        cluster_g: int = 16,
        d_k: int = 64,
        mup_mode: str = "cloud_mup",
        mode: str = "inv1c_loc_only",
    ):
        self.rescue_mode = str(mode)
        self.use_holo = (self.rescue_mode == "v33_fusion")
        self.use_dendritic = (self.rescue_mode == "v33_fusion")
        self.lindblad_sp = self.rescue_mode in ("inv1b_gentle", "inv1d_annular")
        self.lindblad_loc = True
        self.q_min = 0.35 if self.rescue_mode == "inv1d_annular" else 0.0

        base_variant = "inv4_dendritic_hk" if self.use_dendritic else "v32_cloud_locked"
        super().__init__(
            vocab_size=vocab_size,
            n_heads=n_heads,
            n_layers=n_layers,
            base_n_heads=base_n_heads,
            cluster_g=cluster_g,
            d_k=d_k,
            mup_mode=mup_mode,
            variant=base_variant,
            use_loxo_ewald=True,
            use_left_key_holonomy=False,
            use_sparse_right_so3=False,
        )

        # Attach gentle Lindblad scalars (+2H or +4H scalars/block)
        for bi, blk in enumerate(self.blocks):
            if self.lindblad_sp:
                blk.lind_raw_g1_sp = nn.Parameter(torch.full((n_heads,), -1.5))
                blk.lind_raw_gphi_sp = nn.Parameter(torch.full((n_heads,), -2.5))
            else:
                blk.lind_raw_g1_sp = None
                blk.lind_raw_gphi_sp = None
            blk.lind_raw_g1_loc = nn.Parameter(torch.full((n_heads,), -1.5))
            blk.lind_raw_gphi_loc = nn.Parameter(torch.full((n_heads,), -2.5))

            if self.use_holo:
                g = blk.glial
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
                        lam_hi = math.log(2.0) / hl_lo
                        lam_lo = max(0.002, math.log(2.0) / hl_hi)
                        lams = torch.logspace(math.log10(lam_hi), math.log10(lam_lo), g.n_ewald)
                        g.raw_lambda_fwd.copy_(torch.log(torch.expm1(lams.clamp_min(1e-4))))
                blk.holo_skip_logits = nn.Parameter(torch.zeros(bi + 1, n_heads))
                with torch.no_grad():
                    blk.holo_skip_logits[-1].fill_(2.0)

        if self.use_holo:
            self.holo_ro_logits = nn.Parameter(torch.zeros(n_layers, n_heads))
            with torch.no_grad():
                self.holo_ro_logits[-1].fill_(2.5)
        else:
            self.holo_ro_logits = None

    def _glial_forward_mode(self, g, s: torch.Tensor) -> torch.Tensor:
        """Identical to `DeepPhysicsSpinorGPU._glial_forward_mode`, except `s_delta` is normalized onto `S^2`
        inside DeltaNet's `v_id_skip` anchor so radial Bloch-ball mixing NEVER attenuates verbatim KV value writes!
        """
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
                # Normalize s_delta onto S^2 for pure-state KV value transport!
                s_delta = normalize_s2(s[:, :, g.n_ewald : g.n_ewald + g.n_delta_spinors, :].float())
                v_3d = v_raw.float().reshape(B, T, g.n_delta_spinors, 3) + g.v_id_skip.float() * s_delta
                v = normalize_s2(v_3d).reshape(B, T, Nc, dv)
            og = torch.sigmoid(g.o_gate(s_flat).float())
            gates = g.gate_proj(s_flat).float()
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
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

    def _step_block(self, blk, s: torch.Tensor, h_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        use_tri = blk.use_triton and s.is_cuda
        a_sp = self._glial_forward_mode(blk.glial, s)

        if blk.astro_thresh is not None:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_norm = a_sp.float().norm(dim=-1)
                e_ema = causal_astrocyte_ema_gpu(a_norm, eta_g=0.25)
                thresh = blk.astro_thresh.float().clamp(0.25, 3.0).view(1, 1, H)
                kappa = F.softplus(blk.astro_raw_kappa.float()).clamp(0.0, 2.0).view(1, 1, H)
                gain = 1.0 / (1.0 + kappa * F.relu(e_ema - thresh))
                a_sp = (a_sp.float() * gain.unsqueeze(-1)).to(a_sp.dtype)

        # Stage 1: Spatial Field Evolution
        if self.lindblad_sp:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                s_f = s.float()
                a_f = a_sp.float()
                if blk.dm_scale is not None:
                    s_prev = F.pad(s_f[:, :-1], (0, 0, 0, 0, 1, 0))
                    a_f = a_f + (0.8 * torch.tanh(blk.dm_scale.float()))[None, None, :, None] * cross3(s_f, s_prev)
                h_sp_raw = a_f + blk.ext_sp.float() * h_anchor.float()
                s_half, _ = lindblad_cptp_bloch_step_v2(
                    s_f, h_sp_raw, blk.raw_alpha_sp, blk.lind_raw_g1_sp, blk.lind_raw_gphi_sp,
                    dt=blk.dt, h_max=blk.h_max, q_min=self.q_min,
                )
        else:
            # Pure orthogonal SO(3) Cayley rotation (preserves ||r|| exactly! Fused Triton DM-Cayley!)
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

        # Stage 2: Local Exchange (Standard or Dendritic Hopfield-Krotov) + CPTP Lindblad Bloch-Ball Step
        ug = blk.in_fuse(s_half.reshape(B, T, 3 * H).to(a_sp.dtype))
        if self.use_dendritic:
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
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            h_loc_raw = h_nl.float() + blk.ext_loc.float() * s_half.float()
            s_out, h_bnd = lindblad_cptp_bloch_step_v2(
                s_half.float(), h_loc_raw, blk.raw_alpha_loc, blk.lind_raw_g1_loc, blk.lind_raw_gphi_loc,
                dt=blk.dt, h_max=blk.h_max, q_min=self.q_min,
            )
        return s_out, h_bnd

    def forward_states_from_s0(
        self,
        s0: torch.Tensor,
        s0_anchor_ref: Optional[torch.Tensor] = None,
        K_top: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        kt = max(1, int(K_top))
        s_ref0 = s0 if s0_anchor_ref is None else s0_anchor_ref
        s = s0
        h_last = s0
        n_layers = len(self.blocks)
        history = [s_ref0]
        layer_outs: List[torch.Tensor] = []

        for idx, blk in enumerate(self.blocks):
            if self.use_holo:
                w_sk = torch.softmax(blk.holo_skip_logits.float(), dim=0)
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

        if self.use_holo and self.holo_ro_logits is not None:
            # Convex quantum density-matrix mixture across holographic RG depths:
            # rho_ro = sum_z w_z rho^(z) => ||r_ro||_2 <= sum_z w_z ||r^(z)||_2 <= 1 EXACTLY without re-norm!
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                w_ro = torch.softmax(self.holo_ro_logits.float(), dim=0)  # [L, H]
                r_mix = torch.zeros_like(s.float())
                for j, rj in enumerate(layer_outs):
                    r_mix = r_mix + w_ro[j].view(1, 1, self.n_heads, 1) * rj.float()
            return r_mix, h_last
        return s, h_last


def main():
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "Exp 27B requires RTX 4060 CUDA"
    device = torch.device("cuda")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round13_local")
    os.makedirs(out_dir, exist_ok=True)

    print("=== Round 13 Part 2B (Exp 27B): Surgical GKSL Lindblad KV Rescue & TrotterSpinor v3.3 Grand Fusion ===", flush=True)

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

    SYNTH_CODE_LYAP = [
        "def matrix_power(a, n):\n    res = [[1 if i == j else 0 for j in range(len(a))] for i in range(len(a))]\n    while n > 0:\n        if n & 1:\n            res = matmul(res, a)\n        a = matmul(a, a)\n        n >>= 1\n    return res\n",
        "class RingBuffer:\n    def __init__(self, cap):\n        self.buf = [None] * cap\n        self.head = 0\n        self.size = 0\n    def push(self, val):\n        self.buf[self.head] = val\n        self.head = (self.head + 1) % len(self.buf)\n        self.size = min(self.size + 1, len(self.buf))\n",
    ]
    SYNTH_MATH_LYAP = [
        "Let f(x) = x^3 - 3x^2 + 2x. Then f'(x) = 3x^2 - 6x + 2, with roots x = 1 +/- sqrt(3)/3. The definite integral from 0 to 2 equals (16/4 - 8 + 4) = 0.",
        "For any orthogonal matrix Q in SO(3), det(Q) = +1 and Q^T Q = I. Therefore ||Q v||_2^2 = v^T Q^T Q v = ||v||_2^2 for every vector v in R^3.",
    ]
    lyap_pool = [
        torch.from_numpy(tr_ids[10000:10064].astype(np.int64)).unsqueeze(0).to(device),
        torch.tensor([tok_pure.encode_ids(SYNTH_CODE_LYAP[0])[:64]], dtype=torch.long, device=device),
        torch.tensor([tok_pure.encode_ids(SYNTH_CODE_LYAP[1])[:64]], dtype=torch.long, device=device),
        torch.tensor([tok_pure.encode_ids(SYNTH_MATH_LYAP[0])[:64]], dtype=torch.long, device=device),
        torch.tensor([tok_pure.encode_ids(SYNTH_MATH_LYAP[1])[:64]], dtype=torch.long, device=device),
    ]

    modes = [
        ("inv1b_lindblad_gentle_init", "inv1b_gentle"),
        ("inv1c_lindblad_loc_only", "inv1c_loc_only"),
        ("inv1d_lindblad_annular_shell", "inv1d_annular"),
        ("v33_grand_fusion", "v33_fusion"),
    ]

    results: Dict[str, Any] = {}
    for arm_name, mode in modes:
        t_a = time.perf_counter()

        # --- Benchmark 1: H=96 (~5.156M) WT103 V=8,192 (1,000 steps, exact Exp 27 parity!) ---
        torch.manual_seed(13501)
        np.random.seed(13501)
        rng_p = np.random.default_rng(13501)
        mdl = LindbladV33SpinorGPU(
            vocab_size=8192, n_heads=96, n_layers=4, base_n_heads=48, cluster_g=16, d_k=64,
            mup_mode="cloud_mup", mode=mode,
        ).to(device)
        mdl.set_exec_mode("seq", fuse_dm=True)
        n_params_p, _ = count_params(mdl)
        state_kb = compute_o1_state_kb(mdl)
        opt = CleanHybridSpinorMuonAdamW(mdl, base_lr=0.018, muon_lr=0.027, wd=0.05)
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
                lg = mdl(xb)["logits"]
                loss = F.cross_entropy(lg.reshape(-1, 8192), yb.reshape(-1))
            if (step >= 50) and (step % 10 == 0):
                ly_est = compute_diff_lyap(mdl, lyap_pool[(step // 10) % len(lyap_pool)], eps=0.05, seed=None)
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

        # --- Benchmark 2A: Converged Associative KV Recall (`12p -> 32p OOD`, 800 steps!) ---
        torch.manual_seed(13601)
        np.random.seed(13601)
        rng_kv = np.random.default_rng(13601)
        m_kv = LindbladV33SpinorGPU(
            vocab_size=33, n_heads=32, n_layers=2, base_n_heads=32, cluster_g=8, d_k=32,
            mup_mode="sp", mode=mode,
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
                loss = F.cross_entropy(m_kv(xk)["logits"][:, -1, :], yk)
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

        # --- Benchmark 2B: Distractor-Filler KV Recall (`4-filler ID` & `12-filler OOD`, 800 steps!) ---
        torch.manual_seed(13251)
        np.random.seed(13251)
        rng_df = np.random.default_rng(13251)
        m_df = LindbladV33SpinorGPU(
            vocab_size=65, n_heads=32, n_layers=2, base_n_heads=32, cluster_g=8, d_k=32,
            mup_mode="sp", mode=mode,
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
                loss = F.cross_entropy(m_df(xk)["logits"][:, -1, :], yk)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_df.parameters(), 1.0)
            opt_df.step()
            apply_contraction_guard_v31(m_df, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        m_df.eval()
        with torch.no_grad():
            xe4, ye4 = sample_kv_distractor_batch(256, 8, 4, 16, 16, 32, np.random.default_rng(8804))
            xe12, ye12 = sample_kv_distractor_batch(256, 8, 12, 16, 16, 32, np.random.default_rng(8812))
            kv_res["dist_id_4f_bf16"] = round(float((m_df(xe4.to(device))["logits"][:, -1].argmax(-1) == ye4.to(device)).float().mean().item()) * 100.0, 2)
            kv_res["dist_ood_12f_bf16"] = round(float((m_df(xe12.to(device))["logits"][:, -1].argmax(-1) == ye12.to(device)).float().mean().item()) * 100.0, 2)
        del m_df, opt_df
        torch.cuda.empty_cache()

        # --- Benchmark 3: Non-Abelian `S_3` (`T=20 -> T=56 OOD`, 800 steps!) ---
        torch.manual_seed(13701)
        np.random.seed(13701)
        rng_s3 = np.random.default_rng(13701)
        m_s3 = LindbladV33SpinorGPU(
            vocab_size=6, n_heads=32, n_layers=2, base_n_heads=32, cluster_g=8, d_k=32,
            mup_mode="sp", mode=mode,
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
                loss = F.cross_entropy(m_s3(xs)["logits"].reshape(-1, 6), ys.reshape(-1))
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
            "rescue_mode": mode,
            "params": int(n_params_p),
            "o1_state_kb": state_kb,
            "prefill_b1x2048_tok_s": toks_s,
            "state_norm_audit": {"min": norm_min, "mean": norm_mean, "max": norm_max, "cptp_valid": bool(norm_max <= 1.0001)},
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
            f"KV(12/32/D4/D12)={kv_res['id_12p_bf16']:.1f}/{kv_res['ood_32p_bf16']:.1f}/{kv_res['dist_id_4f_bf16']:.1f}/{kv_res['dist_ood_12f_bf16']:.1f}% | "
            f"S3(20/56)={s3_res['id_T20_bf16']:.1f}/{s3_res['ood_T56_bf16']:.1f}% | "
            f"||r||=[{norm_min:.3f},{norm_max:.3f}] {toks_s:.0f}t/s ({arm_wall}s)",
            flush=True,
        )

    wall_s = round(time.perf_counter() - t0, 1)
    best_arm = min(results, key=lambda k: results[k]["wt103_val_dual_d4_w4_bpb"])
    summary = {
        "experiment": "round13_exp27b_lindblad_kv_rescue_and_v33_fusion",
        "hardware": f"{torch.cuda.get_device_name(0)} (8,188 MiB, SM 8.9)",
        "baseline_ref_v32_bf16": 1.7781,
        "baseline_ref_v32_dual_d4_w4": 1.7871,
        "arms": results,
        "best_dual_d4_arm": best_arm,
        "wall_s": wall_s,
    }
    out_json = os.path.join(out_dir, "exp27b_lindblad_kv_rescue_and_v33_fusion.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round13_part2_deep_physics_showdown",
        experiment="round13_exp27b_lindblad_kv_rescue_and_v33_fusion",
        env="local_pc_rtx4060_sm89_wsl2",
        model="lindblad_v33_grand_fusion_H96_5.15M_4arm_kv_rescue",
        seed=13501,
        params_neural=int(results["v33_grand_fusion"]["params"]),
        train_seq_len=256,
        K_train=1,
        steps=1000,
        wall_clock_s=wall_s,
        tokens_per_sec_train=round((1000 * 8 * 256) / max(results["v33_grand_fusion"]["wall_s"], 1.0), 1),
        metrics={
            **{f"{k}_bf16": v["wt103_val_bf16_bpb"] for k, v in results.items()},
            **{f"{k}_d4_w4": v["wt103_val_dual_d4_w4_bpb"] for k, v in results.items()},
            **{f"{k}_lyap_code": v["multidomain_lyap"]["python_code_eps005"] for k, v in results.items()},
            **{f"{k}_kv_ood32": v["kv_recall"]["ood_32p_bf16"] for k, v in results.items()},
            **{f"{k}_kv_dist12": v["kv_recall"]["dist_ood_12f_bf16"] for k, v in results.items()},
            **{f"{k}_s3_ood56": v["s3_tracking"]["ood_T56_bf16"] for k, v in results.items()},
        },
        physics_audit={
            "all_4_domains_lyap_negative": {k: v["all_4_domains_lyap_negative"] for k, v in results.items()},
            "cptp_bloch_ball_bounds": {k: v["state_norm_audit"] for k, v in results.items()},
            "best_dual_d4_arm": best_arm,
        },
        extra={"summary_json": "results/gpu/round13_local/exp27b_lindblad_kv_rescue_and_v33_fusion.json"},
    )
    rp = os.path.join(out_dir, "exp27b_lindblad_kv_rescue_and_v33_fusion.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"\n=== [Exp 27B DONE in {wall_s}s] Best Dual-D4={best_arm} | Validated Receipt -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
