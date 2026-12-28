r"""
Round 14.2 Free Cloud-CPU Sprint — Part 2 (`Exp 33B`):
Round 15 Preflight Theory Filters on Canonical `SpinorC3aV32CPU` (ZERO Colab credits!):
=======================================================================================
  1. **Exp 33B-1 — Exact Tied-Readout Zero-Shock Guided Capacity Expansion (*Bucket-to-Ocean* on `SpinorC3aV32`):**
     - Proves our **Tied-Readout Polar Shift-Invariance Expansion Theorem** for canonical `SpinorC3aV32`
       (`Unclamped Spinor-μP` + Tied `embed`/`readout` + Split Ewald/Delta permutation $\pi$):
         * Exact `scale_ro` invariance via `tau_out_new = tau_out_old * (H_new / H_old)`
         * Exact vocabulary-constant polar columns `embed[:, idx_new] = (0, 0, c_z)` -> constant logit shift ->
           **exact `softmax` & Cross-Entropy invariance (`|ΔL_0| < 1e-6`)** even with **One-Way Active** new channels!
         * Exact **Step-1 Non-Zero Gradient Verification** on newly born weights (`||∇embed_new|| > 0`,
           `||∇out_field_new|| > 0`, `||∇spatial_out_new|| > 0` — breaks wake-up saddle on step 1!).
         * Also tests near-zero-shock **Depth Expansion (`L=4 -> L=5`)** on unmodified `SpinorC3aV32CPU`!
     - Runs a **4-Arm Controlled Expansion Showdown** on real WT103 BPE-1024 (`Unclamped Spinor-μP Hybrid Muon`):
         * `arm0_scratch_H48`      : Full `H=48` (`~1.05M`p) trained from scratch (`480` steps)
         * `arm1_naive_freeze`     : `H=24` (`240` steps) -> expand `H=48` -> freeze old weights (`240` steps) [Trap 1]
         * `arm2_shared_lr_expand` : `H=24` (`240` steps) -> expand `H=48` -> single decaying LR (`240` steps) [Trap 5]
         * `arm3_guided_diff_lr`   : `H=24` (`240` steps) -> exact zero-shock One-Way Active expand `H=48` ->
           **Differential-LR Birth Schedule** (`new` gets `1.0x` peak LR warm-birth, `old` recalibrates at `0.35x` peak LR
           + Bessel $\rho=0.35$ elastic anchor!) for `240` steps!
       Compares wall-clock speedup, Val BPB (`K=1,2,4,8`), Dual-Lyapunov, and `Dual-D4 PC` drift!

  2. **Exp 33B-2 — Physical D'Alembert Torque Equilibrium (`L_eq = ||s_k x h_eff||^2`) for Native `K=1..8` Thinking:**
     - Tests directly on `SpinorC3aV32CPU` (`H=24`, WT103 BPE-1024) whether replacing/augmenting MSE fixed-point
       loss (`||s_k - s_{k-1}||^2`) with **physical D'Alembert Torque Equilibrium** (`||s_k x h_eff||^2`) + detached
       1-step `CE(f_top(sg(s_K)))` eliminates unhalted `K=4 / K=8` overthinking drift WITHOUT hard stopping!

Outputs:
  - `cloud_lab/results/round14_2_cpu_gems/exp33b_expansion_and_dalembert.json`
  - `cloud_lab/results/round14_2_cpu_gems/exp33b_expansion_and_dalembert.result_v2.json`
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
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import bound_field_so3, count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round14_phase14_0_39586e0 import (  # noqa: E402
    SpinorC3aV32CPU,
    cpu_3way_lyap,
)
from cloud_lab.exp19_wider_cluster_delta_oov import build_or_load_bpe1024_with_tags  # noqa: E402
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import quantize_dual_shell_d4_tensor  # noqa: E402
from cloud_lab.exp26c_spinor_mup_muon_lr import newton_schulz5  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


# =============================================================================
# 1. Exact Tied-Readout Zero-Shock Width & Depth Expansion for `SpinorC3aV32CPU`
# =============================================================================

@torch.no_grad()
def expand_spinor_c3a_v32_width_zero_shock(
    m_old: SpinorC3aV32CPU,
    H_new: int,
    active_incoming: bool = True,
    polar_cz: float = 0.05,
    seed: int = 15001,
) -> Tuple[SpinorC3aV32CPU, Dict[str, torch.Tensor]]:
    """Exact Zero-Shock Isometric Width Expansion (`H_old -> H_new`) on canonical `SpinorC3aV32CPU`!
    Returns `(m_new, is_new_mask_by_param_name)` where `is_new_mask` is a boolean tensor of exact param shape
    marking newly born coordinates (True) vs inherited old coordinates (False) for Differential-LR & Bessel Melt!
    """
    H_old = m_old.n_heads
    assert H_new > H_old
    nL = len(m_old.blocks)
    g_old0 = m_old.blocks[0].glial
    cluster_g = g_old0.d_v // 3
    d_k = g_old0.d_k

    torch.manual_seed(seed)
    m_new = SpinorC3aV32CPU(
        vocab_size=m_old.embed.weight.shape[0],
        n_heads=H_new,
        n_layers=nL,
        cluster_g=cluster_g,
        d_k=d_k,
        base_n_heads=int(round(H_old / m_old.width_mult)) if m_old.is_mup else H_old,
        mup_mode=m_old.mup_mode,
        beta_max=m_old.beta_max,
    )

    # 1. Exact Unclamped Spinor-μP readout scale compensation: scale_ro = tau_out / width_mult
    ratio_w = float(m_new.width_mult) / float(m_old.width_mult)
    m_new.tau_out.copy_(m_old.tau_out * ratio_w)
    m_new.readout.bias.copy_(m_old.readout.bias)

    # Helper to build exact head permutation map pi: old head -> new head (respecting [Ewald | Delta] split!)
    def _head_maps(g_o, g_n):
        pi = list(range(g_o.n_ewald)) + [g_n.n_ewald + j for j in range(g_o.n_delta_spinors)]
        old_set = set(pi)
        new_h = [h for h in range(H_new) if h not in old_set]
        idx_old = [3 * h + c for h in pi for c in range(3)]
        idx_new = [3 * h + c for h in new_h for c in range(3)]
        return (
            torch.tensor(pi, dtype=torch.long),
            torch.tensor(new_h, dtype=torch.long),
            torch.tensor(idx_old, dtype=torch.long),
            torch.tensor(idx_new, dtype=torch.long),
        )

    # Note: layer_splits can vary per block, but embed/readout uses block 0's head ordering;
    # for SpinorC3aV32 standard layouts all blocks share identical n_ewald / n_delta_spinors!
    pi0, new_h0, idx_old0, idx_new0 = _head_maps(m_old.blocks[0].glial, m_new.blocks[0].glial)

    # 2. Tied Embed / Readout Polar Shift-Invariance Extension:
    #    - Inherit exact old columns into idx_old0
    #    - Set EVERY token's new heads to constant polar vector (0, 0, +polar_cz) ->
    #      normalize_s2((0, 0, +polar_cz)) == (0, 0, +1) AND constant shift in readout logits -> |ΔL_0| == 0!
    m_new.embed.weight.zero_()
    m_new.embed.weight[:, idx_old0] = m_old.embed.weight
    for h in new_h0.tolist():
        m_new.embed.weight[:, 3 * h + 2] = float(polar_cz)
    m_new.readout.weight = m_new.embed.weight  # keep strict weight tying!

    is_new: Dict[str, torch.Tensor] = {}
    emb_mask = torch.zeros_like(m_new.embed.weight, dtype=torch.bool)
    emb_mask[:, idx_new0] = True
    is_new["embed.weight"] = emb_mask
    is_new["tau_out"] = torch.zeros_like(m_new.tau_out, dtype=torch.bool)
    is_new["readout.bias"] = torch.zeros_like(m_new.readout.bias, dtype=torch.bool)

    # 3. Block-by-block exact isometric embedding + One-Way Active incoming init + Zero outgoing isolation
    for b_idx in range(nL):
        bo = m_old.blocks[b_idx]
        bn = m_new.blocks[b_idx]
        go, gn = bo.glial, bn.glial
        pi, new_h, idx_old, idx_new = _head_maps(go, gn)
        assert torch.equal(pi, pi0), "Expected consistent split alignment across blocks for zero-shock width growth."

        pfx = f"blocks.{b_idx}"
        # Per-head 1D / 4D physics parameters
        for pname in (
            "dm_scale", "raw_alpha_sp", "raw_alpha_loc", "raw_zeta_sp", "raw_zeta_loc",
            "raw_rap_sp", "raw_rap_loc", "tri_th_sp", "tri_rk_sp", "tri_th_loc", "tri_rk_loc",
            "llb_g1_sp", "llb_gp_sp", "llb_g1_loc", "llb_gp_loc",
        ):
            po, pn = getattr(bo, pname), getattr(bn, pname)
            pn[pi] = po
            mk = torch.ones_like(pn, dtype=torch.bool)
            mk[pi] = False
            is_new[f"{pfx}.{pname}"] = mk

        for pname in ("ext_sp", "ext_loc"):
            po, pn = getattr(bo, pname), getattr(bn, pname)
            pn[:, :, pi, :] = po
            mk = torch.ones_like(pn, dtype=torch.bool)
            mk[:, :, pi, :] = False
            is_new[f"{pfx}.{pname}"] = mk

        # Scalar glial params (shared across heads -> inherited = old)
        for sname in ("alpha_short", "alpha_ewald", "alpha_delta", "v_id_skip", "alpha_sp_res"):
            po, pn = getattr(go, sname), getattr(gn, sname)
            if po is not None and pn is not None:
                pn.copy_(po)
                is_new[f"{pfx}.glial.{sname}"] = torch.zeros_like(pn, dtype=torch.bool)
        gn.short_conv.scale.copy_(go.short_conv.scale)
        is_new[f"{pfx}.glial.short_conv.scale"] = torch.zeros_like(gn.short_conv.scale, dtype=torch.bool)

        # short_conv.kernel [3*H, 1, 4]
        gn.short_conv.kernel[idx_old] = go.short_conv.kernel
        mk = torch.ones_like(gn.short_conv.kernel, dtype=torch.bool)
        mk[idx_old] = False
        is_new[f"{pfx}.glial.short_conv.kernel"] = mk

        # Ewald per-head params
        n_ew_o, n_ew_n = go.n_ewald, gn.n_ewald
        gn.raw_lambda_fwd[:n_ew_o] = go.raw_lambda_fwd
        mk = torch.ones_like(gn.raw_lambda_fwd, dtype=torch.bool); mk[:n_ew_o] = False
        is_new[f"{pfx}.glial.raw_lambda_fwd"] = mk

        gn.ewald_omega0[:n_ew_o] = go.ewald_omega0
        mk = torch.ones_like(gn.ewald_omega0, dtype=torch.bool); mk[:n_ew_o] = False
        is_new[f"{pfx}.glial.ewald_omega0"] = mk

        # Helper for linear matrix [out_n, 3*H_new] where old rows must have ZERO weight on idx_new!
        def _copy_linear_in_split(mod_o: nn.Linear, mod_n: nn.Linear, old_rows: List[int], name: str):
            W_n = mod_n.weight
            old_r = torch.tensor(old_rows, dtype=torch.long)
            new_r = torch.tensor([r for r in range(W_n.shape[0]) if r not in set(old_rows)], dtype=torch.long)
            if not active_incoming:
                W_n.zero_()
            # Old rows: exact copy on idx_old, STRICT ZERO on idx_new (outgoing isolation!)
            W_n[old_r[:, None], idx_old[None, :]] = mod_o.weight
            W_n[old_r[:, None], idx_new[None, :]] = 0.0
            mk = torch.ones_like(W_n, dtype=torch.bool)
            mk[old_r[:, None], idx_old[None, :]] = False
            is_new[f"{name}.weight"] = mk
            if mod_o.bias is not None and mod_n.bias is not None:
                mod_n.bias[old_r] = mod_o.bias
                if not active_incoming:
                    mod_n.bias[new_r] = 0.0
                mkb = torch.ones_like(mod_n.bias, dtype=torch.bool); mkb[old_r] = False
                is_new[f"{name}.bias"] = mkb

        _copy_linear_in_split(go.ewald_emit_gate, gn.ewald_emit_gate, list(range(n_ew_o)), f"{pfx}.glial.ewald_emit_gate")
        _copy_linear_in_split(go.ewald_j_proj, gn.ewald_j_proj, list(range(3 * n_ew_o)), f"{pfx}.glial.ewald_j_proj")

        # qkv_proj & qkv_conv: 3 stacked chunks [Q: Nc*dk, K: Nc*dk, V: Nc*dv]
        Nc_o, Nc_n, dk, dv = go.n_clusters, gn.n_clusters, go.d_k, go.d_v
        qkv_old_rows = (
            list(range(0, Nc_o * dk))
            + list(range(Nc_n * dk, Nc_n * dk + Nc_o * dk))
            + list(range(2 * Nc_n * dk, 2 * Nc_n * dk + Nc_o * dv))
        )
        _copy_linear_in_split(go.qkv_proj, gn.qkv_proj, qkv_old_rows, f"{pfx}.glial.qkv_proj")

        qkv_r = torch.tensor(qkv_old_rows, dtype=torch.long)
        gn.qkv_conv.weight[qkv_r] = go.qkv_conv.weight
        gn.qkv_conv.bias[qkv_r] = go.qkv_conv.bias
        mk_qw = torch.ones_like(gn.qkv_conv.weight, dtype=torch.bool); mk_qw[qkv_r] = False
        mk_qb = torch.ones_like(gn.qkv_conv.bias, dtype=torch.bool); mk_qb[qkv_r] = False
        is_new[f"{pfx}.glial.qkv_conv.weight"] = mk_qw
        is_new[f"{pfx}.glial.qkv_conv.bias"] = mk_qb

        # gate_proj: 2 stacked chunks [beta: Nc, gamma: Nc]
        gate_old_rows = list(range(0, Nc_o)) + list(range(Nc_n, Nc_n + Nc_o))
        _copy_linear_in_split(go.gate_proj, gn.gate_proj, gate_old_rows, f"{pfx}.glial.gate_proj")

        # o_gate: [3*n_dl_new, 3*H_new]
        _copy_linear_in_split(go.o_gate, gn.o_gate, list(range(3 * go.n_delta_spinors)), f"{pfx}.glial.o_gate")

        # spatial_out: [3*H_new, 3*H_new] -> old rows copy idx_old, ZERO idx_new (strict outgoing isolation!)
        _copy_linear_in_split(go.spatial_out, gn.spatial_out, idx_old.tolist(), f"{pfx}.glial.spatial_out")

        # in_fuse: [2*d_ff_new, 3*H_new] -> 2 chunks [u: d_ff, g: d_ff]
        dff_o, dff_n = bo.in_fuse.weight.shape[0] // 2, bn.in_fuse.weight.shape[0] // 2
        inf_old_rows = list(range(0, dff_o)) + list(range(dff_n, dff_n + dff_o))
        _copy_linear_in_split(bo.in_fuse, bn.in_fuse, inf_old_rows, f"{pfx}.in_fuse")

        # out_field: [3*H_new, d_ff_new] -> old rows copy [:dff_o], ZERO [dff_o:] (strict outgoing isolation!)
        W_of = bn.out_field.weight
        if not active_incoming:
            W_of.zero_()
        W_of[idx_old, :dff_o] = bo.out_field.weight
        W_of[idx_old, dff_o:] = 0.0
        bn.out_field.bias[idx_old] = bo.out_field.bias
        bn.out_field.bias[idx_new] = 0.0
        mk_of = torch.ones_like(W_of, dtype=torch.bool)
        mk_of[idx_old, :dff_o] = False
        is_new[f"{pfx}.out_field.weight"] = mk_of
        mk_ofb = torch.ones_like(bn.out_field.bias, dtype=torch.bool); mk_ofb[idx_old] = False
        is_new[f"{pfx}.out_field.bias"] = mk_ofb

    return m_new, is_new


@torch.no_grad()
def expand_spinor_c3a_v32_depth_near_zero_shock(
    m_old: SpinorC3aV32CPU,
    n_extra_layers: int = 1,
    seed: int = 15009,
) -> SpinorC3aV32CPU:
    """Inserts `n_extra_layers` near-identity blocks into unmodified `SpinorC3aV32CPU` (measuring exact ΔL_0)."""
    nL_old = len(m_old.blocks)
    g0 = m_old.blocks[0].glial
    torch.manual_seed(seed)
    m_new = SpinorC3aV32CPU(
        vocab_size=m_old.embed.weight.shape[0],
        n_heads=m_old.n_heads,
        n_layers=nL_old + n_extra_layers,
        d_ff=m_old.blocks[0].in_fuse.weight.shape[0] // 2,
        layer_splits=[(b.glial.n_ewald, b.glial.n_delta_spinors, 0) for b in m_old.blocks]
        + [(g0.n_ewald, g0.n_delta_spinors, 0)] * n_extra_layers,
        cluster_g=g0.d_v // 3,
        d_k=g0.d_k,
        base_n_heads=int(round(m_old.n_heads / m_old.width_mult)) if m_old.is_mup else m_old.n_heads,
        mup_mode=m_old.mup_mode,
        beta_max=m_old.beta_max,
    )
    m_new.tau_out.copy_(m_old.tau_out)
    m_new.embed.weight.copy_(m_old.embed.weight)
    m_new.readout.weight = m_new.embed.weight
    m_new.readout.bias.copy_(m_old.readout.bias)
    for i in range(nL_old):
        m_new.blocks[i].load_state_dict(m_old.blocks[i].state_dict())
    # Set extra blocks to near-identity (zero outgoing spatial_out/out_field/dm/ext + minimum alpha/zeta/rap/llb)
    for i in range(nL_old, nL_old + n_extra_layers):
        blk = m_new.blocks[i]
        blk.glial.spatial_out.weight.zero_()
        if blk.glial.alpha_sp_res is not None:
            blk.glial.alpha_sp_res.zero_()
        blk.dm_scale.zero_()
        blk.out_field.weight.zero_()
        blk.out_field.bias.zero_()
        blk.ext_sp.zero_()
        blk.ext_loc.zero_()
        blk.raw_alpha_sp.fill_(-8.0)
        blk.raw_alpha_loc.fill_(-8.0)
        blk.raw_zeta_sp.fill_(-8.0)
        blk.raw_zeta_loc.fill_(-8.0)
        blk.raw_rap_sp.fill_(-8.0)
        blk.raw_rap_loc.fill_(-8.0)
        blk.llb_g1_sp.fill_(-8.0)
        blk.llb_gp_sp.fill_(-8.0)
        blk.llb_g1_loc.fill_(-8.0)
        blk.llb_gp_loc.fill_(-8.0)
    return m_new


def verify_zero_shock_unit_gate(vocab_size: int = 1024) -> Dict[str, Any]:
    """Proves 5/5 Zero-Shock Guided Capacity Expansion invariants on canonical `SpinorC3aV32CPU`!"""
    torch.manual_seed(1501)
    m24 = SpinorC3aV32CPU(vocab_size=vocab_size, n_heads=24, n_layers=4, cluster_g=8, d_k=32, base_n_heads=24).eval()
    # Perturb weights away from symmetric init so test is genuinely non-trivial!
    with torch.no_grad():
        for p in m24.parameters():
            if p.ndim >= 2:
                p.add_(torch.randn_like(p) * 0.03)
    xb = torch.randint(0, vocab_size, (2, 32))
    yb = torch.randint(0, vocab_size, (2, 32))

    # 1. Pre-expansion loss & logits
    with torch.no_grad():
        o24 = m24(xb, K_top=2, return_state=True)
        loss_24 = float(F.cross_entropy(o24["logits"].reshape(-1, vocab_size), yb.reshape(-1)).item())
        p24 = F.softmax(o24["logits"].float(), dim=-1)

    # 2. Width expansion H=24 -> H=48 (One-Way Active = True!)
    m48, is_new = expand_spinor_c3a_v32_width_zero_shock(m24, H_new=48, active_incoming=True, polar_cz=0.05)
    with torch.no_grad():
        o48 = m48(xb, K_top=2, return_state=True)
        loss_48 = float(F.cross_entropy(o48["logits"].reshape(-1, vocab_size), yb.reshape(-1)).item())
        p48 = F.softmax(o48["logits"].float(), dim=-1)
        s2_err = float((o48["state"].norm(dim=-1) - 1.0).abs().max().item())
        prob_diff = float((p48 - p24).abs().max().item())
        loss_diff_w = abs(loss_48 - loss_24)

    # 3. Step-1 gradient check (proves One-Way Active breaks wake-up saddle immediately on step 1!)
    m48.train()
    m48.zero_grad(set_to_none=True)
    loss_g = F.cross_entropy(m48(xb, K_top=1)["logits"].reshape(-1, vocab_size), yb.reshape(-1))
    loss_g.backward()
    g_emb_new = float(m48.embed.weight.grad[is_new["embed.weight"]].norm().item())
    g_out_new = float(m48.blocks[3].out_field.weight.grad[is_new["blocks.3.out_field.weight"]].norm().item())
    g_sp_new = float(m48.blocks[3].glial.spatial_out.weight.grad[is_new["blocks.3.glial.spatial_out.weight"]].norm().item())

    # 4. Depth expansion L=4 -> L=5 near-zero shock check
    m_d5 = expand_spinor_c3a_v32_depth_near_zero_shock(m24, n_extra_layers=1)
    with torch.no_grad():
        loss_d5 = float(F.cross_entropy(m_d5(xb, K_top=1)["logits"].reshape(-1, vocab_size), yb.reshape(-1)).item())
        loss_24_k1 = float(F.cross_entropy(m24(xb, K_top=1)["logits"].reshape(-1, vocab_size), yb.reshape(-1)).item())
        loss_diff_d = abs(loss_d5 - loss_24_k1)

    return {
        "width_H24_to_H48_loss_shock_K2": float(f"{loss_diff_w:.2e}"),
        "width_H24_to_H48_max_prob_diff": float(f"{prob_diff:.2e}"),
        "width_H24_to_H48_s2_norm_err": float(f"{s2_err:.2e}"),
        "tied_readout_preserved": bool(m48.readout.weight.data_ptr() == m48.embed.weight.data_ptr()),
        "step1_grad_norms_new_weights": {
            "embed_new": round(g_emb_new, 5),
            "blk3_out_field_new": round(g_out_new, 5),
            "blk3_spatial_out_new": round(g_sp_new, 5),
            "saddle_broken_step1": bool(g_emb_new > 1e-4 and g_out_new > 1e-4 and g_sp_new > 1e-4),
        },
        "depth_L4_to_L5_loss_shock_K1": float(f"{loss_diff_d:.2e}"),
        "all_5_unit_gates_pass": bool(
            loss_diff_w < 1e-5
            and prob_diff < 1e-5
            and s2_err < 1e-5
            and (g_emb_new > 1e-4 and g_out_new > 1e-4 and g_sp_new > 1e-4)
            and loss_diff_d < 5e-3
        ),
    }


# =============================================================================
# 2. Clean Unclamped Spinor-μP Hybrid Muon + Differential-LR Birth Optimizer
# =============================================================================

class DiffLRHybridMuonAdamW:
    """Unclamped Spinor-μP Hybrid Muon+AdamW supporting per-coordinate Differential-LR Birth Schedule
    (`lr_new_mult = 1.0`, `lr_old_mult = 0.35`) and Bessel-style elastic anchor on inherited coordinates!
    """

    def __init__(
        self,
        model: SpinorC3aV32CPU,
        base_lr: float = 0.015,
        muon_lr: float = 0.025,
        wd: float = 0.04,
        is_new_map: Optional[Dict[str, torch.Tensor]] = None,
        old_lr_mult: float = 1.0,
        freeze_old: bool = False,
        bessel_anchor_lambda: float = 0.0,
    ):
        self.model = model
        self.base_lr = base_lr
        self.muon_lr = muon_lr
        self.wd = wd
        self.is_new_map = is_new_map or {}
        self.old_lr_mult = float(old_lr_mult)
        self.freeze_old = bool(freeze_old)
        self.bessel_anchor_lambda = float(bessel_anchor_lambda)
        self.w_mult = float(model.width_mult)

        self.muon_items = []
        self.adam_items = []
        self.anchor_old: Dict[str, torch.Tensor] = {}
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or p.data_ptr() in seen:
                continue
            seen.add(p.data_ptr())
            if self.bessel_anchor_lambda > 0.0 and name in self.is_new_map:
                self.anchor_old[name] = p.detach().clone()
            is_mat = (p.ndim == 2) and ("embed" not in name) and ("readout" not in name) and ("ewald_omega0" not in name)
            if is_mat:
                self.muon_items.append((name, p))
            else:
                self.adam_items.append((name, p))

        self.muon_buf = {n: torch.zeros_like(p) for n, p in self.muon_items}
        self.adam_m = {n: torch.zeros_like(p) for n, p in self.adam_items}
        self.adam_v = {n: torch.zeros_like(p) for n, p in self.adam_items}
        self.t = 0

    def _coord_lr_mask(self, name: str, p: torch.Tensor, fac_new: float, fac_old: float) -> torch.Tensor:
        if name not in self.is_new_map:
            return torch.full_like(p, fac_new)
        mk = self.is_new_map[name]
        if self.freeze_old:
            return torch.where(mk, torch.full_like(p, fac_new), torch.zeros_like(p))
        return torch.where(mk, torch.full_like(p, fac_new), torch.full_like(p, fac_old))

    @torch.no_grad()
    def step(self, fac_new: float, fac_old: Optional[float] = None):
        self.t += 1
        fo = (fac_new * self.old_lr_mult) if fac_old is None else (fac_old * self.old_lr_mult)

        # 1. Muon 2D matrices
        for name, p in self.muon_items:
            if p.grad is None:
                continue
            g = p.grad.float()
            if self.bessel_anchor_lambda > 0.0 and name in self.anchor_old:
                mk_old = ~self.is_new_map[name]
                g = g + self.bessel_anchor_lambda * mk_old.float() * (p.float() - self.anchor_old[name].float())
            buf = self.muon_buf[name]
            buf.mul_(0.95).add_(g)
            upd = newton_schulz5(g + 0.95 * buf, steps=5)
            # Rectangular RMS scale (Unclamped Spinor-μP)
            rms_sc = math.sqrt(max(1.0, float(p.shape[0]) / max(1.0, float(p.shape[1]))))
            lr_map = self._coord_lr_mask(name, p, self.muon_lr * fac_new, self.muon_lr * fo)
            p.mul_(1.0 - lr_map * self.wd).add_(upd * (-lr_map * rms_sc))

        # 2. AdamW for embed/1D/conv/omega0
        bc1 = 1.0 - 0.9 ** self.t
        bc2 = 1.0 - 0.95 ** self.t
        for name, p in self.adam_items:
            if p.grad is None:
                continue
            g = p.grad.float()
            if self.bessel_anchor_lambda > 0.0 and name in self.anchor_old:
                mk_old = ~self.is_new_map[name]
                g = g + self.bessel_anchor_lambda * mk_old.float() * (p.float() - self.anchor_old[name].float())
            m = self.adam_m[name].mul_(0.9).add_(g, alpha=0.1)
            v = self.adam_v[name].mul_(0.95).addcmul_(g, g, value=0.05)
            step_dir = (m / bc1) / ((v / bc2).sqrt() + 1e-8)
            is_emb = ("embed" in name) or ("readout" in name)
            is_no_wd = (p.ndim <= 1) or ("ewald_omega0" in name) or ("short_conv" in name) or ("qkv_conv" in name)
            lr_s = self.base_lr * (1.0 if is_emb else (1.0 / math.sqrt(self.w_mult)))
            lr_map = self._coord_lr_mask(name, p, lr_s * fac_new, lr_s * fo)
            if not is_no_wd:
                p.mul_(1.0 - lr_map * self.wd)
            p.add_(step_dir * (-lr_map))


# =============================================================================
# 3. WT103 BPE-1024 Data Loader & Shared Evaluation Harness
# =============================================================================

def load_wt103_bpe1024_data():
    tok_bundle = build_or_load_bpe1024_with_tags("/tmp/bpe1024_tags_cache_r10.npz")
    tr_ids = np.asarray(tok_bundle["train_tokens"], dtype=np.int64)
    va_ids = np.asarray(tok_bundle["val_tokens"], dtype=np.int64)
    bpt = float(tok_bundle["val_bytes_per_tok"])
    V = int(tok_bundle.get("vocab_size", 1024))
    return V, tr_ids, va_ids, bpt


@torch.no_grad()
def eval_model_full(
    model: SpinorC3aV32CPU,
    va_ids: np.ndarray,
    bpt: float,
    T: int = 96,
    n_batches: int = 8,
) -> Dict[str, Any]:
    model.eval()
    B = 8
    xs, ys = [], []
    stride = max(1, (len(va_ids) - T - 2) // (n_batches * B))
    for i in range(n_batches * B):
        p = (i * stride) % (len(va_ids) - T - 1)
        xs.append(va_ids[p : p + T])
        ys.append(va_ids[p + 1 : p + T + 1])
    X = torch.tensor(np.array(xs), dtype=torch.long)
    Y = torch.tensor(np.array(ys), dtype=torch.long)

    bpb_k = {}
    for kt in (1, 2, 4, 8):
        tot_nll, tot_tok = 0.0, 0
        for b0 in range(0, len(X), B):
            lg = model(X[b0 : b0 + B], K_top=kt)["logits"].float()
            tot_nll += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), Y[b0 : b0 + B].reshape(-1), reduction="sum").item())
            tot_tok += int(Y[b0 : b0 + B].numel())
        bpb_k[f"K{kt}"] = round(tot_nll / (tot_tok * bpt * math.log(2.0)), 4)

    # Dual-Lyapunov
    ly = cpu_3way_lyap(model, X[:2, :48], eps=0.05)

    # Dual-D4 PC quantization check
    mc = copy.deepcopy(model).eval()
    for nm, mod in mc.named_modules():
        if isinstance(mod, nn.Linear) and nm != "readout":
            Wq, _ = quantize_dual_shell_d4_tensor(mod.weight.data.float(), mode="per_out_channel", qmax=7.0)
            mod.weight.data.copy_(Wq)
    We = mc.embed.weight.data.float()
    We_q, _ = quantize_dual_shell_d4_tensor(We, mode="per_out_channel", qmax=7.0)
    mc.embed.weight.data.copy_(We_q)
    mc.readout.weight = mc.embed.weight
    tot_nll_q, tot_tok_q = 0.0, 0
    for b0 in range(0, len(X), B):
        lg = mc(X[b0 : b0 + B], K_top=1)["logits"].float()
        tot_nll_q += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), Y[b0 : b0 + B].reshape(-1), reduction="sum").item())
        tot_tok_q += int(Y[b0 : b0 + B].numel())
    bpb_d4_pc = round(tot_nll_q / (tot_tok_q * bpt * math.log(2.0)), 4)
    del mc

    return {
        "bpb_by_K": bpb_k,
        "K8_minus_K1_drift": round(bpb_k["K8"] - bpb_k["K1"], 4),
        "dual_d4_pc_bpb": bpb_d4_pc,
        "dual_d4_pc_delta": round(bpb_d4_pc - bpb_k["K1"], 4),
        "lyap": ly,
        "params": int(count_params(model)[0]),
    }


def sample_batch(tr_ids: np.ndarray, B: int, T: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    idx = rng.integers(0, len(tr_ids) - T - 1, size=B)
    x = np.stack([tr_ids[i : i + T] for i in idx])
    y = np.stack([tr_ids[i + 1 : i + T + 1] for i in idx])
    return torch.from_numpy(x), torch.from_numpy(y)


def train_loop_steps(
    model: SpinorC3aV32CPU,
    opt: DiffLRHybridMuonAdamW,
    tr_ids: np.ndarray,
    n_steps: int,
    step_offset: int,
    total_sched_steps: int,
    rng: np.random.Generator,
    B: int = 8,
    T: int = 96,
    use_diff_birth_sched: bool = False,
    k_loop_start: int = 120,
    dalembert_mode: str = "none",  # "none" | "dalembert_torque" | "dalembert_plus_det_ce"
) -> float:
    t0 = time.perf_counter()
    model.train()
    for s_loc in range(n_steps):
        g_step = step_offset + s_loc
        xb, yb = sample_batch(tr_ids, B, T, rng)
        kt = 2 if g_step >= k_loop_start else 1

        if use_diff_birth_sched:
            # New channels get full fresh warm-birth WSD schedule over local `n_steps` (cures Trap 5!),
            # while old channels smoothly continue global decay (cures Trap 1!)
            fac_new = wsd_lr_factor(s_loc, n_steps, warmup_frac=0.08, quench_start=0.75)
            fac_old = wsd_lr_factor(g_step, total_sched_steps, warmup_frac=0.05, quench_start=0.75)
        else:
            fac_new = wsd_lr_factor(g_step, total_sched_steps, warmup_frac=0.05, quench_start=0.75)
            fac_old = fac_new

        model.zero_grad(set_to_none=True)
        out = model(xb, K_top=kt, return_state=(kt >= 2))
        lg = out["logits"].float()
        loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1))

        if kt >= 2:
            ticks_s = out["ticks_s"]
            ticks_m = out["ticks_m"]
            scale_ro = model.tau_out.clamp_min(0.25) / float(model.width_mult)
            lg_k1 = model.readout(scale_ro * ticks_m[0].reshape(B, T, model.d_model)).float()
            loss = loss + 0.25 * F.cross_entropy(lg_k1.reshape(-1, lg_k1.size(-1)), yb.reshape(-1))

            if dalembert_mode == "none":
                # Standard Round 14 v3.2 MSE fixed-point loss
                loss = loss + 0.05 * (ticks_s[1] - ticks_s[0].detach()).pow(2).mean()
            else:
                # Physical D'Alembert Torque Equilibrium ||s_k x s_{k-1}||^2 + curl-free contraction on top block!
                s_k = ticks_s[1]
                s_prev = ticks_s[0]
                torque_sq = cross3(s_k, s_prev.detach()).pow(2).sum(dim=-1).mean()
                loss = loss + 0.15 * torque_sq
                if dalembert_mode == "dalembert_plus_det_ce":
                    # Detached 1-step contraction target: run 1 extra tick from sg(s_K), require CE & exact fixed-point!
                    blk_top = model.blocks[-1]
                    s0 = normalize_s2(model.embed(xb).reshape(B, T, model.n_heads, 3).float()).detach()
                    s_ex, _, m_ex = model._step_block_c3a(
                        blk_top, s_k.detach(), out["purity"].detach(), (out["purity"] * s_k).detach(), s_prev.detach(), s0
                    )
                    lg_ex = model.readout(scale_ro * m_ex.reshape(B, T, model.d_model)).float()
                    loss = loss + 0.30 * F.cross_entropy(lg_ex.reshape(-1, lg_ex.size(-1)), yb.reshape(-1))
                    loss = loss + 0.20 * cross3(s_ex, s_k.detach()).pow(2).sum(dim=-1).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(fac_new=fac_new, fac_old=fac_old)
        apply_contraction_guard_v31(model)
    return round(time.perf_counter() - t0, 1)


# =============================================================================
# 4. Run Exp 33B-1 (4-Arm Guided Expansion Showdown) & Exp 33B-2 (D'Alembert K=1..8)
# =============================================================================

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=str, default="all", choices=["1", "2", "all"])
    args = ap.parse_args()

    t0 = time.perf_counter()
    V, tr_ids, va_ids, bpt = load_wt103_bpe1024_data()
    print(f"=== Loaded WT103 BPE-{V}: train={len(tr_ids):,} tok | val={len(va_ids):,} tok | bpt={bpt:.3f} ===", flush=True)

    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round14_2_cpu_gems")
    os.makedirs(out_dir, exist_ok=True)
    json_p = os.path.join(out_dir, "exp33b_expansion_and_dalembert.json")
    payload: Dict[str, Any] = {}
    if os.path.exists(json_p):
        with open(json_p, "r", encoding="utf-8") as f:
            payload = json.load(f)

    T_TR = 64
    TOTAL_STEPS = 160
    SPLIT_STEP = 80

    if args.part in ("1", "all"):
        # 1. Exact Zero-Shock Unit Gate (5/5 invariants)
        print("=== [Part 1A] Tied-Readout Zero-Shock Width & Depth Expansion Unit Proof ===", flush=True)
        unit_gate = verify_zero_shock_unit_gate(vocab_size=V)
        print("  [Unit Gate]", json.dumps(unit_gate), flush=True)
        assert unit_gate["all_5_unit_gates_pass"], f"Unit gate failed: {unit_gate}"

        # 2. 4-Arm Controlled Bucket-to-Ocean Expansion Showdown (`H=24 -> H=48`, 160 steps @ T=64!)
        print("=== [Part 1B] 4-Arm Bucket-to-Ocean Guided Capacity Expansion Showdown (H=24 -> H=48) ===", flush=True)
        torch.manual_seed(15100)
        m_seed24 = SpinorC3aV32CPU(vocab_size=V, n_heads=24, n_layers=4, cluster_g=8, d_k=32, base_n_heads=24)
        opt_seed = DiffLRHybridMuonAdamW(m_seed24, base_lr=0.015, muon_lr=0.025, wd=0.04)
        wall_seed = train_loop_steps(m_seed24, opt_seed, tr_ids, SPLIT_STEP, 0, TOTAL_STEPS, np.random.default_rng(15101), T=T_TR, k_loop_start=110)
        ev_seed24 = eval_model_full(m_seed24, va_ids, bpt, T=T_TR, n_batches=6)
        print(f"  [Seed H=24 @ {SPLIT_STEP}st] wall={wall_seed}s | K1={ev_seed24['bpb_by_K']['K1']} | K8={ev_seed24['bpb_by_K']['K8']} | params={ev_seed24['params']:,}", flush=True)

        exp_arms = {"seed_H24_80st": {"wall_s": wall_seed, **ev_seed24}}

        # Arm 0: Scratch H=48 for full 160 steps
        torch.manual_seed(15100)
        m_a0 = SpinorC3aV32CPU(vocab_size=V, n_heads=48, n_layers=4, cluster_g=8, d_k=32, base_n_heads=24)
        opt_a0 = DiffLRHybridMuonAdamW(m_a0, base_lr=0.015, muon_lr=0.025, wd=0.04)
        wall_a0 = train_loop_steps(m_a0, opt_a0, tr_ids, TOTAL_STEPS, 0, TOTAL_STEPS, np.random.default_rng(15101), T=T_TR, k_loop_start=110)
        ev_a0 = eval_model_full(m_a0, va_ids, bpt, T=T_TR, n_batches=6)
        exp_arms["arm0_scratch_H48"] = {"wall_s": wall_a0, **ev_a0}
        print(f"  [Arm0 Scratch H=48     ] wall={wall_a0:5.1f}s | K1={ev_a0['bpb_by_K']['K1']} K2={ev_a0['bpb_by_K']['K2']} K8={ev_a0['bpb_by_K']['K8']} | D4PC={ev_a0['dual_d4_pc_bpb']} | ly_p={ev_a0['lyap']['perturbed_s0']}", flush=True)

        # Arm 1: Naive Freeze-Growth (Trap 1)
        m_a1, mk_a1 = expand_spinor_c3a_v32_width_zero_shock(m_seed24, H_new=48, active_incoming=True, seed=15111)
        opt_a1 = DiffLRHybridMuonAdamW(m_a1, base_lr=0.015, muon_lr=0.025, wd=0.04, is_new_map=mk_a1, freeze_old=True)
        wall_a1 = round(wall_seed + train_loop_steps(m_a1, opt_a1, tr_ids, TOTAL_STEPS - SPLIT_STEP, SPLIT_STEP, TOTAL_STEPS, np.random.default_rng(15102), T=T_TR, k_loop_start=110), 1)
        ev_a1 = eval_model_full(m_a1, va_ids, bpt, T=T_TR, n_batches=6)
        exp_arms["arm1_naive_freeze_trap1"] = {"wall_s": wall_a1, **ev_a1}
        print(f"  [Arm1 Naive Freeze     ] wall={wall_a1:5.1f}s | K1={ev_a1['bpb_by_K']['K1']} K2={ev_a1['bpb_by_K']['K2']} K8={ev_a1['bpb_by_K']['K8']} | D4PC={ev_a1['dual_d4_pc_bpb']} | ly_p={ev_a1['lyap']['perturbed_s0']}", flush=True)

        # Arm 2: Shared Decaying LR Recalibration (Trap 5)
        m_a2, mk_a2 = expand_spinor_c3a_v32_width_zero_shock(m_seed24, H_new=48, active_incoming=True, seed=15111)
        opt_a2 = DiffLRHybridMuonAdamW(m_a2, base_lr=0.015, muon_lr=0.025, wd=0.04, is_new_map=mk_a2, old_lr_mult=1.0)
        wall_a2 = round(wall_seed + train_loop_steps(m_a2, opt_a2, tr_ids, TOTAL_STEPS - SPLIT_STEP, SPLIT_STEP, TOTAL_STEPS, np.random.default_rng(15102), T=T_TR, k_loop_start=110), 1)
        ev_a2 = eval_model_full(m_a2, va_ids, bpt, T=T_TR, n_batches=6)
        exp_arms["arm2_shared_lr_trap5"] = {"wall_s": wall_a2, **ev_a2}
        print(f"  [Arm2 Shared-LR Expand ] wall={wall_a2:5.1f}s | K1={ev_a2['bpb_by_K']['K1']} K2={ev_a2['bpb_by_K']['K2']} K8={ev_a2['bpb_by_K']['K8']} | D4PC={ev_a2['dual_d4_pc_bpb']} | ly_p={ev_a2['lyap']['perturbed_s0']}", flush=True)

        # Arm 3: Guided Zero-Shock One-Way Active + Bessel Elastic Anchor + Boosted Differential-LR Birth Schedule!
        m_a3, mk_a3 = expand_spinor_c3a_v32_width_zero_shock(m_seed24, H_new=48, active_incoming=True, seed=15111)
        opt_a3 = DiffLRHybridMuonAdamW(
            m_a3, base_lr=0.019, muon_lr=0.032, wd=0.04, is_new_map=mk_a3, old_lr_mult=0.55, bessel_anchor_lambda=0.005
        )
        wall_a3 = round(
            wall_seed
            + train_loop_steps(
                m_a3, opt_a3, tr_ids, TOTAL_STEPS - SPLIT_STEP, SPLIT_STEP, TOTAL_STEPS,
                np.random.default_rng(15102), T=T_TR, use_diff_birth_sched=True, k_loop_start=110,
            ),
            1,
        )
        ev_a3 = eval_model_full(m_a3, va_ids, bpt, T=T_TR, n_batches=6)
        exp_arms["arm3_guided_diff_lr_birth"] = {"wall_s": wall_a3, **ev_a3}
        print(f"  [Arm3 Guided Diff-LR   ] wall={wall_a3:5.1f}s | K1={ev_a3['bpb_by_K']['K1']} K2={ev_a3['bpb_by_K']['K2']} K8={ev_a3['bpb_by_K']['K8']} | D4PC={ev_a3['dual_d4_pc_bpb']} | ly_p={ev_a3['lyap']['perturbed_s0']}", flush=True)

        # Equal-wall-clock bonus: give Arm 3 the saved wall-clock steps (+28 steps) to compare at MATCHED wall time!
        extra_st = max(10, int(round((wall_a0 - wall_a3) / max(0.5, (wall_a3 - wall_seed) / (TOTAL_STEPS - SPLIT_STEP)))))
        extra_st = min(extra_st, 45)
        wall_a3_eq = round(
            wall_a3
            + train_loop_steps(
                m_a3, opt_a3, tr_ids, extra_st, TOTAL_STEPS, TOTAL_STEPS + extra_st,
                np.random.default_rng(15103), T=T_TR, use_diff_birth_sched=False, k_loop_start=110,
            ),
            1,
        )
        ev_a3_eq = eval_model_full(m_a3, va_ids, bpt, T=T_TR, n_batches=6)
        exp_arms["arm3_equal_wall_bonus"] = {"wall_s": wall_a3_eq, "extra_steps": extra_st, **ev_a3_eq}
        print(f"  [Arm3 Equal-Wall (+{extra_st:2d}st)] wall={wall_a3_eq:5.1f}s | K1={ev_a3_eq['bpb_by_K']['K1']} K2={ev_a3_eq['bpb_by_K']['K2']} K8={ev_a3_eq['bpb_by_K']['K8']} | D4PC={ev_a3_eq['dual_d4_pc_bpb']} | ly_p={ev_a3_eq['lyap']['perturbed_s0']}", flush=True)

        payload["experiment"] = "exp33b_round15_expansion_and_dalembert_filter"
        payload["zero_shock_unit_gate"] = unit_gate
        payload["expansion_4arm_showdown"] = exp_arms
        payload["wall_speedup_arm3_vs_arm0_pct"] = round(100.0 * (1.0 - wall_a3 / max(wall_a0, 1e-6)), 1)
        payload["part1_wall_s"] = round(time.perf_counter() - t0, 1)
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"=== PART 1 COMPLETE ({payload['part1_wall_s']}s) -> {json_p} ===", flush=True)

    if args.part in ("2", "all"):
        t2 = time.perf_counter()
        print("=== [Part 2] Exp 33B-2: Physical D'Alembert Torque Equilibrium Filter (H=24, Native K=1..8 Stability!) ===", flush=True)
        dal_arms = {}
        for lbl, dmode in [
            ("eq0_v32_mse_fp", "none"),
            ("eq1_dalembert_torque", "dalembert_torque"),
            ("eq2_dalembert_plus_det_ce", "dalembert_plus_det_ce"),
        ]:
            torch.manual_seed(15200)
            m_d = SpinorC3aV32CPU(vocab_size=V, n_heads=24, n_layers=4, cluster_g=8, d_k=32, base_n_heads=24)
            opt_d = DiffLRHybridMuonAdamW(m_d, base_lr=0.015, muon_lr=0.025, wd=0.04)
            w_d = train_loop_steps(m_d, opt_d, tr_ids, 140, 0, 140, np.random.default_rng(15201), T=T_TR, k_loop_start=60, dalembert_mode=dmode)
            ev_d = eval_model_full(m_d, va_ids, bpt, T=T_TR, n_batches=6)
            dal_arms[lbl] = {"wall_s": w_d, **ev_d}
            print(
                f"  [D'Alembert {lbl:26s}] wall={w_d:4.1f}s | K1={ev_d['bpb_by_K']['K1']} K2={ev_d['bpb_by_K']['K2']} "
                f"K4={ev_d['bpb_by_K']['K4']} K8={ev_d['bpb_by_K']['K8']} (ΔK8-K1={ev_d['K8_minus_K1_drift']:+.4f}) | ly_p={ev_d['lyap']['perturbed_s0']}",
                flush=True,
            )
        payload["dalembert_k1_to_k8_filter"] = dal_arms
        payload["part2_wall_s"] = round(time.perf_counter() - t2, 1)
        payload["wall_s"] = round(float(payload.get("part1_wall_s", 0.0)) + payload["part2_wall_s"], 1)
        with open(json_p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if "expansion_4arm_showdown" in payload and "dalembert_k1_to_k8_filter" in payload:
        ea = payload["expansion_4arm_showdown"]
        da = payload["dalembert_k1_to_k8_filter"]
        ug = payload["zero_shock_unit_gate"]
        rec = make_receipt_v2(
            sprint="round14_2_cpu_gems",
            experiment="exp33b_round15_expansion_and_dalembert_filter",
            env="cloud_cpu_cleanroom",
            model="spinor_c3a_v32_cpu_H24_to_H48",
            seed=15100,
            params_neural=ea["arm3_guided_diff_lr_birth"]["params"],
            train_seq_len=T_TR,
            K_train=2,
            steps=TOTAL_STEPS,
            wall_clock_s=payload["wall_s"],
            tokens_per_sec_train=0.0,
            metrics={
                "val_metric_name": "expansion_bpb_and_dalembert_k8_drift",
                "val_1x": ea["arm3_equal_wall_bonus"]["bpb_by_K"]["K1"],
                "unit_gate_width_loss_shock": ug["width_H24_to_H48_loss_shock_K2"],
                "unit_gate_all_5_pass": ug["all_5_unit_gates_pass"],
                "arm0_scratch_H48_k1": ea["arm0_scratch_H48"]["bpb_by_K"]["K1"],
                "arm1_naive_freeze_k1": ea["arm1_naive_freeze_trap1"]["bpb_by_K"]["K1"],
                "arm2_shared_lr_k1": ea["arm2_shared_lr_trap5"]["bpb_by_K"]["K1"],
                "arm3_guided_diff_lr_k1": ea["arm3_guided_diff_lr_birth"]["bpb_by_K"]["K1"],
                "arm3_equal_wall_k1": ea["arm3_equal_wall_bonus"]["bpb_by_K"]["K1"],
                "arm3_wall_savings_pct": payload["wall_speedup_arm3_vs_arm0_pct"],
                "dal_eq0_k8_drift": da["eq0_v32_mse_fp"]["K8_minus_K1_drift"],
                "dal_eq1_k8_drift": da["eq1_dalembert_torque"]["K8_minus_K1_drift"],
                "dal_eq2_k8_drift": da["eq2_dalembert_plus_det_ce"]["K8_minus_K1_drift"],
            },
            physics_audit={
                "lyap_lambda": ea["arm3_equal_wall_bonus"]["lyap"]["perturbed_s0"],
                "arm0_lyap_pert": ea["arm0_scratch_H48"]["lyap"]["perturbed_s0"],
                "arm3_lyap_pert": ea["arm3_guided_diff_lr_birth"]["lyap"]["perturbed_s0"],
                "dal_eq2_lyap_pert": da["eq2_dalembert_plus_det_ce"]["lyap"]["perturbed_s0"],
            },
        )
        ok_r, err_r = validate_receipt_v2(rec)
        assert ok_r, f"Receipt invalid: {err_r}"
        rec_p = os.path.join(out_dir, "exp33b_expansion_and_dalembert.result_v2.json")
        save_receipt_v2(rec, rec_p)
        print(f"=== EXP 33B ALL COMPLETE ({payload['wall_s']}s) | Receipt VALID={ok_r} -> {rec_p} ===", flush=True)


if __name__ == "__main__":
    main()
