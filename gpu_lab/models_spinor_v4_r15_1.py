"""
Round 15.1 (`Exp 37A` & `Exp 37B`) — Locked `Spinor v4` (`M3c-E`), Fixed `32 KB B_span_det`, & General `<CALL_SYMPY>` CAS
========================================================================================================================
Clean companion module inside `gpu_lab/` (leaves `models_spinor_v4.py` and `models_spinor_v4_r15c.py` untouched!):

  1. `build_m3ce_model`: Reuses `SpinorV4FinalM3d` with exact Cloud `8f5c7c4` lock:
       - `L=4, H=128, d=384`, **`n_ewald=48, n_su2=0, n_delta=80`** (`DeltaProduct-2`, `beta_1,beta_2 in (0, 2)`)
       - Blocks `0..2`: `bounded_glu` (`d_ff=376`); Block `3`: `TiedHopfieldFFN` (`d_hop=1,128`) + exact `block3_free_energy`
       - Zero slow `SU(2)` scan (`>= 38k tok/s`), `~8.028M` params (tied embed/readout)
  2. `forward_proprioceptive_m3ce`: Zero-training universal scale-invariant relative torque auto-halt
     (`tau_k / tau_1 <= 0.62`, `k >= 2`, + safety brake `rho_brake = 1.05`) for `SpinorV4FinalM3d` (BF16 & Dual-D_4 PC).
  3. `O1SpanDetBinding`: Fixed `32 KB` (`256 x 32` FP32 = `8 slots x 4 offsets`) `O(1)` multi-token binding memory:
       - ZERO `Sigma` mask at inference! Universal 2-token BPE continuation rule:
           `is_cont[t] = is_id_tok[t-1] & (~has_sp_tok[t]) & is_id_tok[t]` (`0/949` false operator merges!)
       - Pure whitespace-invariant lexical unit codes `U_lex` (`256D`) + 1-scalar `want_sp * sp_sign` at readout
       - Live `slot_occ` feedback to `write_proj` + continuation carry of `(slot_prev, prev_b)` & `off_prev -> shift`
       - Stateful occupancy-driven read cursor (`occ_next > 0.5 -> lock slot, advance offset 0->1->2->3, stop immediately`)
         with `(1 - in_cont)` base-prior attenuation during multi-token continuation (kills `www`/`QQQ`/English-prior hijack!)
       - Keeps `backbone.readout` TIED to `backbone.embed`!
  4. `SymPyCASSandbox`: Sandboxed (`<= 1.0s` AST-whitelisted, ZERO `eval`/`exec`) general SymPy CAS supporting ONLY
     standard mathematical primitives (`integrate`, `diff`, `simplify`, `solve_pos`, `vec3_dot_simplify`, `cross`, `sqrt`,
     `Rational`, plus optional single local `L = expr; call`) — ZERO family-named cheat wrappers!
"""

from __future__ import annotations
import ast
import math
import os
import re
import signal
import sys
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import count_params, normalize_s2
from gpu_lab.models_spinor_v4 import RMSNorm
from gpu_lab.models_spinor_v4_r15c import SpinorV4FinalM3d


# =============================================================================
# 1. Locked `Spinor v4` (`M3c-E`) Builder + Proprioceptive Auto-Halt + Energy Audit
# =============================================================================

def build_m3ce_model(vocab_size: int = 8192, algo_small: bool = False) -> SpinorV4FinalM3d:
    """Locked Round 15.1 `Spinor v4` (`M3c-E`):
      - `L=4, H=128, d=384`: `48 Ewald + 0 SU(2) + 80 DeltaProduct-2 (beta in (0,2))`
      - Blocks `0..2`: `bounded_glu` (`d_ff=376`)
      - Block `3`: `TiedHopfieldFFN` (`d_hop=1,128`, exact param parity & exact scalar Free Energy `F(m, H_ext)`)
    """
    if algo_small:
        return SpinorV4FinalM3d(
            vocab_size=vocab_size, n_heads=32, n_layers=4,
            n_ewald=8, n_su2=0, n_delta=24, cluster_g=8, d_k=16,
            d_ff_body=96, d_hop_top=288, base_n_heads=32,
        )
    return SpinorV4FinalM3d(
        vocab_size=vocab_size, n_heads=128, n_layers=4,
        n_ewald=48, n_su2=0, n_delta=80, cluster_g=16, d_k=48,
        d_ff_body=376, d_hop_top=1128, base_n_heads=48,
    )


def clamp_m3ce_ext_sp(model: SpinorV4FinalM3d, max_ext_sp: float = 1.0) -> None:
    """Light stability lock #1: clamp `ext_sp <= 1.0` across all 4 blocks."""
    with torch.no_grad():
        for blk in model.blocks:
            blk.ext_sp.clamp_(max=float(max_ext_sp))


def compute_diff_all4_perturbed_s0_lyap(
    mdl: SpinorV4FinalM3d, xh: torch.Tensor, eps: float = 0.05
) -> torch.Tensor:
    """Light stability lock #2: differentiable perturbed-`s0` True Geodesic `(S^2)^H` Lyapunov across ALL 4 blocks!"""
    B, T = xh.shape
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_emb = mdl.embed(xh).reshape(B, T, mdl.n_heads, 3)
        with torch.amp.autocast("cuda", enabled=False):
            s0 = normalize_s2(h_emb.float())
            noise = torch.randn_like(s0)
            s0_k = normalize_s2(s0 + noise * float(eps))
            d0 = (s0_k - s0).norm(dim=-1).mean().clamp_min(1e-6)
        sc, _, _, _ = mdl.rollout_states(s0, s0, K_top=1)
        sk, _, _, _ = mdl.rollout_states(s0_k, s0_k, K_top=1)
    d_out = (normalize_s2(sk.float()) - normalize_s2(sc.float())).norm(dim=-1).mean().clamp_min(1e-8)
    return torch.log(d_out / d0) / float(mdl.n_layers)


@torch.no_grad()
def forward_proprioceptive_m3ce(
    model: SpinorV4FinalM3d,
    tokens: torch.Tensor,
    K_max: int = 8,
    rel_halt_eps: float = 0.62,
    rho_brake: float = 1.05,
    min_k: int = 1,
) -> Dict[str, Any]:
    """Zero-training universal scale-invariant Per-Token Torque Auto-Halt (`tau_k / tau_1 <= rel_halt_eps`, `k >= 2`)
    + safety contraction brake (`rho_k > rho_brake` freezes at safer previous tick `k - 1`) on `SpinorV4FinalM3d`!
    """
    B, T = tokens.shape
    H = model.n_heads
    h_emb = model.embed(tokens).reshape(B, T, H, 3)
    with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
        s0 = normalize_s2(h_emb.float())
    s = s0
    p = torch.ones((B, T, H, 1), device=tokens.device, dtype=torch.float32)
    m = s0

    nL = model.n_layers
    for idx in range(nL - 1):
        ha = s0 if idx == 0 else s
        s, p, m = model.blocks[idx](s, p, m, ha, s0, wy_mode=model.wy_mode)

    ha_top = s
    top_blk = model.blocks[-1]

    halted = torch.zeros((B, T), dtype=torch.bool, device=tokens.device)
    k_used = torch.full((B, T), int(K_max), dtype=torch.long, device=tokens.device)
    m_final = m.clone()

    prev_tau: Optional[torch.Tensor] = None
    tau1_ref: Optional[torch.Tensor] = None
    tau_means: List[float] = []

    for k in range(1, int(K_max) + 1):
        s_next, p_next, m_next = top_blk(s, p, m, ha_top, s0, wy_mode=model.wy_mode)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            d_head = (s_next.float() - s.float()).norm(dim=-1)  # [B, T, H] geodesic chord norm
            tau_m = d_head.mean(dim=-1)                          # [B, T]
            rho_k = torch.ones_like(tau_m) if prev_tau is None else (tau_m / (prev_tau + 1e-6))
            if tau1_ref is None:
                tau1_ref = tau_m
            tau_means.append(round(float(tau_m.mean().item()), 4))

        osc_brake = (k >= 2) & (k >= min_k) & (rho_k > float(rho_brake))
        conv_halt = (k >= 2) & (k >= min_k) & ((tau_m / (tau1_ref + 1e-6)) <= float(rel_halt_eps))

        newly_osc = osc_brake & (~halted)
        newly_conv = conv_halt & (~halted) & (~newly_osc)

        if newly_osc.any():
            m_final = torch.where(newly_osc[:, :, None, None], m, m_final)
            k_used = torch.where(newly_osc, torch.full_like(k_used, max(1, k - 1)), k_used)
        if newly_conv.any():
            m_final = torch.where(newly_conv[:, :, None, None], m_next, m_final)
            k_used = torch.where(newly_conv, torch.full_like(k_used, k), k_used)

        halted = halted | newly_osc | newly_conv
        prev_tau = tau_m
        s, p, m = s_next, p_next, m_next
        if halted.all():
            break

    if (~halted).any():
        m_final = torch.where((~halted)[:, :, None, None], m, m_final)

    logits = model._readout_from_m(m_final)
    return {
        "logits": logits,
        "k_used": k_used,
        "avg_k": float(k_used.float().mean().item()),
        "tau_means": tau_means,
    }


@torch.no_grad()
def eval_block3_free_energy_ticks(
    model: SpinorV4FinalM3d, x_eval: torch.Tensor, K_max: int = 4
) -> Dict[str, Any]:
    """Verify Block 3 Tied-Hopfield scalar Free Energy `F(m, H_ext)` across `K = 1..4` ticks on held-out eval:
      - `fe_by_tick`: `F(m_k, H_ext_k)` at each tick `k = 1..K_max`
      - `fe_fixed_hext1`: `F(m_k, H_ext_1)` holding Tick-1's external field fixed
      - `hopfield_substep_delta`: exact within-tick Hopfield relaxation `F(m_out_k, H_ext_k) - F(m_half_k, H_ext_k)`
        (must be `< 0` for discrete Hopfield Lyapunov descent!)
    """
    model.eval()
    B, T = x_eval.shape
    H = model.n_heads
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_emb = model.embed(x_eval).reshape(B, T, H, 3)
        with torch.amp.autocast("cuda", enabled=False):
            s0 = normalize_s2(h_emb.float())
        s = s0
        p = torch.ones((B, T, H, 1), device=x_eval.device, dtype=torch.float32)
        m = s0
        for idx in range(model.n_layers - 1):
            s, p, m = model.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=model.wy_mode)
        ha_top = s
        top_blk = model.blocks[-1]

        fe_by_tick: List[float] = []
        fe_fixed_hext1: List[float] = []
        hop_substep_deltas: List[float] = []
        hext_1: Optional[torch.Tensor] = None

        for _k in range(int(K_max)):
            # Step spatial + Hopfield explicitly to measure exact within-tick Hopfield descent too
            a_sp = top_blk.glial(s, m, wy_mode=model.wy_mode)
            s_half, p_half, m_half = top_blk._tick(s, p, a_sp, ha_top, s0, "sp")
            x_h = m_half.reshape(B, T, 3 * H).to(a_sp.dtype)
            h_nl = top_blk.hopfield(x_h).reshape(B, T, H, 3)
            s, p, m = top_blk._tick(s_half, p_half, h_nl, s_half, s0, "loc")
            with torch.amp.autocast("cuda", enabled=False):
                z_loc = F.softplus(top_blk.raw_zeta_loc.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
                h_ext = top_blk.ext_loc.float() * s_half.float() + z_loc * s0.float()
                if hext_1 is None:
                    hext_1 = h_ext
                fe_half = float(model.block3_free_energy(m_half, h_ext).mean().item())
                fe_out = float(model.block3_free_energy(m, h_ext).mean().item())
                fe_fix = float(model.block3_free_energy(m, hext_1).mean().item())
            fe_by_tick.append(round(fe_out, 3))
            fe_fixed_hext1.append(round(fe_fix, 3))
            hop_substep_deltas.append(round(fe_out - fe_half, 3))

    monotone_tick = all(fe_by_tick[i + 1] <= fe_by_tick[i] + 1e-4 for i in range(len(fe_by_tick) - 1))
    monotone_hop = all(d < 0.0 for d in hop_substep_deltas)
    return {
        "fe_by_tick_k1_to_k4": fe_by_tick,
        "fe_fixed_hext1_k1_to_k4": fe_fixed_hext1,
        "hopfield_substep_delta_k1_to_k4": hop_substep_deltas,
        "monotone_k1_to_k4": bool(monotone_tick),
        "all_hopfield_substeps_descent": bool(monotone_hop),
    }


# =============================================================================
# 2. Fixed `32 KB` `O1SpanDetBinding` (`B_span_det`, Universal 2-Token Rule + Occupancy Read Cursor!)
# =============================================================================

def build_vocab_id_and_space_flags(vocab_strings: List[str]) -> Tuple[List[float], List[float]]:
    """Precompute universal per-vocab identifier & leading-space flags across ALL 8,192 BPE tokens (ZERO `Sigma` mask!)."""
    is_id_list: List[float] = []
    has_sp_list: List[float] = []
    for s_tok in vocab_strings:
        has_sp = s_tok.startswith(" ") or s_tok.startswith("\u0120")
        key = s_tok.lstrip(" \u0120")
        is_id = len(key) > 0 and all(ch.isalnum() or ch == "_" for ch in key)
        is_id_list.append(1.0 if is_id else 0.0)
        has_sp_list.append(1.0 if has_sp else 0.0)
    return is_id_list, has_sp_list


def compute_universal_2tok_is_cont(
    tokens: torch.Tensor, is_id_tok: torch.Tensor, has_sp_tok: torch.Tensor
) -> torch.Tensor:
    """Exact universal 2-token BPE subword-continuation rule (Cloud `8f5c7c4` proof: `0/949` false operator merges!):
        `is_cont[:, 0] = 0`
        `is_cont[:, t] = is_id_tok[tokens[:, t-1]] * (1 - has_sp_tok[tokens[:, t]]) * is_id_tok[tokens[:, t]]`
    Applies uniformly to ALL 8,192 BPE tokens with ZERO symbol list / ZERO `Sigma` mask!
    """
    cur_id = F.embedding(tokens, is_id_tok.unsqueeze(-1)).squeeze(-1)     # [B, T]
    cur_sp = F.embedding(tokens, has_sp_tok.unsqueeze(-1)).squeeze(-1)    # [B, T]
    is_cont = torch.zeros_like(cur_id)
    if tokens.size(1) > 1:
        prev_id = cur_id[:, :-1]
        is_cont[:, 1:] = prev_id * (1.0 - cur_sp[:, 1:]) * cur_id[:, 1:]
    return is_cont


@torch.jit.script
def _bspan_write_scan_jit(
    u_seq: torch.Tensor,          # [B, T, d_u]
    id_seq: torch.Tensor,         # [B, T, 1]
    cont_seq: torch.Tensor,       # [B, T, 1]
    w_h_seq: torch.Tensor,        # [B, T, 1]
    aw_seq: torch.Tensor,         # [B, T, 1] (1.0=allow B_mat writes, 0.0=freeze B_mat!)
    aw_any_t: List[bool],         # CPU length-T flag: False -> fast skip all write/flush/fork ops!
    W_w_rec: torch.Tensor,        # [1, d_r + n_slots + 2]
    S_write: torch.Tensor,        # [n_offs, n_offs]
    e0_off: torch.Tensor,         # [n_offs]
    tail_mask: torch.Tensor,      # [n_offs]
    n_slots: int,
    n_offs: int,
    claim_thresh: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """JIT-compiled exact `O(1)` Trie-Deduplicated `32 KB` (`d_u x (n_slots * n_offs)`) span-binding write scan!
      - Universal 2-token `cont_seq` (`0/949` false operator merges, ZERO `Sigma` mask!).
      - Exact prefix-safe deduplication (`cand_mask` `[B, n_slots]` + tiny 4-subword `u_buf` `[B, 4, d_u]`):
          * Repeated spans (`w_vec` x8, `xi` x4) reuse their exact existing slot -> ZERO 16-slot overflow & ZERO
            mid-generation `slot_occ` drift!
          * Prefix-shared spans (`x` vs `xdot` vs `xdd` in ANY order!) fork cleanly into distinct empty slots
            by copying `u_buf` prefix subwords on first mismatch or shorter-prefix end!
      - Round 15.1b-v2 `aw_seq` write-freeze gate: freezes `B_mat` (`b_eff=0, need_flush=0`) during model-generated
        `<STEP>/<CALL_SYMPY>/<FINAL>` tokens so a `<STEP>` typo can NEVER pollute `B_mat`, with fast O(1) skip when
        `not aw_any_t[t]`!
    """
    B = u_seq.size(0)
    T = u_seq.size(1)
    d_u = u_seq.size(2)
    d_r = n_slots * n_offs
    device = u_seq.device

    B_mat = torch.zeros((B, d_u, d_r), device=device, dtype=torch.float32)
    slot_prev = torch.zeros((B, n_slots), device=device, dtype=torch.float32)
    slot_prev[:, 0] = 1.0
    off_prev = e0_off.view(1, n_offs).expand(B, n_offs).clone()
    prev_b = torch.zeros((B, 1), device=device, dtype=torch.float32)
    slot_range = torch.arange(n_slots, device=device, dtype=torch.float32).view(1, n_slots)
    s_occ_cur = torch.full((B, n_slots), 1e-6, device=device, dtype=torch.float32)

    # Exact O(1) trie-dedup state for active span (max 4 subwords)
    cand_mask = torch.zeros((B, n_slots), device=device, dtype=torch.float32)
    dup_active = torch.zeros((B, 1), device=device, dtype=torch.float32)
    dup_b = torch.zeros((B, 1), device=device, dtype=torch.float32)
    u_buf = torch.zeros((B, n_offs, d_u), device=device, dtype=torch.float32)
    zero_b1 = torch.zeros((B, 1), device=device, dtype=torch.float32)
    zero_bs = torch.zeros((B, n_slots), device=device, dtype=torch.float32)

    B_list: List[torch.Tensor] = []
    g_match_list: List[torch.Tensor] = []
    slot_occ_list: List[torch.Tensor] = []
    slot_wr_list: List[torch.Tensor] = []
    b_raw_list: List[torch.Tensor] = []

    S_write_t = S_write.t()
    tail_1 = tail_mask.view(1, 1, n_offs)
    e0_1 = e0_off.view(1, n_offs)
    e0_b = e0_1.expand(B, n_offs)
    I_off = torch.eye(n_offs, device=device, dtype=torch.float32).view(1, n_offs, 1, n_offs)

    for t in range(T):
        u_t = u_seq[:, t, :]
        if not aw_any_t[t]:
            # Fast frozen-B_mat path (bit-exact with aw_t == 0.0: zero write/flush/fork/norm ops!)
            g_t = torch.bmm(B_mat.transpose(1, 2), u_t.unsqueeze(-1)).squeeze(-1)
            g_match_list.append(g_t)
            slot_occ_list.append(s_occ_cur)
            b_raw_list.append(zero_b1)
            B_list.append(B_mat)
            slot_wr_list.append(zero_bs)
            prev_b = zero_b1
            dup_active = zero_b1
            cand_mask = zero_bs
            continue

        id_t = id_seq[:, t, :]
        c_t = cont_seq[:, t, :]
        aw_t = aw_seq[:, t, :]

        # --- Branchless GPU flush of shorter prefix if previous dup span ended (`c_t == 0`) without an exact-length slot! ---
        end_dup = dup_active * (1.0 - c_t)  # [B, 1]
        occ_4 = torch.sqrt(B_mat.view(B, d_u, n_slots, n_offs).pow(2).sum(dim=1) + 1e-12)  # [B, S, 4]
        next_off_prev = torch.cat([torch.zeros((B, 1), device=device), off_prev[:, :-1]], dim=-1)
        next_occ_slot = (occ_4 * next_off_prev.unsqueeze(1)).sum(dim=-1)  # [B, S]
        exact_len_exists = ((cand_mask * (next_occ_slot < 0.35).to(torch.float32)).sum(dim=-1, keepdim=True) > 0.5).to(torch.float32)
        need_flush = end_dup * (1.0 - exact_len_exists) * (dup_b > 0.25).to(torch.float32) * aw_t  # [B, 1]
        s_occ_f = occ_4[:, :, 0]
        uncl_f = (s_occ_f < claim_thresh).to(torch.float32)
        free_f = (uncl_f * slot_range + (1.0 - uncl_f) * (float(n_slots) + s_occ_f)).argmin(dim=-1)
        sl_f = F.one_hot(free_f, n_slots).to(torch.float32)  # [B, S]
        sl_tail_f = (sl_f.unsqueeze(-1) * tail_1).reshape(B, d_r)
        B_mat = B_mat * (1.0 - (need_flush * sl_tail_f).unsqueeze(1))
        pref_m = torch.flip(torch.cumsum(torch.flip(off_prev, dims=[1]), dim=1), dims=[1]).clamp(0.0, 1.0)  # [B, 4]
        # Vectorized prefix write across all 4 offsets in one matmul (ZERO inner Python loop, ZERO .item() sync!):
        w_pref = (need_flush * dup_b) * pref_m  # [B, 4]
        sl_mask_f = (sl_f.unsqueeze(-1) * (need_flush * pref_m).unsqueeze(1)).reshape(B, d_r)
        rf_mat = (sl_f.view(B, 1, n_slots, 1) * I_off * w_pref.view(B, n_offs, 1, 1)).reshape(B, n_offs, d_r)
        B_mat = B_mat * (1.0 - sl_mask_f.unsqueeze(1)) + torch.bmm(u_buf.transpose(1, 2), rf_mat)
        dup_active = dup_active * c_t * aw_t
        cand_mask = cand_mask * c_t * aw_t

        # --- Standard causal match & write gate at token t ---
        g_t = torch.bmm(B_mat.transpose(1, 2), u_t.unsqueeze(-1)).squeeze(-1)  # [B, d_r]
        occ_all_t = torch.sqrt(B_mat.view(B, d_u, n_slots, n_offs).pow(2).sum(dim=1) + 1e-12)  # [B, S, 4]
        s_occ = occ_all_t[:, :, 0]                                             # [B, S]
        g_match_list.append(g_t)
        slot_occ_list.append(s_occ.clamp(0.0, 1.5))

        rec_in = torch.cat([g_t, s_occ.clamp(0.0, 1.5), c_t, prev_b], dim=-1)
        b_logit = w_h_seq[:, t, :] + F.linear(rec_in, W_w_rec)
        b_raw = torch.sigmoid(b_logit) * id_t * aw_t
        b_raw_list.append(b_raw)
        b_new = b_raw * torch.sigmoid(10.0 * (b_raw - 0.25))

        # Exact normalized cosine match per (slot, off) against u_t!
        g_4 = g_t.view(B, n_slots, n_offs)
        cos_4 = g_4 / (occ_all_t + 0.05)  # ~0.95 for exact match regardless of b_eff!
        occ_valid_4 = (occ_all_t > 0.20).to(torch.float32)

        off_shift = torch.matmul(off_prev, S_write_t)
        off_cur = (1.0 - c_t) * e0_b + c_t * off_shift  # [B, 4]

        # Match mask at current offset across all slots: [B, S]
        cos_at_off = (cos_4 * off_cur.unsqueeze(1)).sum(dim=-1)
        val_at_off = (occ_valid_4 * off_cur.unsqueeze(1)).sum(dim=-1)
        match_here = ((cos_at_off > 0.72) & (val_at_off > 0.5)).to(torch.float32)  # [B, S]

        # Update candidate mask & check whether we are deduplicating or must write/fork!
        cand_fresh = match_here                                  # if c_t == 0
        cand_cont = cand_mask * match_here                       # if c_t == 1 and dup_active == 1
        new_cand = ((1.0 - c_t) * cand_fresh + c_t * (dup_active * cand_cont)) * aw_t
        has_cand = (new_cand.sum(dim=-1, keepdim=True) > 0.5).to(torch.float32)

        # Case A: Fresh start (c_t == 0) that matches an existing slot -> enter dup_active (no write!)
        enter_dup = (1.0 - c_t) * has_cand * (b_new > 0.20).to(torch.float32) * aw_t
        # Case B: Continuing dup (c_t == 1 & dup_active == 1) that STILL matches -> stay dup_active (no write!)
        stay_dup = c_t * dup_active * has_cand * aw_t
        # Case C: Continuing dup (c_t == 1 & dup_active == 1) that MISMATCHED (`xdot` after `x`!) -> FORK new slot!
        fork_dup = c_t * dup_active * (1.0 - has_cand) * aw_t

        next_dup_active = (enter_dup + stay_dup).clamp(0.0, 1.0)
        next_dup_b = (1.0 - c_t) * b_new + c_t * dup_b

        # Update tiny 4-subword ring buffer `u_buf` cleanly (non-inplace via masked replace)
        u_buf_cleared = u_buf * c_t.unsqueeze(-1)
        u_buf = u_buf_cleared * (1.0 - off_cur.unsqueeze(-1)) + u_t.unsqueeze(1) * off_cur.unsqueeze(-1)

        # Allocate first unclaimed slot when needed (fresh non-dup OR fork_dup!)
        unclaimed = (s_occ < claim_thresh).to(torch.float32)
        score = unclaimed * slot_range + (1.0 - unclaimed) * (float(n_slots) + s_occ)
        free_idx = score.argmin(dim=-1)
        slot_free = F.one_hot(free_idx, n_slots).to(torch.float32)

        # Branchless GPU fork: if forking a longer prefix (`xdot` after `x`), write saved prefix subwords 0..k-1 into `slot_free`!
        sl_tail_k = (slot_free.unsqueeze(-1) * tail_1).reshape(B, d_r)
        B_mat = B_mat * (1.0 - (fork_dup * sl_tail_k).unsqueeze(1))
        before_m = torch.cat([off_cur[:, 1:], torch.zeros((B, 1), device=device)], dim=-1)
        pref_before = torch.flip(torch.cumsum(torch.flip(before_m, dims=[1]), dim=1), dims=[1]).clamp(0.0, 1.0)
        sl_mask_k = (slot_free.unsqueeze(-1) * (fork_dup * pref_before).unsqueeze(1)).reshape(B, d_r)
        w_pref_k = (fork_dup * dup_b) * pref_before  # [B, 4]
        rk_mat = (slot_free.view(B, 1, n_slots, 1) * I_off * w_pref_k.view(B, n_offs, 1, 1)).reshape(B, n_offs, d_r)
        B_mat = B_mat * (1.0 - sl_mask_k.unsqueeze(1)) + torch.bmm(u_buf.transpose(1, 2), rk_mat)

        # Select active slot & write strength for current token t:
        use_free = ((1.0 - c_t) * (1.0 - enter_dup) + fork_dup).clamp(0.0, 1.0)
        slot_cur = use_free * slot_free + (1.0 - use_free) * slot_prev
        b_write_raw = ((1.0 - c_t) * b_new + c_t * (fork_dup * dup_b + (1.0 - fork_dup) * prev_b)) * aw_t
        b_eff = b_write_raw * (1.0 - next_dup_active)

        # Clear tail ONLY on fresh non-dup write (`c_t == 0` and `b_eff > 0.25`)
        clear_w = (1.0 - c_t) * torch.sigmoid(16.0 * (b_eff - 0.25)) * aw_t
        slot_tail = (slot_cur.unsqueeze(-1) * tail_1).reshape(B, d_r)
        B_mat = B_mat * (1.0 - (clear_w * slot_tail).clamp(0.0, 1.0).unsqueeze(1))

        r_t = (slot_cur.unsqueeze(-1) * off_cur.unsqueeze(1)).reshape(B, d_r)
        Br = torch.bmm(B_mat, r_t.unsqueeze(-1)).squeeze(-1)
        B_mat = B_mat + (b_eff * (u_t - Br)).unsqueeze(-1) * r_t.unsqueeze(1)

        # Post-write slot identity tag (for single-occurrence OR deduped tokens!)
        dup_slot_tag = new_cand / new_cand.sum(dim=-1, keepdim=True).clamp_min(1.0)
        slot_tag = (1.0 - next_dup_active) * (slot_cur * b_eff) + next_dup_active * dup_slot_tag

        B_list.append(B_mat)
        slot_wr_list.append(slot_tag)
        s_occ_cur = torch.sqrt(B_mat.view(B, d_u, n_slots, n_offs)[:, :, :, 0].pow(2).sum(dim=1) + 1e-12).clamp(0.0, 1.5)
        slot_prev = slot_cur
        off_prev = off_cur
        prev_b = b_eff
        cand_mask = new_cand
        dup_active = next_dup_active
        dup_b = next_dup_b

    return (
        torch.stack(B_list, dim=1),
        torch.stack(g_match_list, dim=1),
        torch.stack(slot_occ_list, dim=1),
        torch.stack(slot_wr_list, dim=1),
        torch.stack(b_raw_list, dim=1),
    )


@torch.jit.script
def _bspan_read_cursor_jit(
    slot_pred_all: torch.Tensor,  # [B, T, n_slots]
    copy_p_all: torch.Tensor,     # [B, T, 1]
    want_sp_all: torch.Tensor,    # [B, T, 1]
    id_seq: torch.Tensor,         # [B, T, 1]
    occ_all: torch.Tensor,        # [B, T, n_slots, n_offs] (tiny precomputed norms!)
    S_read_next: torch.Tensor,    # [n_offs, n_offs]
    e0_off: torch.Tensor,         # [n_offs]
    is_training: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """JIT-compiled scale-invariant relative-occupancy stateful read cursor (ZERO `d_u` ops inside loop!)."""
    B = slot_pred_all.size(0)
    T = slot_pred_all.size(1)
    n_slots = slot_pred_all.size(2)
    n_offs = e0_off.size(0)
    device = slot_pred_all.device

    rd_slot_prev = torch.zeros((B, n_slots), device=device, dtype=torch.float32)
    rd_slot_prev[:, 0] = 1.0
    rd_off_prev = e0_off.view(1, n_offs).expand(B, n_offs).clone()
    rd_cont_prev = torch.zeros((B, 1), device=device, dtype=torch.float32)

    slot_eff_l: List[torch.Tensor] = []
    off_eff_l: List[torch.Tensor] = []
    copy_p_eff_l: List[torch.Tensor] = []
    wsp_eff_l: List[torch.Tensor] = []
    in_cont_l: List[torch.Tensor] = []

    S_rn_t = S_read_next.t()
    e0_1 = e0_off.view(1, n_offs)

    for t in range(T):
        in_cont = rd_cont_prev * id_seq[:, t, :]
        slot_eff = (1.0 - in_cont) * slot_pred_all[:, t, :] + in_cont * rd_slot_prev
        off_eff = (1.0 - in_cont) * e0_1 + in_cont * rd_off_prev
        copy_p_eff = (1.0 - in_cont) * copy_p_all[:, t, :] + in_cont
        wsp_eff = (1.0 - in_cont) * want_sp_all[:, t, :] + in_cont * (-1.0)

        slot_eff_l.append(slot_eff)
        off_eff_l.append(off_eff)
        copy_p_eff_l.append(copy_p_eff)
        wsp_eff_l.append(wsp_eff)
        in_cont_l.append(in_cont)

        # Scale-invariant relative occupancy: occ_slot[k] = sum_s slot_eff[s] * occ_all[t, s, k]
        occ_slot = torch.bmm(slot_eff.unsqueeze(1), occ_all[:, t, :, :]).squeeze(1)  # [B, n_offs]
        off_next = torch.matmul(off_eff, S_rn_t)                                     # [B, n_offs]
        occ_0 = occ_slot[:, 0:1]                                                     # [B, 1]
        occ_next = (occ_slot * off_next).sum(dim=-1, keepdim=True)                   # [B, 1]
        # Scale-invariant ratio: ~1.0 when next subword exists regardless of b_eff, ~0.0 when span ended!
        occ_ratio = occ_next / (occ_0 + 0.05)
        if is_training:
            has_more = torch.sigmoid(10.0 * (occ_ratio - 0.5)) * torch.sigmoid(12.0 * (occ_0 - 0.10))
            rd_cont_prev = copy_p_eff * has_more
        else:
            has_more = ((occ_ratio > 0.5) & (occ_0 > 0.10)).to(torch.float32)
            copy_fire = (copy_p_eff > 0.35).to(torch.float32)
            rd_cont_prev = copy_fire * has_more

        rd_slot_prev = slot_eff
        rd_off_prev = off_next

    return (
        torch.stack(slot_eff_l, dim=1),
        torch.stack(off_eff_l, dim=1),
        torch.stack(copy_p_eff_l, dim=1),
        torch.stack(wsp_eff_l, dim=1),
        torch.stack(in_cont_l, dim=1),
    )


class O1SpanDetBinding(nn.Module):
    """Fixed `32 KB` (`128 x 64` FP32 = `16 slots x 4 subword offsets`) `O(1)` Multi-Token Binding Memory (`B_span_det`):
      - ZERO `Sigma` mask at inference!
      - Universal 2-token continuation cue `is_cont[t] = is_id[t-1] & (~has_sp[t]) & is_id[t]` (`0/949` false merges).
      - Pure whitespace-invariant lexical unit codes `U_lex` (`[8192, 128]`) + learned 1-scalar `want_sp * sp_sign`
        at readout (so `"kap"` after `*` and `" kap"` after `=` bind & match at `1.000` identically!).
      - Collision-free first-unclaimed-slot allocation (`16` slots x `4` offsets = `32.0 KB`): prevents ALL variable
        collisions (including prefix-shared `x/xdot/xdd`, `w/wdot/wdd/w_vec`) while `write_gate` filters out prose!
      - JIT-compiled write scan + vectorized scale-invariant relative-occupancy read cursor (`occ_next / (occ_0 + 0.05) > 0.5`),
        locking multi-token continuations (`0->1->2->3->STOP`) with `(1 - in_cont)` base-prior attenuation!
      - Keeps `backbone.readout` TIED to `backbone.embed`!
    """

    def __init__(
        self,
        backbone: SpinorV4FinalM3d,
        vocab_strings: List[str],
        d_u: int = 128,
        n_slots: int = 16,
        n_offs: int = 4,
        code_seed: int = 15371,
    ):
        super().__init__()
        self.backbone = backbone
        self.vocab_size = backbone.vocab_size
        self.d_model = backbone.d_model
        self.width_mult = backbone.width_mult
        self.d_u = int(d_u)
        self.n_slots = int(n_slots)
        self.n_offs = int(n_offs)
        self.d_r = self.n_slots * self.n_offs  # 64 -> 128 * 64 * 4 = 32,768 bytes = 32.0 KB!
        self.state_bytes = int(self.d_u * self.d_r * 4)
        self.claim_thresh = 0.35

        # 1. Fixed full-vocab whitespace-invariant lexical unit codes U_lex in R^{8192 x 128} + universal BPE flags
        gen = torch.Generator(device="cpu").manual_seed(code_seed)
        lex_cache: Dict[str, torch.Tensor] = {}
        rows_u: List[torch.Tensor] = []
        is_id_list, has_sp_list = build_vocab_id_and_space_flags(vocab_strings)
        for s_tok in vocab_strings:
            key = s_tok.lstrip(" \u0120")
            if not key:
                key = s_tok
            if key not in lex_cache:
                lex_cache[key] = F.normalize(torch.randn(self.d_u, generator=gen, dtype=torch.float32), dim=0)
            rows_u.append(lex_cache[key])
        self.register_buffer("U_lex", torch.stack(rows_u, dim=0))                            # [8192, 128]
        self.register_buffer("is_id_tok", torch.tensor(is_id_list, dtype=torch.float32))     # [8192]
        self.register_buffer("has_sp_tok", torch.tensor(has_sp_list, dtype=torch.float32))   # [8192]
        self.register_buffer("sp_sign_tok", torch.tensor([1.0 if h > 0.5 else -1.0 for h in has_sp_list], dtype=torch.float32))

        S_write = torch.zeros((self.n_offs, self.n_offs), dtype=torch.float32)
        S_read_next = torch.zeros((self.n_offs, self.n_offs), dtype=torch.float32)
        for k in range(self.n_offs - 1):
            S_write[k + 1, k] = 1.0
            S_read_next[k + 1, k] = 1.0
        S_write[self.n_offs - 1, self.n_offs - 1] = 1.0
        self.register_buffer("S_write", S_write)
        self.register_buffer("S_read_next", S_read_next)
        e0 = torch.zeros(self.n_offs, dtype=torch.float32)
        e0[0] = 1.0
        self.register_buffer("e0_off", e0)
        tail_mask = torch.tensor([0.0] + [1.0] * (self.n_offs - 1), dtype=torch.float32)
        self.register_buffer("tail_mask", tail_mask)

        # 2. Lightweight write gate & stateful-read controller (preserves warm-started `backbone.embed`!)
        self.mid_norm = RMSNorm(self.d_model)
        self.top_norm = RMSNorm(self.d_model)
        # Write gate: [h_mid (384), g_match (64), slot_occ (16), is_cont (1), prev_b (1)] -> b_logit (1)
        self.write_proj = nn.Linear(self.d_model + self.d_r + self.n_slots + 2, 1, bias=True)
        # Offset-invariant 16D slot identity injector into Blocks 2..3
        self.match_inject = nn.Linear(self.n_slots, self.d_model, bias=False)
        # Read: [h_top (384), g_slot (16), slot_occ (16)] -> [slot_q (16), copy_prob (1), copy_amp (1), want_sp (1)]
        self.read_proj = nn.Linear(self.d_model + 2 * self.n_slots, self.n_slots + 3, bias=True)

        with torch.no_grad():
            nn.init.normal_(self.write_proj.weight, std=0.02)
            self.write_proj.bias.fill_(-0.2)
            nn.init.normal_(self.match_inject.weight, std=0.03)
            nn.init.normal_(self.read_proj.weight, std=0.02)
            nn.init.zeros_(self.read_proj.bias)
            self.read_proj.bias[self.n_slots].fill_(-2.0)       # selective copy_prob start
            self.read_proj.bias[self.n_slots + 1].fill_(0.5)    # smooth initial amp
            self.read_proj.bias[self.n_slots + 2].fill_(0.0)    # neutral space preference

    def forward(
        self,
        tokens: torch.Tensor,
        K_top: int = 1,
        sym_drop_mask: Optional[torch.Tensor] = None,
        sym_tgt_drop_mask: Optional[torch.Tensor] = None,
        allow_write_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        B, T = tokens.shape
        device = tokens.device
        bb = self.backbone
        mid_idx = max(1, bb.n_layers // 2)

        # 1. Warm-start-preserving Random Token-Embedding Substitution on variable slots during training!
        h_emb = bb.embed(tokens)
        if self.training and sym_drop_mask is not None:
            drop = (sym_drop_mask.unsqueeze(-1) > 0.5)
            if drop.any():
                perm = torch.randperm(self.vocab_size, device=device)
                h_sub = bb.embed(perm[tokens]).detach()
                h_emb = torch.where(drop, h_sub, h_emb)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            s0 = normalize_s2(h_emb.reshape(B, T, bb.n_heads, 3).float())

        # 2. Lower half (Blocks 0..1)
        s = s0
        p = torch.ones((B, T, bb.n_heads, 1), device=device, dtype=torch.float32)
        m = s0
        for idx in range(mid_idx):
            s, p, m = bb.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=bb.wy_mode)
        h_mid = self.mid_norm(m.reshape(B, T, self.d_model)).float()

        # 3. JIT-compiled Collision-Free 32 KB Write Scan with Universal 2-Token Continuation Rule + v2 Write-Freeze!
        with torch.amp.autocast(device_type=device.type, enabled=False):
            u_seq = F.embedding(tokens, self.U_lex)                                 # [B, T, 128]
            id_seq = F.embedding(tokens, self.is_id_tok.unsqueeze(-1))              # [B, T, 1]
            cont_seq = compute_universal_2tok_is_cont(tokens, self.is_id_tok, self.has_sp_tok).unsqueeze(-1)
            if allow_write_mask is None:
                aw_seq = torch.ones((B, T, 1), device=device, dtype=torch.float32)
                aw_any_t = [True] * T
            else:
                aw_seq = allow_write_mask.unsqueeze(-1).to(device=device, dtype=torch.float32)
                aw_any_t = (allow_write_mask.max(dim=0).values > 0.5).cpu().tolist()

            W_w_h = self.write_proj.weight[:, : self.d_model]
            W_w_rec = self.write_proj.weight[:, self.d_model :]
            w_h_seq = F.linear(h_mid, W_w_h, self.write_proj.bias)                  # [B, T, 1]

            B_hist, g_match_seq, slot_occ_seq, slot_wr_seq, b_raw_seq = _bspan_write_scan_jit(
                u_seq, id_seq, cont_seq, w_h_seq, aw_seq, aw_any_t, W_w_rec,
                self.S_write, self.e0_off, self.tail_mask,
                self.n_slots, self.n_offs, self.claim_thresh,
            )
            write_sparse_pen = b_raw_seq.sum() / aw_seq.sum().clamp_min(1.0)

            # Offset-invariant 16D slot identity INCLUDING post-write tag so single-occurrence variables tag Blocks 2..3!
            g_slot_pre = g_match_seq.view(B, T, self.n_slots, self.n_offs).max(dim=-1).values
            g_slot_seq = torch.maximum(g_slot_pre, slot_wr_seq)  # [B, T, 16]

            # Orthogonal slot-read query rows regularizer
            W_rd = F.normalize(self.read_proj.weight[: self.n_slots, : self.d_model], dim=-1, eps=1e-6)
            orth_pen = (W_rd @ W_rd.t() - torch.eye(self.n_slots, device=device)).pow(2).mean()

            role_field = self.match_inject(g_slot_seq).reshape(B, T, bb.n_heads, 3)
            s = normalize_s2(s + 0.5 * torch.tanh(role_field))
            m = p * s

        # 4. Upper half (Blocks 2..3, Block 3 = TiedHopfieldFFN!)
        for idx in range(mid_idx, bb.n_layers - 1):
            s, p, m = bb.blocks[idx](s, p, m, s, s0, wy_mode=bb.wy_mode)
        ha_top = s
        for _tick in range(max(1, int(K_top))):
            s, p, m = bb.blocks[-1](s, p, m, ha_top, s0, wy_mode=bb.wy_mode)

        # 5. Vectorized Scale-Invariant Relative-Occupancy Read Cursor!
        logits_base = bb._readout_from_m(m).float()
        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_top = self.top_norm(m.reshape(B, T, self.d_model)).float()
            rd_all = self.read_proj(torch.cat([h_top, g_slot_seq, slot_occ_seq], dim=-1))
            slot_pred_all = F.softmax(rd_all[..., : self.n_slots] * 2.5, dim=-1)             # [B, T, 16]
            copy_p_all = torch.sigmoid(rd_all[..., self.n_slots : self.n_slots + 1])         # [B, T, 1]
            copy_amp_all = F.softplus(rd_all[..., self.n_slots + 1 : self.n_slots + 2]) * 6.0 + 4.0
            want_sp_all = torch.tanh(rd_all[..., self.n_slots + 2 : self.n_slots + 3])       # [B, T, 1]

            B_4d = B_hist.view(B, T, self.d_u, self.n_slots, self.n_offs)
            occ_all = B_4d.norm(dim=2)                                                       # [B, T, 16, 4]

            slot_eff_seq, off_eff_seq, copy_p_eff_seq, wsp_eff_seq, in_cont_seq = _bspan_read_cursor_jit(
                slot_pred_all, copy_p_all, want_sp_all, id_seq, occ_all,
                self.S_read_next, self.e0_off, bool(self.training),
            )
            # Single vectorized retrieval OUTSIDE the loop!
            r_eff_seq = (slot_eff_seq.unsqueeze(-1) * off_eff_seq.unsqueeze(2)).reshape(B, T, self.d_r)  # [B, T, 64]
            v_ret_seq = torch.einsum("btur,btr->btu", B_hist, r_eff_seq)                                  # [B, T, 128]
            c_eff_seq = copy_p_eff_seq * copy_amp_all

            lex_sim = torch.matmul(v_ret_seq, self.U_lex.t())                                             # [B, T, 8192]
            copy_logits = c_eff_seq * (lex_sim + 0.15 * wsp_eff_seq * self.sp_sign_tok.view(1, 1, -1))

            base_var_pen = torch.tensor(0.0, device=device)
            if self.training and sym_tgt_drop_mask is not None:
                tm = (sym_tgt_drop_mask > 0.5).unsqueeze(-1)
                base_eff = (1.0 - in_cont_seq) * logits_base
                logits = torch.where(tm, base_eff.detach() + copy_logits, base_eff + copy_logits)
                if tm.any():
                    base_var_pen = (logits_base * tm.float()).pow(2).sum() / (tm.float().sum() * self.vocab_size + 1e-6)
            else:
                logits = (1.0 - in_cont_seq) * logits_base + copy_logits

        return {
            "logits": logits,
            "copy_gate_mean": float(c_eff_seq.mean().item()),
            "base_var_pen": base_var_pen,
            "orth_pen": orth_pen,
            "write_sparse_pen": write_sparse_pen,
        }

    @torch.no_grad()
    def init_eval_bspan_cache(
        self,
        tokens: torch.Tensor,
        allow_write_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Prefill exact causal `B_span` state on `tokens` `[B, T]` (no padding!), returning `(last_logits, cache)`
        so subsequent autoregressive tokens advance `B_span` in `O(1)` (`~25x` faster eval with `< 1e-5` parity!).
        Supports `allow_write_mask` (`[B, T]`, 1=allow writes on prompt/`<RES_SYMPY>`, 0=freeze during model output).
        """
        B, T = tokens.shape
        device = tokens.device
        bb = self.backbone
        mid_idx = max(1, bb.n_layers // 2)

        h_emb = bb.embed(tokens)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            s0 = normalize_s2(h_emb.reshape(B, T, bb.n_heads, 3).float())
        s = s0
        p = torch.ones((B, T, bb.n_heads, 1), device=device, dtype=torch.float32)
        m = s0
        for idx in range(mid_idx):
            s, p, m = bb.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=bb.wy_mode)
        h_mid = self.mid_norm(m.reshape(B, T, self.d_model)).float()

        with torch.amp.autocast(device_type=device.type, enabled=False):
            u_seq = F.embedding(tokens, self.U_lex)
            id_seq = F.embedding(tokens, self.is_id_tok.unsqueeze(-1))
            cont_seq = compute_universal_2tok_is_cont(tokens, self.is_id_tok, self.has_sp_tok).unsqueeze(-1)
            if allow_write_mask is None:
                aw_seq = None
                aw_any_t = [True] * T
            else:
                aw_seq = allow_write_mask.unsqueeze(-1).to(device=device, dtype=torch.float32)
                aw_any_t = (allow_write_mask.max(dim=0).values > 0.5).cpu().tolist()
            W_w_h = self.write_proj.weight[:, : self.d_model]
            W_w_rec = self.write_proj.weight[:, self.d_model :]
            w_h_seq = F.linear(h_mid, W_w_h, self.write_proj.bias)

            # Exact trie-deduplicated single-step write helper shared between init & step cache (100% parity with JIT scan!)
            B_mat = torch.zeros((B, self.d_u, self.d_r), device=device, dtype=torch.float32)
            slot_prev = torch.zeros((B, self.n_slots), device=device, dtype=torch.float32)
            slot_prev[:, 0] = 1.0
            off_prev = self.e0_off.view(1, self.n_offs).expand(B, self.n_offs).clone()
            prev_b = torch.zeros((B, 1), device=device, dtype=torch.float32)
            cand_mask = torch.zeros((B, self.n_slots), device=device, dtype=torch.float32)
            dup_active = torch.zeros((B, 1), device=device, dtype=torch.float32)
            dup_b = torch.zeros((B, 1), device=device, dtype=torch.float32)
            u_buf = torch.zeros((B, self.n_offs, self.d_u), device=device, dtype=torch.float32)
            s_occ_post = torch.full((B, self.n_slots), 1e-6, device=device, dtype=torch.float32)
            occ_post = torch.zeros((B, self.n_slots, self.n_offs), device=device, dtype=torch.float32)

            st_w = {
                "B_mat": B_mat, "slot_prev": slot_prev, "off_prev": off_prev, "prev_b": prev_b,
                "cand_mask": cand_mask, "dup_active": dup_active, "dup_b": dup_b, "u_buf": u_buf,
                "s_occ_post": s_occ_post, "occ_post": occ_post,
            }
            g_slot_l, s_occ_l, occ_all_l = [], [], []
            for t in range(T):
                aw_t = None if aw_seq is None else aw_seq[:, t, :]
                g_slot_t, s_occ_t, occ_t, st_w = self._write_one_step_eval(
                    u_seq[:, t, :], id_seq[:, t, :], cont_seq[:, t, :], w_h_seq[:, t, :], W_w_rec, st_w,
                    allow_write=aw_any_t[t], allow_write_t=aw_t,
                )
                g_slot_l.append(g_slot_t)
                s_occ_l.append(s_occ_t)
                occ_all_l.append(occ_t)
            B_mat = st_w["B_mat"]

            g_slot_seq = torch.stack(g_slot_l, dim=1)
            slot_occ_seq = torch.stack(s_occ_l, dim=1)
            occ_all = torch.stack(occ_all_l, dim=1)
            role_field = self.match_inject(g_slot_seq).reshape(B, T, bb.n_heads, 3)
            s = normalize_s2(s + 0.5 * torch.tanh(role_field))
            m = p * s

        for idx in range(mid_idx, bb.n_layers - 1):
            s, p, m = bb.blocks[idx](s, p, m, s, s0, wy_mode=bb.wy_mode)
        s, p, m = bb.blocks[-1](s, p, m, s, s0, wy_mode=bb.wy_mode)

        logits_base_last = bb._readout_from_m(m[:, -1:, :]).float().squeeze(1)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_top = self.top_norm(m.reshape(B, T, self.d_model)).float()
            rd_all = self.read_proj(torch.cat([h_top, g_slot_seq, slot_occ_seq], dim=-1))
            slot_pred_all = F.softmax(rd_all[..., : self.n_slots] * 2.5, dim=-1)
            copy_p_all = torch.sigmoid(rd_all[..., self.n_slots : self.n_slots + 1])
            copy_amp_all = F.softplus(rd_all[..., self.n_slots + 1 : self.n_slots + 2]) * 6.0 + 4.0
            want_sp_all = torch.tanh(rd_all[..., self.n_slots + 2 : self.n_slots + 3])

            rd_slot_prev = torch.zeros((B, self.n_slots), device=device, dtype=torch.float32)
            rd_slot_prev[:, 0] = 1.0
            rd_off_prev = self.e0_off.view(1, self.n_offs).expand(B, self.n_offs).clone()
            rd_cont_prev = torch.zeros((B, 1), device=device, dtype=torch.float32)
            for t in range(T):
                in_cont = rd_cont_prev * id_seq[:, t, :]
                slot_eff = (1.0 - in_cont) * slot_pred_all[:, t, :] + in_cont * rd_slot_prev
                off_eff = (1.0 - in_cont) * self.e0_off.view(1, self.n_offs) + in_cont * rd_off_prev
                copy_p_eff = (1.0 - in_cont) * copy_p_all[:, t, :] + in_cont
                wsp_eff = (1.0 - in_cont) * want_sp_all[:, t, :] + in_cont * (-1.0)
                occ_slot = torch.bmm(slot_eff.unsqueeze(1), occ_all[:, t, :, :]).squeeze(1)
                off_next = torch.matmul(off_eff, self.S_read_next.t())
                occ_0 = occ_slot[:, 0:1]
                occ_next = (occ_slot * off_next).sum(dim=-1, keepdim=True)
                has_more = ((occ_next / (occ_0 + 0.05) > 0.5) & (occ_0 > 0.10)).to(torch.float32)
                copy_fire = (copy_p_eff > 0.35).to(torch.float32)
                rd_cont_prev = copy_fire * has_more
                rd_slot_prev, rd_off_prev = slot_eff, off_next

            r_last = (slot_eff.unsqueeze(-1) * off_eff.unsqueeze(1)).reshape(B, self.d_r)
            v_ret = torch.bmm(B_mat, r_last.unsqueeze(-1)).squeeze(-1)
            c_eff = copy_p_eff * copy_amp_all[:, -1, :]
            lex_sim = torch.matmul(v_ret, self.U_lex.t())
            copy_lg = c_eff * (lex_sim + 0.15 * wsp_eff * self.sp_sign_tok.view(1, -1))
            logits_last = (1.0 - in_cont) * logits_base_last + copy_lg

        cache = {
            "st_w": st_w, "g_slot_hist": g_slot_seq,
            "rd_slot_prev": rd_slot_prev, "rd_off_prev": rd_off_prev,
            "rd_cont_prev": rd_cont_prev, "last_id": id_seq[:, -1, :],
        }
        return logits_last, cache

    @torch.no_grad()
    def _write_one_step_eval(
        self,
        u_t: torch.Tensor,
        id_t: torch.Tensor,
        c_t: torch.Tensor,
        w_h_t: torch.Tensor,
        W_w_rec: torch.Tensor,
        st: Dict[str, torch.Tensor],
        allow_write: bool = True,
        allow_write_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Exact single-token mirror of `_bspan_write_scan_jit` for `O(1)` eval cache parity (with v2 write-freeze!)."""
        B = u_t.size(0)
        device = u_t.device
        n_slots, n_offs, d_u, d_r = self.n_slots, self.n_offs, self.d_u, self.d_r
        B_mat = st["B_mat"]

        if not allow_write:
            g_t = torch.bmm(B_mat.transpose(1, 2), u_t.unsqueeze(-1)).squeeze(-1)
            g_slot_new = g_t.view(B, n_slots, n_offs).max(dim=-1).values
            st_new = {
                "B_mat": B_mat,
                "slot_prev": st["slot_prev"],
                "off_prev": st["off_prev"],
                "prev_b": torch.zeros((B, 1), device=device, dtype=torch.float32),
                "cand_mask": torch.zeros((B, n_slots), device=device, dtype=torch.float32),
                "dup_active": torch.zeros((B, 1), device=device, dtype=torch.float32),
                "dup_b": st["dup_b"],
                "u_buf": st["u_buf"],
                "s_occ_post": st["s_occ_post"],
                "occ_post": st["occ_post"],
            }
            return g_slot_new, st["s_occ_post"], st["occ_post"], st_new

        aw_t = torch.ones((B, 1), device=device, dtype=torch.float32) if allow_write_t is None else allow_write_t
        slot_prev, off_prev, prev_b = st["slot_prev"], st["off_prev"], st["prev_b"]
        cand_mask, dup_active, dup_b, u_buf = st["cand_mask"], st["dup_active"], st["dup_b"], st["u_buf"]
        slot_range = torch.arange(n_slots, device=device, dtype=torch.float32).view(1, n_slots)
        tail_1 = self.tail_mask.view(1, 1, n_offs)
        e0_b = self.e0_off.view(1, n_offs).expand(B, n_offs)
        I_off = torch.eye(n_offs, device=device, dtype=torch.float32).view(1, n_offs, 1, n_offs)

        end_dup = dup_active * (1.0 - c_t)
        occ_4 = torch.sqrt(B_mat.view(B, d_u, n_slots, n_offs).pow(2).sum(dim=1) + 1e-12)
        next_off_prev = torch.cat([torch.zeros((B, 1), device=device), off_prev[:, :-1]], dim=-1)
        next_occ_slot = (occ_4 * next_off_prev.unsqueeze(1)).sum(dim=-1)
        exact_len_exists = ((cand_mask * (next_occ_slot < 0.35).to(torch.float32)).sum(dim=-1, keepdim=True) > 0.5).to(torch.float32)
        need_flush = end_dup * (1.0 - exact_len_exists) * (dup_b > 0.25).to(torch.float32) * aw_t
        s_occ_f = occ_4[:, :, 0]
        uncl_f = (s_occ_f < self.claim_thresh).to(torch.float32)
        free_f = (uncl_f * slot_range + (1.0 - uncl_f) * (float(n_slots) + s_occ_f)).argmin(dim=-1)
        sl_f = F.one_hot(free_f, n_slots).to(torch.float32)
        sl_tail_f = (sl_f.unsqueeze(-1) * tail_1).reshape(B, d_r)
        B_mat = B_mat * (1.0 - (need_flush * sl_tail_f).unsqueeze(1))
        pref_m = torch.flip(torch.cumsum(torch.flip(off_prev, dims=[1]), dim=1), dims=[1]).clamp(0.0, 1.0)
        w_pref = (need_flush * dup_b) * pref_m
        sl_mask_f = (sl_f.unsqueeze(-1) * (need_flush * pref_m).unsqueeze(1)).reshape(B, d_r)
        rf_mat = (sl_f.view(B, 1, n_slots, 1) * I_off * w_pref.view(B, n_offs, 1, 1)).reshape(B, n_offs, d_r)
        B_mat = B_mat * (1.0 - sl_mask_f.unsqueeze(1)) + torch.bmm(u_buf.transpose(1, 2), rf_mat)
        dup_active = dup_active * c_t * aw_t
        cand_mask = cand_mask * c_t * aw_t

        g_t = torch.bmm(B_mat.transpose(1, 2), u_t.unsqueeze(-1)).squeeze(-1)
        occ_all_t = torch.sqrt(B_mat.view(B, d_u, n_slots, n_offs).pow(2).sum(dim=1) + 1e-12)
        s_occ = occ_all_t[:, :, 0]
        rec_in = torch.cat([g_t, s_occ.clamp(0.0, 1.5), c_t, prev_b], dim=-1)
        b_raw = torch.sigmoid(w_h_t + F.linear(rec_in, W_w_rec)) * id_t * aw_t
        b_new = b_raw * torch.sigmoid(10.0 * (b_raw - 0.25))

        g_4 = g_t.view(B, n_slots, n_offs)
        cos_4 = g_4 / (occ_all_t + 0.05)
        occ_valid_4 = (occ_all_t > 0.20).to(torch.float32)
        off_cur = (1.0 - c_t) * e0_b + c_t * torch.matmul(off_prev, self.S_write.t())

        cos_at_off = (cos_4 * off_cur.unsqueeze(1)).sum(dim=-1)
        val_at_off = (occ_valid_4 * off_cur.unsqueeze(1)).sum(dim=-1)
        match_here = ((cos_at_off > 0.72) & (val_at_off > 0.5)).to(torch.float32)

        new_cand = ((1.0 - c_t) * match_here + c_t * (dup_active * cand_mask * match_here)) * aw_t
        has_cand = (new_cand.sum(dim=-1, keepdim=True) > 0.5).to(torch.float32)
        enter_dup = (1.0 - c_t) * has_cand * (b_new > 0.20).to(torch.float32) * aw_t
        stay_dup = c_t * dup_active * has_cand * aw_t
        fork_dup = c_t * dup_active * (1.0 - has_cand) * aw_t
        next_dup_active = (enter_dup + stay_dup).clamp(0.0, 1.0)
        next_dup_b = (1.0 - c_t) * b_new + c_t * dup_b

        u_buf = (u_buf * c_t.unsqueeze(-1)) * (1.0 - off_cur.unsqueeze(-1)) + u_t.unsqueeze(1) * off_cur.unsqueeze(-1)
        unclaimed = (s_occ < self.claim_thresh).to(torch.float32)
        free_idx = (unclaimed * slot_range + (1.0 - unclaimed) * (float(n_slots) + s_occ)).argmin(dim=-1)
        slot_free = F.one_hot(free_idx, n_slots).to(torch.float32)

        sl_tail_k = (slot_free.unsqueeze(-1) * tail_1).reshape(B, d_r)
        B_mat = B_mat * (1.0 - (fork_dup * sl_tail_k).unsqueeze(1))
        before_m = torch.cat([off_cur[:, 1:], torch.zeros((B, 1), device=device)], dim=-1)
        pref_before = torch.flip(torch.cumsum(torch.flip(before_m, dims=[1]), dim=1), dims=[1]).clamp(0.0, 1.0)
        sl_mask_k = (slot_free.unsqueeze(-1) * (fork_dup * pref_before).unsqueeze(1)).reshape(B, d_r)
        w_pref_k = (fork_dup * dup_b) * pref_before
        rk_mat = (slot_free.view(B, 1, n_slots, 1) * I_off * w_pref_k.view(B, n_offs, 1, 1)).reshape(B, n_offs, d_r)
        B_mat = B_mat * (1.0 - sl_mask_k.unsqueeze(1)) + torch.bmm(u_buf.transpose(1, 2), rk_mat)

        use_free = ((1.0 - c_t) * (1.0 - enter_dup) + fork_dup).clamp(0.0, 1.0)
        slot_cur = use_free * slot_free + (1.0 - use_free) * slot_prev
        b_write_raw = ((1.0 - c_t) * b_new + c_t * (fork_dup * dup_b + (1.0 - fork_dup) * prev_b)) * aw_t
        b_eff = b_write_raw * (1.0 - next_dup_active)

        clear_w = (1.0 - c_t) * torch.sigmoid(16.0 * (b_eff - 0.25)) * aw_t
        slot_tail = (slot_cur.unsqueeze(-1) * tail_1).reshape(B, d_r)
        B_mat = B_mat * (1.0 - (clear_w * slot_tail).clamp(0.0, 1.0).unsqueeze(1))

        r_t = (slot_cur.unsqueeze(-1) * off_cur.unsqueeze(1)).reshape(B, d_r)
        Br = torch.bmm(B_mat, r_t.unsqueeze(-1)).squeeze(-1)
        B_mat = B_mat + (b_eff * (u_t - Br)).unsqueeze(-1) * r_t.unsqueeze(1)

        dup_slot_tag = new_cand / new_cand.sum(dim=-1, keepdim=True).clamp_min(1.0)
        slot_tag = (1.0 - next_dup_active) * (slot_cur * b_eff) + next_dup_active * dup_slot_tag
        g_slot_new = torch.maximum(g_t.view(B, n_slots, n_offs).max(dim=-1).values, slot_tag)
        occ_post = B_mat.view(B, d_u, n_slots, n_offs).norm(dim=1)
        s_occ_post = torch.sqrt(B_mat.view(B, d_u, n_slots, n_offs)[:, :, :, 0].pow(2).sum(dim=1) + 1e-12).clamp(0.0, 1.5)
        st_new = {
            "B_mat": B_mat, "slot_prev": slot_cur, "off_prev": off_cur, "prev_b": b_eff,
            "cand_mask": new_cand, "dup_active": next_dup_active, "dup_b": next_dup_b, "u_buf": u_buf,
            "s_occ_post": s_occ_post, "occ_post": occ_post,
        }
        return g_slot_new, s_occ.clamp(0.0, 1.5), occ_post, st_new

    @torch.no_grad()
    def step_eval_bspan_cache(
        self,
        tokens_full: torch.Tensor,
        cache: Dict[str, Any],
        allow_write: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Advance exact cached `B_span` state by 1 newly appended token `tokens_full[:, -1]` (`~25x` faster eval!).
        Pass `allow_write=False` during model-generated `<STEP>/<CALL_SYMPY>/<FINAL>` tokens to freeze `B_mat`!
        """
        B, T = tokens_full.shape
        device = tokens_full.device
        bb = self.backbone
        mid_idx = max(1, bb.n_layers // 2)

        h_emb = bb.embed(tokens_full)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            s0 = normalize_s2(h_emb.reshape(B, T, bb.n_heads, 3).float())
        s = s0
        p = torch.ones((B, T, bb.n_heads, 1), device=device, dtype=torch.float32)
        m = s0
        for idx in range(mid_idx):
            s, p, m = bb.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=bb.wy_mode)
        h_mid_last = self.mid_norm(m[:, -1, :].reshape(B, self.d_model)).float()

        with torch.amp.autocast(device_type=device.type, enabled=False):
            tok_last = tokens_full[:, -1]
            u_t = F.embedding(tok_last, self.U_lex)
            id_t = F.embedding(tok_last, self.is_id_tok.unsqueeze(-1))
            sp_t = F.embedding(tok_last, self.has_sp_tok.unsqueeze(-1))
            c_t = cache["last_id"] * (1.0 - sp_t) * id_t

            W_w_h = self.write_proj.weight[:, : self.d_model]
            W_w_rec = self.write_proj.weight[:, self.d_model :]
            w_h_t = F.linear(h_mid_last, W_w_h, self.write_proj.bias)

            g_slot_new, s_occ_cl, occ_t, st_w_new = self._write_one_step_eval(
                u_t, id_t, c_t, w_h_t, W_w_rec, cache["st_w"], allow_write=allow_write
            )
            B_mat = st_w_new["B_mat"]
            g_slot_hist = torch.cat([cache["g_slot_hist"], g_slot_new.unsqueeze(1)], dim=1)
            role_field = self.match_inject(g_slot_hist).reshape(B, T, bb.n_heads, 3)
            s = normalize_s2(s + 0.5 * torch.tanh(role_field))
            m = p * s

        for idx in range(mid_idx, bb.n_layers - 1):
            s, p, m = bb.blocks[idx](s, p, m, s, s0, wy_mode=bb.wy_mode)
        s, p, m = bb.blocks[-1](s, p, m, s, s0, wy_mode=bb.wy_mode)

        logits_base_last = bb._readout_from_m(m[:, -1:, :]).float().squeeze(1)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_top_last = self.top_norm(m[:, -1, :].reshape(B, self.d_model)).float()
            rd = self.read_proj(torch.cat([h_top_last, g_slot_new, s_occ_cl], dim=-1))
            slot_pred = F.softmax(rd[:, : self.n_slots] * 2.5, dim=-1)
            copy_p = torch.sigmoid(rd[:, self.n_slots : self.n_slots + 1])
            copy_amp = F.softplus(rd[:, self.n_slots + 1 : self.n_slots + 2]) * 6.0 + 4.0
            want_sp = torch.tanh(rd[:, self.n_slots + 2 : self.n_slots + 3])

            in_cont = cache["rd_cont_prev"] * id_t
            slot_eff = (1.0 - in_cont) * slot_pred + in_cont * cache["rd_slot_prev"]
            off_eff = (1.0 - in_cont) * self.e0_off.view(1, self.n_offs) + in_cont * cache["rd_off_prev"]
            copy_p_eff = (1.0 - in_cont) * copy_p + in_cont
            wsp_eff = (1.0 - in_cont) * want_sp + in_cont * (-1.0)

            occ_slot = torch.bmm(slot_eff.unsqueeze(1), occ_t).squeeze(1)
            off_next = torch.matmul(off_eff, self.S_read_next.t())
            occ_0 = occ_slot[:, 0:1]
            occ_next = (occ_slot * off_next).sum(dim=-1, keepdim=True)
            has_more = ((occ_next / (occ_0 + 0.05) > 0.5) & (occ_0 > 0.10)).to(torch.float32)
            copy_fire = (copy_p_eff > 0.35).to(torch.float32)

            r_last = (slot_eff.unsqueeze(-1) * off_eff.unsqueeze(1)).reshape(B, self.d_r)
            v_ret = torch.bmm(B_mat, r_last.unsqueeze(-1)).squeeze(-1)
            c_eff = copy_p_eff * copy_amp
            lex_sim = torch.matmul(v_ret, self.U_lex.t())
            copy_lg = c_eff * (lex_sim + 0.15 * wsp_eff * self.sp_sign_tok.view(1, -1))
            logits_last = (1.0 - in_cont) * logits_base_last + copy_lg

        new_cache = {
            "st_w": st_w_new, "g_slot_hist": g_slot_hist,
            "rd_slot_prev": slot_eff, "rd_off_prev": off_next,
            "rd_cont_prev": copy_fire * has_more, "last_id": id_t,
        }
        return logits_last, new_cache


# =============================================================================
# 3. General Sandboxed `<CALL_SYMPY>` CAS Evaluator (Opus Idea #4 — ZERO Family Cheat Wrappers!)
# =============================================================================

class _SymPyTimeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _SymPyTimeout("SymPy sandbox timeout")


def _flatten_mul(node: ast.AST) -> List[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _flatten_mul(node.left) + _flatten_mul(node.right)
    return [node]


def _eval_vec3_ast(node: ast.AST, v1_nm: str, v2_nm: str, v1_m: sp.Matrix, v2_m: sp.Matrix, env_scalars: Dict[str, Any]) -> Any:
    """Evaluate a 3D vector expression cleanly, disambiguating overloaded scalar/vector names (e.g. `2*D*D` or `5*B*cross(n, B)`)
    via standard 3D linear algebra: in any product chain `f_1 * ... * f_k`, a `cross(...)` factor is a vector (all others
    are scalars); if no `cross` factor exists, the rightmost factor matching `{v1, v2}` is the vector and all preceding
    factors are scalar coefficients!
    """
    if isinstance(node, ast.UnaryOp):
        v = _eval_vec3_ast(node.operand, v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("Unsupported unary op in vec3")
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        l = _eval_vec3_ast(node.left, v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        r = _eval_vec3_ast(node.right, v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        return (l + r) if isinstance(node.op, ast.Add) else (l - r)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "cross":
        if len(node.args) != 2:
            raise ValueError("cross takes 2 vectors")
        a = _eval_vec3_ast(node.args[0], v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        b = _eval_vec3_ast(node.args[1], v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        return a.cross(b)
    if isinstance(node, ast.Name):
        if node.id == v1_nm:
            return v1_m
        if node.id == v2_nm:
            return v2_m
        return _eval_ast_node(node, env_scalars, allow_vec=False)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        factors = _flatten_mul(node)
        # Find which single factor is the 3D vector (explicit cross/sum first, else rightmost v1/v2 Name)
        vec_idx = -1
        for i, fn in enumerate(factors):
            if isinstance(fn, ast.Call) and isinstance(fn.func, ast.Name) and fn.func.id == "cross":
                vec_idx = i
            elif isinstance(fn, ast.BinOp) and isinstance(fn.op, (ast.Add, ast.Sub)):
                vec_idx = i
        if vec_idx < 0:
            for i in range(len(factors) - 1, -1, -1):
                fn = factors[i]
                if isinstance(fn, ast.Name) and fn.id in (v1_nm, v2_nm):
                    vec_idx = i
                    break
        if vec_idx < 0:
            raise ValueError("Product term has no 3D vector factor")
        vec_val = _eval_vec3_ast(factors[vec_idx], v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        sc_val = sp.Integer(1)
        for i, fn in enumerate(factors):
            if i != vec_idx:
                sc_val = sc_val * _eval_ast_node(fn, env_scalars, allow_vec=False)
        return sc_val * vec_val
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        l = _eval_vec3_ast(node.left, v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        r = _eval_ast_node(node.right, env_scalars, allow_vec=False)
        return l / r
    return _eval_ast_node(node, env_scalars, allow_vec=False)


def _vec3_dot_simplify_impl(v1_sym: sp.Symbol, v2_sym: sp.Symbol, rhs_ast: ast.AST, env_scalars: Dict[str, Any]) -> sp.Expr:
    """Standard 3D symbolic vector dot-product calculus:
    Replaces `v1`, `v2` by general 3D Cartesian vectors `[x1,y1,z1]`, `[x2,y2,z2]`, evaluates `cross(a, b)`
    and vector linear combinations, computes `v1 . rhs`, and rewrites `|v1|^2 -> S2`, `v1.v2 -> sdotH`!
    """
    x1, y1, z1, x2, y2, z2 = sp.symbols("_vx1 _vy1 _vz1 _vx2 _vy2 _vz2", real=True)
    v1_m = sp.Matrix([x1, y1, z1])
    v2_m = sp.Matrix([x2, y2, z2])

    rhs_vec = _eval_vec3_ast(rhs_ast, str(v1_sym), str(v2_sym), v1_m, v2_m, env_scalars)
    if not isinstance(rhs_vec, sp.MatrixBase):
        raise ValueError("vec3_dot_simplify rhs must evaluate to a 3D vector")
    dot_poly = sp.expand(v1_m.dot(rhs_vec))
    if dot_poly == 0:
        return sp.Integer(0)

    # Extract exact coefficients of |v1|^2 = x1^2+y1^2+z1^2 and (v1.v2) = x1*x2+y1*y2+z1*z2!
    S2, sdotH = sp.symbols("S2 sdotH", real=True)
    c_s2 = sp.simplify(dot_poly.coeff(x1, 2))
    c_sh = sp.simplify(dot_poly.coeff(x1).coeff(x2))
    rem = sp.expand(dot_poly - c_s2 * (x1**2 + y1**2 + z1**2) - c_sh * (x1 * x2 + y1 * y2 + z1 * z2))
    if rem != 0:
        raise ValueError(f"Non-invariant residual in vec3_dot_simplify: {rem}")
    return sp.simplify(c_s2 * S2 + c_sh * sdotH)


def _solve_pos_impl(expr: sp.Expr, var: sp.Symbol) -> sp.Expr:
    """Standard SymPy equation solver `sp.solve(expr, var)` returning the unique simplified positive root."""
    sols = sp.solve(expr, var)
    if not sols:
        raise ValueError("No solution found")
    # Pick positive real branch (filtering out negative `-sqrt(...)` branches)
    pos_sols = []
    for s in sols:
        s_simp = sp.simplify(s)
        if s_simp.is_positive is True:
            pos_sols.append(s_simp)
        elif s_simp.is_negative is True:
            continue
        else:
            # Numeric positivity probe with all positive symbol values = 2.0
            fvars = list(s_simp.free_symbols)
            try:
                val = complex(s_simp.subs({fv: 2.0 for fv in fvars}).evalf())
                if abs(val.imag) < 1e-7 and val.real > 0:
                    pos_sols.append(s_simp)
            except Exception:
                pass
    if not pos_sols:
        raise ValueError("No positive solution found")
    return sp.simplify(pos_sols[0])


def _eval_ast_node(node: ast.AST, env: Dict[str, Any], allow_vec: bool = False) -> Any:
    """Pure AST-whitelisted evaluator (ZERO `eval`/`exec` arbitrary code execution!)."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env, allow_vec=allow_vec)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int):
            return sp.Integer(node.value)
        if isinstance(node.value, float):
            return sp.nsimplify(node.value)
        raise ValueError(f"Unsupported constant: {node.value!r}")
    if isinstance(node, ast.Name):
        nm = node.id
        if nm in env:
            return env[nm]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", nm):
            raise ValueError(f"Bad identifier: {nm}")
        sym = sp.Symbol(nm, positive=True, real=True)
        env[nm] = sym
        return sym
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast_node(e, env, allow_vec=allow_vec) for e in node.elts)
    if isinstance(node, ast.UnaryOp):
        val = _eval_ast_node(node.operand, env, allow_vec=allow_vec)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError("Unsupported unary op")
    if isinstance(node, ast.BinOp):
        l = _eval_ast_node(node.left, env, allow_vec=allow_vec)
        r = _eval_ast_node(node.right, env, allow_vec=allow_vec)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.Div):
            return l / r
        if isinstance(node.op, ast.Pow):
            return l ** r
        raise ValueError("Unsupported binary op")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct whitelisted calls allowed")
        fn = node.func.id
        if fn == "vec3_dot_simplify":
            if len(node.args) != 3:
                raise ValueError("vec3_dot_simplify expects 3 args: (v1, v2, rhs_expr)")
            v1 = _eval_ast_node(node.args[0], env)
            v2 = _eval_ast_node(node.args[1], env)
            return _vec3_dot_simplify_impl(v1, v2, node.args[2], env)
        args = [_eval_ast_node(a, env, allow_vec=allow_vec) for a in node.args]
        if fn == "integrate":
            return sp.simplify(sp.integrate(*args))
        if fn == "diff":
            return sp.simplify(sp.diff(*args))
        if fn == "simplify":
            if len(args) != 1:
                raise ValueError("simplify takes 1 arg")
            return sp.simplify(args[0])
        if fn == "solve_pos":
            if len(args) != 2:
                raise ValueError("solve_pos takes (expr, var)")
            return _solve_pos_impl(args[0], args[1])
        if fn == "cross" and allow_vec:
            if len(args) != 2:
                raise ValueError("cross takes 2 vectors")
            return args[0].cross(args[1])
        if fn == "sqrt":
            return sp.sqrt(*args)
        if fn == "Rational":
            return sp.Rational(*args)
        raise ValueError(f"Disallowed function call: {fn}")
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def execute_sympy_cas_call(call_str: str, timeout_s: float = 1.0) -> Dict[str, Any]:
    """Execute a general SymPy CAS expression inside an isolated AST sandbox (`<= 1.0s`).
    Supports optional single local binding `L = <expr>; <call>` + standard general primitives ONLY:
      `integrate`, `diff`, `simplify`, `solve_pos`, `vec3_dot_simplify`, `cross`, `sqrt`, `Rational`.
    """
    code = call_str.strip().replace("^", "**")
    if not code or len(code) > 400:
        return {"ok": False, "result": "ERR_SYNTAX", "error": "empty_or_too_long"}

    use_alarm = hasattr(signal, "SIGALRM")
    old_handler = None
    try:
        if use_alarm:
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.setitimer(signal.ITIMER_REAL, float(timeout_s))

        tree = ast.parse(code, mode="exec")
        if not tree.body or len(tree.body) > 3:
            return {"ok": False, "result": "ERR_SYNTAX", "error": "statement_count"}

        env: Dict[str, Any] = {}
        last_val: Any = None
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    return {"ok": False, "result": "ERR_SYNTAX", "error": "bad_assign"}
                var_name = stmt.targets[0].id
                env[var_name] = _eval_ast_node(stmt.value, env)
            elif isinstance(stmt, ast.Expr):
                last_val = _eval_ast_node(stmt.value, env)
            else:
                return {"ok": False, "result": "ERR_SYNTAX", "error": f"bad_stmt:{type(stmt).__name__}"}

        if last_val is None:
            return {"ok": False, "result": "ERR_EMPTY", "error": "no_expr_value"}
        res_expr = sp.simplify(last_val)
        return {"ok": True, "result": str(res_expr), "error": ""}
    except _SymPyTimeout:
        return {"ok": False, "result": "ERR_TIMEOUT", "error": "timeout"}
    except Exception as exc:
        return {"ok": False, "result": "ERR_EXEC", "error": f"{type(exc).__name__}:{str(exc)[:80]}"}
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


def _convert_infix_cross_to_func(expr_txt: str) -> str:
    """Convert standard prompt notation `(a x b)` and `(a x (a x b))` into `cross(a, b)` & `cross(a, cross(a, b))`."""
    out = expr_txt
    # Repeatedly replace innermost `(A x B)` where A and B contain no unmatched parens
    pat = re.compile(r"\(([A-Za-z0-9_]+)\s+x\s+([A-Za-z0-9_()., ]+?)\)")
    for _ in range(4):
        # Innermost simple cross: (A x B) with no parens inside
        out_new = re.sub(r"\(([A-Za-z0-9_]+)\s+x\s+([A-Za-z0-9_]+)\)", r"cross(\1, \2)", out)
        # Nested cross: (A x cross(...))
        out_new = re.sub(r"\(([A-Za-z0-9_]+)\s+x\s+(cross\([^()]+\))\)", r"cross(\1, \2)", out_new)
        if out_new == out:
            break
        out = out_new
    return out


def build_general_sympy_tool_target(row: Dict[str, Any]) -> Dict[str, str]:
    """Derive the exact general-primitive `<CALL_SYMPY>` call and full closed-loop target from an `Exp 35` prompt!
    Uses ONLY standard general CAS primitives (`integrate`, `diff`/`simplify`, `solve_pos`, `vec3_dot_simplify`).
    """
    fam = row["family"]
    p = row["prompt"]
    ans = row["final_expr"]

    if fam == "work_energy":
        m = re.search(
            r"Given force F\(([^)]+)\)\s*=\s*(.+?),\s*derive the work W done from\s+([A-Za-z0-9_]+)\s*=\s*0\s+to\s+[A-Za-z0-9_]+\s*=\s*([A-Za-z0-9_]+)\.",
            p,
        )
        assert m, f"Cannot parse work_energy prompt: {p}"
        x_var, f_expr, _, lim_var = m.group(1).strip(), m.group(2).strip(), m.group(3).strip(), m.group(4).strip()
        call = f"integrate({f_expr}, ({x_var}, 0, {lim_var}))"
        step = f"Integrate force F({x_var}) from 0 to {lim_var}"
    elif fam == "euler_lagrange":
        m = re.search(
            r"Given Lagrangian L\s*=\s*(.+?)\s+with coordinate\s+([A-Za-z0-9_]+),\s*velocity\s+([A-Za-z0-9_]+),\s*and acceleration\s+([A-Za-z0-9_]+),",
            p,
        )
        assert m, f"Cannot parse euler_lagrange prompt: {p}"
        l_expr, q_var, v_var, a_var = m.group(1).strip(), m.group(2).strip(), m.group(3).strip(), m.group(4).strip()
        call = f"L = {l_expr}; simplify({a_var}*diff(L, {v_var}, 2) - diff(L, {q_var}))"
        step = f"Evaluate Euler-Lagrange for {q_var}, {v_var}, {a_var}"
    elif fam == "energy_conserv":
        m = re.search(
            r"From energy conservation\s+(.+?)\s*=\s*(.+?),\s*solve for the positive speed\s+([A-Za-z0-9_]+)\.",
            p,
        )
        assert m, f"Cannot parse energy_conserv prompt: {p}"
        lhs, rhs, v_var = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        call = f"solve_pos(({lhs}) - ({rhs}), {v_var})"
        step = f"Solve energy equation for positive {v_var}"
    elif fam == "cross_llg":
        m = re.search(
            r"Given 3D vectors\s+([A-Za-z0-9_]+),\s*([A-Za-z0-9_]+)\s*\(.*?\),\s*compute the dot product\s+[A-Za-z0-9_]+\s*\.\s*\((.+)\)\.\s*</DERIVE>",
            p,
        )
        assert m, f"Cannot parse cross_llg prompt: {p}"
        v1, v2, rhs_txt = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        rhs_cross = _convert_infix_cross_to_func(rhs_txt)
        call = f"vec3_dot_simplify({v1}, {v2}, {rhs_cross})"
        step = f"Compute 3D dot product {v1} . rhs"
    else:
        raise ValueError(f"Unknown family: {fam}")

    prefix_solution = f"<STEP> {step} </STEP><CALL_SYMPY> {call} </CALL_SYMPY>"
    res_block = f"<RES_SYMPY> {ans} </RES_SYMPY>"
    suffix_solution = f"<FINAL> {ans} </FINAL><END>"
    return {
        "call_str": call,
        "prefix_solution": prefix_solution,
        "res_block": res_block,
        "suffix_solution": suffix_solution,
        "full_solution": prefix_solution + res_block + suffix_solution,
    }


def check_call_arg_binding_exact(
    pred_call: str, expected_call: str, expected_symbols: List[str]
) -> Dict[str, Any]:
    """Check whether `<CALL_SYMPY>` preserves ALL expected unseen variable identifiers AND executes to the
    exact expected symbolic result (catching both missing/garbled symbol names AND wrong operator arguments!).
    """
    pred_clean = pred_call.strip()
    if not pred_clean:
        return {"arg_bind_ok": False, "syms_present_ok": False, "exec_ok": False, "result": ""}
    # Check exact whole-word identifier set inside the emitted call vs expected call
    # Extract identifier tokens appearing in expected_call that belong to expected_symbols
    exp_syms_in_call = [
        sy for sy in expected_symbols
        if sy not in ("S2", "sdotH") and re.search(rf"(?<![A-Za-z0-9_]){re.escape(sy)}(?![A-Za-z0-9_])", expected_call)
    ]
    missing = [
        sy for sy in exp_syms_in_call
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(sy)}(?![A-Za-z0-9_])", pred_clean)
    ]
    syms_ok = (len(missing) == 0)
    ev = execute_sympy_cas_call(pred_clean, timeout_s=1.0)
    # Check call executes cleanly AND matches expected call's output symbolically!
    exec_ok = bool(ev["ok"])
    arg_bind_ok = False
    if syms_ok and exec_ok:
        ev_gt = execute_sympy_cas_call(expected_call, timeout_s=1.0)
        if ev_gt["ok"]:
            try:
                loc = {s: sp.Symbol(s, positive=True, real=True) for s in set(expected_symbols + ["S2", "sdotH"])}
                loc["sqrt"] = sp.sqrt
                p_e = sp.sympify(ev["result"], locals=loc)
                g_e = sp.sympify(ev_gt["result"], locals=loc)
                diff = sp.simplify(sp.expand(p_e - g_e))
                arg_bind_ok = bool(diff == 0)
                if not arg_bind_ok and (p_e.has(sp.sqrt) or g_e.has(sp.sqrt)):
                    arg_bind_ok = bool(sp.simplify(sp.expand(p_e**2 - g_e**2)) == 0)
            except Exception:
                arg_bind_ok = False
    return {
        "arg_bind_ok": arg_bind_ok,
        "syms_present_ok": syms_ok,
        "missing_syms": missing,
        "exec_ok": exec_ok,
        "result": ev["result"],
        "error": ev["error"],
    }


if __name__ == "__main__":
    from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter
    from cloud_lab.exp35_sympy_derivation_dataset import build_exp35_dataset, grade_derivation_sympy

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Round 15.1 Unit Verification on {dev} ===", flush=True)

    # 1. Verify M3c-E params & Free Energy
    m3ce = build_m3ce_model(8192).to(dev)
    n_p, _ = count_params(m3ce)
    print(f"  1. M3c-E params = {n_p:,d} ({n_p/1e6:.3f}M) | heads=48Ew+0SU2+80DP2 | B3=TiedHopfield", flush=True)

    # 2. Verify 0/949 false operator-merges on ALL 120 real Exp 35 ood_symbols prompts!
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = CleanRoomTokenizerAdapter(tok_path)
    vocab_strs = [tok.decode_ids([i]) for i in range(8192)]
    is_id_l, has_sp_l = build_vocab_id_and_space_flags(vocab_strs)
    is_id_t = torch.tensor(is_id_l, dtype=torch.float32)
    has_sp_t = torch.tensor(has_sp_l, dtype=torch.float32)

    ds = build_exp35_dataset(n_train=100, n_id_val=60, n_ood_sym=120, n_ood_combo=60, seed=3500)
    false_merges = 0
    total_occ = 0
    for row in ds["ood_symbols"]:
        ids = tok.encode_ids(row["prompt"])
        strs = [vocab_strs[i] for i in ids]
        ic = compute_universal_2tok_is_cont(torch.tensor([ids], dtype=torch.long), is_id_t, has_sp_t)[0].tolist()
        syms = set(row["symbols"])
        i = 0
        while i < len(ids):
            if is_id_l[ids[i]] > 0.5:
                j = i + 1
                while j < len(ids) and ic[j] > 0.5:
                    j += 1
                txt = "".join(strs[i:j]).lstrip(" ")
                if txt in syms:
                    total_occ += 1
                    if ic[i] > 0.5:
                        false_merges += 1
                i = j
            else:
                i += 1
    print(f"  2. Universal 2-tok rule on Exp 35 OOD-Symbols: false operator-merges = {false_merges}/{total_occ}", flush=True)
    assert false_merges == 0 and total_occ == 949, f"Expected 0/949, got {false_merges}/{total_occ}"

    # 3. Verify O1SpanDetBinding forward + 32 KB state + tied readout
    bdet = O1SpanDetBinding(m3ce, vocab_strs).to(dev)
    n_bd, _ = count_params(bdet)
    x_dum = torch.randint(0, 8192, (2, 24), device=dev)
    o_bd = bdet(x_dum)
    assert o_bd["logits"].shape == (2, 24, 8192) and torch.isfinite(o_bd["logits"]).all()
    assert bdet.state_bytes == 32768 and bdet.backbone.readout.weight is bdet.backbone.embed.weight
    print(f"  3. O1SpanDetBinding (32 KB, TIED readout, ZERO Sigma mask) = {n_bd:,d} ({n_bd/1e6:.3f}M) -> PASS!", flush=True)
    if dev.type == "cuda":
        import time as _time
        bdet.backbone.wy_mode = "seq"
        x_b = torch.randint(0, 8192, (16, 180), device=dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bdet(x_b)["logits"].sum().backward()
        bdet.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t_s = _time.perf_counter()
        for _ in range(5):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                bdet(x_b)["logits"].sum().backward()
            bdet.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = (_time.perf_counter() - t_s) / 5.0
        print(f"  3b. O1SpanDetBinding train step (B16x180): {dt*1000:.1f} ms -> {16*180/dt:.0f} tok/s", flush=True)
        # Verify exact incremental eval cache parity vs full forward (BOTH full-write AND v2 write-freeze!)
        bdet.eval()
        with torch.no_grad():
            x_c = torch.randint(0, 8192, (4, 24), device=dev)
            full_lg = bdet(x_c)["logits"][:, -1, :]
            lg0, cch = bdet.init_eval_bspan_cache(x_c[:, :18])
            for tt in range(18, 24):
                lg_step, cch = bdet.step_eval_bspan_cache(x_c[:, : tt + 1], cch, allow_write=True)
            c_err = float((full_lg - lg_step).abs().max().item())

            aw_c = torch.zeros((4, 24), device=dev, dtype=torch.float32)
            aw_c[:, :10] = 1.0
            aw_c[:, 14:18] = 1.0
            full_lg_f = bdet(x_c, allow_write_mask=aw_c)["logits"][:, -1, :]
            lg0_f, cch_f = bdet.init_eval_bspan_cache(x_c[:, :18], allow_write_mask=aw_c[:, :18])
            for tt in range(18, 24):
                lg_step_f, cch_f = bdet.step_eval_bspan_cache(x_c[:, : tt + 1], cch_f, allow_write=False)
            c_err_f = float((full_lg_f - lg_step_f).abs().max().item())
        print(f"  3c. O1SpanDetBinding incremental eval cache parity: full={c_err:.2e} | v2_freeze={c_err_f:.2e}", flush=True)
        assert c_err < 1e-4 and c_err_f < 1e-4, f"Cache parity error too large: full={c_err}, freeze={c_err_f}"

        # Benchmark v2 write-freeze speedup (~35% prompt writes, ~65% frozen generation tokens!)
        bdet.train()
        aw_b = torch.zeros((16, 180), device=dev, dtype=torch.float32)
        aw_b[:, :64] = 1.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bdet(x_b, allow_write_mask=aw_b)["logits"].sum().backward()
        bdet.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t_s2 = _time.perf_counter()
        for _ in range(5):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                bdet(x_b, allow_write_mask=aw_b)["logits"].sum().backward()
            bdet.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt2 = (_time.perf_counter() - t_s2) / 5.0
        print(f"  3d. O1SpanDetBinding v2 write-freeze train step (B16x180): {dt2*1000:.1f} ms -> {16*180/dt2:.0f} tok/s ({dt/dt2:.2f}x vs full-write)", flush=True)

    # 4. Verify general <CALL_SYMPY> CAS Sandbox on ALL 4 splits (100% exact SymPy match!)
    for sp_nm in ("train", "id_val", "ood_symbols", "ood_combos"):
        ok_cnt = 0
        for r in ds[sp_nm]:
            tgt = build_general_sympy_tool_target(r)
            ev = execute_sympy_cas_call(tgt["call_str"], timeout_s=1.0)
            if ev["ok"]:
                gr = grade_derivation_sympy(f"<FINAL> {ev['result']} </FINAL>", r["final_expr"], r["symbols"])
                if gr["ok"]:
                    ok_cnt += 1
        print(f"  4. General <CALL_SYMPY> CAS [{sp_nm:11s}]: {ok_cnt}/{len(ds[sp_nm])} exact SymPy match!", flush=True)
        assert ok_cnt == len(ds[sp_nm]), f"CAS failed on {sp_nm}: {ok_cnt}/{len(ds[sp_nm])}"
    print("ALL ROUND 15.1 UNIT CHECKS PASSED!", flush=True)
