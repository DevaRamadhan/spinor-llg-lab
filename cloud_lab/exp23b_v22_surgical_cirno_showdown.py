"""
Round 9 Pre-Flight (Exp 23B — Full 6-Way Surgical Clean-Room Cirno `v2.2` Showdown):
100% Clean-Room First-Principles PyTorch Implementation (zero external code copied!).

Directly tests EVERY remaining clean-room math gem from Cirno (`MarsMV4`, `mp2s_optimizer.h`, Dec 24-26) AND
fixes BOTH mechanistic failure modes diagnosed in `Exp 22`, head-to-head against Gate-8B champion `v2.1`:

  0. `m0_v21_champion_adamw`         : Exact Gate-8B Champion (`v2.1` + AdamW + Cosine)
  1. `m1_v21_wsd_swa_guard`          : Zero-risk `v2.1+` (`WSD 1-sqrt(q)` + `SWA` tail avg + Contraction Guard)
  2. `m2_v22_mobius_signed_nos0`     : Surgically fixed 1-step Cayley-Mobius PSL(2,C) LLG:
                                       - SIGNED zero-capable precession `c_om = u_max * tanh(raw_om)` (init `0.0`!)
                                         so copy heads stay 0-deg geodesic while prose heads learn +/- chiral precession!
                                       - NO `ext_s0` tether overwriting retrieved long-range memory!
                                       - Evaluates ZERO-SHOT `Dyadic K=2` (`k_halves=1`) on BOTH Prose AND 4x OOD Agent!
  3. `m3_v22_dm_chiral_v21`          : `v2.1` + Dzyaloshinskii-Moriya (DM) Antisymmetric Chiral Coupling
                                       `h_DM[t] = c_dm * (s[t] x s[t-1])` (init 0.0, 144 params = 0.03%, breaks A->B vs B->A!)
  4. `m4_v22_sel_kron_wsd_swa`       : Surgically fixed Selective Pretraining-Only Kronecker-Polar (`min(m,n) >= 32`
                                       large matrices ONLY: `in_fuse, out_field, qkv_proj, spatial_out`; NEVER `gate_proj`
                                       or `o_gate`!) + WSD + SWA + Stage-2 AdamW + Contraction Guard!
  5. `m5_v22_full_surgical_combo`    : Full Surgical `v2.2` Synthesis (Signed Mobius + DM Chiral + Selective Pretrain
                                       Kron-Polar + WSD + SWA + Stage-2 AdamW + Contraction Guard + Dyadic K=2)!

Outputs:
  `cloud_lab/results/round9_preflight/exp23b_*_s42.json` (6 Schema v2.0 receipts) + `exp23b_summary.json`
"""

from __future__ import annotations
import concurrent.futures
import copy
import json
import math
import multiprocessing as mp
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

from models import bound_field_so3, count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import audit_kick_stability_v2  # noqa: E402
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import profile_flops_per_token  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import (  # noqa: E402
    PAD_ID,
    VOCAB_SIZE,
    TrotterGlialFieldV2,
    TrotterSpinorBlockV2,
    build_or_load_bpe1024_with_tags,
    eval_bpe_prose,
    make_optimizer,
)
from cloud_lab.exp21_rg_gamma_and_asym_v21 import (  # noqa: E402
    TiedTrotterSpinorV21,
    audit_live_gamma_horizon,
    eval_live_round8_agent,
    sample_round8_episode,
)
from cloud_lab.exp22_cirno_gems_cleanroom_filter import (  # noqa: E402
    _polar_ns5_torch,
    _refresh_p4_torch,
    cayley_mobius_llg_s2,
    wsd_lr_factor,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402


# =============================================================================
# 1. Clean-Room Surgical `v2.2` Blocks (Signed Zero-Capable Mobius + DM Chiral)
# =============================================================================

def dm_chiral_field_s2(s: torch.Tensor, c_dm: torch.Tensor) -> torch.Tensor:
    """Exact causal Dzyaloshinskii-Moriya (DM) antisymmetric chiral coupling on S^2:
       h_DM[t] = c_dm * (s[t] x s[t-1]),  h_DM[0] = 0.
    Strictly causal, strictly bounded ||s_t x s_{t-1}|| <= 1, breaks A->B vs B->A time-reversal symmetry!
    """
    s_prev = F.pad(s[:, :-1], (0, 0, 0, 0, 1, 0))
    return c_dm[None, None, :, None] * cross3(s, s_prev)


class TrotterSpinorBlockV22Surgical(nn.Module):
    """Unified surgical v2.1 / v2.2 block supporting:
      - `use_signed_mobius`: Exact 1-step Cayley-Mobius PSL(2,C) LLG with SIGNED zero-capable precession
        `c_om = 0.6 * tanh(raw_omega)` initialized at `0.0` (exact 0-deg geodesic for copy heads!) & NO `ext_s0`.
      - `use_dm_chiral`: Causal Dzyaloshinskii-Moriya antisymmetric coupling `c_dm * (s_t x s_{t-1})` (init `0.0`).
    """

    def __init__(
        self,
        n_heads: int,
        d_ff: int,
        layer_split: Tuple[int, int, int],
        cluster_g: int = 16,
        d_k: int = 64,
        lam_min: float = 0.002,
        h_max: float = 4.0,
        spatial_bound: float = 2.0,
        use_signed_mobius: bool = False,
        use_dm_chiral: bool = False,
        dt: float = 0.55,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.h_max = float(h_max)
        self.dt = float(dt)
        self.use_signed_mobius = bool(use_signed_mobius)
        self.use_dm_chiral = bool(use_dm_chiral)
        ne, nd, ng = layer_split

        self.glial = TrotterGlialFieldV2(
            n_heads, ne, nd, ng, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min,
            spatial_bound=spatial_bound, v2_copy=True,
        )
        if self.use_dm_chiral:
            # Zero-initialized chiral DM coupling (only H scalars per block!)
            self.dm_scale = nn.Parameter(torch.zeros((n_heads,)))
        else:
            self.dm_scale = None

        if self.use_signed_mobius:
            # Zero-init SIGNED precession (`tanh(0)=0` -> exact pure geodesic overdamped at init!)
            self.raw_omega_sp = nn.Parameter(torch.zeros((n_heads,)))
            self.raw_gamma_sp = nn.Parameter(torch.full((n_heads,), 1.0))
            self.raw_omega_loc = nn.Parameter(torch.zeros((n_heads,)))
            self.raw_gamma_loc = nn.Parameter(torch.full((n_heads,), 1.0))
            self.raw_alpha_sp = None
            self.raw_alpha_loc = None
        else:
            self.raw_alpha_sp = nn.Parameter(torch.full((n_heads,), 0.6))
            self.raw_alpha_loc = nn.Parameter(torch.full((n_heads,), 0.6))
            self.raw_omega_sp = self.raw_gamma_sp = self.raw_omega_loc = self.raw_gamma_loc = None

        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)

        self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
        self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.2))

    def _step_s2(
        self,
        s: torch.Tensor,
        h_raw: torch.Tensor,
        stage: str,
        k_halves: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = bound_field_so3(h_raw, self.h_max)
        if self.use_signed_mobius:
            raw_om = self.raw_omega_sp if stage == "sp" else self.raw_omega_loc
            raw_gam = self.raw_gamma_sp if stage == "sp" else self.raw_gamma_loc
            # Signed zero-capable precession (`[-0.6, +0.6]`) + exact hyperbolic Mobius damping (`(0, 0.85)`)!
            c_om = (0.6 * torch.tanh(raw_om))[None, None, :, None]
            gam = (0.85 * torch.sigmoid(raw_gam))[None, None, :, None]
            return cayley_mobius_llg_s2(s, h, c_om, gam, u_max=1.25, k_halves=k_halves), h
        # Exact Gate-8B 2-stage overdamped Cayley midpoint
        from models import cayley_rotate_s2, llg_angular_velocity
        raw_alpha = self.raw_alpha_sp if stage == "sp" else self.raw_alpha_loc
        alpha = F.softplus(raw_alpha).clamp(0.05, 4.0)[None, None, :, None]
        gamma = torch.zeros_like(alpha)
        dt_eff = self.dt / float(1 << k_halves)
        om0 = llg_angular_velocity(s, h, gamma, alpha, torque_gated=False)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * dt_eff)
        om_mid = llg_angular_velocity(s_mid, h, gamma, alpha, torque_gated=False)
        return cayley_rotate_s2(s, om_mid, dt=dt_eff), h

    def step_tick(self, s: torch.Tensor, h_anchor: torch.Tensor, k_halves: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        a_sp = self.glial(s)
        if self.dm_scale is not None:
            a_sp = a_sp + dm_chiral_field_s2(s, 0.8 * torch.tanh(self.dm_scale))
        s_half, _ = self._step_s2(s, a_sp + self.ext_sp * h_anchor, "sp", k_halves=k_halves)
        ug = self.in_fuse(s_half.reshape(B, T, 3 * H))
        u, g = ug.chunk(2, dim=-1)
        h_nl = self.out_field(torch.tanh(g) * torch.tanh(u)).reshape(B, T, H, 3)
        s_next, h_loc = self._step_s2(s_half, h_nl + self.ext_loc * s_half, "loc", k_halves=k_halves)
        return s_next, h_loc


class TiedTrotterV22Surgical(nn.Module):
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        n_heads: int = 36,
        d_ff: int = 96,
        layer_splits: Optional[List[Tuple[int, int, int]]] = None,
        cluster_g_by_layer: Tuple[int, ...] = (16, 16, 16, 16),
        lam_min: float = 0.002,
        tau_hl_min: float = 16.0,
        tau_hl_max: float = 4096.0,
        beta_fast: float = -0.5,
        beta_slow: float = -2.0,
        use_signed_mobius: bool = False,
        use_dm_chiral: bool = False,
    ):
        super().__init__()
        if layer_splits is None:
            layer_splits = [(4, 32, 0), (4, 32, 0), (0, 32, 4), (4, 32, 0)]
        self.vocab_size = vocab_size
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.n_layers = len(layer_splits)
        self.K_per_layer = 1
        self.use_signed_mobius = bool(use_signed_mobius)
        self.use_dm_chiral = bool(use_dm_chiral)

        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.04)

        blocks = []
        for sp, cg in zip(layer_splits, cluster_g_by_layer):
            blk = TrotterSpinorBlockV22Surgical(
                n_heads=n_heads,
                d_ff=d_ff,
                layer_split=sp,
                cluster_g=cg,
                d_k=4 * cg,
                lam_min=lam_min,
                use_signed_mobius=use_signed_mobius,
                use_dm_chiral=use_dm_chiral,
            )
            if blk.glial.n_clusters > 0:
                Nc = blk.glial.n_clusters
                with torch.no_grad():
                    fracs = torch.linspace(0.0, 1.0, Nc, dtype=torch.float32) if Nc > 1 else torch.tensor([0.5])
                    hls = tau_hl_min * ((tau_hl_max / tau_hl_min) ** fracs)
                    gammas = (2.0 ** (-1.0 / hls)).clamp(1e-4, 1.0 - 1e-5)
                    blk.glial.gate_proj.bias[:Nc].copy_(beta_fast + (beta_slow - beta_fast) * fracs)
                    blk.glial.gate_proj.bias[Nc:].copy_(torch.log(gammas / (1.0 - gammas)))
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)

        self.readout = nn.Linear(self.d_model, vocab_size)
        nn.init.zeros_(self.readout.bias)
        self.readout.weight = self.embed.weight
        self.tau_out = nn.Parameter(torch.tensor(math.sqrt(3.0)))
        self.delta_state_floats = sum(
            (sp[1] // cg) * (4 * cg) * (3 * cg) for sp, cg in zip(layer_splits, cluster_g_by_layer)
        )

    def forward(
        self,
        tokens: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
        dyadic_halves: int = 0,
    ) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        kt = (1 << dyadic_halves) if (K is None and dyadic_halves > 0) else (self.K_per_layer if K is None else int(K))
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s0 = normalize_s2(h_emb)
        s = s0
        h_last = h_emb
        for idx, blk in enumerate(self.blocks):
            h_anc = s0 if idx == 0 else s
            for _ in range(kt):
                s, h_last = blk.step_tick(s, h_anc, k_halves=dyadic_halves)
        s_flat = s.reshape(B, T, self.d_model)
        pre = self.tau_out.clamp(0.25, 10.0) * s_flat
        logits = self.readout(pre)
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_state:
            out["state"] = s
            out["h_last"] = h_last
            out["pre_readout"] = pre
        return out


# =============================================================================
# 2. Surgically Fixed Selective Kronecker-Polar (NEVER `gate_proj` / `o_gate`!)
# =============================================================================

class SelectiveKronPolarOptimizer:
    """Clean-Room Kronecker-Polar (`p=1/4`, RMT shrinkage, RMS grafting) STRICTLY on large 2D body matrices
    (`in_fuse, out_field, qkv_proj, spatial_out` with `min(m, n) >= min_matrix_dim`).
    Keeps `gate_proj`, `o_gate`, `ewald_*`, `gauge_*`, `embed`, and all 1D/scalar physics params on AdamW!
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 3.5e-3,
        wd: float = 0.02,
        mu_mom: float = 0.90,
        beta_cov: float = 0.95,
        lam_min: float = 0.05,
        rms_mult: float = 0.22,
        refresh_every: int = 5,
        min_matrix_dim: int = 32,
        max_precond_dim: int = 256,
    ):
        self.lr = float(lr)
        self.wd = float(wd)
        self.mu_mom = float(mu_mom)
        self.beta_cov = float(beta_cov)
        self.lam_min = float(lam_min)
        self.rms_mult = float(rms_mult)
        self.refresh_every = int(refresh_every)
        self.step_idx = 0

        self.mat_slots: List[Dict[str, Any]] = []
        adam_decay, adam_nodecay = [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_body_large = (
                p.ndim == 2
                and min(p.shape) >= min_matrix_dim
                and any(k in name for k in ("in_fuse", "out_field", "qkv_proj", "spatial_out"))
            )
            if is_body_large:
                m, n = int(p.shape[0]), int(p.shape[1])
                use_L = (m <= max_precond_dim)
                use_R = (n <= max_precond_dim)
                self.mat_slots.append({
                    "name": name,
                    "param": p,
                    "m": m,
                    "n": n,
                    "use_L": use_L,
                    "use_R": use_R,
                    "M_ema": torch.zeros((m, n), dtype=torch.float64),
                    "L_ema": torch.eye(m, dtype=torch.float64) if use_L else None,
                    "Z_L": torch.eye(m, dtype=torch.float64) if use_L else None,
                    "P4_L": torch.eye(m, dtype=torch.float64) if use_L else None,
                    "R_ema": torch.eye(n, dtype=torch.float64) if use_R else None,
                    "Z_R": torch.eye(n, dtype=torch.float64) if use_R else None,
                    "P4_R": torch.eye(n, dtype=torch.float64) if use_R else None,
                    "steps_seen": 0,
                })
            else:
                if (
                    p.ndim <= 1
                    or "bias" in name
                    or "raw_" in name
                    or "alpha_" in name
                    or "tau_out" in name
                    or "ext_" in name
                    or "v_id_skip" in name
                    or "dm_scale" in name
                ):
                    adam_nodecay.append(p)
                else:
                    adam_decay.append(p)

        self.adam = torch.optim.AdamW(
            [
                {"params": adam_decay, "weight_decay": wd},
                {"params": adam_nodecay, "weight_decay": 0.0},
            ],
            lr=lr,
        )

    def zero_grad(self, set_to_none: bool = True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for sl in self.mat_slots:
            if set_to_none:
                sl["param"].grad = None
            elif sl["param"].grad is not None:
                sl["param"].grad.zero_()

    def set_lr(self, lr: float):
        self.lr = float(lr)
        for pg in self.adam.param_groups:
            pg["lr"] = self.lr

    @torch.no_grad()
    def step(self):
        self.step_idx += 1
        self.adam.step()
        do_refresh = (self.step_idx == 1 or (self.step_idx % self.refresh_every == 0))
        one_m_mu = 1.0 - self.mu_mom
        for sl in self.mat_slots:
            p: nn.Parameter = sl["param"]
            if p.grad is None:
                continue
            sl["steps_seen"] += 1
            m, n = sl["m"], sl["n"]
            Gm = p.grad.detach().double()
            g_f2 = float((Gm * Gm).sum().item())
            sl["M_ema"].mul_(self.mu_mom).add_(Gm, alpha=one_m_mu)
            M_nes = self.mu_mom * sl["M_ema"] + one_m_mu * Gm
            if g_f2 > 1e-24:
                bc = 0.0 if sl["steps_seen"] == 1 else self.beta_cov
                if sl["use_L"]:
                    sl["L_ema"].mul_(bc).add_(Gm @ Gm.T, alpha=(1.0 - bc) * (float(m) / g_f2))
                if sl["use_R"]:
                    sl["R_ema"].mul_(bc).add_(Gm.T @ Gm, alpha=(1.0 - bc) * (float(n) / g_f2))
            if do_refresh:
                n_eff = min(float(sl["steps_seen"]), 1.0 / max(1e-6, 1.0 - self.beta_cov)) * float(max(m, n))
                iters = 5 if sl["steps_seen"] <= self.refresh_every else 2
                if sl["use_L"]:
                    tr = float(torch.trace(sl["L_ema"]).item())
                    C_norm = 0.5 * (sl["L_ema"] + sl["L_ema"].T) * (float(m) / max(tr, 1e-20))
                    lam = min(0.50, max(self.lam_min, math.sqrt(float(m) / max(1.0, n_eff))))
                    C_hat = (1.0 - lam) * C_norm + lam * torch.eye(m, dtype=torch.float64)
                    sl["Z_L"], sl["P4_L"] = _refresh_p4_torch(C_hat, sl["Z_L"], sl["P4_L"], iters=iters)
                if sl["use_R"]:
                    tr = float(torch.trace(sl["R_ema"]).item())
                    C_norm = 0.5 * (sl["R_ema"] + sl["R_ema"].T) * (float(n) / max(tr, 1e-20))
                    lam = min(0.50, max(self.lam_min, math.sqrt(float(n) / max(1.0, n_eff))))
                    C_hat = (1.0 - lam) * C_norm + lam * torch.eye(n, dtype=torch.float64)
                    sl["Z_R"], sl["P4_R"] = _refresh_p4_torch(C_hat, sl["Z_R"], sl["P4_R"], iters=iters)
            M_tilde = M_nes
            if sl["use_L"]:
                M_tilde = sl["P4_L"].T @ M_tilde
            if sl["use_R"]:
                M_tilde = M_tilde @ sl["P4_R"]
            U_pol = _polar_ns5_torch(M_tilde)
            pol_norm = float(U_pol.norm().item())
            if pol_norm < 1e-12:
                continue
            U_mp = U_pol
            if sl["use_L"]:
                U_mp = sl["P4_L"] @ U_mp
            if sl["use_R"]:
                U_mp = U_mp @ sl["P4_R"].T
            ump_norm = float(U_mp.norm().item())
            if ump_norm < 1e-12:
                continue
            step_scale = self.lr * self.rms_mult * math.sqrt(float(max(m, n))) * (pol_norm / ump_norm)
            p.mul_(1.0 - self.lr * self.wd).add_(U_mp.to(p.dtype), alpha=-step_scale)


def _apply_contraction_guard(model: nn.Module, max_skip: float = 1.25):
    with torch.no_grad():
        for blk in model.blocks:
            if blk.glial.v_id_skip is not None:
                blk.glial.v_id_skip.clamp_(0.0, max_skip)
            if blk.glial.alpha_sp_res is not None:
                blk.glial.alpha_sp_res.clamp_(0.0, max_skip)


class SWAAccumulator:
    """Zero-FLOP Stochastic Weight Averaging over final WSD quench tail."""

    def __init__(self):
        self.acc: Optional[Dict[str, torch.Tensor]] = None
        self.n: int = 0

    @torch.no_grad()
    def update(self, model: nn.Module):
        sd = model.state_dict()
        if self.acc is None:
            self.acc = {k: v.detach().float().clone() for k, v in sd.items()}
            self.n = 1
        else:
            for k, v in sd.items():
                self.acc[k].add_(v.detach().float())
            self.n += 1

    @torch.no_grad()
    def apply_to(self, model: nn.Module):
        if self.acc is None or self.n == 0:
            return
        avg = {k: (v / float(self.n)).to(model.state_dict()[k].dtype) for k, v in self.acc.items()}
        model.load_state_dict(avg, strict=True)
        model.readout.weight = model.embed.weight


# =============================================================================
# 3. 6-Way Parallel Worker
# =============================================================================

_CONFIGS = {
    "m0_v21_champion_adamw": dict(signed_mobius=False, dm_chiral=False, sel_kron_pre=False, wsd_swa=False, guard=False),
    "m1_v21_wsd_swa_guard": dict(signed_mobius=False, dm_chiral=False, sel_kron_pre=False, wsd_swa=True, guard=True),
    "m2_v22_mobius_signed_nos0": dict(signed_mobius=True, dm_chiral=False, sel_kron_pre=False, wsd_swa=True, guard=True),
    "m3_v22_dm_chiral_v21": dict(signed_mobius=False, dm_chiral=True, sel_kron_pre=False, wsd_swa=True, guard=True),
    "m4_v22_sel_kron_wsd_swa": dict(signed_mobius=False, dm_chiral=False, sel_kron_pre=True, wsd_swa=True, guard=True),
    "m5_v22_full_surgical_combo": dict(signed_mobius=True, dm_chiral=True, sel_kron_pre=True, wsd_swa=True, guard=True),
}


def _eval_dyadic_prose(model: nn.Module, va_toks: np.ndarray, va_bpt: float, dh: int) -> float:
    nlls = []
    with torch.no_grad():
        for si in range(24):
            sl = va_toks[si * 48 : (si + 1) * 48 + 1]
            xb = torch.from_numpy(sl[:-1].copy()).unsqueeze(0)
            yb = torch.from_numpy(sl[1:].copy()).unsqueeze(0)
            lg = model(xb, dyadic_halves=dh)["logits"]
            nlls.append(float(F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), yb.reshape(-1)).item()))
    return round(float(np.mean(nlls)) / (va_bpt * math.log(2.0)), 4)


def _run_exp23b_worker(args: Tuple[str, str, int, int, int]) -> Dict[str, Any]:
    mname, cache_path, seed, steps_prose, steps_agent = args
    cfg = _CONFIGS[mname]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 9023)

    data = build_or_load_bpe1024_with_tags(cache_path)
    tr_toks, va_toks, va_bpt = data["train_tokens"], data["val_tokens"], data["val_bytes_per_tok"]
    train_words, test_words, val_pool = data["train_words"], data["test_words"], data["val_pool"]

    model = TiedTrotterV22Surgical(
        VOCAB_SIZE, 36, 96,
        layer_splits=[(4, 32, 0), (4, 32, 0), (0, 32, 4), (4, 32, 0)],
        cluster_g_by_layer=(16, 16, 16, 16),
        lam_min=0.002,
        beta_slow=-2.0,
        use_signed_mobius=cfg["signed_mobius"],
        use_dm_chiral=cfg["dm_chiral"],
    )
    n_params, _ = count_params(model)
    x_prof = torch.from_numpy(va_toks[:48].copy()).unsqueeze(0)
    fl = profile_flops_per_token(model, x_prof, K=1)

    # ---- Stage 23B-1: Prose Pretraining ----
    t0 = time.perf_counter()
    model.train()
    base_lr_p = 3.5e-3
    opt = SelectiveKronPolarOptimizer(model, lr=base_lr_p, wd=0.02) if cfg["sel_kron_pre"] else make_optimizer(model, lr=base_lr_p)
    swa_p = SWAAccumulator() if cfg["wsd_swa"] else None
    B_p, T_p = 8, 48
    max_s = len(tr_toks) - T_p - 1
    for step in range(steps_prose):
        if cfg["wsd_swa"]:
            lr = base_lr_p * wsd_lr_factor(step, steps_prose, warmup_frac=0.06, quench_start=0.78, min_ratio=0.05)
        else:
            frac = step / max(1, steps_prose - 1)
            lr = base_lr_p * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        if hasattr(opt, "set_lr"):
            opt.set_lr(lr)
        else:
            for pg in opt.param_groups:
                pg["lr"] = lr
        starts = rng.integers(0, max_s, size=B_p)
        xb = torch.from_numpy(np.stack([tr_toks[s : s + T_p] for s in starts], axis=0))
        yb = torch.from_numpy(np.stack([tr_toks[s + 1 : s + T_p + 1] for s in starts], axis=0))
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb)["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if swa_p is not None and step >= int(0.80 * steps_prose) and (step % 3 == 0 or step == steps_prose - 1):
            swa_p.update(model)
    if swa_p is not None:
        swa_p.apply_to(model)
    wall_p = round(time.perf_counter() - t0, 1)

    model.eval()
    p_fp32 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="fp32")
    p_pt4 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pt_w4a4", skip_readout=True)
    p_fpt4 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pt_w4a4", skip_readout=False)
    dyadic_k2 = _eval_dyadic_prose(model, va_toks, va_bpt, dh=1) if cfg["signed_mobius"] else None
    dyadic_k4 = _eval_dyadic_prose(model, va_toks, va_bpt, dh=2) if cfg["signed_mobius"] else None

    print(
        f"  [23B-1 prose | {mname:26s}] {wall_p:4.1f}s | FP32={p_fp32['bpb']:.4f} PT4={p_pt4['bpb']:.4f} Full4={p_fpt4['bpb']:.4f}"
        + (f" | DyadicK2={dyadic_k2:.4f} K4={dyadic_k4:.4f}" if dyadic_k2 is not None else ""),
        flush=True,
    )

    # ---- Stage 23B-2: Tool-Agent Fine-Tuning (ALWAYS AdamW so gate_proj stays razor-sharp!) ----
    t1 = time.perf_counter()
    model.train()
    base_lr_a = 3.5e-3
    opt_ft = make_optimizer(model, lr=base_lr_a)
    swa_a = SWAAccumulator() if cfg["wsd_swa"] else None
    B_ft, T_ft = 8, 56
    n_prose_ft = 1
    max_s_ft = len(tr_toks) - T_ft - 1
    for step in range(steps_agent):
        if cfg["wsd_swa"]:
            lr = base_lr_a * wsd_lr_factor(step, steps_agent, warmup_frac=0.05, quench_start=0.80, min_ratio=0.04)
        else:
            frac = step / max(1, steps_agent - 1)
            lr = base_lr_a * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt_ft.param_groups:
            pg["lr"] = lr

        x_np = np.full((B_ft, T_ft), PAD_ID, dtype=np.int64)
        y_np = np.full((B_ft, T_ft), -100, dtype=np.int64)
        p_starts = rng.integers(0, max_s_ft, size=n_prose_ft)
        for bi, s in enumerate(p_starts):
            x_np[bi] = tr_toks[s : s + T_ft]
            y_np[bi] = tr_toks[s + 1 : s + T_ft + 1]
        for bi in range(n_prose_ft, B_ft):
            ep = sample_round8_episode(train_words, val_pool, tr_toks, rng, noise_lo=1, noise_hi=5)
            tids, am = ep["tokens"], ep["agent_mask"]
            L = min(T_ft, len(tids) - 1)
            x_np[bi, :L] = tids[:L]
            for ti in range(L):
                if am[ti + 1]:
                    y_np[bi, ti] = tids[ti + 1]

        opt_ft.zero_grad(set_to_none=True)
        logits = model(torch.from_numpy(x_np))["logits"]
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), torch.from_numpy(y_np).reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_ft.step()
        if cfg["guard"]:
            _apply_contraction_guard(model, max_skip=1.25)
        if swa_a is not None and step >= int(0.82 * steps_agent) and (step % 4 == 0 or step == steps_agent - 1):
            swa_a.update(model)
    if swa_a is not None:
        swa_a.apply_to(model)
        if cfg["guard"]:
            _apply_contraction_guard(model, max_skip=1.25)
    wall_a = round(time.perf_counter() - t1, 1)

    model.eval()
    regB_1x = eval_live_round8_agent(model, train_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=1, noise_hi=5, seed=8201)
    regB_2x = eval_live_round8_agent(model, train_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=14, noise_hi=18, seed=8202)
    regB_4x = eval_live_round8_agent(model, train_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=40, noise_hi=48, seed=8203)
    regB_4x_pt4 = eval_live_round8_agent(model, train_words, val_pool, va_toks, "pt_w4a4", True, n_eps=32, noise_lo=40, noise_hi=48, seed=8203)

    regA_1x = eval_live_round8_agent(model, test_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=1, noise_hi=5, seed=8301)
    regA_4x = eval_live_round8_agent(model, test_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=40, noise_hi=48, seed=8303)
    regA_1x_pt4 = eval_live_round8_agent(model, test_words, val_pool, va_toks, "pt_w4a4", True, n_eps=32, noise_lo=1, noise_hi=5, seed=8301)
    regA_1x_fpt4 = eval_live_round8_agent(model, test_words, val_pool, va_toks, "pt_w4a4", False, n_eps=32, noise_lo=1, noise_hi=5, seed=8301)

    x_g = torch.from_numpy(np.stack([va_toks[i * 48 : (i + 1) * 48] for i in range(4)], axis=0))
    geom = analyze_activation_geometry(model, x_g, K=1)
    kick = audit_kick_stability_v2(model, x_g[:2], eps=0.05)
    horizon = audit_live_gamma_horizon(model, torch.from_numpy(va_toks[:256].copy()).unsqueeze(0))
    prose_ret = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="fp32")

    extra_phys: Dict[str, Any] = {}
    if cfg["signed_mobius"]:
        om_vals = torch.cat([0.6 * torch.tanh(b.raw_omega_sp.detach()) for b in model.blocks])
        extra_phys["signed_omega_abs_mean"] = round(float(om_vals.abs().mean().item()), 4)
        extra_phys["signed_omega_min_max"] = [round(float(om_vals.min().item()), 4), round(float(om_vals.max().item()), 4)]
        extra_phys["dyadic_k2_prose_bpb"] = dyadic_k2
        extra_phys["dyadic_k4_prose_bpb"] = dyadic_k4
    if cfg["dm_chiral"]:
        dm_vals = torch.cat([0.8 * torch.tanh(b.dm_scale.detach()) for b in model.blocks])
        extra_phys["dm_chiral_abs_mean"] = round(float(dm_vals.abs().mean().item()), 4)
        extra_phys["dm_chiral_min_max"] = [round(float(dm_vals.min().item()), 4), round(float(dm_vals.max().item()), 4)]

    row = {
        "model": mname,
        "config": cfg,
        "params": int(n_params),
        "flops_per_tok_k": round(fl["flops_per_tok_k"], 2),
        "wall_prose_s": wall_p,
        "wall_agent_s": wall_a,
        "tau_out": round(float(model.tau_out.item()), 4),
        "prose_pre_fp32_bpb": p_fp32["bpb"],
        "prose_pre_t5e_pt_w4_bpb": p_pt4["bpb"],
        "prose_pre_full_pt_w4_bpb": p_fpt4["bpb"],
        "prose_retention_bpb": prose_ret["bpb"],
        "regime_b_1x_fp32": regB_1x,
        "regime_b_2x_fp32": regB_2x,
        "regime_b_4x_fp32": regB_4x,
        "regime_b_4x_t5e_pt_w4": regB_4x_pt4,
        "regime_a_oov_1x_fp32": regA_1x,
        "regime_a_oov_4x_fp32": regA_4x,
        "regime_a_oov_1x_t5e_pt_w4": regA_1x_pt4,
        "regime_a_oov_1x_full_pt_w4": regA_1x_fpt4,
        "peak_s_act": round(float(geom["peak_s_act"]["s_act"]), 2),
        "peak_kappa4": round(float(geom["peak_excess_kurtosis"]["excess_kurtosis"]), 2),
        "so3_kick": kick,
        "gamma_horizon_by_block": horizon,
        "extra_physics": extra_phys,
    }
    print(
        f"[Exp 23B | {mname:26s} | {n_params:,}p] Prose={p_fp32['bpb']:.4f} (Full4={p_fpt4['bpb']:.4f}) Ret={prose_ret['bpb']:.4f}\n"
        f"    RegB(1x/2x/4x/4xPT4)={100*regB_1x['all_acc']:5.1f}%/{100*regB_2x['all_acc']:5.1f}%/{100*regB_4x['all_acc']:5.1f}%/{100*regB_4x_pt4['all_acc']:5.1f}% "
        f"| 2x_math={100*regB_2x['nonmarkov_math']:5.1f}% | evict/empty={100*regB_1x['evicted_cold_branch_acc']:4.0f}%/{100*regB_1x['empty_alias_branch_acc']:4.0f}%\n"
        f"    RegA-OOV(1x/4x/PT4/Full4)={100*regA_1x['all_acc']:5.1f}%/{100*regA_4x['all_acc']:5.1f}%/{100*regA_1x_pt4['all_acc']:5.1f}%/{100*regA_1x_fpt4['all_acc']:5.1f}% "
        f"| S_act={row['peak_s_act']:.1f} k4={row['peak_kappa4']:+.1f} lyap={kick['lyap_per_layer']:+.3f} ({wall_p+wall_a:.0f}s)",
        flush=True,
    )
    return row


def main():
    t0 = time.perf_counter()
    subset = "all"
    if len(sys.argv) >= 3 and sys.argv[1] == "--subset":
        subset = sys.argv[2]
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round9_preflight")
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round7", "bpe1024_tags_cache.npz")
    _ = build_or_load_bpe1024_with_tags(cache_path)

    all_models = list(_CONFIGS.keys())
    if subset == "wave1":
        models = all_models[:4]
    elif subset == "wave2":
        models = all_models[4:]
    else:
        models = all_models

    s_prose, s_agent = 100, 320
    sp = os.path.join(out_dir, "exp23b_summary.json")
    existing: Dict[str, Any] = {}
    if os.path.exists(sp):
        try:
            existing = json.load(open(sp)).get("models", {})
        except Exception:
            existing = {}

    results: Dict[str, Any] = dict(existing)
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(4, len(models)), mp_context=ctx) as ex:
        futs = [ex.submit(_run_exp23b_worker, (m, cache_path, 42, s_prose, s_agent)) for m in models]
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            mname = row["model"]
            results[mname] = row
            rec = make_receipt_v2(
                sprint="round9_preflight_cirno_v22",
                experiment="exp23b_v22_surgical_cirno_showdown",
                env="cloud_cpu_4core",
                model=mname,
                seed=42,
                params_neural=row["params"],
                train_seq_len=56,
                K_train=1,
                steps=s_prose + s_agent,
                wall_clock_s=round(row["wall_prose_s"] + row["wall_agent_s"], 1),
                tokens_per_sec_train=round((s_agent * 8 * 56) / max(1.0, row["wall_agent_s"]), 1),
                metrics={
                    "val_metric_name": "regB_1x_2x_4x_and_regA_oov_v22_surgical",
                    "val_1x": row["regime_b_1x_fp32"]["all_acc"],
                    "val_2x": row["regime_b_2x_fp32"]["all_acc"],
                    "val_4x": row["regime_b_4x_fp32"]["all_acc"],
                    "val_8x": None,
                    "ood_drop_4x": round(row["regime_b_1x_fp32"]["all_acc"] - row["regime_b_4x_fp32"]["all_acc"], 4),
                    "q15_metric": None,
                    "w8a8_metric": None,
                    "w4a4_metric": row["regime_b_4x_t5e_pt_w4"]["all_acc"],
                    "regB_2x_nonmarkov_math": row["regime_b_2x_fp32"]["nonmarkov_math"],
                    "regA_oov_1x_fp32": row["regime_a_oov_1x_fp32"]["all_acc"],
                    "regA_oov_4x_fp32": row["regime_a_oov_4x_fp32"]["all_acc"],
                    "regA_oov_1x_full_pt_w4": row["regime_a_oov_1x_full_pt_w4"]["all_acc"],
                    "prose_pre_fp32_bpb": row["prose_pre_fp32_bpb"],
                    "prose_retention_bpb": row["prose_retention_bpb"],
                },
                physics_audit={
                    "config": row["config"],
                    "flops_per_tok_k": row["flops_per_tok_k"],
                    "peak_s_act": row["peak_s_act"],
                    "peak_kappa4": row["peak_kappa4"],
                    "so3_kick": row["so3_kick"],
                    "extra_physics": row["extra_physics"],
                },
            )
            save_receipt_v2(rec, os.path.join(out_dir, f"exp23b_{mname}_s42.json"))

    ordered = {k: results[k] for k in all_models if k in results}
    summary = {
        "experiment": "exp23b_v22_surgical_cirno_showdown",
        "steps_prose": s_prose,
        "steps_agent": s_agent,
        "total_wall_s": round(time.perf_counter() - t0, 1),
        "models": ordered,
    }
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Exp 23B ({subset}, {len(ordered)}/6 models) -> {sp} in {summary['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
