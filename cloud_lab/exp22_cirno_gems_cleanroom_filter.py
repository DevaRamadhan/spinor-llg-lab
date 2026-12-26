"""
Round 8 Phase 8.2b (Exp 22 — Clean-Room 2x2 Factorial Filter of Cirno's `MarsMV4` / Dec 24-26 Math Gems):
100% Clean-Room First-Principles PyTorch Implementation (ZERO external code copied; strict license hygiene!).

Tests the two highest-ROI mathematical upgrades extracted from `evaccorp/MarsMV4` & Dec 24-26 tweets in an
exact 2x2 factorial ablation directly on top of our Gate-8B champion `TrotterSpinor v2.1` (`(16,16,16,16)`,
RG log-spaced `gamma [16..4096t]`, sparse `beta [-0.5..-2.0]`, `Ewald lam_min=0.002`, `~496K` params):

  1. `v21_champion_adamw`        : Gate-8B Champion (2-stage overdamped Cayley midpoint + AdamW + Cosine)
  2. `v22_mobius_s0_adamw`       : Exact 1-step Cayley-Mobius PSL(2,C) LLG (SO(3) precession omega + hyperbolic
                                   Mobius Gilbert damping gamma + persistent Layer-0 S_0 tether) + AdamW + Cosine
  3. `v22_kron_polar_wsd`        : Gate-8B Champion + Clean-Room Kronecker-Polar (p=1/4, warm-started NS,
                                   Marchenko-Pastur RMT shrinkage, quintic Polar NS_5, Frobenius RMS grafting)
                                   + WSD (5% warmup -> 75% plateau -> 20% 1-sqrt(q) quench)
  4. `v22_combo_mobius_kron_wsd` : Full Synergistic Combo (Cayley-Mobius PSL(2,C) LLG + S_0 tether +
                                   Kronecker-Polar p=1/4 + WSD 1-sqrt(q))!

Also verifies two formal mathematical gates before training:
  - Gate M1 (Exact 12-FLOP Dyadic Halving on S^2): Phi(dt/2) o Phi(dt/2) == Phi(dt) to < 1e-13 in FP64,
    exact unit norm ||s||=1 to < 1e-14, PLUS zero-shot K=2 dyadic test-time refinement check!
  - Gate M2 (Exact Kronecker Inverse & Descent): Q = (P4 P4^T)^2 == C^{-1} to < 1e-10 under non-symmetric
    orthogonal gauge twist (kappa=64), and strict descent <M, U_MP> > 0!

Outputs:
  `cloud_lab/results/round8/exp22_*_s42.json` (Schema v2.0) + `exp22_summary.json`
"""

from __future__ import annotations
import concurrent.futures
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
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402


# =============================================================================
# 1. Clean-Room Exact 1-Step Cayley-Mobius PSL(2,C) LLG Integrator on S^2
# =============================================================================

def cayley_mobius_llg_s2(
    s: torch.Tensor,
    B_field: torch.Tensor,
    c_omega: torch.Tensor,
    gamma: torch.Tensor,
    u_max: float = 1.25,
    k_halves: int = 0,
) -> torch.Tensor:
    """Exact single-step PSL(2,C) ~ SO^+(3,1) loxodromic map on S^2 (zero sin/cos/exp, exact ||s'||=1!):
      1. Bounded Cayley SO(3) precession around B_field (max angle 2*atan(u_max) ~ 1.79 rad)
      2. Exact Mobius hyperbolic boost (Gilbert damping) along B_field on S^2
      3. Optional exact 12-FLOP algebraic dyadic halving (dt = 2^{-k_halves})!
    """
    b2 = (B_field * B_field).sum(dim=-1, keepdim=True)
    # Bounded Cayley rotation vector r
    alpha = c_omega / torch.sqrt(1.0 + (c_omega * c_omega) * b2 / (u_max * u_max))
    r = alpha * B_field
    # Bounded Mobius hyperbolic boost vector p (||p|| < 2 strictly!)
    sig = 0.5 * gamma / torch.sqrt(1.0 + b2)
    p = sig * B_field

    for _ in range(k_halves):
        r2 = (r * r).sum(dim=-1, keepdim=True)
        r = r / (1.0 + torch.sqrt(1.0 + r2))
        p2 = (p * p).sum(dim=-1, keepdim=True)
        p = p / (1.0 + torch.sqrt((1.0 - 0.25 * p2).clamp_min(1e-12)))

    # 1. Exact SO(3) Cayley precession: s_rot = s + 2/(1+|r|^2) * (r x s + r x (r x s))
    r2 = (r * r).sum(dim=-1, keepdim=True)
    c1 = cross3(r, s)
    c2 = cross3(r, c1)
    s_rot = s + (2.0 / (1.0 + r2)) * (c1 + c2)

    # 2. Exact Mobius (hyperbolic Pade Lorentz boost) Gilbert damping on S^2
    p2 = (p * p).sum(dim=-1, keepdim=True)
    p0 = 1.0 + 0.25 * p2
    ps = (p * s_rot).sum(dim=-1, keepdim=True)
    num = (p0 * p0 - p2) * s_rot + 2.0 * (ps + p0) * p
    den = (p0 * p0 + p2) + 2.0 * p0 * ps
    return num / den.clamp_min(1e-12)


class TrotterMobiusBlockV22(nn.Module):
    """Trotter-Strang Split-Operator Block upgraded with Exact Cayley-Mobius PSL(2,C) LLG + Persistent S_0 Tether!"""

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
        u_max: float = 1.25,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.h_max = float(h_max)
        self.u_max = float(u_max)
        ne, nd, ng = layer_split

        self.glial = TrotterGlialFieldV2(
            n_heads, ne, nd, ng, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min,
            spatial_bound=spatial_bound, v2_copy=True,
        )
        # Per-head learnable (omega, gamma) for exact PSL(2,C) Cayley-Mobius dynamics
        self.raw_omega_sp = nn.Parameter(torch.full((n_heads,), -1.0))   # gentle initial precession c_om ~ 0.15
        self.raw_gamma_sp = nn.Parameter(torch.full((n_heads,), 0.8))    # initial damping gam ~ 0.55
        self.raw_omega_loc = nn.Parameter(torch.full((n_heads,), -1.0))
        self.raw_gamma_loc = nn.Parameter(torch.full((n_heads,), 0.8))

        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)

        # Per-head geodesic tethers + persistent Layer-0 S_0 tether (`ext_s0`, init 0.0!)
        self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
        self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.2))
        self.ext_s0 = nn.Parameter(torch.zeros((1, 1, n_heads, 1)))

    def _mobius_step(
        self,
        s: torch.Tensor,
        h_raw: torch.Tensor,
        raw_om: torch.Tensor,
        raw_gam: torch.Tensor,
        k_halves: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = bound_field_so3(h_raw, self.h_max)
        c_om = (0.5 * F.softplus(raw_om))[None, None, :, None]
        gam = (0.8 * torch.sigmoid(raw_gam))[None, None, :, None]
        s_next = cayley_mobius_llg_s2(s, h, c_om, gam, u_max=self.u_max, k_halves=k_halves)
        return s_next, h

    def step_tick(
        self,
        s: torch.Tensor,
        h_anchor: torch.Tensor,
        s0: Optional[torch.Tensor] = None,
        k_halves: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        a_sp = self.glial(s)
        s_half, _ = self._mobius_step(s, a_sp + self.ext_sp * h_anchor, self.raw_omega_sp, self.raw_gamma_sp, k_halves=k_halves)
        ug = self.in_fuse(s_half.reshape(B, T, 3 * H))
        u, g = ug.chunk(2, dim=-1)
        h_nl = self.out_field(torch.tanh(g) * torch.tanh(u)).reshape(B, T, H, 3)
        h_loc_raw = h_nl + self.ext_loc * s_half
        if s0 is not None:
            h_loc_raw = h_loc_raw + self.ext_s0 * s0
        s_next, h_loc = self._mobius_step(s_half, h_loc_raw, self.raw_omega_loc, self.raw_gamma_loc, k_halves=k_halves)
        return s_next, h_loc


class TiedTrotterMobiusV22(nn.Module):
    """`TrotterSpinor v2.2`: RG multi-scale `gamma/beta` + Exact 1-Step Cayley-Mobius PSL(2,C) LLG + Persistent `S_0` Tether!"""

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
    ):
        super().__init__()
        if layer_splits is None:
            layer_splits = [(4, 32, 0), (4, 32, 0), (0, 32, 4), (4, 32, 0)]
        self.vocab_size = vocab_size
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.n_layers = len(layer_splits)
        self.K_per_layer = 1
        self.cluster_g_by_layer = tuple(cluster_g_by_layer)
        self.rg_multiscale = True

        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.04)

        blocks = []
        for sp, cg in zip(layer_splits, cluster_g_by_layer):
            blk = TrotterMobiusBlockV22(
                n_heads=n_heads,
                d_ff=d_ff,
                layer_split=sp,
                cluster_g=cg,
                d_k=4 * cg,
                lam_min=lam_min,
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
                s, h_last = blk.step_tick(s, h_anc, s0=s0, k_halves=dyadic_halves)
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
# 2. Clean-Room Kronecker-Polar (p=1/4, RMT Shrinkage, RMS Graft) + WSD 1-sqrt(q)
# =============================================================================

def wsd_lr_factor(step: int, total_steps: int, warmup_frac: float = 0.05, quench_start: float = 0.80, min_ratio: float = 0.02) -> float:
    """Clean-room Warmup -> Stable Plateau -> 1 - sqrt(q) Cooling Quench schedule."""
    prog = float(step) / float(max(1, total_steps - 1))
    if warmup_frac > 0.0 and prog < warmup_frac:
        return max(min_ratio, prog / warmup_frac)
    if prog < quench_start:
        return 1.0
    q = min(1.0, max(0.0, (prog - quench_start) / max(1e-6, 1.0 - quench_start)))
    return min_ratio + (1.0 - min_ratio) * (1.0 - math.sqrt(q))


def _tight_spec_bound_torch(S: torch.Tensor) -> float:
    """Continuous spectral upper bound min(||S||_inf, 1 + ||S - I||_F, Tr(S))."""
    d = S.shape[0]
    eye = torch.eye(d, dtype=S.dtype, device=S.device)
    inf_n = float(S.abs().sum(dim=1).max().item())
    frob_b = 1.0 + float((S - eye).norm().item())
    tr = max(1e-12, float(torch.trace(S).item()))
    return max(1e-12, min(inf_n, frob_b, tr))


def _ns_inv_sqrt_step(A: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    S = P.T @ (A @ P)
    alpha = _tight_spec_bound_torch(S)
    s_fac = min(1.0, 2.0 / alpha)
    d = A.shape[0]
    eye = torch.eye(d, dtype=A.dtype, device=A.device)
    return (0.5 * math.sqrt(s_fac)) * (P @ (3.0 * eye - s_fac * S))


def _refresh_p4_torch(C_hat: torch.Tensor, Z: torch.Tensor, P4: torch.Tensor, iters: int = 2) -> Tuple[torch.Tensor, torch.Tensor]:
    for _ in range(iters):
        Z = _ns_inv_sqrt_step(C_hat, Z)
        Z = 0.5 * (Z + Z.T)
    Y = 0.5 * (C_hat @ Z + Z @ C_hat)
    for _ in range(iters):
        P4 = _ns_inv_sqrt_step(Y, P4)
    return Z, P4


def _polar_ns5_torch(M: torch.Tensor, eps_ns: float = 1e-7) -> torch.Tensor:
    """5-step quintic Polar Newton-Schulz orthogonalization (standard Muon coefficients)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    fnorm = float(M.norm().item())
    if fnorm < eps_ns:
        return torch.zeros_like(M)
    tall = M.shape[0] > M.shape[1]
    X = (M.T if tall else M) / (fnorm + eps_ns)
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if tall else X


class CleanRoomKronPolarOptimizer:
    """Clean-room Hybrid Kronecker-Polar (p=1/4, RMT shrinkage, RMS grafting) for 2D body matrices + Decoupled AdamW for 1D/embed."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 3.5e-3,
        wd: float = 0.02,
        mu_mom: float = 0.90,
        beta_cov: float = 0.95,
        lam_min: float = 0.05,
        rms_mult: float = 0.20,
        refresh_every: int = 5,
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
            is_embed = ("embed" in name or "readout" in name)
            if p.ndim == 2 and (not is_embed) and min(p.shape) >= 2:
                m, n = int(p.shape[0]), int(p.shape[1])
                use_L = (m <= max_precond_dim)
                use_R = (n <= max_precond_dim)
                slot: Dict[str, Any] = {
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
                }
                self.mat_slots.append(slot)
            else:
                if p.ndim <= 1 or "bias" in name or "raw_" in name or "alpha_" in name or "tau_out" in name or "ext_" in name or "v_id_skip" in name:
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

            # Exact Frobenius RMS Grafting (matches AdamW per-element step RMS!)
            step_scale = self.lr * self.rms_mult * math.sqrt(float(max(m, n))) * (pol_norm / ump_norm)
            p.mul_(1.0 - self.lr * self.wd).add_(U_mp.to(p.dtype), alpha=-step_scale)


# =============================================================================
# 3. Formal Mathematical Gates M1 (Dyadic S^2 Halving) & M2 (Exact Q = C^-1 & Descent)
# =============================================================================

@torch.no_grad()
def verify_formal_math_gates() -> Dict[str, Any]:
    # Gate M1: Exact 12-FLOP Dyadic Halving in FP64 (Phi(0.5) o Phi(0.5) == Phi(1.0) & 4x Phi(0.25))
    torch.manual_seed(2201)
    s0 = normalize_s2(torch.randn(1, 32, 8, 3, dtype=torch.float64))
    B = torch.randn(1, 32, 8, 3, dtype=torch.float64) * 1.2
    c_om = torch.rand(1, 1, 8, 1, dtype=torch.float64) * 0.8 + 0.2
    gam = torch.rand(1, 1, 8, 1, dtype=torch.float64) * 0.6 + 0.1

    s_full = cayley_mobius_llg_s2(s0, B, c_om, gam, k_halves=0)
    s_h1 = cayley_mobius_llg_s2(s0, B, c_om, gam, k_halves=1)
    s_h2 = cayley_mobius_llg_s2(s_h1, B, c_om, gam, k_halves=1)
    s_q = s0.clone()
    for _ in range(4):
        s_q = cayley_mobius_llg_s2(s_q, B, c_om, gam, k_halves=2)

    dyadic_half_err = float((s_h2 - s_full).abs().max().item())
    dyadic_qtr_err = float((s_q - s_full).abs().max().item())
    norm_err = float((s_full.norm(dim=-1) - 1.0).abs().max().item())

    # Gate M2: Exact Q = (P4 P4^T)^2 == C^{-1} on kappa=64 SPD matrix under orthogonal twist + strict descent
    d = 16
    vals = torch.tensor([2.0 ** (-3.0 + 6.0 * i / (d - 1)) for i in range(d)], dtype=torch.float64)
    Q_orth, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    C = Q_orth @ torch.diag(vals) @ Q_orth.T
    O_twist, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    Z = torch.eye(d, dtype=torch.float64)
    P4 = O_twist.clone()
    Z, P4 = _refresh_p4_torch(C, Z, P4, iters=14)
    G = P4 @ P4.T
    Q_inv = G @ G
    q_rel_err = float(((Q_inv @ C - torch.eye(d, dtype=torch.float64)).norm() / math.sqrt(d)).item())
    M_test = torch.randn(d, d, dtype=torch.float64)
    U_mp = P4 @ _polar_ns5_torch(P4.T @ M_test @ P4) @ P4.T
    descent_ip = float((M_test * U_mp).sum().item())

    return {
        "gate_m1_dyadic_half_err_fp64": float(f"{dyadic_half_err:.3e}"),
        "gate_m1_dyadic_quarter_err_fp64": float(f"{dyadic_qtr_err:.3e}"),
        "gate_m1_unitarity_err_fp64": float(f"{norm_err:.3e}"),
        "gate_m1_pass": bool(max(dyadic_half_err, dyadic_qtr_err) < 1e-13 and norm_err < 1e-14),
        "gate_m2_q_inv_rel_err_fp64": float(f"{q_rel_err:.3e}"),
        "gate_m2_strict_descent_ip": round(descent_ip, 4),
        "gate_m2_pass": bool(q_rel_err < 1e-10 and descent_ip > 0.0),
    }


# =============================================================================
# 4. 4-Core Parallel Worker (2x2 Factorial Shootout!)
# =============================================================================

def _build_exp22_model(mname: str) -> Tuple[nn.Module, bool, bool]:
    """Returns `(model, use_mobius, use_kron_wsd)`."""
    splits = [(4, 32, 0), (4, 32, 0), (0, 32, 4), (4, 32, 0)]
    if mname == "v21_champion_adamw":
        m = TiedTrotterSpinorV21(
            VOCAB_SIZE, 36, 96, splits, cluster_g_by_layer=(16, 16, 16, 16),
            rg_multiscale=True, lam_min=0.002, beta_slow=-2.0,
        )
        return m, False, False
    if mname == "v22_mobius_s0_adamw":
        m = TiedTrotterMobiusV22(
            VOCAB_SIZE, 36, 96, splits, cluster_g_by_layer=(16, 16, 16, 16),
            lam_min=0.002, beta_slow=-2.0,
        )
        return m, True, False
    if mname == "v22_kron_polar_wsd":
        m = TiedTrotterSpinorV21(
            VOCAB_SIZE, 36, 96, splits, cluster_g_by_layer=(16, 16, 16, 16),
            rg_multiscale=True, lam_min=0.002, beta_slow=-2.0,
        )
        return m, False, True
    if mname == "v22_combo_mobius_kron_wsd":
        m = TiedTrotterMobiusV22(
            VOCAB_SIZE, 36, 96, splits, cluster_g_by_layer=(16, 16, 16, 16),
            lam_min=0.002, beta_slow=-2.0,
        )
        return m, True, True
    raise ValueError(mname)


def _run_exp22_worker(args: Tuple[str, str, int, int, int]) -> Dict[str, Any]:
    mname, cache_path, seed, steps_prose, steps_agent = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 8022)

    data = build_or_load_bpe1024_with_tags(cache_path)
    tr_toks = data["train_tokens"]
    va_toks = data["val_tokens"]
    va_bpt = data["val_bytes_per_tok"]
    train_words = data["train_words"]
    test_words = data["test_words"]
    val_pool = data["val_pool"]

    model, use_mobius, use_kron_wsd = _build_exp22_model(mname)
    n_params, _ = count_params(model)
    x_prof = torch.from_numpy(va_toks[:48].copy()).unsqueeze(0)
    fl = profile_flops_per_token(model, x_prof, K=1)

    # ---- Stage 22A: V=1,024 Tied BPE Prose Pretraining ----
    t0 = time.perf_counter()
    model.train()
    base_lr_p = 3.5e-3
    opt = CleanRoomKronPolarOptimizer(model, lr=base_lr_p, wd=0.02) if use_kron_wsd else make_optimizer(model, lr=base_lr_p)
    B_p, T_p = 8, 48
    max_s = len(tr_toks) - T_p - 1
    for step in range(steps_prose):
        if use_kron_wsd:
            lr = base_lr_p * wsd_lr_factor(step, steps_prose, warmup_frac=0.06, quench_start=0.78, min_ratio=0.05)
            opt.set_lr(lr)
        else:
            frac = step / max(1, steps_prose - 1)
            lr = base_lr_p * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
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
    wall_p = round(time.perf_counter() - t0, 1)

    model.eval()
    p_fp32 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="fp32")
    p_pt4 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pt_w4a4", skip_readout=True)
    p_pc4 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pc_ptk_w4a4", skip_readout=True)
    p_fpt4 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pt_w4a4", skip_readout=False)

    # Zero-shot dyadic step-halving test (K=2 half-steps at test time with ZERO retraining!)
    dyadic_k2_bpb = None
    if use_mobius:
        nlls = []
        with torch.no_grad():
            for si in range(24):
                sl = va_toks[si * 48 : (si + 1) * 48 + 1]
                xb = torch.from_numpy(sl[:-1].copy()).unsqueeze(0)
                yb = torch.from_numpy(sl[1:].copy()).unsqueeze(0)
                lg = model(xb, dyadic_halves=1)["logits"]
                nlls.append(float(F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), yb.reshape(-1)).item()))
        dyadic_k2_bpb = round(float(np.mean(nlls)) / (va_bpt * math.log(2.0)), 4)

    print(
        f"  [22A-prose | {mname:25s}] {wall_p:4.1f}s | FP32={p_fp32['bpb']:.4f} PT4={p_pt4['bpb']:.4f} FullPT4={p_fpt4['bpb']:.4f}"
        + (f" | DyadicK2={dyadic_k2_bpb:.4f}" if dyadic_k2_bpb is not None else ""),
        flush=True,
    )

    # ---- Stage 22B: Non-Markovian Multi-Hop + `<ERR_EVICTED>` Tool-Agent Fine-Tuning ----
    t1 = time.perf_counter()
    model.train()
    base_lr_a = 3.5e-3
    opt_ft = CleanRoomKronPolarOptimizer(model, lr=base_lr_a, wd=0.02) if use_kron_wsd else make_optimizer(model, lr=base_lr_a)
    B_ft, T_ft = 8, 56
    n_prose_ft = 1
    max_s_ft = len(tr_toks) - T_ft - 1
    for step in range(steps_agent):
        if use_kron_wsd:
            lr = base_lr_a * wsd_lr_factor(step, steps_agent, warmup_frac=0.05, quench_start=0.80, min_ratio=0.04)
            opt_ft.set_lr(lr)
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
        if step + 1 == steps_agent // 2:
            print(f"  [22B-agent | {mname:25s}] step {step+1}/{steps_agent} loss={loss.item():.3f} ({time.perf_counter()-t1:.1f}s)", flush=True)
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

    mobius_stats = None
    if use_mobius:
        mobius_stats = {
            "mean_c_omega_sp": round(float(np.mean([0.5 * F.softplus(b.raw_omega_sp).mean().item() for b in model.blocks])), 4),
            "mean_gamma_sp": round(float(np.mean([0.8 * torch.sigmoid(b.raw_gamma_sp).mean().item() for b in model.blocks])), 4),
            "mean_abs_ext_s0": round(float(np.mean([b.ext_s0.abs().mean().item() for b in model.blocks])), 4),
            "dyadic_k2_prose_bpb": dyadic_k2_bpb,
        }

    row = {
        "model": mname,
        "use_mobius": use_mobius,
        "use_kron_wsd": use_kron_wsd,
        "params": int(n_params),
        "flops_per_tok_k": round(fl["flops_per_tok_k"], 2),
        "delta_state_kb": round(model.delta_state_floats * 4 / 1024.0, 2),
        "wall_prose_s": wall_p,
        "wall_agent_s": wall_a,
        "tau_out": round(float(model.tau_out.item()), 4),
        "prose_pre_fp32_bpb": p_fp32["bpb"],
        "prose_pre_t5e_pt_w4_bpb": p_pt4["bpb"],
        "prose_pre_t5e_pc_w4_bpb": p_pc4["bpb"],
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
        "mobius_stats": mobius_stats,
    }
    print(
        f"[Exp 22 | {mname:25s} | {n_params:,}p] Prose={p_fp32['bpb']:.4f} (PT4={p_pt4['bpb']:.4f}, Full4={p_fpt4['bpb']:.4f})\n"
        f"    RegB(1x/2x/4x/4xPT4)={100*regB_1x['all_acc']:5.1f}%/{100*regB_2x['all_acc']:5.1f}%/{100*regB_4x['all_acc']:5.1f}%/{100*regB_4x_pt4['all_acc']:5.1f}% "
        f"| 2x_math={100*regB_2x['nonmarkov_math']:5.1f}% | 4x_v1={100*regB_4x['math_v1_acc']:4.0f}% | evict/empty={100*regB_1x['evicted_escalate']:4.0f}%/{100*regB_1x['retry_err_empty']:4.0f}%\n"
        f"    RegA-OOV(1x/4x/PT4/Full4)={100*regA_1x['all_acc']:5.1f}%/{100*regA_4x['all_acc']:5.1f}%/{100*regA_1x_pt4['all_acc']:5.1f}%/{100*regA_1x_fpt4['all_acc']:5.1f}% "
        f"| S_act={row['peak_s_act']:.1f} k4={row['peak_kappa4']:+.1f} lyap={kick['lyap_per_layer']:+.3f} ({wall_p+wall_a:.0f}s)",
        flush=True,
    )
    return row


def main():
    t0 = time.perf_counter()
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round8")
    os.makedirs(out_dir, exist_ok=True)

    gates = verify_formal_math_gates()
    print(f"[Exp 22 Formal Math Gates] M1_dyadic={gates['gate_m1_pass']} ({gates['gate_m1_dyadic_half_err_fp64']:.2e}) | "
          f"M2_kron_inv={gates['gate_m2_pass']} ({gates['gate_m2_q_inv_rel_err_fp64']:.2e}, ip={gates['gate_m2_strict_descent_ip']})", flush=True)
    assert gates["gate_m1_pass"] and gates["gate_m2_pass"], f"Formal math gate failed: {gates}"

    cache_path = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round7", "bpe1024_tags_cache.npz")
    data = build_or_load_bpe1024_with_tags(cache_path)

    models = [
        "v21_champion_adamw",
        "v22_mobius_s0_adamw",
        "v22_kron_polar_wsd",
        "v22_combo_mobius_kron_wsd",
    ]
    s_prose, s_agent = 100, 320
    results: Dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        futs = [ex.submit(_run_exp22_worker, (m, cache_path, 42, s_prose, s_agent)) for m in models]
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            results[row["model"]] = row

    ordered = {k: results[k] for k in models}
    for mname, row in ordered.items():
        rec = make_receipt_v2(
            sprint="round8_phase82b_cirno_cleanroom",
            experiment="exp22_cirno_gems_cleanroom_filter",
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
                "val_metric_name": "regB_1x_2x_4x_and_prose_cirno_factorial",
                "val_1x": row["regime_b_1x_fp32"]["all_acc"],
                "val_2x": row["regime_b_2x_fp32"]["all_acc"],
                "val_4x": row["regime_b_4x_fp32"]["all_acc"],
                "val_8x": None,
                "ood_drop_4x": round(row["regime_b_1x_fp32"]["all_acc"] - row["regime_b_4x_fp32"]["all_acc"], 4),
                "q15_metric": None,
                "w8a8_metric": None,
                "w4a4_metric": row["regime_b_4x_t5e_pt_w4"]["all_acc"],
                "regB_2x_nonmarkov_math": row["regime_b_2x_fp32"]["nonmarkov_math"],
                "regB_4x_math_v1_acc": row["regime_b_4x_fp32"]["math_v1_acc"],
                "regA_oov_1x_fp32": row["regime_a_oov_1x_fp32"]["all_acc"],
                "regA_oov_4x_fp32": row["regime_a_oov_4x_fp32"]["all_acc"],
                "regA_oov_1x_full_pt_w4": row["regime_a_oov_1x_full_pt_w4"]["all_acc"],
                "prose_pre_fp32_bpb": row["prose_pre_fp32_bpb"],
                "prose_pre_t5e_pt_w4_bpb": row["prose_pre_t5e_pt_w4_bpb"],
                "prose_pre_full_pt_w4_bpb": row["prose_pre_full_pt_w4_bpb"],
            },
            physics_audit={
                "use_mobius": row["use_mobius"],
                "use_kron_wsd": row["use_kron_wsd"],
                "flops_per_tok_k": row["flops_per_tok_k"],
                "peak_s_act": row["peak_s_act"],
                "peak_kappa4": row["peak_kappa4"],
                "so3_kick": row["so3_kick"],
                "mobius_stats": row["mobius_stats"],
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp22_{mname}_s42.json"))

    summary = {
        "experiment": "exp22_cirno_gems_cleanroom_filter",
        "formal_math_gates": gates,
        "steps_prose": s_prose,
        "steps_agent": s_agent,
        "total_wall_s": round(time.perf_counter() - t0, 1),
        "models": ordered,
    }
    sp = os.path.join(out_dir, "exp22_summary.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Exp 22 summary -> {sp} in {summary['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
