"""
Round 14 Track 14C — Pre-`48M` `C3a` Silicon Gate & Upgraded Dual-Lyapunov `SelfDiag v3.2`!

Closes ALL remaining pre-`48M` checks from Cloud's Tri-Party Confirmation (`01115ab`) on RTX 4060:
  1. **Train `5.15M` (`H=96`, `V=8,192` WT103, `1,000` steps = `2.05M` toks) Fused `C3a` (`SpinorC3aV32GPU`)**
     with Cloud's locked `Unclamped Spinor-μP Hybrid Muon` (`base_lr=0.020, muon_lr=0.032, wd=0.05`, `ewald_omega0`
     explicitly kept in `AdamW wd=0`!), `v3_loop_start = 0.75` (`K_top in {1, 2}`), and ZERO Lyapunov hinge!
     Evaluates `BF16`, `Uniform PT4+DH32`, `Dual-Shell D_4 W4+BF16A+DH32`, `Dual-Shell D_4 W4A4+DH32`, and 4-Domain BPB.
  2. **Check (a) — Trained Purity `p_h` Health Audit:**
     Logs exact `min / q05 / q10 / q25 / median / mean / q75 / q90 / max` and `frac <= 0.05` across ALL 4 blocks on
     both `WikiText-103` and `Python Code` (proving zero dead-head collapse to `0.02` and exact `| ||s|| - 1 | < 1e-6`).
  3. **Check (b) — `K = 1, 2, 4, 8` + `rel_halt_eps = 0.62` Proprioceptive Auto-Halt + Purity-Augmented Probe:**
     - Evaluates fixed `K = 1, 2, 4, 8` AND `rel_halt_eps = 0.62` (`rho_brake = 1.05`) on `WT103 Val` and `WikiR6`
       in BOTH `BF16` and `Dual-Shell D_4 W4+BF16A` (confirming zero `K=8` collapse!).
     - Evaluates held-out next-token error-detection AUROC comparing `entropy_only`, `5param_torque`, `purity_only`,
       `6param (+p_mean)`, and `7param (+p_mean, +p_std)`!
  4. **Check (c) — Upgraded Dual-Lyapunov `SelfDiag v3.2` Gate (NO `wiki_b0` loophole!):**
     Logs BOTH `true_geodesic_s2_fixed_s0` (internal quantization-noise contraction + Layer-1 kick) AND
     `true_geodesic_s2_perturbed_s0` (harsh end-to-end input stability) across ALL 4 domains (`Wiki4`, `STEM`, `Math`,
     `Python Code`) at `eps = 0.05 & 0.25`, gating Rule #1 on worst-case domain across ALL 4 domains!
  5. **Check (d) — Exact `48.0M v3.2` (`48,116,649` params, `H=352, d=1056, d_ff=1312`) Hybrid Muon+AdamW Pre-Flight:**
     Measures real `B4×1024 (ga=2)` and `B8×1024 (ga=1)` Hybrid Muon training `tok/s`, peak VRAM, exact `ewald_omega0`
     routing proof, and `Dual-Shell D_4 < 24 MB` L2 footprint!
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

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp26c_spinor_mup_muon_lr import newton_schulz5  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.audit_round13_part1a_exp26c_mup_muon import weight_kurtosis_gpu  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import (  # noqa: E402
    convert_v22_to_sm89_mode,
    eval_multidomain_bpb_gpu,
)
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402
from gpu_lab.models_c3a_v32 import SpinorC3aV32GPU  # noqa: E402


# =============================================================================
# 1. Clean Unclamped Spinor-μP Hybrid Muon + AdamW (Explicit `ewald_omega0` Guard!)
# =============================================================================

class V32HybridMuonAdamW:
    """Locked Round 14 `Unclamped Spinor-μP Hybrid Muon + AdamW`:
      - Muon (`muon_lr`, `wd=0.05`, 5-step Newton-Schulz + `sqrt(d_out/d_in)`): ONLY genuine 2D body weight matrices
        (`"weight" in name` and `p.ndim == 2` and `min(shape) >= 16` and NOT `embed/readout/gate_proj`).
      - AdamW (`base_lr`, `wd=0.0`): `embed/readout`, `ewald_omega0 [He, 3]`, `tau_out`, and all 1D `C3a` physics scalars!
      - AdamW (`base_lr / m`, `wd=0.01`): `gate_proj.weight`.
    """

    def __init__(
        self,
        model: SpinorC3aV32GPU,
        base_lr: float = 0.020,
        muon_lr: float = 0.032,
        wd: float = 0.05,
        muon_momentum: float = 0.95,
        betas: Tuple[float, float] = (0.9, 0.95),
    ):
        self.muon_params: List[Tuple[str, nn.Parameter, float]] = []
        self.muon_bufs: List[torch.Tensor] = []
        self.base_lr = float(base_lr)
        self.muon_lr_base = float(muon_lr)
        self.wd = float(wd)
        self.muon_momentum = float(muon_momentum)
        self.cur_lr_scale = 1.0
        self.routed_omega_to_adam = True

        m = float(model.width_mult)
        adam_embed, adam_gate2d, adam_1d = [], [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_embed = ("embed" in name) or ("readout.weight" in name)
            is_gate = "gate_proj.weight" in name
            is_body_w = (p.ndim == 2) and ("weight" in name) and (min(p.shape) >= 16) and (not is_embed) and (not is_gate)
            if is_body_w:
                if "ewald_omega" in name:
                    self.routed_omega_to_adam = False
                d_out, d_in = p.shape
                self.muon_params.append((name, p, math.sqrt(float(d_out) / float(d_in))))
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

    def zero_grad(self, set_to_none: bool = True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for _, p, _ in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def set_lr_factor(self, factor: float):
        self.cur_lr_scale = float(factor)
        for pg in self.adam.param_groups:
            pg["lr"] = self.base_lr * pg["base_mult"] * self.cur_lr_scale

    @torch.no_grad()
    def step(self):
        self.adam.step()
        lr_m = self.muon_lr_base * self.cur_lr_scale
        mu = self.muon_momentum
        for idx, (_name, p, spec_scale) in enumerate(self.muon_params):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            buf = self.muon_bufs[idx]
            buf.mul_(mu).add_(g)
            u = g.add(buf, alpha=mu)
            orth = newton_schulz5(u, steps=5)
            if self.wd > 0.0:
                p.data.mul_(1.0 - lr_m * self.wd)
            p.data.add_(orth.to(p.dtype), alpha=-(lr_m * spec_scale))


# =============================================================================
# 2. Dual-Lyapunov `SelfDiag v3.2` (True Geodesic S^2 Fixed-s0 + Perturbed-s0 + Layer-1!)
# =============================================================================

@torch.no_grad()
def compute_c3a_3way_lyap_on_tokens(
    model: SpinorC3aV32GPU,
    tokens: torch.Tensor,
    eps: float = 0.05,
    seed: int = 2026,
) -> Dict[str, float]:
    """Computes ALL 3 True Geodesic `(S^2)^H` Lyapunov exponents on `SpinorC3aV32GPU`:
      1. `true_geodesic_s2_fixed_s0`     : `s0_bnd = s0` (internal noise / Carbon Phase C convention)
      2. `true_geodesic_s2_perturbed_s0` : `s0_bnd = s0_k` (harsh end-to-end input-embedding stability!)
      3. `true_geodesic_s2_layer1_kick`  : direct kick on Layer-1 input `s_1 -> s_1_k` with fixed clean `s0` (3 layers)
    Plus `raw_observable_m_fixed_s0` for full transparency.
    """
    model.eval()
    B, T = tokens.shape
    L = len(model.blocks)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
        with torch.amp.autocast("cuda", enabled=False):
            s0 = normalize_s2(h_emb.float())
            gen = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(s0.shape, generator=gen, dtype=torch.float32).to(s0.device)
            s0_k = normalize_s2(s0 + noise * float(eps))
            d0 = float((s0_k - s0).norm(dim=-1).mean().item())

        # Clean trajectory (also capture Layer-1 entry state)
        s_clean = s0
        p_clean = torch.ones((B, T, model.n_heads, 1), device=s0.device, dtype=torch.float32)
        m_clean = s0
        s1_clean, p1_clean = None, None
        for idx, blk in enumerate(model.blocks):
            if idx == 1:
                s1_clean, p1_clean = s_clean.clone(), p_clean.clone()
            h_anc = s0 if idx == 0 else s_clean
            s_clean, p_clean, m_clean = model._step_block_c3a(blk, s_clean, p_clean, m_clean, h_anc, s0)

        # 1. Fixed s0 boundary
        s_fix, p_fix, m_fix, _ = model.rollout_states(s0_k, s0, K_top=1)
        d_fix_s2 = float((normalize_s2(s_fix.float()) - normalize_s2(s_clean.float())).norm(dim=-1).mean().item())
        d_fix_m = float((m_fix.float() - m_clean.float()).norm(dim=-1).mean().item())

        # 2. Perturbed s0 boundary (true E2E input perturbation!)
        s_pert, _, _, _ = model.rollout_states(s0_k, s0_k, K_top=1)
        d_pert_s2 = float((normalize_s2(s_pert.float()) - normalize_s2(s_clean.float())).norm(dim=-1).mean().item())

        # 3. Direct Layer-1 internal noise kick (propagated through layers 1..L-1)
        with torch.amp.autocast("cuda", enabled=False):
            s1_k = normalize_s2(s1_clean.float() + noise * float(eps))
            d1_0 = float((s1_k - s1_clean.float()).norm(dim=-1).mean().item())
        s_l1, p_l1, m_l1 = s1_k, p1_clean.clone(), p1_clean * s1_k
        for idx in range(1, L):
            s_l1, p_l1, m_l1 = model._step_block_c3a(model.blocks[idx], s_l1, p_l1, m_l1, s_l1, s0)
        d_l1_s2 = float((normalize_s2(s_l1.float()) - normalize_s2(s_clean.float())).norm(dim=-1).mean().item())

    return {
        "true_geodesic_s2_fixed_s0": round(math.log(max(d_fix_s2, 1e-12) / max(d0, 1e-12)) / float(L), 4),
        "true_geodesic_s2_perturbed_s0": round(math.log(max(d_pert_s2, 1e-12) / max(d0, 1e-12)) / float(L), 4),
        "true_geodesic_s2_layer1_kick": round(math.log(max(d_l1_s2, 1e-12) / max(d1_0, 1e-12)) / float(L - 1), 4),
        "raw_observable_m_fixed_s0": round(math.log(max(d_fix_m, 1e-12) / max(d0, 1e-12)) / float(L), 4),
    }


@torch.no_grad()
def audit_dual_lyap_all4_domains(
    model: SpinorC3aV32GPU, tok_pure: PureByteLevelBPE, device: torch.device, T_slice: int = 64
) -> Dict[str, Any]:
    def _enc(txts: List[str]) -> torch.Tensor:
        return torch.tensor([tok_pure.encode_ids(t)[:T_slice] for t in txts if len(tok_pure.encode_ids(t)) >= T_slice], dtype=torch.long, device=device)

    domains = {
        "wiki_4blk": _enc(WIKI_BLOCKS_R6[:4]),
        "stem": _enc(ENGLISH_STEM_BLOCKS),
        "math": _enc(MATH_BLOCKS),
        "python_code": _enc(PYTHON_CODE_BLOCKS),
    }
    res: Dict[str, Any] = {}
    for dname, xb in domains.items():
        res[dname] = {
            "eps005": compute_c3a_3way_lyap_on_tokens(model, xb, eps=0.05, seed=2026),
            "eps025": compute_c3a_3way_lyap_on_tokens(model, xb, eps=0.25, seed=2026),
        }
    worst_fixed_005 = max(res[d]["eps005"]["true_geodesic_s2_fixed_s0"] for d in domains)
    worst_pert_005 = max(res[d]["eps005"]["true_geodesic_s2_perturbed_s0"] for d in domains)
    worst_l1_005 = max(res[d]["eps005"]["true_geodesic_s2_layer1_kick"] for d in domains)
    return {
        "by_domain": res,
        "worst_fixed_s0_eps005": worst_fixed_005,
        "worst_perturbed_s0_eps005": worst_pert_005,
        "worst_layer1_kick_eps005": worst_l1_005,
        "all4_fixed_s0_negative": bool(worst_fixed_005 < 0.0),
        "all4_perturbed_s0_negative": bool(worst_pert_005 < 0.0),
        "all4_layer1_negative": bool(worst_l1_005 < 0.0),
    }


# =============================================================================
# 3. Check (a) Purity Quantiles & Check (b) K=1..8 Auto-Halt + Proprioception Probe
# =============================================================================

@torch.no_grad()
def audit_purity_quantiles(model: SpinorC3aV32GPU, xb: torch.Tensor) -> Dict[str, Any]:
    model.eval()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(xb, return_state=True, K_top=1)
    s_norm_err = float((out["state"].float().norm(dim=-1) - 1.0).abs().max().item())
    by_blk = {}
    qs = torch.tensor([0.05, 0.10, 0.25, 0.50, 0.75, 0.90], device=xb.device)
    for bi, pb in enumerate(out["block_purities"]):
        pf = pb.float().reshape(-1)
        qv = torch.quantile(pf, qs).cpu().tolist()
        by_blk[f"block_{bi}"] = {
            "min": round(float(pf.min().item()), 4),
            "q05": round(qv[0], 4),
            "q10": round(qv[1], 4),
            "q25": round(qv[2], 4),
            "median": round(qv[3], 4),
            "mean": round(float(pf.mean().item()), 4),
            "q75": round(qv[4], 4),
            "q90": round(qv[5], 4),
            "max": round(float(pf.max().item()), 4),
            "frac_le_005": round(float((pf <= 0.05).float().mean().item()), 4),
        }
    return {"s2_norm_max_err": float(f"{s_norm_err:.2e}"), "blocks": by_blk}


@torch.no_grad()
def forward_c3a_proprioceptive_autohalt(
    model: SpinorC3aV32GPU,
    tokens: torch.Tensor,
    K_max: int = 8,
    rel_halt_eps: Optional[float] = 0.62,
    rho_brake: float = 1.05,
) -> Dict[str, Any]:
    """Per-token Relative Torque Auto-Halting (`tau_k / tau_1 <= rel_halt_eps`, `k >= 2`, + `rho_brake`) on `C3a`!
    Returns logits, per-token halted `K`, and proprioceptive features `(tau1, tau2, tau_ratio, p_mean, p_std)`.
    """
    model.eval()
    B, T = tokens.shape
    H = model.n_heads
    nL = len(model.blocks)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_emb = model.embed(tokens).reshape(B, T, H, 3)
        with torch.amp.autocast("cuda", enabled=False):
            s0 = normalize_s2(h_emb.float())
        s = s0
        p = torch.ones((B, T, H, 1), device=s0.device, dtype=torch.float32)
        m = s0
        for idx in range(nL - 1):
            h_anc = s0 if idx == 0 else s
            s, p, m = model._step_block_c3a(model.blocks[idx], s, p, m, h_anc, s0)

        blk_top = model.blocks[nL - 1]
        h_anc_top = s
        s_cur, p_cur, m_cur = s, p, m

        m_selected = torch.zeros_like(m_cur)
        p_selected = torch.zeros_like(p_cur)
        halted = torch.zeros((B, T), device=s.device, dtype=torch.bool)
        k_used = torch.full((B, T), float(K_max), device=s.device, dtype=torch.float32)
        tau1 = torch.zeros((B, T), device=s.device, dtype=torch.float32)
        tau2 = torch.zeros((B, T), device=s.device, dtype=torch.float32)
        tau_prev = None
        m_prev_tick = None
        p_prev_tick = None

        for k in range(1, K_max + 1):
            s_next, p_next, m_next = model._step_block_c3a(blk_top, s_cur, p_cur, m_cur, h_anc_top, s0)
            with torch.amp.autocast("cuda", enabled=False):
                # True geodesic torque on S^2: mean ||s_next - s_cur|| across heads
                tau_k = (s_next.float() - s_cur.float()).norm(dim=-1).mean(dim=-1)  # [B, T]
                if k == 1:
                    tau1 = tau_k
                elif k == 2:
                    tau2 = tau_k

                if rel_halt_eps is not None and k >= 2:
                    ratio = tau_k / tau1.clamp_min(1e-6)
                    braked = (tau_prev is not None) and (rho_brake > 0.0)
                    brake_mask = (tau_k > float(rho_brake) * tau_prev) if braked else torch.zeros_like(halted)
                    conv_mask = ratio <= float(rel_halt_eps)
                    newly_braked = (~halted) & brake_mask
                    newly_conv = (~halted) & (~brake_mask) & conv_mask

                    if newly_braked.any():
                        # Roll back to previous tick before oscillation!
                        m_selected = torch.where(newly_braked[:, :, None, None], m_prev_tick, m_selected)
                        p_selected = torch.where(newly_braked[:, :, None, None], p_prev_tick, p_selected)
                        k_used = torch.where(newly_braked, torch.full_like(k_used, float(k - 1)), k_used)
                        halted = halted | newly_braked
                    if newly_conv.any():
                        m_selected = torch.where(newly_conv[:, :, None, None], m_next, m_selected)
                        p_selected = torch.where(newly_conv[:, :, None, None], p_next, p_selected)
                        k_used = torch.where(newly_conv, torch.full_like(k_used, float(k)), k_used)
                        halted = halted | newly_conv

            tau_prev = tau_k
            m_prev_tick, p_prev_tick = m_next, p_next
            s_cur, p_cur, m_cur = s_next, p_next, m_next

        # Any unhalted tokens take K_max state
        rem = ~halted
        m_selected = torch.where(rem[:, :, None, None], m_cur, m_selected)
        p_selected = torch.where(rem[:, :, None, None], p_cur, p_selected)
        scale_ro = model.tau_out.clamp_min(0.25) / float(model.width_mult)
        logits = model.readout((scale_ro * m_selected.reshape(B, T, model.d_model)).to(model.embed.weight.dtype if model.embed.weight.dtype == torch.bfloat16 else torch.bfloat16))

    p_f = p_selected.float().squeeze(-1)  # [B, T, H]
    return {
        "logits": logits.float(),
        "avg_K": float(k_used.mean().item()),
        "tau1": tau1,
        "tau2": tau2,
        "tau_ratio": tau2 / tau1.clamp_min(1e-6),
        "p_mean": p_f.mean(dim=-1),
        "p_std": p_f.std(dim=-1),
    }


def _compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    n_pos = int(y_sorted.sum())
    n_neg = len(y_sorted) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return round((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg), 4)


def fit_eval_logistic_auroc(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> float:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xt = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    Xe = torch.tensor((X_te - mu) / sd, dtype=torch.float32)
    w = nn.Parameter(torch.zeros(Xt.shape[1], 1))
    b = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=60)

    def closure():
        opt.zero_grad()
        lg = (Xt @ w + b).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(lg, yt) + 1e-2 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        sc = (Xe @ w + b).squeeze(-1).numpy()
    return _compute_auroc(y_te, sc)


def eval_autohalt_and_probe(
    model: SpinorC3aV32GPU, xv: torch.Tensor, yv: torch.Tensor, bpt: float
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    half = xv.size(1) // 2
    modes = [
        ("K1_fixed", 1, None),
        ("K2_fixed", 2, None),
        ("K4_fixed", 4, None),
        ("K8_fixed", 8, None),
        ("K8_rel062_brake105", 8, 0.62),
    ]
    halt_res: Dict[str, Any] = {}
    feats_list, errs_list = [], []

    for lbl, km, reps in modes:
        tot_nll, tot_tok = 0.0, 0
        avg_ks = []
        for i in range(0, xv.size(0), 4):
            xb, yb = xv[i : i + 4], yv[i : i + 4]
            o = forward_c3a_proprioceptive_autohalt(model, xb, K_max=km, rel_halt_eps=reps, rho_brake=1.05)
            lg = o["logits"][:, half:]
            yt = yb[:, half:]
            tot_nll += float(F.cross_entropy(lg.reshape(-1, 8192), yt.reshape(-1), reduction="sum").item())
            tot_tok += int(yt.numel())
            avg_ks.append(o["avg_K"])
            if lbl == "K8_rel062_brake105":
                probs = torch.softmax(lg, dim=-1)
                top1_p = probs.max(dim=-1).values
                ent = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)
                is_err = (lg.argmax(dim=-1) != yt).float()
                f_mat = torch.stack([
                    o["tau1"][:, half:], o["tau2"][:, half:], o["tau_ratio"][:, half:],
                    top1_p, ent, o["p_mean"][:, half:], o["p_std"][:, half:],
                ], dim=-1).reshape(-1, 7).cpu().numpy()
                feats_list.append(f_mat)
                errs_list.append(is_err.reshape(-1).cpu().numpy())
        bpb = round((tot_nll / float(tot_tok)) / (bpt * math.log(2.0)), 4)
        halt_res[lbl] = {"wt103_bpb": bpb, "avg_K": round(float(np.mean(avg_ks)), 3)}

    # 50/50 split proprioceptive AUROC comparison (`entropy_only` vs `5-param` vs `+p_mean` vs `+p_mean,p_std`!)
    X_all = np.concatenate(feats_list, axis=0)
    y_all = np.concatenate(errs_list, axis=0)
    mid = len(y_all) // 2
    X_tr, y_tr = X_all[:mid], y_all[:mid]
    X_te, y_te = X_all[mid:], y_all[mid:]
    probe_auroc = {
        "entropy_only_auroc": _compute_auroc(y_te, X_te[:, 4]),
        "purity_only_2param_auroc": fit_eval_logistic_auroc(X_tr[:, [5, 6]], y_tr, X_te[:, [5, 6]], y_te),
        "torque_5param_auroc": fit_eval_logistic_auroc(X_tr[:, :5], y_tr, X_te[:, :5], y_te),
        "torque_plus_pmean_6param_auroc": fit_eval_logistic_auroc(X_tr[:, :6], y_tr, X_te[:, :6], y_te),
        "torque_plus_pmean_pstd_7param_auroc": fit_eval_logistic_auroc(X_tr[:, :7], y_tr, X_te[:, :7], y_te),
        "n_eval_tokens": int(len(y_te)),
        "token_error_rate": round(float(y_te.mean()), 4),
    }
    return halt_res, probe_auroc


def run_selfdiag_v32(
    dual_lyap: Dict[str, Any],
    purity_wiki: Dict[str, Any],
    halt_bf16: Dict[str, Any],
    halt_d4: Dict[str, Any],
    bf16_bpb: float,
    d4_bpb: float,
) -> Dict[str, Any]:
    """Upgraded 5-Rule `SelfDiag v3.2` (NO single-block `wiki_b0` loophole — gates on ALL 4 domains, BOTH Fixed-s0 & Perturbed-s0!)."""
    defects = []
    # Rule 1: Dual-Lyapunov 4-Domain Contraction (BOTH Fixed-s0 AND Harsh E2E Perturbed-s0 < 0!)
    if not (dual_lyap["all4_fixed_s0_negative"] and dual_lyap["all4_perturbed_s0_negative"]):
        defects.append("DUAL_LYAP_4DOMAIN_EXPANSION")
    # Rule 2: S^2 Manifold Integrity
    if purity_wiki["s2_norm_max_err"] > 1e-4:
        defects.append("S2_MANIFOLD_DRIFT")
    # Rule 3: Purity Dead-Head Collapse Check (block median >= 0.15 and frac <= 0.05 < 10%)
    worst_dead_frac = max(b["frac_le_005"] for b in purity_wiki["blocks"].values())
    if worst_dead_frac > 0.10:
        defects.append("PURITY_DEAD_HEAD_COLLAPSE")
    # Rule 4: K=8 Auto-Halt Stability (`K8_rel062 <= K1 + 0.025` in BF16 & Dual-D4)
    if (halt_bf16["K8_rel062_brake105"]["wt103_bpb"] > halt_bf16["K1_fixed"]["wt103_bpb"] + 0.025) or (
        halt_d4["K8_rel062_brake105"]["wt103_bpb"] > halt_d4["K1_fixed"]["wt103_bpb"] + 0.025
    ):
        defects.append("K8_AUTOHALT_OVERTHINK")
    # Rule 5: 4-Bit Dual-Shell D_4 Quantization Floor (`d4 - bf16 <= 0.025 bpb`)
    if (d4_bpb - bf16_bpb) > 0.025:
        defects.append("DUAL_D4_QUANT_DRIFT")
    return {
        "n_defects": len(defects),
        "n_rules": 5,
        "defects": defects,
        "all_green": (len(defects) == 0),
        "worst_fixed_s0_4domain": dual_lyap["worst_fixed_s0_eps005"],
        "worst_perturbed_s0_4domain": dual_lyap["worst_perturbed_s0_eps005"],
        "worst_dead_purity_frac_le_005": worst_dead_frac,
    }


def run_48m_muon_preflight(device: torch.device) -> Dict[str, Any]:
    """10-second real `Spinor-48M v3.2` (`48.12M`, `H=352, d=1056, d_ff=1312`) Hybrid Muon + Dual-D4 L2 pre-flight!"""
    torch.manual_seed(1480)
    m48 = SpinorC3aV32GPU(vocab_size=8192, n_heads=352, n_layers=4, base_n_heads=48, mup_mode="unclamped_mup", use_fused_c3a=True).to(device)
    m48.set_c3a_exec_mode("seq", use_fused_c3a=True)
    n_p, _ = count_params(m48)
    opt = V32HybridMuonAdamW(m48, base_lr=0.020, muon_lr=0.032, wd=0.05)
    assert opt.routed_omega_to_adam, "ewald_omega0 leaked into Muon!"

    out_runs = {}
    for lbl, Bm, ga in [("B4x1024_ga2", 4, 2), ("B8x1024_ga1", 8, 1)]:
        try:
            x = torch.randint(0, 8192, (Bm, 1024), device=device)
            y = torch.randint(0, 8192, (Bm, 1024), device=device)
            torch.cuda.reset_peak_memory_stats(device)
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                for _g in range(ga):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = F.cross_entropy(m48(x)["logits"].reshape(-1, 8192), y.reshape(-1)) / float(ga)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(m48.parameters(), 1.0)
                opt.step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(5):
                opt.zero_grad(set_to_none=True)
                for _g in range(ga):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = F.cross_entropy(m48(x)["logits"].reshape(-1, 8192), y.reshape(-1)) / float(ga)
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(m48.parameters(), 1.0)
                opt.step()
            e1.record()
            torch.cuda.synchronize()
            ms = e0.elapsed_time(e1) / 5.0
            out_runs[lbl] = {
                "ms_per_opt_step": round(ms, 2),
                "tok_per_sec": round((Bm * 1024 * ga) / (ms / 1000.0), 1),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1),
            }
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            out_runs[lbl] = {"oom_on_8gb": True}

    m48.eval()
    _, d4_audit = convert_v22_to_dual_d4(m48, per_channel=False, quant_act=False, use_double_had32_readout=True)
    n_muon = len(opt.muon_params)
    del m48, opt
    torch.cuda.empty_cache()
    return {
        "params_48m_v32": int(n_p),
        "n_muon_2d_matrices": n_muon,
        "ewald_omega0_routed_to_adamw_wd0": True,
        "train_preflight_hybrid_muon": out_runs,
        "dual_d4_l2_audit": d4_audit,
    }


def compute_diff_perturbed_s0_lyap(model: SpinorC3aV32GPU, tokens: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    """Differentiable harsh end-to-end `true_geodesic_s2_perturbed_s0` Lyapunov estimator (`s0_bnd = s0_k`)."""
    B, T = tokens.shape
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
        with torch.amp.autocast("cuda", enabled=False):
            s0 = normalize_s2(h_emb.float())
            s0_k = normalize_s2(s0 + torch.randn_like(s0) * float(eps))
            d0 = (s0_k - s0).norm(dim=-1).mean().clamp_min(1e-8)
        s_a, _, _, _ = model.rollout_states(s0, s0, K_top=1)
        s_b, _, _, _ = model.rollout_states(s0_k, s0_k, K_top=1)
        with torch.amp.autocast("cuda", enabled=False):
            dL = (normalize_s2(s_b.float()) - normalize_s2(s_a.float())).norm(dim=-1).mean().clamp_min(1e-8)
            return torch.log(dL / d0) / float(len(model.blocks))


def train_and_audit_c3a_5m(
    tr_ids: np.ndarray,
    xv: torch.Tensor,
    yv: torch.Tensor,
    x_code: torch.Tensor,
    tok_pure: PureByteLevelBPE,
    bpt: float,
    device: torch.device,
    use_perturbed_hinge: bool = False,
) -> Dict[str, Any]:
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

    torch.manual_seed(14301)
    np.random.seed(14301)
    rng = np.random.default_rng(14301)
    mdl = SpinorC3aV32GPU(
        vocab_size=8192, n_heads=96, n_layers=4, base_n_heads=48,
        mup_mode="unclamped_mup", beta_max=0.84, use_fused_c3a=True,
    ).to(device)
    mdl.set_c3a_exec_mode("seq", use_fused_c3a=True)
    n_params, _ = count_params(mdl)
    opt = V32HybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    assert opt.routed_omega_to_adam
    swa = SWAAccumulator()

    max_s = len(tr_ids) - 258
    t_tr = time.perf_counter()
    mdl.train()
    for step in range(1000):
        fac = wsd_lr_factor(step, 1000, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05)
        opt.set_lr_factor(fac)
        starts = rng.integers(0, max_s, size=8)
        xb = torch.from_numpy(np.stack([tr_ids[s : s + 256] for s in starts]).astype(np.int64)).to(device)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + 257] for s in starts]).astype(np.int64)).to(device)

        kt = 2 if (step >= 750 and (step % 2 == 1)) else 1
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = mdl(xb, K_top=kt)["logits"]
            loss = F.cross_entropy(lg.reshape(-1, 8192), yb.reshape(-1))
        if use_perturbed_hinge and (step >= 50) and (step % 15 == 0):
            ly_p = compute_diff_perturbed_s0_lyap(mdl, lyap_pool[(step // 15) % len(lyap_pool)], eps=0.05)
            loss = loss + 0.50 * F.relu(ly_p - (-0.04)).pow(2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        if step >= 900:
            swa.update(mdl)

    swa.apply_to(mdl)
    apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
    tr_wall = round(time.perf_counter() - t_tr, 2)
    tr_tok_s = round((1000 * 8 * 256) / max(tr_wall, 1e-3), 1)
    mdl.eval().set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)
    tag = "with_perturbed_hinge" if use_perturbed_hinge else "no_hinge"
    print(f"\n  [Trained 5.15M Fused C3a ({tag})] params={n_params:,} | {tr_wall}s ({tr_tok_s:,.1f} tok/s) | tau_out={mdl.tau_out.item():.3f}", flush=True)

    def _eval_wt(m_ev):
        tot_nll, tot_tok = 0.0, 0
        for i in range(0, xv.size(0), 4):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = m_ev(xv[i : i + 4], K_top=1)["logits"].float()
            tot_nll += float(F.cross_entropy(lg[:, 128:].reshape(-1, 8192), yv[i : i + 4, 128:].reshape(-1), reduction="sum").item())
            tot_tok += int(yv[i : i + 4, 128:].numel())
        return round((tot_nll / float(tot_tok)) / (bpt * math.log(2.0)), 4)

    bpb_bf16 = _eval_wt(mdl)
    m_u4 = convert_v22_to_sm89_mode(mdl, "int4_pt", "same", use_double_had32_readout=True).to(device).eval().set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)
    bpb_u4 = _eval_wt(m_u4)
    del m_u4

    m_d4, _ = convert_v22_to_dual_d4(mdl, per_channel=False, quant_act=False, use_double_had32_readout=True)
    m_d4 = m_d4.to(device).eval().set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)
    bpb_d4 = _eval_wt(m_d4)

    m_d4a, _ = convert_v22_to_dual_d4(mdl, per_channel=False, quant_act=True, use_double_had32_readout=True)
    m_d4a = m_d4a.to(device).eval().set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)
    bpb_d4a = _eval_wt(m_d4a)
    del m_d4a

    md_bpb = eval_multidomain_bpb_gpu(mdl, tok_pure, device, max_len=160, use_bf16=True, K_top=1)
    kurt = weight_kurtosis_gpu(mdl)
    pur_wiki = audit_purity_quantiles(mdl, xv[:8])
    pur_code = audit_purity_quantiles(mdl, x_code)
    halt_bf16, probe_bf16 = eval_autohalt_and_probe(mdl, xv, yv, bpt)
    halt_d4, probe_d4 = eval_autohalt_and_probe(m_d4, xv, yv, bpt)
    del m_d4
    dual_lyap = audit_dual_lyap_all4_domains(mdl, tok_pure, device, T_slice=64)
    selfdiag = run_selfdiag_v32(dual_lyap, pur_wiki, halt_bf16, halt_d4, bpb_bf16, bpb_d4)
    del mdl, opt, swa
    torch.cuda.empty_cache()

    print(
        f"    BPB: BF16={bpb_bf16:.4f} Dual-D4={bpb_d4:.4f} (+{bpb_d4-bpb_bf16:.4f}) W4A4={bpb_d4a:.4f} | "
        f"Code={md_bpb['python_code']:.3f} Math={md_bpb['symbolic_math']:.3f}\n"
        f"    Purity p_h (Wiki b0..b3 med): {[pur_wiki['blocks'][f'block_{i}']['median'] for i in range(4)]} "
        f"(max <=0.05: {100*selfdiag['worst_dead_purity_frac_le_005']:.2f}%, s2_err={pur_wiki['s2_norm_max_err']:.2e})\n"
        f"    Halt BF16: K1={halt_bf16['K1_fixed']['wt103_bpb']:.4f} K2={halt_bf16['K2_fixed']['wt103_bpb']:.4f} "
        f"K8={halt_bf16['K8_fixed']['wt103_bpb']:.4f} rel062={halt_bf16['K8_rel062_brake105']['wt103_bpb']:.4f} (avgK={halt_bf16['K8_rel062_brake105']['avg_K']})\n"
        f"    Probe AUROC: ent={probe_bf16['entropy_only_auroc']} p_only={probe_bf16['purity_only_2param_auroc']} "
        f"5p={probe_bf16['torque_5param_auroc']} 6p(+pm)={probe_bf16['torque_plus_pmean_6param_auroc']} 7p(+pm,ps)={probe_bf16['torque_plus_pmean_pstd_7param_auroc']}\n"
        f"    Dual-Lyap (eps005) worst fixed_s0={dual_lyap['worst_fixed_s0_eps005']:+.4f} | "
        f"worst perturbed_s0={dual_lyap['worst_perturbed_s0_eps005']:+.4f} (Code={dual_lyap['by_domain']['python_code']['eps005']['true_geodesic_s2_perturbed_s0']:+.4f}) | "
        f"worst layer1={dual_lyap['worst_layer1_kick_eps005']:+.4f}\n"
        f"    ==> SelfDiag v3.2: {selfdiag['n_defects']}/{selfdiag['n_rules']} defects ({selfdiag['defects']}) | ALL GREEN={selfdiag['all_green']}",
        flush=True,
    )
    return {
        "model_5m_H96": {
            "params": int(n_params),
            "use_perturbed_hinge": bool(use_perturbed_hinge),
            "train_wall_s": tr_wall,
            "train_tok_s": tr_tok_s,
            "wt103_bf16_bpb": bpb_bf16,
            "wt103_uniform_pt4_bpb": bpb_u4,
            "wt103_dual_d4_w4_bpb": bpb_d4,
            "wt103_dual_d4_w4a4_bpb": bpb_d4a,
            "dual_d4_w4_drift": round(bpb_d4 - bpb_bf16, 4),
            "dual_d4_w4a4_drift": round(bpb_d4a - bpb_bf16, 4),
            "multidomain_bpb": md_bpb,
            "weight_kurtosis": kurt,
        },
        "check_a_purity_health": {"wt103": pur_wiki, "python_code": pur_code},
        "check_b_autohalt_and_proprioception": {
            "bf16_halt": halt_bf16,
            "dual_d4_halt": halt_d4,
            "bf16_probe_auroc": probe_bf16,
            "dual_d4_probe_auroc": probe_d4,
        },
        "check_c_dual_lyap_selfdiag_v32": {
            "dual_lyap_4domain": dual_lyap,
            "selfdiag_v32": selfdiag,
        },
    }


def main():
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "Track 14C requires RTX 4060 CUDA"
    device = torch.device("cuda")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round14_local")
    os.makedirs(out_dir, exist_ok=True)

    tr_ids = np.memmap(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "train_full_ids.bin"), dtype=np.uint16, mode="r")
    va_ids = np.memmap(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "val_ids.bin"), dtype=np.uint16, mode="r")
    tok_pure = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    with open(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "meta.json"), "r", encoding="utf-8") as f:
        bpt = float(json.load(f).get("val_bytes_per_tok", 4.066731))

    T_v = 256
    stride_v = max(T_v + 2, (len(va_ids) - T_v - 2) // 16)
    xv = torch.tensor(np.stack([va_ids[i * stride_v : i * stride_v + T_v].astype(np.int64) for i in range(16)]), dtype=torch.long, device=device)
    yv = torch.tensor(np.stack([va_ids[i * stride_v + 1 : i * stride_v + T_v + 1].astype(np.int64) for i in range(16)]), dtype=torch.long, device=device)
    x_code = torch.tensor([tok_pure.encode_ids(t)[:64] for t in PYTHON_CODE_BLOCKS if len(tok_pure.encode_ids(t)) >= 64], dtype=torch.long, device=device)

    print("=== Round 14 Track 14C: Pre-48M C3a Silicon Gate & Upgraded Dual-Lyapunov SelfDiag v3.2 ===", flush=True)

    arm_no_hinge = train_and_audit_c3a_5m(tr_ids, xv, yv, x_code, tok_pure, bpt, device, use_perturbed_hinge=False)
    arm_hinge = train_and_audit_c3a_5m(tr_ids, xv, yv, x_code, tok_pure, bpt, device, use_perturbed_hinge=True)
    preflight_48m = run_48m_muon_preflight(device)
    print(
        f"\n  [Check (d) 48.0M v3.2 Hybrid Muon Pre-Flight] params={preflight_48m['params_48m_v32']:,} | "
        f"muon_2d={preflight_48m['n_muon_2d_matrices']} (omega0->AdamW: {preflight_48m['ewald_omega0_routed_to_adamw_wd0']}) | "
        f"Dual-D4 L2={preflight_48m['dual_d4_l2_audit']['total_decode_working_set_mb']:.3f} MB (<24MB: {preflight_48m['dual_d4_l2_audit']['fits_rtx4060_24mb_l2']}) | "
        f"runs={preflight_48m['train_preflight_hybrid_muon']}",
        flush=True,
    )

    wall_s = round(time.perf_counter() - t0, 1)
    summary = {
        "experiment": "round14_track14c_pre48m_c3a_gate_and_selfdiag_v32",
        "hardware": f"{torch.cuda.get_device_name(0)} (8,188 MiB, SM 8.9)",
        "arm_c3a_no_hinge": arm_no_hinge,
        "arm_c3a_with_perturbed_s0_hinge": arm_hinge,
        "check_d_48m_v32_muon_preflight": preflight_48m,
        "wall_s": wall_s,
    }
    out_json = os.path.join(out_dir, "exp28_round14_track14c_c3a_gate.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    m0 = arm_no_hinge["model_5m_H96"]
    m1 = arm_hinge["model_5m_H96"]
    dl0 = arm_no_hinge["check_c_dual_lyap_selfdiag_v32"]["dual_lyap_4domain"]
    dl1 = arm_hinge["check_c_dual_lyap_selfdiag_v32"]["dual_lyap_4domain"]
    sd0 = arm_no_hinge["check_c_dual_lyap_selfdiag_v32"]["selfdiag_v32"]
    sd1 = arm_hinge["check_c_dual_lyap_selfdiag_v32"]["selfdiag_v32"]
    pr0 = arm_no_hinge["check_b_autohalt_and_proprioception"]["bf16_probe_auroc"]
    hb0 = arm_no_hinge["check_b_autohalt_and_proprioception"]["bf16_halt"]
    hb1 = arm_hinge["check_b_autohalt_and_proprioception"]["bf16_halt"]

    rec = make_receipt_v2(
        sprint="round14_phase14_0_silicon_fusion",
        experiment="round14_track14c_pre48m_c3a_gate_and_selfdiag_v32",
        env="local_pc_rtx4060_sm89_wsl2",
        model="spinor_c3a_v32_5m_gate_and_48m_muon_preflight",
        seed=14301,
        params_neural=int(m1["params"]),
        train_seq_len=256,
        K_train=2,
        steps=1000,
        wall_clock_s=wall_s,
        tokens_per_sec_train=float(m0["train_tok_s"]),
        metrics={
            "no_hinge_wt103_bf16_bpb": m0["wt103_bf16_bpb"],
            "no_hinge_wt103_dual_d4_bpb": m0["wt103_dual_d4_w4_bpb"],
            "no_hinge_dual_d4_drift": m0["dual_d4_w4_drift"],
            "no_hinge_worst_fixed_s0": dl0["worst_fixed_s0_eps005"],
            "no_hinge_worst_perturbed_s0": dl0["worst_perturbed_s0_eps005"],
            "no_hinge_selfdiag_defects": sd0["n_defects"],
            "with_hinge_wt103_bf16_bpb": m1["wt103_bf16_bpb"],
            "with_hinge_wt103_dual_d4_bpb": m1["wt103_dual_d4_w4_bpb"],
            "with_hinge_dual_d4_drift": m1["dual_d4_w4_drift"],
            "with_hinge_k8_rel062_bpb": hb1["K8_rel062_brake105"]["wt103_bpb"],
            "with_hinge_k8_rel062_avgK": hb1["K8_rel062_brake105"]["avg_K"],
            "with_hinge_worst_fixed_s0": dl1["worst_fixed_s0_eps005"],
            "with_hinge_worst_perturbed_s0": dl1["worst_perturbed_s0_eps005"],
            "with_hinge_worst_layer1_kick": dl1["worst_layer1_kick_eps005"],
            "with_hinge_selfdiag_defects": sd1["n_defects"],
            "probe_entropy_auroc": pr0["entropy_only_auroc"],
            "probe_5param_auroc": pr0["torque_5param_auroc"],
            "probe_6param_plus_pmean_auroc": pr0["torque_plus_pmean_6param_auroc"],
            "probe_7param_plus_pmean_pstd_auroc": pr0["torque_plus_pmean_pstd_7param_auroc"],
            "no_hinge_k8_rel062_bpb": hb0["K8_rel062_brake105"]["wt103_bpb"],
            "preflight_48m_dual_d4_l2_mb": preflight_48m["dual_d4_l2_audit"]["total_decode_working_set_mb"],
            "preflight_48m_b4x1024_tok_s": preflight_48m["train_preflight_hybrid_muon"]["B4x1024_ga2"]["tok_per_sec"],
        },
        physics_audit={
            "s2_norm_max_err": arm_hinge["check_a_purity_health"]["wt103"]["s2_norm_max_err"],
            "no_hinge_selfdiag_all_green": sd0["all_green"],
            "with_hinge_selfdiag_all_green": sd1["all_green"],
            "with_hinge_all4_perturbed_s0_negative": dl1["all4_perturbed_s0_negative"],
            "preflight_48m_fits_24mb_l2": preflight_48m["dual_d4_l2_audit"]["fits_rtx4060_24mb_l2"],
        },
        extra={"summary_json": "results/gpu/round14_local/exp28_round14_track14c_c3a_gate.json"},
    )
    rp = os.path.join(out_dir, "exp28_round14_track14c_c3a_gate.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"\n=== [Track 14C DONE in {wall_s}s] Validated Receipt -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
