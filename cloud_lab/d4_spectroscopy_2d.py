"""
Sprint 2 (Cloud) — Reusable 2D D_4 SVD Spectroscopy & Empirical Green's Function Auditor.

Designed for zero-GPU auditing of BOTH Cloud CPU 2D prototypes (Exp 7: 2D Poisson)
AND Local PC's upcoming RTX 4060 Track 2A (2D Poisson / Shallow-Water Wave PDE) and
Track 2B (8x8 Othello 4K-32K SRAM) checkpoints — answering Gate 2 objectively:

  "Are J1-J2 Star, B1/B2 Four-Leaf Clover, UV -> IR shift, and G_Neum -> G_Dir shift
   upon unburying unique to (S^2)^H Spinor-LLG, or replicated by a D_4-CNN with fixed-point loss?"

Diagnostics included:
  1. `audit_2d_stencils(model)`:
       Extracts 3x3 / 5x5 spatial kernels, projects onto exact D_4 irreps (A1, B1, B2, A2, E),
       and runs SVD spectroscopy reporting top-4 eigenmodes & canonical Star/Clover alignments.
  2. `measure_empirical_greens_2d(model, N, in_ch=1)`:
       Model-agnostic linearized impulse response K(r, r_0) = (f(eps*delta_{r0}) - f(0)) / eps
       across interior, edge, and corner probe sites -> measures:
         - Cosine alignment to exact G_Dir(kappa) vs G_Neum(kappa)
         - Boundary-vs-interior amplitude ratio (Dirichlet < 1 vs Neumann > 1)
         - IR vs UV 2D spectral energy ratio (low-k vs high-k)
         - Exact empirical D_4 equivariance error across all 8 square symmetries
  3. `run_2d_physics_audit(model, x_probe)`:
       Canonical K_base tangent-kick Lyapunov lambda_L, kick recovery %, S_act, S^2 norm err,
       plus learned Ewald/Helmholtz kappa and Dirichlet-vs-Neumann boundary weights.
"""

from __future__ import annotations
import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _CODE_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from d4_greens_theory import (  # noqa: E402
    D4_ELEMENTS,
    D4ShellConv2d,
    DiscreteGreens2D,
    EwaldGreens2DField,
    apply_d4_tensor,
    decompose_stencils_d4,
)
from models import normalize_s2  # noqa: E402


def audit_2d_stencils(model: nn.Module) -> Dict[str, Any]:
    """Collect all learned 3x3 or 5x5 2D spatial stencils and run exact D_4 irrep + SVD analysis."""
    stencils_by_k: Dict[int, List[np.ndarray]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, D4ShellConv2d):
            w = mod.full_kernel().detach().float().cpu().numpy()  # [out, in/g, k, k]
            k = w.shape[-1]
            stencils_by_k.setdefault(k, []).append(w.reshape(-1, k, k))
        elif isinstance(mod, nn.Conv2d) and mod.kernel_size[0] == mod.kernel_size[1] and mod.kernel_size[0] in (3, 5):
            w = mod.weight.detach().float().cpu().numpy()
            k = w.shape[-1]
            stencils_by_k.setdefault(k, []).append(w.reshape(-1, k, k))
        elif isinstance(mod, EwaldGreens2DField) and mod.stencil_mode == "analytic":
            w = mod.analytic_kernel.detach().float().cpu().numpy()
            k = w.shape[-1]
            stencils_by_k.setdefault(k, []).append(w.reshape(-1, k, k))

    out: Dict[str, Any] = {}
    for k, chunks in sorted(stencils_by_k.items()):
        stacked = np.concatenate(chunks, axis=0)
        out[f"k{k}x{k}"] = decompose_stencils_d4(stacked)
    return out


@torch.no_grad()
def measure_empirical_greens_2d(
    model: nn.Module,
    N: int = 16,
    in_ch: int = 1,
    eps: float = 0.05,
    output_extract_fn: Optional[Callable[[Any], torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Probe the linearized empirical Green's function K(r, r_0) of ANY 2D spatial model.

    Uses a symmetric set of interior, edge, and corner probe sites r_0 to compare the model's
    actual spatial response against exact analytical G_Dir(kappa) and G_Neum(kappa) AND measure
    IR vs. UV spectral energy concentration.
    """
    model.eval()
    device = next(model.parameters()).device

    def _call(x: torch.Tensor) -> torch.Tensor:
        out = model(x)
        if output_extract_fn is not None:
            return output_extract_fn(out)
        if isinstance(out, dict):
            for key in ("pred", "phi", "logits"):
                if key in out:
                    return out[key]
        return out

    # Probe sites covering interior center, mid-interior, edge, and corner
    c = N // 2
    q = max(1, N // 4)
    probe_sites = [
        ("center", c, c),
        ("mid", q, q),
        ("edge", 0, c),
        ("corner", 0, 0),
        ("near_edge", 1, c),
    ]

    # Symmetric central-difference linear response: (f(+eps*delta) - f(-eps*delta)) / (2*eps)
    deltas_pos = []
    deltas_neg = []
    for _, py, px in probe_sites:
        d = torch.zeros(in_ch, N, N, device=device, dtype=torch.float32)
        d[0, py, px] = eps
        deltas_pos.append(d)
        deltas_neg.append(-d)

    x_pos = torch.stack(deltas_pos, dim=0)
    x_neg = torch.stack(deltas_neg, dim=0)
    y_pos = _call(x_pos).float()  # [P, out_ch, N, N]
    y_neg = _call(x_neg).float()
    K_emp = (y_pos - y_neg) / (2.0 * eps)  # [P, out_ch, N, N]
    # Primary scalar output channel 0
    K_emp0 = K_emp[:, 0]  # [P, N, N]

    # Match against exact analytical G_Dir(kappa) and G_Neum(kappa) across screening scales kappa
    unit_src = torch.zeros(len(probe_sites), N, N, device=device, dtype=torch.float32)
    for idx, (_, py, px) in enumerate(probe_sites):
        unit_src[idx, py, px] = 1.0

    # Note: for gravitational Poisson, Phi = -G * rho (negative sign); compare absolute cosine!
    kappas = [0.0, 1.0, 2.5, 5.0, 10.0, 20.0]
    best_dir = (-1.0, 0.0)
    best_neu = (-1.0, 0.0)
    cos_dir_k0 = 0.0
    cos_neu_k0 = 0.0

    emp_flat = K_emp0.reshape(-1)
    emp_norm = emp_flat.norm().clamp_min(1e-12)

    for kp in kappas:
        g_d = DiscreteGreens2D.apply_helmholtz(unit_src, kappa=kp, bc="dirichlet").reshape(-1)
        g_n = DiscreteGreens2D.apply_helmholtz(unit_src, kappa=kp, bc="neumann").reshape(-1)
        cd = float((emp_flat * g_d).sum().abs().item() / (emp_norm * g_d.norm().clamp_min(1e-12)).item())
        cn = float((emp_flat * g_n).sum().abs().item() / (emp_norm * g_n.norm().clamp_min(1e-12)).item())
        if kp == 0.0:
            cos_dir_k0 = cd
            cos_neu_k0 = cn
        if cd > best_dir[0]:
            best_dir = (cd, kp)
        if cn > best_neu[0]:
            best_neu = (cn, kp)

    # Boundary-vs-interior self-response ratio:
    #   Under Dirichlet G_Dir, corner/edge response is SMALLER than center (ratio < 1)
    #   Under Neumann G_Neum, corner/edge response is LARGER than center (ratio > 1)
    resp_center = float(K_emp0[0].abs().amax().item())
    resp_edge = float(K_emp0[2].abs().amax().item())
    resp_corner = float(K_emp0[3].abs().amax().item())
    edge_over_center = resp_edge / max(resp_center, 1e-8)
    corner_over_center = resp_corner / max(resp_center, 1e-8)

    # 2D IR vs UV Spectral Energy Ratio on the center impulse response (via DST-I modes)
    S, _ = DiscreteGreens2D.get_basis(N, "dirichlet", device, torch.float32)
    spec = torch.matmul(torch.matmul(S.T, K_emp0[0]), S)  # [N, N]
    power = spec.pow(2)
    my, mx = torch.meshgrid(
        torch.arange(1, N + 1, device=device, dtype=torch.float32),
        torch.arange(1, N + 1, device=device, dtype=torch.float32),
        indexing="ij",
    )
    k_rad = torch.sqrt(mx * mx + my * my)
    total_pow = float(power.sum().clamp_min(1e-12).item())
    ir_pct = float(power[k_rad <= 3.5].sum().item() / total_pow * 100.0)
    uv_pct = float(power[k_rad > (N * 0.5)].sum().item() / total_pow * 100.0)

    # Empirical D_4 equivariance error on a random smooth+localized test input
    torch.manual_seed(77)
    x_eq = torch.randn(2, in_ch, N, N, device=device, dtype=torch.float32)
    y_base = _call(x_eq).float()
    y_rms = y_base.pow(2).mean().sqrt().clamp_min(1e-8).item()
    max_eq_rel = 0.0
    for g in D4_ELEMENTS:
        yg = _call(apply_d4_tensor(x_eq, g)).float()
        y_rot = apply_d4_tensor(y_base, g)
        rel = float((yg - y_rot).pow(2).mean().sqrt().item() / y_rms)
        max_eq_rel = max(max_eq_rel, rel)

    return {
        "grid_N": N,
        "cos_g_dir_poisson_k0": round(cos_dir_k0, 4),
        "cos_g_neum_poisson_k0": round(cos_neu_k0, 4),
        "dir_minus_neum_k0": round(cos_dir_k0 - cos_neu_k0, 4),
        "best_g_dir_cos": round(best_dir[0], 4),
        "best_g_dir_kappa": best_dir[1],
        "best_g_neum_cos": round(best_neu[0], 4),
        "best_g_neum_kappa": best_neu[1],
        "edge_over_center_ratio": round(edge_over_center, 4),
        "corner_over_center_ratio": round(corner_over_center, 4),
        "ir_spectral_energy_pct": round(ir_pct, 2),
        "uv_spectral_energy_pct": round(uv_pct, 2),
        "d4_equivariance_rel_err": round(max_eq_rel, 6),
    }


@torch.no_grad()
def run_2d_physics_audit(model: nn.Module, x_probe: torch.Tensor) -> Dict[str, Any]:
    """Canonical K_base tangent-kick Lyapunov lambda_L, kick recovery %, S_act, S^2 err, and Green's params."""
    model.eval()
    is_su2 = bool(getattr(model, "is_spinor_s2", False))
    out = model(x_probe, return_state=True)
    state = out["state"]     # [B, H, 3, N, N] for SU2 or [B, D, N, N] for CNN
    h_ext = out["h_ext"]
    rho_term = float(out["rho_term"].item())

    rms = state.pow(2).mean().sqrt().clamp_min(1e-8).item()
    s_act = float(state.abs().amax().item() / rms)
    s2_err = float((state.norm(dim=2) - 1.0).abs().amax().item()) if is_su2 else None

    eps_lyap = 1e-3
    eps_kick = 0.25
    eval_ticks = 4
    torch.manual_seed(0)
    noise = torch.randn_like(state)

    if is_su2:
        # Tangent perturbation on S^2 along dim=2 (the 3D spin vector dimension!)
        dot = (noise * state).sum(dim=2, keepdim=True)
        t_dir = noise - dot * state
        t_dir = t_dir / t_dir.norm(dim=2, keepdim=True).clamp_min(1e-8)
        s_ref = state.clone()
        s_lyap = state + eps_lyap * t_dir
        s_lyap = s_lyap / s_lyap.norm(dim=2, keepdim=True).clamp_min(1e-8)
        s_kick = state + eps_kick * t_dir
        s_kick = s_kick / s_kick.norm(dim=2, keepdim=True).clamp_min(1e-8)
        d0_l = (s_lyap - s_ref).norm(dim=2).mean().item()
        d0_k = (s_kick - s_ref).norm(dim=2).mean().item()
        for _ in range(eval_ticks):
            s_ref, _ = model.step_tick(s_ref, h_ext)
            s_lyap, _ = model.step_tick(s_lyap, h_ext)
            s_kick, _ = model.step_tick(s_kick, h_ext)
        d1_l = (s_lyap - s_ref).norm(dim=2).mean().item()
        d1_k = (s_kick - s_ref).norm(dim=2).mean().item()
    else:
        n_dir = noise / noise.norm(dim=1, keepdim=True).clamp_min(1e-8)
        s_ref = state.clone()
        s_lyap = state + eps_lyap * n_dir
        s_kick = state + eps_kick * n_dir
        d0_l = (s_lyap - s_ref).norm(dim=1).mean().item()
        d0_k = (s_kick - s_ref).norm(dim=1).mean().item()
        for _ in range(eval_ticks):
            s_ref = model.step_tick(s_ref, h_ext)
            s_lyap = model.step_tick(s_lyap, h_ext)
            s_kick = model.step_tick(s_kick, h_ext)
        d1_l = (s_lyap - s_ref).norm(dim=1).mean().item()
        d1_k = (s_kick - s_ref).norm(dim=1).mean().item()

    lyap = math.log(max(d1_l, 1e-12) / max(d0_l, 1e-12)) / float(eval_ticks)
    kick_rec = (1.0 - d1_k / max(d0_k, 1e-12)) * 100.0

    audit: Dict[str, Any] = {
        "lyap_lambda": round(lyap, 4),
        "kick_recovery_pct": round(kick_rec, 2),
        "s_act": round(s_act, 4),
        "probe_r2": None,
        "rho_term": round(rho_term, 5),
        "s2_norm_err": float(f"{s2_err:.2e}") if s2_err is not None else None,
    }
    if hasattr(model, "get_llg_params"):
        a, g = model.get_llg_params()
        audit["alpha_mean"] = round(float(a.mean().item()), 4)
        audit["gamma_mean"] = round(float(g.mean().item()), 4)
    if hasattr(model, "glial") and isinstance(model.glial, EwaldGreens2DField):
        audit["greens_params"] = model.glial.get_greens_diagnostics()
    return audit
