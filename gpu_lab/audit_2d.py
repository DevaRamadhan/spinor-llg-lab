"""
2D D_4 Kernel SVD Spectroscopy, Discrete G_Neum vs. G_Dir Green's Function Audit,
and Universal Zero-Calibration Quantization / Physics Audit for Track 2A & 2B.

Directly tests Korobochka's `43713.jpg` claims:
  - Panel (a): SVD decomposition of 7x7 Micro & 15x15 Macro kernels against exact D_4 templates
               (`Helmholtz_Core`, `J1_J2_Star`, `Orthogonal_Cross`, `Four_Leaf_Clover`) + IR/UV ratio.
  - Panel (b): Empirical 64x64 board impulse-response Jacobian projected onto exact 8x8 discrete
               G_Neum = (-Delta_Neum + kappa^2 I)^{-1} vs. G_Dir = (-Delta_Dir + kappa^2 I)^{-1},
               plus corner `a1` boundary amplification & learned `bc_mix` weights.
  - Universal S_act crest factor, S^2 norm error, and Lyapunov lambda_L / kick recovery on 2D lattices.
"""

from __future__ import annotations
import math
import os
import sys
from typing import Any, Dict, Optional
import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from gpu_lab.models_2d import D4SymmetricConv2d, SpinorLLG2D  # noqa: E402


def _effective_rank(s: torch.Tensor) -> float:
    p = s.pow(2)
    p = p / p.sum().clamp_min(1e-12)
    h = -(p * p.clamp_min(1e-12).log()).sum().item()
    return math.exp(h)


def _d4_templates(k: int) -> Dict[str, np.ndarray]:
    """Canonical orthonormalized D_4 physics templates on a k x k centered grid."""
    r = k // 2
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float64)
    rr = np.sqrt(xx ** 2 + yy ** 2)
    theta = np.arctan2(yy, xx)

    # 1. Helmholtz IR Monopole (smooth exponential Green's core, excluding center delta optionally included)
    helm = np.exp(-rr / max(1.0, r * 0.45)) / (1.0 + 0.5 * rr)
    # 2. J1-J2 Star (UV nearest-neighbor + diagonal ring: r in {1, sqrt(2)}, center negative/neutral)
    j1j2 = ((rr > 0.5) & (rr < 1.6)).astype(np.float64)
    j1j2[r, r] = -j1j2.sum() / 4.0
    # 3. Orthogonal Cross (dx == 0 or dy == 0, excluding center)
    cross = (((xx == 0) | (yy == 0)) & (rr > 0)).astype(np.float64) * np.exp(-rr / max(1.5, r * 0.6))
    # 4. Four-Leaf Clover (cos(4*theta) B_1 quadrupole harmonic!)
    clover = np.cos(4.0 * theta) * np.exp(-rr / max(1.5, r * 0.5)) * (rr > 0).astype(np.float64)

    out = {}
    for name, arr in [
        ("helmholtz_core", helm),
        ("j1_j2_star", j1j2),
        ("orthogonal_cross", cross),
        ("four_leaf_clover", clover),
    ]:
        v = arr.reshape(-1)
        nrm = np.linalg.norm(v)
        out[name] = v / max(nrm, 1e-12)
    return out


def analyze_d4_conv_svd(conv: D4SymmetricConv2d) -> Dict[str, Any]:
    """SVD spectroscopy + D_4 template alignment + IR/UV spectral energy ratio of a D4SymmetricConv2d."""
    with torch.no_grad():
        w = conv.effective_kernel().detach().cpu().float()  # [C_out, C_in//g, k, k]
        k = w.shape[-1]
        mat = w.reshape(-1, k * k)
        _, S, Vh = torch.linalg.svd(mat, full_matrices=False)
        s2 = S.pow(2)
        tot = s2.sum().clamp_min(1e-12)
        var_pcts = [(s2[i] / tot).item() * 100.0 for i in range(min(4, len(S)))]
        r_eff = _effective_rank(S)

        templates = _d4_templates(k)
        mode_align = {}
        for m_idx in range(min(3, Vh.shape[0])):
            v = Vh[m_idx].numpy().astype(np.float64)
            v = v / max(np.linalg.norm(v), 1e-12)
            # Absolute cosine squared (R^2) against each canonical D_4 template
            scores = {tn: round(float((v @ tv) ** 2), 4) for tn, tv in templates.items()}
            best_t = max(scores, key=scores.get)
            mode_align[f"mode{m_idx}"] = {"var_pct": round(var_pcts[m_idx], 2), "best_template": best_t, "r2": scores}

        # IR vs UV spectral energy ratio via 2D FFT of the kernels
        fft2 = torch.fft.fft2(w.reshape(-1, k, k))
        power = (fft2.real ** 2 + fft2.imag ** 2).mean(dim=0)  # [k, k]
        freqs = torch.fft.fftfreq(k) * 2.0 * math.pi
        fy, fx = torch.meshgrid(freqs, freqs, indexing="ij")
        kmag = torch.sqrt(fx ** 2 + fy ** 2)
        ir_mask = kmag <= (0.5 * math.pi)
        ir_frac = float(power[ir_mask].sum().item() / power.sum().clamp_min(1e-12).item())

        res: Dict[str, Any] = {
            "kernel_size": k,
            "r_eff": round(r_eff, 3),
            "top_var_pct": [round(x, 2) for x in var_pcts],
            "ir_energy_frac": round(ir_frac, 4),
            "uv_energy_frac": round(1.0 - ir_frac, 4),
            "modes": mode_align,
        }
        if conv.bc_mix is not None:
            bm = conv.bc_mix.detach().cpu().float()
            d_abs = bm[:, 0].abs().mean().item()
            n_abs = bm[:, 1].abs().mean().item()
            res["bc_mix_dir_frac"] = round(d_abs / max(1e-8, d_abs + n_abs), 4)
            res["bc_mix_neu_frac"] = round(n_abs / max(1e-8, d_abs + n_abs), 4)
            res["bc_mix_dir_mean"] = round(bm[:, 0].mean().item(), 4)
            res["bc_mix_neu_mean"] = round(bm[:, 1].mean().item(), 4)
        return res


def _discrete_laplacian_8x8(bc: str) -> np.ndarray:
    """Exact 64x64 negative 2D 5-point Laplacian -Delta on an 8x8 board (Dirichlet vs Neumann)."""
    L = np.zeros((64, 64), dtype=np.float64)
    for r in range(8):
        for c in range(8):
            i = r * 8 + c
            deg = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 8 and 0 <= nc < 8:
                    L[i, nr * 8 + nc] = -1.0
                    deg += 1
            L[i, i] = 4.0 if bc == "dirichlet" else float(deg)
    return L


def audit_othello_greens_bc(model: nn.Module, x_sample: torch.Tensor) -> Dict[str, Any]:
    """Measure effective 64x64 spatial impulse response & compare against discrete G_Neum vs G_Dir.

    Computes average sensitivity J[i, j] = ||d state[i] / d input[j]||_2 on `x_sample` [B, 8, 8, 4],
    then fits best-kappa R^2 against G_Dir = (-Delta_Dir + kappa^2 I)^{-1} and G_Neum = (-Delta_Neum + kappa^2 I)^{-1},
    plus corner `a1` (sq=0) vs center `d4` (sq=27) self-coupling ratio!
    """
    model.eval()
    x_in = x_sample[:4].detach().clone().float().requires_grad_(True)
    B = x_in.shape[0]
    # Compute 64x64 spatial influence matrix via exact input-output Jacobian norm (fast: 64 probes on B=4!)
    out = model(x_in, return_state=True)
    # Use policy_logits [B, 64] so BOTH unburied & buried readout effects appear in the board impulse response!
    pl = out["policy_logits"]  # [B, 64]
    J = np.zeros((64, 64), dtype=np.float64)
    for sq_out in range(64):
        grad_x = torch.autograd.grad(pl[:, sq_out].sum(), x_in, retain_graph=(sq_out < 63))[0]  # [B, 8, 8, 4]
        J[sq_out] = grad_x.detach().float().pow(2).sum(dim=-1).sqrt().mean(dim=0).reshape(64).cpu().numpy()

    L_dir = _discrete_laplacian_8x8("dirichlet")
    L_neu = _discrete_laplacian_8x8("neumann")
    eye = np.eye(64)

    # Fit best-kappa R^2 on off-diagonal + full matrix
    def _best_r2(L_mat: np.ndarray, target: np.ndarray) -> tuple[float, float]:
        t = target.reshape(-1)
        t_c = t - t.mean()
        t_var = float(np.dot(t_c, t_c)) + 1e-12
        best_r2, best_k = -1.0, 1.0
        for kappa in (0.25, 0.4, 0.6, 0.85, 1.2, 1.7, 2.4, 3.5):
            G = np.linalg.inv(L_mat + (kappa ** 2) * eye)
            g = G.reshape(-1)
            g_c = g - g.mean()
            corr = float(np.dot(t_c, g_c)) / math.sqrt(t_var * (float(np.dot(g_c, g_c)) + 1e-12))
            r2 = corr * corr
            if r2 > best_r2:
                best_r2, best_k = r2, kappa
        return round(best_r2, 4), best_k

    r2_dir, k_dir = _best_r2(L_dir, J)
    r2_neu, k_neu = _best_r2(L_neu, J)
    # Corner a1 (sq 0, 7, 56, 63) vs center d4 (sq 27, 28, 35, 36) self-coupling & total influence
    corners = [0, 7, 56, 63]
    centers = [27, 28, 35, 36]
    a1_self = float(np.mean([J[c, c] for c in corners]))
    d4_self = float(np.mean([J[c, c] for c in centers]))
    a1_row_sum = float(np.mean([J[c].sum() for c in corners]))
    d4_row_sum = float(np.mean([J[c].sum() for c in centers]))

    return {
        "r2_g_dir": r2_dir,
        "best_kappa_dir": k_dir,
        "r2_g_neum": r2_neu,
        "best_kappa_neum": k_neu,
        "dir_minus_neum_r2": round(r2_dir - r2_neu, 4),
        "a1_self_gain": round(a1_self, 4),
        "d4_self_gain": round(d4_self, 4),
        "a1_to_d4_self_ratio": round(a1_self / max(d4_self, 1e-8), 4),
        "a1_to_d4_rowsum_ratio": round(a1_row_sum / max(d4_row_sum, 1e-8), 4),
    }


@torch.no_grad()
def audit_2d_physics(model: nn.Module, x_sample: torch.Tensor, K_base: int = 6, K_extra: int = 4) -> Dict[str, Any]:
    """Universal 2D physics audit: S_act, S^2 norm err, Lyapunov lambda_L, kick recovery, and kernel SVD."""
    model.eval()
    is_spinor = isinstance(model, SpinorLLG2D)
    is_looped = bool(getattr(model, "looped", False))

    out = model(x_sample, K=K_base, return_state=True)
    st = out["state"].detach().float()
    s_act = float((st.abs().amax() / st.pow(2).mean().sqrt().clamp_min(1e-8)).item())

    s2_err = 0.0
    if is_spinor:
        s2_err = float((torch.linalg.vector_norm(st, dim=-1) - 1.0).abs().amax().item())

    lyap = None
    kick_rec = None
    if is_looped and hasattr(model, "step_tick") and "h_ext" in out:
        h_ext = out["h_ext"]
        st0 = out["state"]

        def _adv(s_in, n):
            cur = s_in.clone()
            for _ in range(n):
                if is_spinor:
                    cur, _ = model.step_tick(cur, h_ext)
                else:
                    cur = model.step_tick(cur, h_ext)
            return cur

        def _kick(s_in, mag, seed):
            gen = torch.Generator(device=s_in.device).manual_seed(seed)
            noise = torch.randn(s_in.shape, generator=gen, device=s_in.device, dtype=s_in.dtype)
            if is_spinor:
                tan = noise - (noise * s_in).sum(dim=-1, keepdim=True) * s_in
                tan = tan / tan.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                sp = s_in + mag * tan
                return sp / sp.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            rms = s_in.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            tan = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            return s_in + (mag * rms) * tan

        def _dist(a, b):
            return float((a - b).float().pow(2).mean().sqrt().clamp_min(1e-10).item())

        clean_end = _adv(st0, K_extra)
        s_l = _kick(st0, 1e-3, 12345)
        lyap = round(math.log(_dist(_adv(s_l, K_extra), clean_end) / _dist(s_l, st0)) / float(K_extra), 4)
        s_k = _kick(st0, 0.25, 54321)
        kick_rec = round(100.0 * (1.0 - _dist(_adv(s_k, K_extra), clean_end) / _dist(s_k, st0)), 2)

    svd_info: Dict[str, Any] = {}
    if hasattr(model, "spatial"):
        if getattr(model.spatial, "micro_conv", None) is not None:
            svd_info["micro"] = analyze_d4_conv_svd(model.spatial.micro_conv)
        if getattr(model.spatial, "macro_conv", None) is not None:
            svd_info["macro"] = analyze_d4_conv_svd(model.spatial.macro_conv)
        if getattr(model.spatial, "macro_green", None) is not None:
            kap = torch.nn.functional.softplus(model.spatial.macro_green.raw_kappa.detach().cpu().float())
            svd_info["helmholtz_kappa"] = {
                "min": round(float(kap.min().item()), 4),
                "median": round(float(kap.median().item()), 4),
                "max": round(float(kap.max().item()), 4),
            }

    return {
        "lyap_lambda": lyap,
        "kick_recovery_pct": kick_rec,
        "s_act": round(s_act, 4),
        "probe_r2": None,
        "s2_norm_err": float(f"{s2_err:.2e}"),
        "svd_2d": svd_info,
    }
