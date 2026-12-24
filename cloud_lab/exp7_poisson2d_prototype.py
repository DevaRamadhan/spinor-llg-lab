"""
Sprint 2 (Cloud) — Exp 7: Toy 2D Gravitational Poisson Prototype (nabla^2 Phi = 4*pi*G*rho, ~20K Params).

Tests @cirnosad's flagship 2D claims AND Gate 2's hostile-referee falsification criteria on an
exact-ground-truth 2D astrophysical PDE (exact Dirichlet DST-I solver, zero boundary ambiguity):

  7 Controlled Models (~20K neural params, strict < 0.5% parity across all 6 learned models;
  stripped analytical model uses strictly FEWER params by deleting all spatial weights):
    1. d4_su2_unburied         : (S^2)^H Overdamped LLG (gamma=0), 0% buried MLP, free 5x5 + learned_bc Green's
    2. d4_su2_buried           : (S^2)^H Overdamped LLG (gamma=0), ~40% buried MLP readout (unburying control!)
    3. d4_su2_sympllg          : (S^2)^H SympLLG (gamma>0), 0% buried MLP (elliptic PDE precession check!)
    4. d4_su2_analytic_stripped: (S^2)^H Overdamped LLG with 0-PARAM analytical D_4 Star/Clover + G_Dir basis!
    5. d4_cnn_greens_unburied  : Fair flat-R^D looped CNN + RMSNorm + EXACT SAME 2D Green's field, 0% buried MLP
    6. d4_cnn_greens_buried    : Fair flat-R^D looped CNN + RMSNorm + EXACT SAME 2D Green's field, ~40% buried MLP
    7. d4_cnn_local_unburied   : Standard local 5x5 flat-R^D looped CNN + RMSNorm (no global Green's field)

Evaluated on:
  - Grid-size OOD extrapolation: trained ONLY on 16x16 -> tested on 16x16 (1x), 32x32 (2x), 64x64 (4x)!
  - Potential relative L2 error ||Phi_hat - Phi*|| / ||Phi*|| AND gravitational force field error ||grad Phi||
  - Zero-calibration Q1.15, W8A8, and W4A4 quantization at 16x16 and 64x64
  - Test-time K-tick refinement (K = 4, 6, 10, 16)
  - Full 2D D_4 SVD Spectroscopy (A1 Star / B1-B2 Clover emergence) + Empirical Green's Probe
    (G_Dir vs G_Neum alignment, boundary/center ratio, IR vs UV spectral energy, D_4 equivariance)

Every run emits a validated Schema v2.0 receipt to:
  cloud_lab/results/sprint2/exp7_poisson2d_{model}_s{seed}.result_v2.json
"""

from __future__ import annotations
import argparse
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
for _p in (_THIS_DIR, _CODE_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from d4_greens_theory import (  # noqa: E402
    EwaldGreens2DField,
    apply_d4_tensor,
    D4_ELEMENTS,
    solve_poisson_2d_exact,
)
from d4_spectroscopy_2d import (  # noqa: E402
    audit_2d_stencils,
    measure_empirical_greens_2d,
    run_2d_physics_audit,
)
from models import (  # noqa: E402
    bound_field_so3,
    cayley_rotate_s2,
    count_params,
    cross3,
    llg_angular_velocity,
)
from receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    save_receipt_v2,
)


# =============================================================================
# 1. Exact 2D Gravitational Poisson Dataset Generator (Continuum-Consistent across N)
# =============================================================================

def generate_poisson2d_batch(
    batch_size: int,
    N: int,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate exact 2D astrophysical gravitational potential pairs (rho, phi) on N x N.

    Each sample is a superposition of 1..4 compact positive Gaussian mass clumps on [0,1]^2:
        rho(x, y) = sum_c (m_c / (2*pi*sigma_c^2)) * exp(-((x-xc)^2 + (y-yc)^2) / (2*sigma_c^2))
    normalized by total mass integral so that continuous rho(x,y) and Phi(x,y) have IDENTICAL
    physical scale across N = 16, 32, and 64 (true resolution-invariant PDE operator test!).
    """
    if rng is None:
        rng = np.random.default_rng()

    # Exact interior Dirichlet grid coordinates x_j = (j+1)/(N+1) in (0, 1)
    coords = np.arange(1, N + 1, dtype=np.float64) / float(N + 1)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")  # [N, N]
    h = 1.0 / float(N + 1)

    rhos = np.zeros((batch_size, 1, N, N), dtype=np.float64)
    for b in range(batch_size):
        n_clumps = int(rng.integers(1, 5))
        field = np.zeros((N, N), dtype=np.float64)
        for _ in range(n_clumps):
            xc = rng.uniform(0.16, 0.84)
            yc = rng.uniform(0.16, 0.84)
            sig = rng.uniform(0.065, 0.16)
            mass = rng.uniform(0.4, 1.6)
            r2 = (xx - xc) ** 2 + (yy - yc) ** 2
            field += (mass / (2.0 * math.pi * sig * sig)) * np.exp(-0.5 * r2 / (sig * sig))
        # Normalize continuum mass integral int rho dA = 2.0 (resolution-independent scale!)
        mass_int = float(np.sum(field) * (h * h))
        field *= (2.0 / max(mass_int, 1e-8))
        rhos[b, 0] = field

    rho_t = torch.from_numpy(rhos)
    # Solve nabla^2 Phi = rho exactly in float64, then cast to float32
    phi_t = solve_poisson_2d_exact(rho_t, bc="dirichlet")
    # Rescale both by a fixed constant (10.0) so Phi has O(1) RMS (~0.5-1.2) across all N
    return (rho_t * 0.1).float(), (phi_t * 10.0).float()


def compute_grad_2d(phi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute central finite-difference gravitational field g = -nabla Phi on [B, 1, N, N]."""
    N = phi.shape[-1]
    h = 1.0 / float(N + 1)
    p = F.pad(phi, (1, 1, 1, 1), mode="constant", value=0.0)
    gx = -(p[..., 1:-1, 2:] - p[..., 1:-1, :-2]) / (2.0 * h)
    gy = -(p[..., 2:, 1:-1] - p[..., :-2, 1:-1]) / (2.0 * h)
    return gx, gy


# =============================================================================
# 2. 2D Spinor-LLG & Fair Flat-R^D 2D CNN Architectures (~20K Params)
# =============================================================================

class RMSNorm2D(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class SpinorLLG2DModel(nn.Module):
    """2D Lattice Spinor-LLG on (S^2)^H per spatial site (y, x).

    ZERO LayerNorm / ZERO RMSNorm / ZERO positional embeddings.
    Supports:
      - Unburied (0% buried MLP: pure 1x1 linear readout) vs. ~40% buried 3-layer MLP readout
      - Overdamped (gamma=0) vs. SympLLG (gamma>0)
      - Learned spatial 5x5 + learned_bc Green's vs. 0-param analytical Star/Clover + G_Dir!
    """
    is_spinor_s2 = True

    def __init__(
        self,
        in_ch: int = 1,
        out_ch: int = 1,
        n_heads: int = 12,
        d_ff: int = 72,
        K: int = 6,
        dt: float = 0.45,
        h_max: float = 4.0,
        use_precession: bool = False,
        stencil_mode: str = "free",
        greens_mode: str = "learned_bc",
        buried_mlp: bool = False,
        buried_hidden: int = 72,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.K = K
        self.dt = dt
        self.h_max = h_max
        self.use_precession = use_precession
        self.buried_mlp = buried_mlp

        # Pointwise external Zeeman field from input density rho(x, y)
        self.in_proj = nn.Conv2d(in_ch, self.d_model, kernel_size=1, bias=True)
        nn.init.normal_(self.in_proj.weight, std=0.6)
        # Non-zero small bias breaks rho=0 degeneracy cleanly into an isotropic vacuum axis
        nn.init.normal_(self.in_proj.bias, std=0.25)

        # 2D spatial Ewald + Helmholtz Green's glial medium
        self.glial = EwaldGreens2DField(
            n_heads=n_heads, ch_per_head=3, stencil_mode=stencil_mode, greens_mode=greens_mode
        )

        # Pointwise spin-glial exchange (1x1 convolutions = exact D_4 equivariant!)
        self.in_fuse = nn.Conv2d(2 * self.d_model, 2 * d_ff, kernel_size=1, bias=True)
        self.out_field = nn.Conv2d(d_ff, self.d_model, kernel_size=1, bias=True)
        self.linear_ex = nn.Conv2d(2 * self.d_model, self.d_model, kernel_size=1, bias=False)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        nn.init.normal_(self.linear_ex.weight, std=0.05)

        self.raw_alpha = nn.Parameter(torch.full((n_heads,), 0.45))
        if use_precession:
            self.raw_gamma = nn.Parameter(torch.linspace(0.3, 1.4, n_heads))
        else:
            self.register_buffer("raw_gamma", torch.zeros(n_heads))
        self.ext_scale = nn.Parameter(torch.tensor(0.6))

        if buried_mlp:
            self.readout = nn.Sequential(
                nn.Conv2d(self.d_model, buried_hidden, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(buried_hidden, buried_hidden, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(buried_hidden, out_ch, kernel_size=1),
            )
        else:
            self.readout = nn.Conv2d(self.d_model, out_ch, kernel_size=1)

    def get_llg_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = F.softplus(self.raw_alpha).clamp(0.05, 4.0)
        if self.use_precession:
            gamma = F.softplus(self.raw_gamma).clamp(0.0, 4.0)
        else:
            gamma = torch.zeros_like(alpha)
        return alpha, gamma

    def compute_effective_field(self, s: torch.Tensor, h_ext: torch.Tensor) -> torch.Tensor:
        """s: [B, H, 3, N, N], h_ext: [B, H, 3, N, N] -> H_eff: [B, H, 3, N, N]."""
        B, H, _, N, W = s.shape
        s_flat = s.reshape(B, 3 * H, N, W)
        a_flat = self.glial(s_flat)
        cat = torch.cat([s_flat, a_flat], dim=1)
        u, g = self.in_fuse(cat).chunk(2, dim=1)
        h_raw = (self.out_field(F.silu(g) * u) + self.linear_ex(cat)).reshape(B, H, 3, N, W)
        h_raw = h_raw + self.ext_scale * h_ext
        # SO(3)-equivariant radial bounding along dim=2
        h_perm = h_raw.permute(0, 3, 4, 1, 2)  # [B, N, W, H, 3]
        h_bnd = bound_field_so3(h_perm, self.h_max).permute(0, 3, 4, 1, 2)
        return h_bnd

    def step_tick(self, s: torch.Tensor, h_ext: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha, gamma = self.get_llg_params()
        a = alpha[None, None, None, :, None]  # broadcast over [B, N, W, H, 3]
        g = gamma[None, None, None, :, None]
        h = self.compute_effective_field(s, h_ext)

        s_p = s.permute(0, 3, 4, 1, 2)
        h_p = h.permute(0, 3, 4, 1, 2)
        om0 = llg_angular_velocity(s_p, h_p, g, a, torque_gated=False)
        s_mid = cayley_rotate_s2(s_p, om0, dt=0.5 * self.dt)
        om_m = llg_angular_velocity(s_mid, h_p, g, a, torque_gated=False)
        s_next = cayley_rotate_s2(s_p, om_m, dt=self.dt).permute(0, 3, 4, 1, 2)
        return s_next, h

    def forward(
        self,
        x: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, _, N, W = x.shape
        H = self.n_heads
        steps = self.K if K is None else K

        h_ext = self.in_proj(x).reshape(B, H, 3, N, W)
        s = h_ext / h_ext.norm(dim=2, keepdim=True).clamp_min(1e-8)
        for _ in range(steps):
            s, _ = self.step_tick(s, h_ext)

        h_final = self.compute_effective_field(s, h_ext)
        s_p = s.permute(0, 3, 4, 1, 2)
        h_p = h_final.permute(0, 3, 4, 1, 2)
        rho_term = cross3(s_p, h_p).pow(2).sum(dim=-1).mean()
        pred = self.readout(s.reshape(B, 3 * H, N, W))
        out = {"pred": pred, "rho_term": rho_term}
        if return_state:
            out["state"] = s
            out["h_ext"] = h_ext
        return out


class LoopedCNN2DModel(nn.Module):
    """Fair Flat-R^D Looped 2D CNN (+ RMSNorm + SwiGLU + optional identical 2D Green's field).

    Mirrors SpinorLLG2DModel apples-to-apples (same K=6 weight-tied ticks, same input injection,
    same fixed-point loss, optional exact same EwaldGreens2DField, and 0% vs ~40% buried MLP)
    so Gate 2 cleanly isolates (S^2)^H Cayley-LLG geometry vs. Flat-R^D Euclidean residuals!
    """
    is_spinor_s2 = False

    def __init__(
        self,
        in_ch: int = 1,
        out_ch: int = 1,
        n_heads: int = 12,
        d_ff: int = 72,
        K: int = 6,
        stencil_mode: str = "free",
        greens_mode: str = "learned_bc",  # "learned_bc" (fair Green's rival) or "none" (pure local CNN)
        buried_mlp: bool = False,
        buried_hidden: int = 72,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.K = K
        self.buried_mlp = buried_mlp

        self.in_proj = nn.Conv2d(in_ch, self.d_model, kernel_size=1, bias=True)
        nn.init.normal_(self.in_proj.weight, std=0.4)
        nn.init.zeros_(self.in_proj.bias)

        self.norm1 = RMSNorm2D(self.d_model)
        self.glial = EwaldGreens2DField(
            n_heads=n_heads, ch_per_head=3, stencil_mode=stencil_mode, greens_mode=greens_mode
        )
        self.in_fuse = nn.Conv2d(2 * self.d_model, 2 * d_ff, kernel_size=1, bias=True)
        self.out_proj = nn.Conv2d(d_ff, self.d_model, kernel_size=1, bias=True)
        self.linear_ex = nn.Conv2d(2 * self.d_model, self.d_model, kernel_size=1, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.05)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.normal_(self.linear_ex.weight, std=0.05)

        self.in_inj = nn.Parameter(torch.tensor(0.3))
        self.final_norm = RMSNorm2D(self.d_model)

        if buried_mlp:
            self.readout = nn.Sequential(
                nn.Conv2d(self.d_model, buried_hidden, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(buried_hidden, buried_hidden, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(buried_hidden, out_ch, kernel_size=1),
            )
        else:
            self.readout = nn.Conv2d(self.d_model, out_ch, kernel_size=1)

    def step_tick(self, h: torch.Tensor, h_ext: torch.Tensor) -> torch.Tensor:
        x = self.norm1(h + self.in_inj * h_ext)
        a = self.glial(x)
        cat = torch.cat([x, a], dim=1)
        u, g = self.in_fuse(cat).chunk(2, dim=1)
        dh = self.out_proj(F.silu(g) * u) + self.linear_ex(cat)
        return h + dh

    def forward(
        self,
        x: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
    ) -> Dict[str, torch.Tensor]:
        steps = self.K if K is None else K
        h_ext = self.in_proj(x)
        h = h_ext
        prev_h = h
        for _ in range(steps):
            prev_h = h
            h = self.step_tick(h, h_ext)
        rho_term = (h - prev_h).pow(2).mean()
        pred = self.readout(self.final_norm(h))
        out = {"pred": pred, "rho_term": rho_term}
        if return_state:
            out["state"] = h
            out["h_ext"] = h_ext
        return out


# =============================================================================
# 3. Strict Parameter-Parity Factory (~20K params, < 0.5% spread on learned rivals)
# =============================================================================

ALL_MODELS = [
    "d4_su2_unburied",
    "d4_su2_buried",
    "d4_su2_sympllg",
    "d4_su2_analytic_stripped",
    "d4_cnn_greens_unburied",
    "d4_cnn_greens_buried",
    "d4_cnn_local_unburied",
]


def build_exp7_model(model_name: str) -> nn.Module:
    # Target ~20,000 neural params for all 6 learned models; buried models move ~40% (~8K) into MLP readout!
    if model_name == "d4_su2_unburied":
        return SpinorLLG2DModel(
            n_heads=12, d_ff=84, K=6, use_precession=False,
            stencil_mode="free", greens_mode="learned_bc", buried_mlp=False,
        )
    if model_name == "d4_su2_buried":
        # ~39% of params (~7,630) buried in 3-layer MLP readout (exact total parity < 0.5%!)
        return SpinorLLG2DModel(
            n_heads=12, d_ff=42, K=6, use_precession=False,
            stencil_mode="free", greens_mode="learned_bc", buried_mlp=True, buried_hidden=70,
        )
    if model_name == "d4_su2_sympllg":
        return SpinorLLG2DModel(
            n_heads=12, d_ff=84, K=6, use_precession=True,
            stencil_mode="free", greens_mode="learned_bc", buried_mlp=False,
        )
    if model_name == "d4_su2_analytic_stripped":
        # 0-PARAM SPATIAL STRIPPING: deletes all 900 stencil weights + 900 Green's gate/kappa params!
        # Uses IDENTICAL core d_ff=84 as d4_su2_unburied (strictly FEWER total params: ~18.0K vs 19.9K!)
        return SpinorLLG2DModel(
            n_heads=12, d_ff=84, K=6, use_precession=False,
            stencil_mode="analytic", greens_mode="analytic_dir", buried_mlp=False,
        )
    if model_name == "d4_cnn_greens_unburied":
        return LoopedCNN2DModel(
            n_heads=12, d_ff=84, K=6,
            stencil_mode="free", greens_mode="learned_bc", buried_mlp=False,
        )
    if model_name == "d4_cnn_greens_buried":
        return LoopedCNN2DModel(
            n_heads=12, d_ff=42, K=6,
            stencil_mode="free", greens_mode="learned_bc", buried_mlp=True, buried_hidden=70,
        )
    if model_name == "d4_cnn_local_unburied":
        # Pure local 5x5 CNN (no global Green's field): bump d_ff slightly to match exact 20.0K params!
        return LoopedCNN2DModel(
            n_heads=12, d_ff=89, K=6,
            stencil_mode="free", greens_mode="none", buried_mlp=False,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


# =============================================================================
# 4. Evaluation, Training, and Full 2D Spectroscopy Runner
# =============================================================================

@torch.no_grad()
def eval_poisson_split(
    model: nn.Module,
    rho: torch.Tensor,
    phi_true: torch.Tensor,
    K: Optional[int] = None,
    batch_size: int = 16,
) -> Dict[str, float]:
    model.eval()
    preds = []
    for i in range(0, rho.shape[0], batch_size):
        preds.append(model(rho[i : i + batch_size], K=K)["pred"])
    phi_hat = torch.cat(preds, dim=0)

    # Potential relative L2 error
    diff = (phi_hat - phi_true).reshape(phi_true.shape[0], -1)
    ref = phi_true.reshape(phi_true.shape[0], -1)
    rel_l2 = float((diff.norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-8)).mean().item())
    mse = float(F.mse_loss(phi_hat, phi_true).item())

    # Gravitational force field (-nabla Phi) relative L2 error
    gx_h, gy_h = compute_grad_2d(phi_hat)
    gx_t, gy_t = compute_grad_2d(phi_true)
    g_diff = torch.cat([gx_h - gx_t, gy_h - gy_t], dim=1).reshape(phi_true.shape[0], -1)
    g_ref = torch.cat([gx_t, gy_t], dim=1).reshape(phi_true.shape[0], -1)
    force_rel_l2 = float((g_diff.norm(dim=-1) / g_ref.norm(dim=-1).clamp_min(1e-8)).mean().item())

    return {
        "rel_l2": round(rel_l2, 5),
        "force_rel_l2": round(force_rel_l2, 5),
        "mse": round(mse, 6),
    }


def run_single(
    model_name: str,
    steps: int,
    batch_size: int,
    lr: float,
    fp_weight: float,
    seed: int,
    out_dir: str,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_train = np.random.default_rng(seed * 1000 + 31)
    rng_test = np.random.default_rng(202602)  # Fixed deterministic multi-grid test set!

    model = build_exp7_model(model_name)
    n_params, _ = count_params(model)
    readout_params = sum(p.numel() for p in model.readout.parameters())
    buried_pct = round(readout_params / max(n_params, 1) * 100.0, 1)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    # Fixed held-out test sets at 16x16 (1x ID), 32x32 (2x OOD), and 64x64 (4x OOD!)
    test_16 = generate_poisson2d_batch(64, 16, rng=rng_test)
    test_32 = generate_poisson2d_batch(32, 32, rng=rng_test)
    test_64 = generate_poisson2d_batch(16, 64, rng=rng_test)

    t0 = time.perf_counter()
    total_sites = 0
    model.train()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        rho, phi = generate_poisson2d_batch(batch_size, 16, rng=rng_train)
        # Random D_4 data augmentation (identical for every model — fair symmetry test!)
        g = D4_ELEMENTS[int(rng_train.integers(0, 8))]
        if g != "e":
            rho = apply_d4_tensor(rho, g)
            phi = apply_d4_tensor(phi, g)

        out = model(rho)
        loss_task = F.mse_loss(out["pred"], phi)
        loss = loss_task + fp_weight * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        total_sites += batch_size * 16 * 16

        if step in (steps // 4, steps // 2, (3 * steps) // 4, steps):
            el = time.perf_counter() - t0
            print(
                f"  [poisson2d | {model_name:24s} | s{seed}] step {step:4d}/{steps} | "
                f"mse={loss_task.item():.6f} | rho={out['rho_term'].item():.4f} | {el:.1f}s",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    tok_s_train = total_sites / max(wall_s, 1e-6)

    # 1. Multi-resolution FP32 evaluation (16x16 -> 32x32 -> 64x64)
    t_ev0 = time.perf_counter()
    m16 = eval_poisson_split(model, *test_16)
    m32 = eval_poisson_split(model, *test_32)
    m64 = eval_poisson_split(model, *test_64)

    # 2. Zero-calibration quantization (Q1.15, W8A8, W4A4) at 16x16 & 32x32
    m16_q15 = eval_poisson_split(quantize_weights_copy(model, bits=16), *test_16)
    m16_w8 = evaluate_quantized_wXaX(model, lambda m: eval_poisson_split(m, *test_16), w_bits=8, a_bits=8)
    m16_w4 = evaluate_quantized_wXaX(model, lambda m: eval_poisson_split(m, *test_16), w_bits=4, a_bits=4)
    m32_w4 = evaluate_quantized_wXaX(model, lambda m: eval_poisson_split(m, *test_32), w_bits=4, a_bits=4)

    # 3. Test-time K-tick scaling (K=4, 6, 10, 16 on 16x16 & 32x32)
    k_16 = {f"K{k}": eval_poisson_split(model, test_16[0][:32], test_16[1][:32], K=k)["rel_l2"] for k in (4, 6, 10, 16)}
    k_32 = {f"K{k}": eval_poisson_split(model, test_32[0][:16], test_32[1][:16], K=k)["rel_l2"] for k in (4, 6, 10, 16)}

    eval_s = time.perf_counter() - t_ev0
    tok_s_eval = (64 * 256 + 32 * 1024 + 16 * 4096) / max(eval_s, 1e-6)

    # 4. Full 2D Physics Audit + D_4 Stencil SVD + Empirical Green's Probe (G_Dir vs G_Neum + IR/UV)
    audit = run_2d_physics_audit(model, test_16[0][:16])
    stencils = audit_2d_stencils(model)
    emp_greens = measure_empirical_greens_2d(model, N=16, in_ch=1)

    metrics = {
        "rel_l2_16x16": m16["rel_l2"],
        "rel_l2_32x32": m32["rel_l2"],
        "rel_l2_64x64": m64["rel_l2"],
        "force_rel_l2_16x16": m16["force_rel_l2"],
        "force_rel_l2_32x32": m32["force_rel_l2"],
        "force_rel_l2_64x64": m64["force_rel_l2"],
        "rel_l2_16x16_q15": m16_q15["rel_l2"],
        "rel_l2_16x16_w8a8": m16_w8["rel_l2"],
        "rel_l2_16x16_w4a4": m16_w4["rel_l2"],
        "rel_l2_32x32_w4a4": m32_w4["rel_l2"],
        "k_scaling_16x16": k_16,
        "k_scaling_32x32": k_32,
    }

    extra = {
        "readout_params": readout_params,
        "buried_readout_pct": buried_pct,
        "fp_weight": fp_weight,
        "stencil_spectroscopy": stencils,
        "empirical_greens_16x16": emp_greens,
    }

    receipt = make_receipt_v2(
        sprint="sprint2",
        experiment="exp7_poisson2d_prototype",
        env="cloud_cpu_4c",
        model=model_name,
        seed=seed,
        params_neural=n_params,
        train_seq_len=256,  # 16x16 grid sites
        K_train=model.K,
        steps=steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=tok_s_train,
        tokens_per_sec_eval=tok_s_eval,
        peak_vram_mb=0.0,
        external_ram_mb=0.0,
        metrics=metrics,
        physics_audit=audit,
        checkpoint_path=None,
        extra=extra,
    )
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"exp7_poisson2d_{model_name}_s{seed}.result_v2.json")
    save_receipt_v2(receipt, out_path)
    print(
        f"==> SAVED {out_path} | params={n_params} (buried={buried_pct}%) | {wall_s:.1f}s\n"
        f"    L2: 16={m16['rel_l2']:.4f} | 32={m32['rel_l2']:.4f} | 64={m64['rel_l2']:.4f} | "
        f"16_W8={m16_w8['rel_l2']:.4f} | 16_W4={m16_w4['rel_l2']:.4f}\n"
        f"    Greens: cos_Dir={emp_greens['cos_g_dir_poisson_k0']:.3f} vs Neum={emp_greens['cos_g_neum_poisson_k0']:.3f} | "
        f"IR={emp_greens['ir_spectral_energy_pct']:.1f}% | edge/ctr={emp_greens['edge_over_center_ratio']:.3f} | "
        f"D4_err={emp_greens['d4_equivariance_rel_err']:.4f}\n"
        f"    Audit: lyap={audit['lyap_lambda']} | S_act={audit['s_act']} | greens_p={audit.get('greens_params')}\n",
        flush=True,
    )
    return receipt


def main():
    ap = argparse.ArgumentParser(description="Sprint 2 Cloud — Exp 7 Toy 2D Gravitational Poisson Prototype")
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3.0e-3)
    ap.add_argument("--fp_weight", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--check_parity", action="store_true")
    ap.add_argument("--out_dir", default=os.path.join(_REPO_ROOT, "cloud_lab", "results", "sprint2"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.check_parity:
        print("=== Exp 7 (2D Gravitational Poisson) Parameter Parity Check ===")
        learned = []
        for m in ALL_MODELS:
            mod = build_exp7_model(m)
            n, _ = count_params(mod)
            r_n = sum(p.numel() for p in mod.readout.parameters())
            pct = r_n / n * 100.0
            print(f"  {m:26s}: {n:6d} params | readout={r_n:5d} ({pct:4.1f}%)")
            if m != "d4_su2_analytic_stripped":
                learned.append(n)
        spread = (max(learned) - min(learned)) / min(learned) * 100.0
        print(f"  Learned-model spread (6 models): {spread:.2f}%")
        return

    for m in args.models:
        run_single(
            model_name=m,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            fp_weight=args.fp_weight,
            seed=args.seed,
            out_dir=args.out_dir,
        )


if __name__ == "__main__":
    main()
