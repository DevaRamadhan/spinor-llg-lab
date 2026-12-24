"""
Sprint 1 (Cloud) — Exp 6C: Oscillatory Precession Filter (30K–60K Params, CPU).

Controlled head-to-head shootout testing WHERE conservative Larmor precession (gamma > 0)
on (S^2)^H genuinely outperforms pure Gilbert damping (gamma = 0) AND how both compare
against a strictly parameter-matched modern flat-R^D Gated DeltaNet (+ RMSNorm):

Models (strict < 1% parameter parity, ~50K neural params, ZERO buried MLP):
  1. su2_overdamped       : Spinor-LLG with gamma = 0 (pure Gilbert friction on S^2)
  2. su2_sympllg          : Spinor-LLG with learnable gamma > 0 (conservative Larmor precession)
  3. su2_gated_llg        : Spinor-LLG with Torque-Gated gamma_eff = gamma * tanh(2||s x H||)
  4. flat_deltanet_looped : Fair modern flat-R^D Gated DeltaNet (+ RMSNorm, looped K ticks)

Three Exact-Ground-Truth Oscillatory / Hamiltonian Tasks:
  - Task 6C-1 (`kepler`)    : 2-Body Eccentric Kepler Orbit Rollout (GM=1, e in [0, 0.55]).
      Train causal 16-step dynamics -> closed-loop autoregressive rollout at 1x (16), 2x (32),
      4x (64 steps ~ 1 full orbit), tracking trajectory MSE, relative orbital energy drift
      |dE/E0|, angular momentum drift |dL/L0|, and zero-calibration Q1.15/W8A8/W4A4 drop.
  - Task 6C-2 (`wave1d`)    : 1D Vibrating String Wave Equation PDE (d_tt u = c^2 d_xx u,
      N=32 Dirichlet grid, exact spectral sine-series ground truth, 1..5 Fourier modes).
      Train 1-step bidirectional spatial propagator (dt=0.08, K=6 ticks) -> closed-loop time
      rollout at 1x (1), 4x (4), 16x (16), 32x (32 steps), tracking MSE, wave energy drift
      |dE/E0|, cosine waveform correlation, and Q1.15/W8A8/W4A4 drop.
  - Task 6C-3 (`phase_osc`) : Modular SO(2) Phase Oscillator Tracking
      (theta_t = theta_{t-1} + omega_t mod 2*pi, omega_t in [-pi, pi]).
      Train at L=16 -> length extrapolation at 1x (16), 2x (32), 4x (64), 8x (128), tracking
      (cos, sin) MSE, mean angular error (degrees), within-10-deg accuracy, and W4A4 drop.

Every run emits a Schema v2.0 validated receipt to:
  cloud_lab/results/sprint1/exp6c_{task}_{model}_s{seed}.result_v2.json
"""

from __future__ import annotations
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_CODE_DIR, os.path.dirname(__file__)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import (  # noqa: E402
    DeltaPolarizabilityGlialField,
    EwaldGlialField,
    NonAbelianGaugeGlialField,
    RMSNorm,
    bound_field_so3,
    cayley_rotate_s2,
    count_params,
    cross3,
    llg_angular_velocity,
    normalize_s2,
)
from baselines_spec import FlatGatedDeltaNetLayer  # noqa: E402
from receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    save_receipt_v2,
)


# =============================================================================
# 1. Continuous-State Models (Exact Spinor-LLG & Fair Bidirectional/Causal DeltaNet)
# =============================================================================

class ContinuousSpinorLLG(nn.Module):
    """Exact Spinor-LLG architecture adapted for continuous state-space sequences [B, T, in_dim].

    Identical geometric core to `code/models.py:SpinorLLGModel`:
      - ZERO LayerNorm / ZERO RMSNorm / ZERO positional embeddings
      - Unit-sphere spins s in (S^2)^H with 2-stage exact SO(3) Cayley midpoint
      - Persistent external Zeeman field h_ext = in_proj(x)
      - Linear (0% buried MLP) readout
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_heads: int = 16,
        d_ff: int = 96,
        K: int = 4,
        dt: float = 0.5,
        h_max: float = 4.0,
        use_precession: bool = True,
        torque_gated: bool = False,
        glial_type: str = "hybrid",
        causal: bool = True,
        d_k_delta: int = 8,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.K = K
        self.dt = dt
        self.h_max = h_max
        self.use_precession = use_precession
        self.torque_gated = torque_gated
        self.glial_type = glial_type
        self.causal = causal

        self.in_proj = nn.Linear(in_dim, self.d_model, bias=True)
        nn.init.normal_(self.in_proj.weight, std=0.4)
        nn.init.zeros_(self.in_proj.bias)

        if glial_type == "ewald":
            self.glial = EwaldGlialField(n_heads, causal=causal)
        elif glial_type == "gauge":
            self.glial = NonAbelianGaugeGlialField(n_heads, causal=causal)
        elif glial_type == "delta":
            self.glial = DeltaPolarizabilityGlialField(n_heads, d_k=d_k_delta, causal=causal, use_gauge=False)
        elif glial_type == "hybrid":
            self.glial = DeltaPolarizabilityGlialField(n_heads, d_k=d_k_delta, causal=causal, use_gauge=True)
        else:
            raise ValueError(f"Unknown glial_type: {glial_type}")

        self.in_fuse = nn.Linear(2 * self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        self.linear_ex = nn.Linear(2 * self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        nn.init.normal_(self.linear_ex.weight, std=0.05)

        # Allow low-damping underdamped regime (alpha down to 0.01) so precession can truly shine!
        self.raw_alpha = nn.Parameter(torch.full((n_heads,), 0.25))
        if use_precession:
            init_g = torch.linspace(0.3, 1.5, n_heads)
            self.raw_gamma = nn.Parameter(init_g)
        else:
            self.register_buffer("raw_gamma", torch.zeros(n_heads))

        self.ext_scale = nn.Parameter(torch.tensor(0.6))
        self.readout = nn.Linear(self.d_model, out_dim)

    def get_llg_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = F.softplus(self.raw_alpha).clamp(0.01, 4.0)
        if self.use_precession:
            gamma = F.softplus(self.raw_gamma).clamp(0.0, 4.0)
        else:
            gamma = torch.zeros_like(alpha)
        return alpha, gamma

    def compute_effective_field(self, s: torch.Tensor, h_ext: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = s.shape
        a_field = self.glial(s, mask=None)
        cat = torch.cat([s.reshape(B, T, 3 * H), a_field.reshape(B, T, 3 * H)], dim=-1)
        u, g = self.in_fuse(cat).chunk(2, dim=-1)
        h_nl = self.out_field(F.silu(g) * u)
        h_lin = self.linear_ex(cat)
        h_raw = (h_nl + h_lin).reshape(B, T, H, 3) + self.ext_scale * h_ext
        return bound_field_so3(h_raw, self.h_max)

    def step_tick(self, s: torch.Tensor, h_ext: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha, gamma = self.get_llg_params()
        a = alpha[None, None, :, None]
        g = gamma[None, None, :, None]
        h = self.compute_effective_field(s, h_ext)
        om0 = llg_angular_velocity(s, h, g, a, torque_gated=self.torque_gated)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * self.dt)
        om_mid = llg_angular_velocity(s_mid, h, g, a, torque_gated=self.torque_gated)
        s_next = cayley_rotate_s2(s, om_mid, dt=self.dt)
        return s_next, h

    def forward(
        self,
        x: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, T, _ = x.shape
        H = self.n_heads
        steps = self.K if K is None else K

        h_ext = self.in_proj(x).reshape(B, T, H, 3)
        s = normalize_s2(h_ext)
        last_h = h_ext
        for _ in range(steps):
            s, last_h = self.step_tick(s, h_ext)

        h_final = self.compute_effective_field(s, h_ext)
        rho_term = cross3(s, h_final).pow(2).sum(dim=-1).mean()
        pred = self.readout(s.reshape(B, T, 3 * H))
        out = {"pred": pred, "rho_term": rho_term}
        if return_state:
            out["state"] = s
            out["h_ext"] = h_ext
        return out


class ContinuousFlatDeltaNet(nn.Module):
    """Fair modern flat-R^D Gated DeltaNet (+ RMSNorm, looped K ticks) for continuous sequences.

    When causal=False (bidirectional 1D wave PDE), runs exact left-right symmetric split-head
    scanning (half heads forward, half heads backward) with zero extra parameters!
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        d_model: int = 48,
        n_heads: int = 4,
        d_ff: int = 120,
        K: int = 4,
        causal: bool = True,
    ):
        super().__init__()
        assert n_heads % 2 == 0 or causal, "Bidirectional DeltaNet requires even n_heads"
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.K = K
        self.causal = causal

        self.in_proj = nn.Linear(in_dim, d_model, bias=True)
        nn.init.normal_(self.in_proj.weight, std=0.3)
        nn.init.zeros_(self.in_proj.bias)

        self.layer = FlatGatedDeltaNetLayer(d_model, n_heads=n_heads, d_ff=d_ff, conv_kernel=4, causal=causal)
        if not causal:
            self.layer.delta_recurrence_fn = self._bidir_delta_rule
        self.in_inj = nn.Parameter(torch.tensor(0.25))
        self.final_norm = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, out_dim)

    @staticmethod
    def _bidir_delta_rule(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
    ) -> torch.Tensor:
        H = q.shape[2]
        h2 = H // 2
        o_fwd = FlatGatedDeltaNetLayer._sequential_delta_rule(
            q[:, :, :h2], k[:, :, :h2], v[:, :, :h2], beta[:, :, :h2], gamma[:, :, :h2]
        )
        o_bwd = FlatGatedDeltaNetLayer._sequential_delta_rule(
            torch.flip(q[:, :, h2:], dims=[1]),
            torch.flip(k[:, :, h2:], dims=[1]),
            torch.flip(v[:, :, h2:], dims=[1]),
            torch.flip(beta[:, :, h2:], dims=[1]),
            torch.flip(gamma[:, :, h2:], dims=[1]),
        )
        o_bwd = torch.flip(o_bwd, dims=[1])
        return torch.cat([o_fwd, o_bwd], dim=2)

    def step_tick(self, h: torch.Tensor, h_ext: torch.Tensor) -> torch.Tensor:
        return self.layer(h + self.in_inj * h_ext, mask=None)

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
# 2. Strict Parameter-Parity Factory (< 0.5% spread across all 4 rivals per task)
# =============================================================================

def build_exp6c_model(task: str, model_name: str) -> nn.Module:
    if task == "kepler":
        in_dim, out_dim, causal, K, glial = 4, 4, True, 4, "hybrid"
        su2_cfg = dict(n_heads=16, d_ff=136, d_k_delta=8, dt=0.45)
        flat_cfg = dict(d_model=48, n_heads=4, d_ff=234)
    elif task == "wave1d":
        in_dim, out_dim, causal, K, glial = 2, 2, False, 6, "ewald"
        su2_cfg = dict(n_heads=16, d_ff=160, d_k_delta=8, dt=0.45)
        flat_cfg = dict(d_model=48, n_heads=4, d_ff=236)
    elif task == "phase_osc":
        in_dim, out_dim, causal, K, glial = 4, 2, True, 4, "hybrid"
        su2_cfg = dict(n_heads=16, d_ff=136, d_k_delta=8, dt=0.45)
        flat_cfg = dict(d_model=48, n_heads=4, d_ff=234)
    else:
        raise ValueError(f"Unknown task: {task}")

    if model_name == "su2_overdamped":
        return ContinuousSpinorLLG(
            in_dim=in_dim, out_dim=out_dim, K=K, glial_type=glial, causal=causal,
            use_precession=False, torque_gated=False, **su2_cfg,
        )
    if model_name == "su2_sympllg":
        return ContinuousSpinorLLG(
            in_dim=in_dim, out_dim=out_dim, K=K, glial_type=glial, causal=causal,
            use_precession=True, torque_gated=False, **su2_cfg,
        )
    if model_name == "su2_gated_llg":
        return ContinuousSpinorLLG(
            in_dim=in_dim, out_dim=out_dim, K=K, glial_type=glial, causal=causal,
            use_precession=True, torque_gated=True, **su2_cfg,
        )
    if model_name == "flat_deltanet_looped":
        return ContinuousFlatDeltaNet(
            in_dim=in_dim, out_dim=out_dim, K=K, causal=causal, **flat_cfg,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def auto_calibrate_flat_dff(task: str) -> Tuple[int, int]:
    """Exact closed-form calibration for logging/verification of < 0.5% parity."""
    m_su2 = build_exp6c_model(task, "su2_sympllg")
    m_flat = build_exp6c_model(task, "flat_deltanet_looped")
    p_s = count_params(m_su2)[0]
    p_f = count_params(m_flat)[0]
    return p_s, p_f


# =============================================================================
# 3. Exact-Ground-Truth Physics Generators
# =============================================================================

# --- Task 6C-1: 2-Body Eccentric Kepler Orbits (Symplectic Velocity Verlet) ---

def generate_kepler_batch(
    batch_size: int,
    seq_len: int,
    dt_obs: float = 0.10,
    n_sub: int = 50,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Return exact Kepler trajectories [B, seq_len + 1, 4] = (x, y, vx, vy) with GM = 1.0."""
    if rng is None:
        rng = np.random.default_rng()

    # Sample semi-major axis a in [0.85, 1.35], eccentricity e in [0.0, 0.55]
    a = rng.uniform(0.85, 1.35, size=(batch_size,))
    e = rng.uniform(0.0, 0.55, size=(batch_size,))
    # Random periapsis rotation omega and random starting eccentric anomaly E0 in [0, 2pi)
    omega = rng.uniform(0.0, 2.0 * math.pi, size=(batch_size,))
    E0 = rng.uniform(0.0, 2.0 * math.pi, size=(batch_size,))

    # Exact Keplerian position & velocity in orbital plane (GM = 1)
    cosE = np.cos(E0)
    sinE = np.sin(E0)
    one_m_ecosE = 1.0 - e * cosE
    b = a * np.sqrt(1.0 - e * e)
    n_mean = a ** (-1.5)  # mean motion sqrt(GM / a^3)

    x_orb = a * (cosE - e)
    y_orb = b * sinE
    vx_orb = -(a * n_mean / one_m_ecosE) * sinE
    vy_orb = (b * n_mean / one_m_ecosE) * cosE

    co, so = np.cos(omega), np.sin(omega)
    x = co * x_orb - so * y_orb
    y = so * x_orb + co * y_orb
    vx = co * vx_orb - so * vy_orb
    vy = so * vx_orb + co * vy_orb

    traj = np.empty((batch_size, seq_len + 1, 4), dtype=np.float64)
    traj[:, 0, 0] = x
    traj[:, 0, 1] = y
    traj[:, 0, 2] = vx
    traj[:, 0, 3] = vy

    dt = dt_obs / float(n_sub)
    r3 = (x * x + y * y) ** 1.5
    ax = -x / r3
    ay = -y / r3

    for t in range(1, seq_len + 1):
        for _ in range(n_sub):
            vx += 0.5 * dt * ax
            vy += 0.5 * dt * ay
            x += dt * vx
            y += dt * vy
            r3 = (x * x + y * y) ** 1.5
            ax = -x / r3
            ay = -y / r3
            vx += 0.5 * dt * ax
            vy += 0.5 * dt * ay
        traj[:, t, 0] = x
        traj[:, t, 1] = y
        traj[:, t, 2] = vx
        traj[:, t, 3] = vy

    return traj.astype(np.float32)


def kepler_invariants(states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute orbital energy E = 0.5*v^2 - 1/r and angular momentum Lz = x*vy - y*vx."""
    x, y, vx, vy = states.unbind(-1)
    r = torch.sqrt((x * x + y * y).clamp_min(1e-8))
    E = 0.5 * (vx * vx + vy * vy) - 1.0 / r
    Lz = x * vy - y * vx
    return E, Lz


# --- Task 6C-2: 1D Vibrating String Wave Equation PDE (Exact Sine-Series Ground Truth) ---

def _string_basis(n_grid: int = 32, max_mode: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Return sin(m*pi*(j+1)/(N+1)) [max_mode, N] and modal frequencies omega_m = pi*m."""
    j = np.arange(1, n_grid + 1, dtype=np.float64) / float(n_grid + 1)
    m = np.arange(1, max_mode + 1, dtype=np.float64)
    basis = np.sin(np.outer(m, math.pi * j))  # [M, N]
    omega = math.pi * m                        # [M]
    return basis, omega


def generate_wave1d_batch(
    batch_size: int,
    n_steps: int,
    n_grid: int = 32,
    max_mode: int = 5,
    dt_step: float = 0.08,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Return exact 1D wave PDE snapshots [B, n_steps + 1, N, 2] = (u, v / (pi*max_mode/2)).

    We scale velocity channel v_scaled = v / v_scale (v_scale = 2.0 * pi) so u and v_scaled
    have comparable O(1) RMS while preserving exact analytical wave energy!
    """
    if rng is None:
        rng = np.random.default_rng()
    basis, omega = _string_basis(n_grid=n_grid, max_mode=max_mode)  # [M, N], [M]
    # Sample random multi-mode amplitudes decaying gently with mode number (1/m)
    scale = 1.0 / np.arange(1, max_mode + 1, dtype=np.float64)
    A = rng.normal(0.0, 1.0, size=(batch_size, max_mode)) * scale[None, :]
    B_c = rng.normal(0.0, 1.0, size=(batch_size, max_mode)) * scale[None, :]
    # Randomly zero some modes to include pure single-mode & packet regimes
    keep = (rng.uniform(size=(batch_size, max_mode)) > 0.25).astype(np.float64)
    # Guarantee at least one active mode per sample
    zero_rows = keep.sum(axis=1) == 0
    keep[zero_rows, 0] = 1.0
    A *= keep
    B_c *= keep

    # Normalize each sample so initial RMS(u, v_scaled) ~ 0.7
    v_scale = 2.0 * math.pi
    t_grid = np.arange(n_steps + 1, dtype=np.float64) * dt_step  # [S+1]
    wt = np.outer(t_grid, omega)                                  # [S+1, M]
    cos_wt = np.cos(wt)                                           # [S+1, M]
    sin_wt = np.sin(wt)                                           # [S+1, M]

    # modal_u[b, s, m] = A[b,m]*cos(w_m t_s) + B_c[b,m]*sin(w_m t_s)
    modal_u = A[:, None, :] * cos_wt[None, :, :] + B_c[:, None, :] * sin_wt[None, :, :]
    modal_v = (-A[:, None, :] * sin_wt[None, :, :] + B_c[:, None, :] * cos_wt[None, :, :]) * (omega[None, None, :] / v_scale)

    u = np.einsum("bsm,mn->bsn", modal_u, basis)
    v = np.einsum("bsm,mn->bsn", modal_v, basis)
    uv = np.stack([u, v], axis=-1)  # [B, S+1, N, 2]

    rms0 = np.sqrt(np.mean(uv[:, 0] ** 2, axis=(1, 2), keepdims=True)).clip(1e-6)[:, None, :, :]
    uv = uv / rms0
    return uv.astype(np.float32)


def wave1d_energy(uv: torch.Tensor, v_scale: float = 2.0 * math.pi) -> torch.Tensor:
    """Discrete wave energy E = 0.5 * sum_x [ (v_scale * v_x)^2 + ((u_{x+1}-u_x)/dx)^2 ] with Dirichlet ends."""
    # uv: [..., N, 2]
    u = uv[..., 0]
    v = uv[..., 1] * v_scale
    N = u.shape[-1]
    dx = 1.0 / float(N + 1)
    # Pad Dirichlet zeros u(0) = u(1) = 0
    zeros = torch.zeros_like(u[..., :1])
    u_pad = torch.cat([zeros, u, zeros], dim=-1)
    du_dx = (u_pad[..., 1:] - u_pad[..., :-1]) / dx
    kin = 0.5 * (v * v).sum(dim=-1) * dx
    pot = 0.5 * (du_dx * du_dx).sum(dim=-1) * dx
    return kin + pot


# --- Task 6C-3: Modular Phase Oscillator Tracking (SO(2) Cumulative Rotation) ---

def generate_phase_osc_batch(
    batch_size: int,
    seq_len: int,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return inputs [B, T, 4] and targets [B, T, 2] = (cos theta_t, sin theta_t).

    Step 0 gives initial phase (cos theta_0, sin theta_0, 0, 1).
    Step t >= 1 gives angular velocity impulse (cos omega_t, sin omega_t, omega_t / pi, 0).
    Target at step t is cumulative phase theta_t = theta_0 + sum_{j=1}^t omega_j (mod 2pi).
    """
    if rng is None:
        rng = np.random.default_rng()
    theta0 = rng.uniform(-math.pi, math.pi, size=(batch_size, 1))
    omega = rng.uniform(-math.pi, math.pi, size=(batch_size, seq_len - 1))
    angles = np.concatenate([theta0, omega], axis=1)
    cum_theta = np.cumsum(angles, axis=1)

    inp = np.zeros((batch_size, seq_len, 4), dtype=np.float32)
    inp[:, 0, 0] = np.cos(theta0[:, 0])
    inp[:, 0, 1] = np.sin(theta0[:, 0])
    inp[:, 0, 2] = 0.0
    inp[:, 0, 3] = 1.0

    inp[:, 1:, 0] = np.cos(omega)
    inp[:, 1:, 1] = np.sin(omega)
    inp[:, 1:, 2] = omega / math.pi
    inp[:, 1:, 3] = 0.0

    tgt = np.stack([np.cos(cum_theta), np.sin(cum_theta)], axis=-1).astype(np.float32)
    return inp, tgt


# =============================================================================
# 4. Continuous-State Physics Audit (S_act, S^2 norm, K_base-kick lambda_L, alpha/gamma)
# =============================================================================

@torch.no_grad()
def run_continuous_physics_audit(model: nn.Module, x_probe: torch.Tensor) -> Dict[str, Any]:
    model.eval()
    is_su2 = isinstance(model, ContinuousSpinorLLG)
    out = model(x_probe, return_state=True)
    state = out["state"]
    h_ext = out["h_ext"]
    rho_term = float(out["rho_term"].item())

    rms = state.pow(2).mean().sqrt().clamp_min(1e-8).item()
    s_act = float(state.abs().amax().item() / rms)
    s2_err = float((state.norm(dim=-1) - 1.0).abs().amax().item()) if is_su2 else None

    # Canonical K_base tangent-kick Lyapunov exponent lambda_L & kick recovery %
    K_base = model.K
    eps_lyap = 1e-3
    eps_kick = 0.25
    eval_ticks = 4
    torch.manual_seed(0)
    noise = torch.randn_like(state)

    if is_su2:
        t_dir = noise - (noise * state).sum(dim=-1, keepdim=True) * state
        t_dir = t_dir / t_dir.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        s_ref = state.clone()
        s_lyap = normalize_s2(state + eps_lyap * t_dir)
        s_kick = normalize_s2(state + eps_kick * t_dir)
        d0_lyap = (s_lyap - s_ref).norm(dim=-1).mean().item()
        d0_kick = (s_kick - s_ref).norm(dim=-1).mean().item()
        for _ in range(eval_ticks):
            s_ref, _ = model.step_tick(s_ref, h_ext)
            s_lyap, _ = model.step_tick(s_lyap, h_ext)
            s_kick, _ = model.step_tick(s_kick, h_ext)
        d1_lyap = (s_lyap - s_ref).norm(dim=-1).mean().item()
        d1_kick = (s_kick - s_ref).norm(dim=-1).mean().item()
    else:
        n_dir = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        s_ref = state.clone()
        s_lyap = state + eps_lyap * n_dir
        s_kick = state + eps_kick * n_dir
        d0_lyap = (s_lyap - s_ref).norm(dim=-1).mean().item()
        d0_kick = (s_kick - s_ref).norm(dim=-1).mean().item()
        for _ in range(eval_ticks):
            s_ref = model.step_tick(s_ref, h_ext)
            s_lyap = model.step_tick(s_lyap, h_ext)
            s_kick = model.step_tick(s_kick, h_ext)
        d1_lyap = (s_lyap - s_ref).norm(dim=-1).mean().item()
        d1_kick = (s_kick - s_ref).norm(dim=-1).mean().item()

    lyap = math.log(max(d1_lyap, 1e-12) / max(d0_lyap, 1e-12)) / float(eval_ticks)
    kick_rec = (1.0 - d1_kick / max(d0_kick, 1e-12)) * 100.0

    audit: Dict[str, Any] = {
        "lyap_lambda": round(lyap, 4),
        "kick_recovery_pct": round(kick_rec, 2),
        "s_act": round(s_act, 4),
        "probe_r2": None,
        "rho_term": round(rho_term, 5),
        "s2_norm_err": float(f"{s2_err:.2e}") if s2_err is not None else None,
    }
    if is_su2:
        alpha, gamma = model.get_llg_params()
        a_m = float(alpha.mean().item())
        g_m = float(gamma.mean().item())
        audit["alpha_mean"] = round(a_m, 4)
        audit["gamma_mean"] = round(g_m, 4)
        audit["gamma_over_alpha"] = round(g_m / max(a_m, 1e-6), 4)
    return audit


# =============================================================================
# 5. Task Evaluators (Exact Rollout + Invariants + Q1.15 / W8A8 / W4A4)
# =============================================================================

@torch.no_grad()
def eval_kepler(model: nn.Module, test_trajs: torch.Tensor, seed_len: int = 4) -> Dict[str, float]:
    """Closed-loop autoregressive rollout from seed_len=4 out to 16 (1x), 32 (2x), 64 (4x) steps."""
    model.eval()
    B, T_tot, _ = test_trajs.shape  # T_tot = seed_len + 64
    horizon = T_tot - seed_len

    # 1-step teacher-forced MSE on first 16 steps
    inp_tf = test_trajs[:, :16]
    tgt_tf = test_trajs[:, 1:17] - test_trajs[:, :16]
    pred_tf = model(inp_tf)["pred"]
    mse_1step = float(F.mse_loss(pred_tf, tgt_tf).item())

    # Autoregressive closed-loop rollout
    hist = test_trajs[:, :seed_len].clone()  # [B, seed_len, 4]
    preds = []
    for _ in range(horizon):
        # Use causal history (keep window up to 64 steps; O(1) recurrent models extrapolate natively)
        delta = model(hist)["pred"][:, -1:, :]
        nxt = hist[:, -1:, :] + delta
        # Clamp extreme numerical explosions to avoid NaN propagation during quantized eval
        nxt = nxt.clamp(-20.0, 20.0)
        preds.append(nxt)
        hist = torch.cat([hist, nxt], dim=1)

    pred_traj = torch.cat(preds, dim=1)                    # [B, horizon, 4]
    true_traj = test_trajs[:, seed_len : seed_len + horizon]

    E0, L0 = kepler_invariants(test_trajs[:, seed_len - 1])  # [B]
    E_pred, L_pred = kepler_invariants(pred_traj)            # [B, horizon]

    out = {"mse_1step_tf": round(mse_1step, 6)}
    for tag, h in [("1x_16", 16), ("2x_32", 32), ("4x_64", 64)]:
        if h <= horizon:
            mse_h = float(F.mse_loss(pred_traj[:, :h], true_traj[:, :h]).item())
            dE = float(((E_pred[:, :h] - E0[:, None]).abs() / E0[:, None].abs().clamp_min(1e-4)).mean().item())
            dL = float(((L_pred[:, :h] - L0[:, None]).abs() / L0[:, None].abs().clamp_min(1e-4)).mean().item())
            out[f"rollout_mse_{tag}"] = round(mse_h, 6)
            out[f"rel_energy_drift_{tag}"] = round(dE, 5)
            out[f"rel_angmom_drift_{tag}"] = round(dL, 5)
    return out


@torch.no_grad()
def eval_wave1d(model: nn.Module, test_waves: torch.Tensor) -> Dict[str, float]:
    """Closed-loop time rollout on 1D Dirichlet wave PDE at 1, 4, 16, 32 steps."""
    model.eval()
    B, S_tot, N, _ = test_waves.shape  # S_tot = 33 (0..32)
    horizon = S_tot - 1

    state = test_waves[:, 0].clone()  # [B, N, 2]
    E0 = wave1d_energy(state)         # [B]
    preds = []
    for _ in range(horizon):
        delta = model(state)["pred"]
        state = (state + delta).clamp(-20.0, 20.0)
        preds.append(state)
    pred_seq = torch.stack(preds, dim=1)       # [B, horizon, N, 2]
    true_seq = test_waves[:, 1 : 1 + horizon]  # [B, horizon, N, 2]
    E_pred = wave1d_energy(pred_seq)           # [B, horizon]

    out = {}
    for tag, h in [("1x_1", 1), ("4x_4", 4), ("16x_16", 16), ("32x_32", 32)]:
        if h <= horizon:
            mse_h = float(F.mse_loss(pred_seq[:, :h], true_seq[:, :h]).item())
            # Energy drift at step h (and mean over 1..h)
            dE_mean = float(((E_pred[:, :h] - E0[:, None]).abs() / E0[:, None].clamp_min(1e-4)).mean().item())
            # Spatial waveform cosine correlation at final step h-1
            p_end = pred_seq[:, h - 1, :, 0]
            t_end = true_seq[:, h - 1, :, 0]
            cos_h = float(F.cosine_similarity(p_end, t_end, dim=-1).mean().item())
            out[f"rollout_mse_{tag}"] = round(mse_h, 6)
            out[f"rel_energy_drift_{tag}"] = round(dE_mean, 5)
            out[f"wave_cos_{tag}"] = round(cos_h, 4)
    return out


@torch.no_grad()
def eval_phase_osc(model: nn.Module, test_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, float]:
    """Evaluate modular SO(2) phase tracking across 1x (16), 2x (32), 4x (64), 8x (128)."""
    model.eval()
    out = {}
    for tag, (inp, tgt) in test_sets.items():
        pred = model(inp)["pred"]
        mse = float(F.mse_loss(pred, tgt).item())
        p_norm = F.normalize(pred, dim=-1, eps=1e-6)
        cos_err = (p_norm * tgt).sum(dim=-1).clamp(-1.0, 1.0)
        ang_deg = torch.acos(cos_err) * (180.0 / math.pi)
        mean_deg = float(ang_deg.mean().item())
        acc10 = float((ang_deg < 10.0).float().mean().item() * 100.0)
        out[f"mse_{tag}"] = round(mse, 6)
        out[f"ang_err_deg_{tag}"] = round(mean_deg, 3)
        out[f"acc_10deg_{tag}"] = round(acc10, 2)
    return out


# =============================================================================
# 6. Training & Full Evaluation Runner
# =============================================================================

def run_single(
    task: str,
    model_name: str,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: str,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_train = np.random.default_rng(seed * 1000 + 17)
    rng_test = np.random.default_rng(99991)  # Fixed deterministic held-out test set across all models!

    model = build_exp6c_model(task, model_name)
    n_params = count_params(model)[0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    # Pre-generate fixed held-out evaluation sets
    if task == "kepler":
        train_seq_len = 16
        test_data = torch.from_numpy(generate_kepler_batch(96, 68, rng=rng_test))
        probe_x = test_data[:32, :16]
    elif task == "wave1d":
        train_seq_len = 32
        test_data = torch.from_numpy(generate_wave1d_batch(96, 32, n_grid=32, rng=rng_test))
        probe_x = test_data[:32, 0]
    elif task == "phase_osc":
        train_seq_len = 16
        test_data = {}
        for tag, L in [("1x_16", 16), ("2x_32", 32), ("4x_64", 64), ("8x_128", 128)]:
            ix, ty = generate_phase_osc_batch(128, L, rng=rng_test)
            test_data[tag] = (torch.from_numpy(ix), torch.from_numpy(ty))
        probe_x = test_data["1x_16"][0][:32]
    else:
        raise ValueError(task)

    t0 = time.perf_counter()
    total_tokens = 0
    model.train()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        if task == "kepler":
            # Online exact Verlet trajectories (length 16 transitions) + tiny noise for rollout stability
            traj = torch.from_numpy(generate_kepler_batch(batch_size, 16, rng=rng_train))
            inp = traj[:, :-1]
            tgt = traj[:, 1:] - traj[:, :-1]
            if step > steps // 4:
                # Tiny isotropic jitter (1e-3) shared identically across all 4 models to prevent teacher-forcing overfitting
                inp_noisy = inp + 1e-3 * torch.randn_like(inp)
                pred = model(inp_noisy)["pred"]
                loss = F.mse_loss(pred, (traj[:, 1:] - inp_noisy))
            else:
                pred = model(inp)["pred"]
                loss = F.mse_loss(pred, tgt)
            total_tokens += batch_size * 16
        elif task == "wave1d":
            # Train on random 1-step (and 2-step unrolled in second half!) wave transitions
            if step > steps // 2:
                waves = torch.from_numpy(generate_wave1d_batch(batch_size, 2, n_grid=32, rng=rng_train))
                u0 = waves[:, 0]
                d1 = model(u0)["pred"]
                u1_hat = u0 + d1
                d2 = model(u1_hat)["pred"]
                u2_hat = u1_hat + d2
                loss = 0.5 * F.mse_loss(u1_hat, waves[:, 1]) + 0.5 * F.mse_loss(u2_hat, waves[:, 2])
                total_tokens += batch_size * 32 * 2
            else:
                waves = torch.from_numpy(generate_wave1d_batch(batch_size, 1, n_grid=32, rng=rng_train))
                u0 = waves[:, 0]
                u1_hat = u0 + model(u0)["pred"]
                loss = F.mse_loss(u1_hat, waves[:, 1])
                total_tokens += batch_size * 32
        elif task == "phase_osc":
            ix, ty = generate_phase_osc_batch(batch_size, 16, rng=rng_train)
            inp = torch.from_numpy(ix)
            tgt = torch.from_numpy(ty)
            pred = model(inp)["pred"]
            loss = F.mse_loss(pred, tgt)
            total_tokens += batch_size * 16

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (steps // 4, steps // 2, (3 * steps) // 4, steps):
            el = time.perf_counter() - t0
            print(f"  [{task} | {model_name:20s} | s{seed}] step {step:4d}/{steps} | loss={loss.item():.6f} | {el:.1f}s", flush=True)

    wall_s = time.perf_counter() - t0
    tok_s_train = total_tokens / max(wall_s, 1e-6)

    # Full evaluation (FP32 + zero-calibration Q1.15 / W8A8 / W4A4)
    t_eval0 = time.perf_counter()
    if task == "kepler":
        metrics = eval_kepler(model, test_data)
        q15_m = eval_kepler(quantize_weights_copy(model, bits=16), test_data)
        w8_m = evaluate_quantized_wXaX(model, lambda m: eval_kepler(m, test_data), w_bits=8, a_bits=8)
        w4_m = evaluate_quantized_wXaX(model, lambda m: eval_kepler(m, test_data), w_bits=4, a_bits=4)
        metrics["rollout_mse_4x_64_q15"] = q15_m["rollout_mse_4x_64"]
        metrics["rollout_mse_4x_64_w8a8"] = w8_m["rollout_mse_4x_64"]
        metrics["rollout_mse_4x_64_w4a4"] = w4_m["rollout_mse_4x_64"]
        metrics["rollout_mse_1x_16_w4a4"] = w4_m["rollout_mse_1x_16"]
        eval_tokens = 96 * 64
    elif task == "wave1d":
        metrics = eval_wave1d(model, test_data)
        q15_m = eval_wave1d(quantize_weights_copy(model, bits=16), test_data)
        w8_m = evaluate_quantized_wXaX(model, lambda m: eval_wave1d(m, test_data), w_bits=8, a_bits=8)
        w4_m = evaluate_quantized_wXaX(model, lambda m: eval_wave1d(m, test_data), w_bits=4, a_bits=4)
        metrics["rollout_mse_16x_16_q15"] = q15_m["rollout_mse_16x_16"]
        metrics["rollout_mse_16x_16_w8a8"] = w8_m["rollout_mse_16x_16"]
        metrics["rollout_mse_16x_16_w4a4"] = w4_m["rollout_mse_16x_16"]
        metrics["rollout_mse_1x_1_w4a4"] = w4_m["rollout_mse_1x_1"]
        eval_tokens = 96 * 32 * 32
    elif task == "phase_osc":
        metrics = eval_phase_osc(model, test_data)
        q15_m = eval_phase_osc(quantize_weights_copy(model, bits=16), test_data)
        w8_m = evaluate_quantized_wXaX(model, lambda m: eval_phase_osc(m, test_data), w_bits=8, a_bits=8)
        w4_m = evaluate_quantized_wXaX(model, lambda m: eval_phase_osc(m, test_data), w_bits=4, a_bits=4)
        metrics["ang_err_deg_4x_64_q15"] = q15_m["ang_err_deg_4x_64"]
        metrics["ang_err_deg_4x_64_w8a8"] = w8_m["ang_err_deg_4x_64"]
        metrics["ang_err_deg_4x_64_w4a4"] = w4_m["ang_err_deg_4x_64"]
        metrics["mse_4x_64_w4a4"] = w4_m["mse_4x_64"]
        eval_tokens = 128 * (16 + 32 + 64 + 128)
    eval_s = time.perf_counter() - t_eval0
    tok_s_eval = eval_tokens / max(eval_s, 1e-6)

    audit = run_continuous_physics_audit(model, probe_x)

    receipt = make_receipt_v2(
        sprint="sprint1",
        experiment=f"exp6c_{task}",
        env="cloud_cpu_4c",
        model=model_name,
        seed=seed,
        params_neural=n_params,
        train_seq_len=train_seq_len,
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
    )
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"exp6c_{task}_{model_name}_s{seed}.result_v2.json")
    save_receipt_v2(receipt, out_path)
    print(f"==> SAVED {out_path} | params={n_params} | {wall_s:.1f}s")
    print(f"    metrics={metrics}")
    print(f"    audit={audit}\n", flush=True)
    return receipt


def main():
    ap = argparse.ArgumentParser(description="Sprint 1 Cloud — Exp 6C Oscillatory Precession Filter")
    ap.add_argument("--task", choices=["kepler", "wave1d", "phase_osc", "check_parity"], required=True)
    ap.add_argument(
        "--models",
        nargs="+",
        default=["su2_overdamped", "su2_sympllg", "su2_gated_llg", "flat_deltanet_looped"],
    )
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument(
        "--out_dir",
        default=os.path.join(_REPO_ROOT, "cloud_lab", "results", "sprint1"),
    )
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.task == "check_parity":
        print("=== Exp 6C Parameter Parity Check ===")
        for t in ("kepler", "wave1d", "phase_osc"):
            counts = {m: count_params(build_exp6c_model(t, m))[0] for m in ["su2_overdamped", "su2_sympllg", "su2_gated_llg", "flat_deltanet_looped"]}
            lo, hi = min(counts.values()), max(counts.values())
            spread = (hi - lo) / lo * 100.0
            print(f"  {t:10s}: {counts} | spread={spread:.2f}%")
        return

    for m in args.models:
        run_single(
            task=args.task,
            model_name=m,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            out_dir=args.out_dir,
        )


if __name__ == "__main__":
    main()
