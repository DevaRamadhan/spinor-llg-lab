"""
Track 1 Models: Exact Parameter-Parity Comparison of
  1. LoopedTransformer (Pre-RMSNorm + RoPE + SwiGLU baseline)
  2. SU(2)-Overdamped-FixPt (gamma=0 damped flow on S^2 + Glial Ewald)
  3. SU(2)-SympLLG-Ewald (Full symplectic Cayley-midpoint LLG + Glial Ewald)
  4. SU(2)-SympLLG-BuriedMLP (Ablation testing the "0% buried MLP" claim)
  5. SU(2)-SympLLG-GaugeGlial (Upgrade #1: Non-Abelian SO(3) Gauge Holonomy)
  6. SU(2)-SympLLG-DeltaGlial (Upgrade #2: Spinor Polarizability Delta-Rule Medium)
  7. SU(2)-SympLLG-HybridGlial (Upgrade #3: Combined Non-Abelian Gauge + Delta Medium)

All SU(2) models use:
  - ZERO LayerNorm / ZERO RMSNorm
  - ZERO RoPE / ZERO positional embeddings
  - Unit 2-sphere states s in (S^2)^H with exact SO(3) Cayley transport
  - Persistent external field boundary clamp from token embeddings
  - Fixed-point terminal torque rho_term = E[||s^(K) x H_eff^(K)||^2]
"""

from __future__ import annotations
import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Exact S^2 / SO(3) Geometric Primitives
# =============================================================================

def normalize_s2(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Project vectors [..., 3] onto the unit 2-sphere S^2."""
    return v / (v.norm(dim=-1, keepdim=True).clamp_min(eps))


def bound_field_so3(h: torch.Tensor, h_max: float = 4.0, eps: float = 1e-8) -> torch.Tensor:
    """SO(3)-equivariant radial bounding: preserves 3D direction, bounds ||H|| < h_max."""
    norm = h.norm(dim=-1, keepdim=True)
    scale = h_max * torch.tanh(norm / h_max) / norm.clamp_min(eps)
    return h * scale


def cross3(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fast 3D cross product avoiding torch.linalg.cross CPU dispatch overhead."""
    ax, ay, az = a.unbind(-1)
    bx, by, bz = b.unbind(-1)
    return torch.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], dim=-1)


def cayley_rotate_s2(s: torch.Tensor, omega: torch.Tensor, dt: float) -> torch.Tensor:
    """Exact norm-preserving SO(3) Cayley rotation for ds/dt = omega x s.

    Computes (I - [w]_x)^{-1} (I + [w]_x) s with w = (dt/2) * omega in closed form:
        s' = ((1 - ||w||^2) s + 2 (w . s) w + 2 (w x s)) / (1 + ||w||^2)

    Preserves ||s'||_2 == ||s||_2 == 1 to machine precision for ANY dt and omega!
    """
    w = (0.5 * dt) * omega
    w2 = (w * w).sum(dim=-1, keepdim=True)
    ws = (w * s).sum(dim=-1, keepdim=True)
    w_cross_s = cross3(w, s)
    num = (1.0 - w2) * s + 2.0 * ws * w + 2.0 * w_cross_s
    return num / (1.0 + w2)


def llg_angular_velocity(
    s: torch.Tensor,
    h_eff: torch.Tensor,
    gamma: torch.Tensor,
    alpha: torch.Tensor,
    torque_gated: bool = False,
) -> torch.Tensor:
    """LLG equation written as ds/dt = Omega x s:
        ds/dt = -gamma (s x H) - alpha (s x (s x H))
              = (gamma H + alpha (s x H)) x s
    gamma >= 0: conservative gyroscopic precession (orbits saddle points)
    alpha >  0: Gilbert damping (contracts toward H_eff)
    torque_gated: scales gamma by tanh(2 * ||s x H||), preserving exact Zeeman
      energy neutrality while eliminating linear orbital swirl around fixed points.
    """
    s_cross_h = cross3(s, h_eff)
    if torque_gated:
        tau = torch.linalg.vector_norm(s_cross_h, dim=-1, keepdim=True)
        gamma = gamma * torch.tanh(2.0 * tau)
    return gamma * h_eff + alpha * s_cross_h


# =============================================================================
# Glial Medium Couplings (O(T) / O(1)-per-step Non-Local Integral Operators)
# =============================================================================

class EwaldGlialField(nn.Module):
    """Korobochka's O(T) / O(1)-per-step Ewald-Split Glial Medium.

    Splits non-local coupling into:
      1. Short-range Ewald stencil: depthwise local convolution (width 5 bidir / 4 causal).
      2. Long-range Ewald Green's function: multi-scale exponential modes
         G_h(dt) = exp(-lambda_h * dt), bidirectional (fwd + bwd) or strictly causal.
    Input-gated emission/absorption allows tokens to modulate glial currents.
    """
    def __init__(self, n_heads: int, causal: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.causal = causal
        d = 3 * n_heads

        # Short-range local stencil
        self.k_short = 4 if causal else 5
        self.short_conv = nn.Conv1d(d, d, kernel_size=self.k_short, groups=d, bias=False)
        nn.init.normal_(self.short_conv.weight, std=0.15)

        # Long-range exponential Green's function screening rates lambda_h > 0
        # Log-spaced initialization covering short (~2 tokens) to global (~64 tokens) scales
        init_rates = torch.logspace(-2.2, 0.2, n_heads)
        init_inv_sp = torch.log(torch.expm1(init_rates).clamp_min(1e-4))
        self.raw_lambda_fwd = nn.Parameter(init_inv_sp.clone())
        if not causal:
            self.raw_lambda_bwd = nn.Parameter(init_inv_sp.clone())

        # Input-gated current emission into the glial medium
        self.j_proj = nn.Linear(d, d, bias=False)
        self.emit_gate = nn.Linear(d, n_heads, bias=True)
        nn.init.zeros_(self.emit_gate.bias)

        # Mix short + fwd (+ bwd) back into 3*H
        n_branches = 2 if causal else 3
        self.branch_mix = nn.Parameter(torch.full((n_heads, n_branches), 1.0 / n_branches))

    def _exp_green_conv(self, j: torch.Tensor, lam: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        """Exact 1D exponential Green's function convolution:
           a_t = sum_{t' <= t} exp(-lam * (t - t')) * j_{t'}   (causal, O(1)/step recurrence)
        Computed via exact Green's matrix for fast vectorized CPU execution.
        """
        B, T, H, _ = j.shape
        device = j.device
        idx = torch.arange(T, device=device, dtype=j.dtype)
        # diff[t, t'] = t - t'
        diff = idx[:, None] - idx[None, :]
        if reverse:
            diff = -diff
        mask = (diff >= 0).to(j.dtype)
        # Normalized decay so steady-state gain stays O(1) across lengths
        # G[h, t, t'] = (1 - exp(-lam_h)) * exp(-lam_h * diff) * mask
        decay = torch.exp(-lam[:, None, None] * diff.clamp_min(0.0)[None, :, :]) * mask[None, :, :]
        norm_factor = (1.0 - torch.exp(-lam)).clamp_min(0.05)[:, None, None]
        G = decay * norm_factor  # [H, T, T]
        # Fast BLAS batched matmul: [H, T, T] @ [H, T, 3*B] -> [H, T, 3*B]
        j_htb = j.permute(2, 1, 0, 3).reshape(H, T, B * 3)
        out_htb = torch.bmm(G, j_htb)
        return out_htb.reshape(H, T, B, 3).permute(2, 1, 0, 3)

    def forward(self, s: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # s: [B, T, H, 3]
        B, T, H, _ = s.shape
        if mask is not None:
            s_m = s * mask[:, :, None, None]
        else:
            s_m = s

        s_flat = s_m.reshape(B, T, 3 * H)
        # 1. Short-range Ewald stencil
        x_c = s_flat.transpose(1, 2)  # [B, 3H, T]
        if self.causal:
            x_c = F.pad(x_c, (self.k_short - 1, 0))
            short = self.short_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)
        else:
            x_c = F.pad(x_c, (self.k_short // 2, self.k_short // 2))
            short = self.short_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)

        # 2. Input-gated projected glial current emission
        gate = torch.sigmoid(self.emit_gate(s_flat)).unsqueeze(-1)  # [B, T, H, 1]
        j = self.j_proj(s_flat).reshape(B, T, H, 3) * gate
        if mask is not None:
            j = j * mask[:, :, None, None]

        lam_fwd = F.softplus(self.raw_lambda_fwd).clamp(1e-3, 5.0)
        fwd = self._exp_green_conv(j, lam_fwd, reverse=False)

        if self.causal:
            w = self.branch_mix  # [H, 2]
            out = w[None, None, :, 0:1] * short + w[None, None, :, 1:2] * fwd
        else:
            lam_bwd = F.softplus(self.raw_lambda_bwd).clamp(1e-3, 5.0)
            bwd = self._exp_green_conv(j, lam_bwd, reverse=True)
            w = self.branch_mix  # [H, 3]
            out = (
                w[None, None, :, 0:1] * short
                + w[None, None, :, 1:2] * fwd
                + w[None, None, :, 2:3] * bwd
            )

        if mask is not None:
            out = out * mask[:, :, None, None]
        return out


class NonAbelianGaugeGlialField(nn.Module):
    """UPGRADE #1: Non-Abelian SO(3)/SU(2) Gauge Holonomy Glial Field.

    Replaces scalar Abelian Ewald decay with data-dependent non-Abelian parallel
    transport on SO(3):
        a_t = decay_t * R(theta_t) a_{t-1} + (1 - decay_t) * j_t
    where R(theta_t) in SO(3) is an exact Cayley rotation generated by s_t!

    Properties:
      - O(1) state per token (just 3 floats per head!)
      - Strictly norm-bounded (||R(theta_t)||_2 = 1 -> zero explosion at 4x-16x OOD length)
      - Non-Abelian: can track non-commutative groups (S_3, A_4) and nested tree stacks!
    """
    def __init__(self, n_heads: int, causal: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.causal = causal
        d = 3 * n_heads

        # Short-range local stencil (Ewald near-field)
        self.k_short = 4 if causal else 5
        self.short_conv = nn.Conv1d(d, d, kernel_size=self.k_short, groups=d, bias=False)
        nn.init.normal_(self.short_conv.weight, std=0.15)

        # Gauge connection omega_t in so(3) + selective decay gate per head
        # Map s_flat -> [omega_fwd (3H), gate_fwd (H), decay_fwd (H)]
        self.n_dirs = 1 if causal else 2
        self.gauge_proj = nn.Linear(d, self.n_dirs * (5 * n_heads), bias=True)
        # Initialize decay bias so initial retention spans short to long scales
        with torch.no_grad():
            self.gauge_proj.bias.zero_()
            init_decay_logits = torch.linspace(-1.0, 3.0, n_heads)
            for dir_i in range(self.n_dirs):
                base = dir_i * 5 * n_heads
                # decay sits at [3H + H : 5H]
                self.gauge_proj.bias[base + 4 * n_heads : base + 5 * n_heads] = init_decay_logits

        self.branch_mix = nn.Parameter(
            torch.full((n_heads, 1 + self.n_dirs), 1.0 / (1 + self.n_dirs))
        )
        # Learnable vacuum spinor a_vac in (S^2)^H for lossless SU(2) Wilson-line holonomy when decay -> 1
        self.a_init = nn.Parameter(torch.randn(1, 1, n_heads, 3) * 0.5)

    @staticmethod
    def _omega_to_su2_quat(omega: torch.Tensor) -> torch.Tensor:
        """Map Lie algebra element omega in so(3) to unit quaternion q = (w, x, y, z) in SU(2)
        matching exact Cayley rotation R(0.5*omega):
            q = (1, 0.5*omega) / sqrt(1 + ||0.5*omega||^2)
        """
        u = 0.5 * omega  # [..., 3]
        inv_norm = torch.rsqrt(1.0 + (u * u).sum(dim=-1, keepdim=True))
        w = inv_norm
        xyz = u * inv_norm
        return torch.cat([w, xyz], dim=-1)  # [..., 4]

    @staticmethod
    def _quat_mul(q2: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
        """Hamilton product q2 * q1 in SU(2), shape [..., 4]."""
        w2, x2, y2, z2 = q2.unbind(-1)
        w1, x1, y1, z1 = q1.unbind(-1)
        return torch.stack([
            w2 * w1 - x2 * x1 - y2 * y1 - z2 * z1,
            w2 * x1 + x2 * w1 + y2 * z1 - z2 * y1,
            w2 * y1 - x2 * z1 + y2 * w1 + z2 * x1,
            w2 * z1 + x2 * y1 - y2 * x1 + z2 * w1,
        ], dim=-1)

    @staticmethod
    def _quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Rotate 3-vector v by unit quaternion q = (w, u): v' = v + 2 w (u x v) + 2 u x (u x v)."""
        w = q[..., :1]
        u = q[..., 1:]
        t = 2.0 * cross3(u, v)
        return v + w * t + cross3(u, t)

    def _gauge_sweep(
        self,
        j: torch.Tensor,       # [B, T, H, 3]
        omega: torch.Tensor,   # [B, T, H, 3]
        decay: torch.Tensor,   # [B, T, H, 1] in (0, 1)
        reverse: bool = False,
    ) -> torch.Tensor:
        """Exact O(log T) parallel associative prefix scan in SU(2) quaternion algebra!
           a_t = d_t * (q_t a_{t-1} q_t*) + (1 - d_t) * j_t,  a_{-1} = normalize(a_init)
        Composition: (d2, q2, b2) o (d1, q1, b1) = (d2*d1, q2*q1, d2*(q2 b1 q2*) + b2).
        """
        if reverse:
            j = torch.flip(j, dims=[1])
            omega = torch.flip(omega, dims=[1])
            decay = torch.flip(decay, dims=[1])

        T = j.size(1)
        q = self._omega_to_su2_quat(omega)  # [B, T, H, 4]
        d = decay                           # [B, T, H, 1]
        b = (1.0 - d) * j                   # [B, T, H, 3]

        stride = 1
        while stride < T:
            q_prev, q_curr = q[:, :-stride], q[:, stride:]
            d_prev, d_curr = d[:, :-stride], d[:, stride:]
            b_prev, b_curr = b[:, :-stride], b[:, stride:]
            new_b = d_curr * self._quat_rotate(q_curr, b_prev) + b_curr
            new_q = self._quat_mul(q_curr, q_prev)
            new_d = d_curr * d_prev
            q = torch.cat([q[:, :stride], new_q], dim=1)
            d = torch.cat([d[:, :stride], new_d], dim=1)
            b = torch.cat([b[:, :stride], new_b], dim=1)
            stride *= 2

        # Transport vacuum spinor a_vac via cumulative SU(2) Wilson line Q_t
        a_vac = normalize_s2(self.a_init).expand_as(b)
        out = d * self._quat_rotate(q, a_vac) + b
        if reverse:
            out = torch.flip(out, dims=[1])
        return out

    def forward(self, s: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_m = s * mask[:, :, None, None] if mask is not None else s
        s_flat = s_m.reshape(B, T, 3 * H)

        # Short-range stencil
        x_c = s_flat.transpose(1, 2)
        if self.causal:
            x_c = F.pad(x_c, (self.k_short - 1, 0))
        else:
            x_c = F.pad(x_c, (self.k_short // 2, self.k_short // 2))
        short = self.short_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)

        # Gauge connection parameters
        params = self.gauge_proj(s_flat)  # [B, T, n_dirs * 5H]
        if self.causal:
            p = params
            omega = 3.0 * torch.tanh(p[..., : 3 * H].reshape(B, T, H, 3))
            emit = torch.sigmoid(p[..., 3 * H : 4 * H]).unsqueeze(-1)
            decay = torch.sigmoid(p[..., 4 * H : 5 * H]).unsqueeze(-1)
            if mask is not None:
                m_t = mask[:, :, None, None]
                omega = omega * m_t
                emit = emit * m_t
                decay = torch.where(m_t > 0.5, decay, torch.ones_like(decay))
            j = s_m * emit
            fwd = self._gauge_sweep(j, omega, decay, reverse=False)
            out = self.branch_mix[None, None, :, 0:1] * short + self.branch_mix[None, None, :, 1:2] * fwd
        else:
            # Batch forward and flipped-backward sweeps into a SINGLE O(log T) SU(2) scan!
            p0 = params[..., : 5 * H]
            p1 = params[..., 5 * H :]
            om0 = 3.0 * torch.tanh(p0[..., : 3 * H].reshape(B, T, H, 3))
            em0 = torch.sigmoid(p0[..., 3 * H : 4 * H]).unsqueeze(-1)
            dc0 = torch.sigmoid(p0[..., 4 * H : 5 * H]).unsqueeze(-1)
            om1 = 3.0 * torch.tanh(p1[..., : 3 * H].reshape(B, T, H, 3))
            em1 = torch.sigmoid(p1[..., 3 * H : 4 * H]).unsqueeze(-1)
            dc1 = torch.sigmoid(p1[..., 4 * H : 5 * H]).unsqueeze(-1)
            if mask is not None:
                m_t = mask[:, :, None, None]
                om0, em0 = om0 * m_t, em0 * m_t
                om1, em1 = om1 * m_t, em1 * m_t
                dc0 = torch.where(m_t > 0.5, dc0, torch.ones_like(dc0))
                dc1 = torch.where(m_t > 0.5, dc1, torch.ones_like(dc1))
            j0 = s_m * em0
            j1 = s_m * em1
            j_both = torch.cat([j0, torch.flip(j1, dims=[1])], dim=0)
            om_both = torch.cat([om0, torch.flip(om1, dims=[1])], dim=0)
            dc_both = torch.cat([dc0, torch.flip(dc1, dims=[1])], dim=0)
            both_out = self._gauge_sweep(j_both, om_both, dc_both, reverse=False)
            fwd = both_out[:B]
            bwd = torch.flip(both_out[B:], dims=[1])
            out = (
                self.branch_mix[None, None, :, 0:1] * short
                + self.branch_mix[None, None, :, 1:2] * fwd
                + self.branch_mix[None, None, :, 2:3] * bwd
            )

        if mask is not None:
            out = out * mask[:, :, None, None]
        return out


class DeltaPolarizabilityGlialField(nn.Module):
    """UPGRADE #2: Spinor Polarizability Tensor Medium with Delta-Rule Screening.

    For content-addressed long-range recall in O(1) memory per token:
    Each head h maintains a compact (d_k x 3) spinor polarizability tensor M_{t,h}.
    Keys k_t in S^{d_k-1} and values v_t in S^2 are unit-sphere normalized (zero LayerNorm!),
    and the medium updates via self-consistent Delta-Rule screening:
        M_t = gamma_t * M_{t-1} + beta_t * k_t (v_t - M_{t-1}^T k_t)^T
        h_assoc_t = M_t^T q_t

    Because ||k_t|| = ||q_t|| = ||v_t|| = 1 and beta_t in (0, 1),
    (I - beta_t k_t k_t^T) is provably contractive -> zero blowup at 4x-16x OOD gaps!
    Optionally fuses with Non-Abelian SO(3) Gauge Holonomy (use_gauge=True).
    """
    def __init__(
        self,
        n_heads: int,
        d_k: int = 8,
        causal: bool = True,
        use_gauge: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        self.causal = causal
        self.use_gauge = use_gauge
        d = 3 * n_heads

        # Near-field local stencil
        self.k_short = 4 if causal else 5
        self.short_conv = nn.Conv1d(d, d, kernel_size=self.k_short, groups=d, bias=False)
        nn.init.normal_(self.short_conv.weight, std=0.15)

        # Compact polarizability heads
        self.n_mem_heads = max(4, n_heads // 4)
        self.q_proj = nn.Linear(d, self.n_mem_heads * d_k, bias=False)
        self.k_proj = nn.Linear(d, self.n_mem_heads * d_k, bias=False)
        self.v_proj = nn.Linear(d, self.n_mem_heads * 3, bias=False)
        self.gate_proj = nn.Linear(d, self.n_mem_heads * 2, bias=True)  # beta (write), gamma (retain)
        with torch.no_grad():
            self.gate_proj.bias[: self.n_mem_heads].fill_(-1.0)   # selective write
            self.gate_proj.bias[self.n_mem_heads :].fill_(4.5)    # near-lossless retention (~0.99)
        self.mem_out = nn.Linear(self.n_mem_heads * 3, d, bias=False)

        if use_gauge:
            self.gauge = NonAbelianGaugeGlialField(n_heads, causal=causal)
        else:
            self.gauge = None

        self.alpha_short = nn.Parameter(torch.tensor(0.5))
        self.alpha_mem = nn.Parameter(torch.tensor(0.8))

    def forward(self, s: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_m = s * mask[:, :, None, None] if mask is not None else s
        s_flat = s_m.reshape(B, T, 3 * H)

        # 1. Near-field local causal dipole stencil (forms local (K_i, V_i) dipole before long-range write!)
        x_c = s_flat.transpose(1, 2)
        if self.causal:
            x_c = F.pad(x_c, (self.k_short - 1, 0))
        else:
            x_c = F.pad(x_c, (self.k_short // 2, self.k_short // 2))
        short_flat = self.short_conv(x_c).transpose(1, 2)
        short = short_flat.reshape(B, T, H, 3)
        # Dipole-enriched field for key/value/gate binding (zero extra params!)
        dip_flat = s_flat + short_flat

        # 2. Unit-sphere Q, K, V for Delta-Rule polarizability tensor
        Hm = self.n_mem_heads
        q = F.normalize(self.q_proj(s_flat).reshape(B, T, Hm, self.d_k), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(dip_flat).reshape(B, T, Hm, self.d_k), dim=-1, eps=1e-6)
        v = normalize_s2(self.v_proj(dip_flat).reshape(B, T, Hm, 3))
        gates = self.gate_proj(dip_flat)
        beta = torch.sigmoid(gates[..., :Hm])       # [B, T, Hm] write strength in (0, 1)
        gamma = torch.sigmoid(gates[..., Hm:])      # [B, T, Hm] retention in (0, 1), init ~0.99

        M = torch.zeros(B, Hm, self.d_k, 3, device=s.device, dtype=s.dtype)
        ks = k.unbind(1)
        vs = v.unbind(1)
        qs = q.unbind(1)
        bs = beta.unsqueeze(-1).unsqueeze(-1).unbind(1)
        gs = gamma.unsqueeze(-1).unsqueeze(-1).unbind(1)
        mem_outs = []
        for t in range(T):
            k_u = ks[t].unsqueeze(-1)  # [B, Hm, d_k, 1]
            # Retrieve existing value at key k_t: M^T k_t -> [B, Hm, 3]
            pred_v = (M * k_u).sum(dim=-2)
            err = vs[t] - pred_v  # Delta-rule screening residual!
            # Rank-1 update: M = g * M + b * k_t (x) err
            M = gs[t] * M + bs[t] * (k_u * err.unsqueeze(-2))
            # Query polarizability medium: M^T q_t -> [B, Hm, 3]
            r_t = (M * qs[t].unsqueeze(-1)).sum(dim=-2)
            mem_outs.append(r_t)

        mem = torch.stack(mem_outs, dim=1).reshape(B, T, Hm * 3)
        mem_field = self.mem_out(mem).reshape(B, T, H, 3)

        out = self.alpha_short * short + self.alpha_mem * mem_field
        if self.gauge is not None:
            out = out + self.gauge(s, mask=mask)
        if mask is not None:
            out = out * mask[:, :, None, None]
        return out


# =============================================================================
# Unified SU(2) Spinor-LLG + Glial Network
# =============================================================================

class SpinorLLGModel(nn.Module):
    """Two-Compartment Spinor (S^2)^H + Glial Medium Network driven by SympLLG.

    Supports all ablations via clean flags:
      - use_precession: True -> full LLG (gamma > 0); False -> Overdamped (gamma = 0)
      - glial_type: 'ewald' | 'gauge' | 'delta' | 'hybrid' | 'local'
      - buried_mlp: False -> 0% buried MLP (pure linear readout off top S^2);
                    True  -> 2-layer GELU MLP consuming ~40% of params on top
      - causal: False (for Hierarchical EVAL) | True (for S_3 / Associative Recall)
      - pool_mode: 'cls' (token 0) | 'seq' (all tokens) | 'pos' (indexed query pos)
    """
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        n_heads: int = 32,
        d_ff: int = 216,
        K: int = 6,
        dt: float = 0.5,
        h_max: float = 4.0,
        use_precession: bool = True,
        torque_gated: bool = False,
        glial_type: str = "ewald",
        causal: bool = False,
        buried_mlp: bool = False,
        buried_hidden: int = 256,
        pool_mode: str = "cls",
        d_k_delta: int = 8,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.K = K
        self.dt = dt
        self.h_max = h_max
        self.use_precession = use_precession
        self.torque_gated = torque_gated
        self.glial_type = glial_type
        self.causal = causal
        self.buried_mlp = buried_mlp
        self.pool_mode = pool_mode

        # External Zeeman boundary field from tokens (no LayerNorm, no RoPE!)
        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.5)

        # Glial medium coupling
        if glial_type == "ewald":
            self.glial = EwaldGlialField(n_heads, causal=causal)
        elif glial_type == "gauge":
            self.glial = NonAbelianGaugeGlialField(n_heads, causal=causal)
        elif glial_type == "delta":
            self.glial = DeltaPolarizabilityGlialField(n_heads, d_k=d_k_delta, causal=causal, use_gauge=False)
        elif glial_type == "hybrid":
            self.glial = DeltaPolarizabilityGlialField(n_heads, d_k=d_k_delta, causal=causal, use_gauge=True)
        elif glial_type == "local":
            # Pure local stencil (ell -> 0 ablation!)
            self.glial = None
            self.k_short = 4 if causal else 5
            self.local_conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=self.k_short, groups=self.d_model, bias=False)
        else:
            raise ValueError(f"Unknown glial_type: {glial_type}")

        # Intra-token spin-glial exchange producing effective magnetic field H_eff
        # Combines linear/anisotropic exchange + biquadratic spin-gated exchange (SwiGLU-like)
        self.in_fuse = nn.Linear(2 * self.d_model, d_ff * 2, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        self.linear_ex = nn.Linear(2 * self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        nn.init.normal_(self.linear_ex.weight, std=0.05)

        # Learnable per-head LLG physics parameters:
        #   alpha > 0 (Gilbert damping), gamma >= 0 (gyroscopic precession)
        self.raw_alpha = nn.Parameter(torch.full((n_heads,), 0.4))
        if use_precession:
            # Mix of precession frequencies across heads (log-like spread)
            init_g = torch.linspace(0.2, 1.2, n_heads)
            self.raw_gamma = nn.Parameter(init_g)
        else:
            self.register_buffer("raw_gamma", torch.zeros(n_heads))

        # External boundary clamp weight (prevents input erasure as K -> infinity)
        self.ext_scale = nn.Parameter(torch.tensor(0.6))

        # Readout head: 0% buried MLP (pure linear) OR buried MLP ablation
        if buried_mlp:
            self.readout = nn.Sequential(
                nn.Linear(self.d_model, buried_hidden),
                nn.GELU(),
                nn.Linear(buried_hidden, buried_hidden),
                nn.GELU(),
                nn.Linear(buried_hidden, num_classes),
            )
        else:
            self.readout = nn.Linear(self.d_model, num_classes)

    def _compute_glial(self, s: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if self.glial is not None:
            return self.glial(s, mask=mask)
        B, T, H, _ = s.shape
        s_m = s * mask[:, :, None, None] if mask is not None else s
        x_c = s_m.reshape(B, T, 3 * H).transpose(1, 2)
        if self.causal:
            x_c = F.pad(x_c, (self.k_short - 1, 0))
        else:
            x_c = F.pad(x_c, (self.k_short // 2, self.k_short // 2))
        out = self.local_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)
        return out * mask[:, :, None, None] if mask is not None else out

    def compute_effective_field(
        self,
        s: torch.Tensor,
        h_ext: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        a_field: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute SO(3)-bounded effective field H_eff(s; A, h_ext)."""
        B, T, H, _ = s.shape
        if a_field is None:
            a_field = self._compute_glial(s, mask=mask)
        cat = torch.cat([s.reshape(B, T, 3 * H), a_field.reshape(B, T, 3 * H)], dim=-1)

        # Biquadratic gated exchange + linear exchange
        u, g = self.in_fuse(cat).chunk(2, dim=-1)
        h_nl = self.out_field(F.silu(g) * u)
        h_lin = self.linear_ex(cat)
        h_raw = (h_nl + h_lin).reshape(B, T, H, 3) + self.ext_scale * h_ext
        h_bnd = bound_field_so3(h_raw, self.h_max)
        if mask is not None:
            h_bnd = h_bnd * mask[:, :, None, None]
        return h_bnd

    def step_tick(
        self,
        s: torch.Tensor,
        h_ext: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Symplectic Cayley-Midpoint LLG tick on (S^2)^H (1 field eval per tick = FLOP parity):
        Evaluates H_eff(s^(k); A^(k), h_ext) once, then integrates the nonlinear LLG ODE
            ds/dt = (gamma * H + alpha * (s x H)) x s
        with 2-stage exact SO(3) Cayley midpoint (exact norm ||s||=1, symplectic when alpha=0).
        """
        alpha = F.softplus(self.raw_alpha).clamp(0.05, 4.0)[None, None, :, None]
        if self.use_precession:
            gamma = F.softplus(self.raw_gamma).clamp(0.0, 4.0)[None, None, :, None]
        else:
            gamma = torch.zeros_like(alpha)

        h = self.compute_effective_field(s, h_ext, mask=mask)
        # Stage 1: Half-step midpoint predictor on S^2
        om0 = llg_angular_velocity(s, h, gamma, alpha, torque_gated=self.torque_gated)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * self.dt)
        # Stage 2: Exact Cayley midpoint rotation on S^2
        om_mid = llg_angular_velocity(s_mid, h, gamma, alpha, torque_gated=self.torque_gated)
        s_next = cayley_rotate_s2(s, om_mid, dt=self.dt)
        return s_next, h

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        K: Optional[int] = None,
        query_pos: Optional[torch.Tensor] = None,
        return_state: bool = False,
        init_perturb: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, T = x.shape
        n_ticks = self.K if K is None else K
        h_ext = self.embed(x).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_ext)
        if init_perturb is not None:
            s = normalize_s2(s + init_perturb)

        s_prev = s
        h_last = h_ext
        for i in range(n_ticks):
            if i == n_ticks - 1:
                s_prev = s
            s, h_last = self.step_tick(s, h_ext, mask=mask)

        # Final-tick torque ||s^(K) x H_eff^(K)||^2 for fixed-point contraction loss
        torque_vec = cross3(s, h_last)
        if mask is not None:
            m = mask[:, :, None, None]
            rho_term = ((torque_vec ** 2) * m).sum() / (m.sum() * self.n_heads * 3).clamp_min(1.0)
        else:
            rho_term = (torque_vec ** 2).mean()

        s_flat = s.reshape(B, T, self.d_model)
        s_prev_flat = s_prev.reshape(B, T, self.d_model)
        if self.pool_mode == "cls":
            logits = self.readout(s_flat[:, 0, :])
            logits_prev = self.readout(s_prev_flat[:, 0, :])
        elif self.pool_mode == "seq":
            logits = self.readout(s_flat)
            logits_prev = self.readout(s_prev_flat)
        elif self.pool_mode == "pos":
            assert query_pos is not None
            b_idx = torch.arange(B, device=x.device)
            logits = self.readout(s_flat[b_idx, query_pos, :])
            logits_prev = self.readout(s_prev_flat[b_idx, query_pos, :])
        else:
            raise ValueError(self.pool_mode)

        res = {
            "logits": logits,
            "logits_prev": logits_prev,
            "rho_term": rho_term,
            "h_ext": h_ext,
        }
        if return_state:
            res["state"] = s
            res["state_flat"] = s_flat
        return res


# =============================================================================
# Baseline: Fair Modern Looped Transformer (Pre-RMSNorm + RoPE + SwiGLU)
# =============================================================================

class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Rotary Positional Embeddings on [B, n_heads, T, head_dim]."""
    B, nh, T, hd = x.shape
    half = hd // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
    pos = torch.arange(T, device=x.device, dtype=x.dtype)
    angles = pos[:, None] * freqs[None, :]  # [T, half]
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class LoopedTransformerModel(nn.Module):
    """Fair Modern Looped Transformer Baseline (Pre-RMSNorm + RoPE + SwiGLU).

    Weight-tied single transformer block looped K times with input injection
    (standard Universal Transformer / Looped-TF design).
    """
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 96,
        n_heads: int = 4,
        d_ff: int = 216,
        K: int = 6,
        causal: bool = False,
        pool_mode: str = "cls",
        use_input_inject: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.K = K
        self.causal = causal
        self.pool_mode = pool_mode
        self.use_input_inject = use_input_inject

        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        self.final_norm = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, num_classes)
        if use_input_inject:
            self.inject_scale = nn.Parameter(torch.tensor(0.2))

    def step_tick(
        self,
        x: torch.Tensor,
        x_emb: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q)
        k = apply_rope(k)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.causal:
            causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal_mask[None, None, :, :], float("-inf"))
        if mask is not None:
            pad_mask = (mask < 0.5)[:, None, None, :]
            scores = scores.masked_fill(pad_mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, D)
        x = x + self.o_proj(out)

        # SwiGLU FFN
        h2 = self.norm2(x)
        u, g = self.w_gate_up(h2).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(g) * u)

        if self.use_input_inject:
            x = x + self.inject_scale * x_emb
        if mask is not None:
            x = x * mask[:, :, None]
        return x

    def forward(
        self,
        x_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        K: Optional[int] = None,
        query_pos: Optional[torch.Tensor] = None,
        return_state: bool = False,
        init_perturb: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, T = x_ids.shape
        n_ticks = self.K if K is None else K
        x_emb = self.embed(x_ids)
        x = x_emb.clone()
        if init_perturb is not None:
            x = x + init_perturb

        x_prev = x
        for _ in range(n_ticks):
            x_prev = x
            x = self.step_tick(x, x_emb, mask=mask)

        # Final-tick fixed-point residual (for optional fair Looped-TF + FixPt ablation)
        diff_fp = x - x_prev
        if mask is not None:
            m = mask[:, :, None]
            rho_term = ((diff_fp ** 2) * m).sum() / (m.sum() * self.d_model).clamp_min(1.0)
        else:
            rho_term = (diff_fp ** 2).mean()

        x_out = self.final_norm(x)
        x_prev_out = self.final_norm(x_prev)
        if self.pool_mode == "cls":
            logits = self.readout(x_out[:, 0, :])
            logits_prev = self.readout(x_prev_out[:, 0, :])
        elif self.pool_mode == "seq":
            logits = self.readout(x_out)
            logits_prev = self.readout(x_prev_out)
        elif self.pool_mode == "pos":
            assert query_pos is not None
            b_idx = torch.arange(B, device=x_ids.device)
            logits = self.readout(x_out[b_idx, query_pos, :])
            logits_prev = self.readout(x_prev_out[b_idx, query_pos, :])
        else:
            raise ValueError(self.pool_mode)

        res = {
            "logits": logits,
            "logits_prev": logits_prev,
            "rho_term": rho_term,
            "h_ext": x_emb,
        }
        if return_state:
            res["state"] = x
            res["state_flat"] = x
        return res


# =============================================================================
# Parameter Count & Q1.15 Footprint Helper
# =============================================================================

def count_params(model: nn.Module) -> Tuple[int, float]:
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    kb_q15 = n * 2.0 / 1024.0
    return n, kb_q15
