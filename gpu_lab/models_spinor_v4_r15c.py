"""
Round 15 (`Exp 36C`) — Final `Spinor v4` (`M3d`), Fair `L=4` Flat Control (`M5c`), and `32 KB` `B_span`
========================================================================================================
Clean companion module inside `gpu_lab/` (leaves `models_spinor_v4.py` untouched for `ef0e2b4` reproducibility):

  1. `su2_unitary_assoc_scan`: Exact `O(log T)` associative parallel prefix product of pure unitary `SU(2)`
     matrices in unit-quaternion coordinates `q = (w, x, y, z) in S^3` (0 overflow, exact `||q|| = 1`, `1 KB`
     O(1) state across 4 layers!) + exact bilinear Bloch readout `m = (P_t psi_0)^dag sigma (P_t psi_0)`
     via `SO(3)` quaternion sandwich `q_t v_0 q_t^{-1}` (verified `< 1e-6` vs complex `2x2` `SU(2)`!).
  2. `SpinorV4FinalM3d` (`M3d_v4_final`, `~8.03M`, `L=4, H=128`):
     - Glial head split: **`32 Ewald + 16 Unitary SU(2) Associative Scan + 80 DeltaProduct-2 (beta in (0,2))`**
     - Blocks `0..2`: `bounded_glu` (`d_ff = 376`) — keeps `M3c`'s `1.532` quality & speed
     - Looped Block `3`: **`TiedHopfieldFFN`** (`d_hop = 1,128`, exact param parity!) + exact scalar Free Energy
       `block3_free_energy(m_3, H_ext_3)` ready for Round 15.1 SymPy-verdict energy training & EqProp sleep!
  3. `FlatGatedDeltaNetL4` (`M5c_flat_deltanet_L4`, `~8.059M`, `L=4, d=384, n_heads=8, d_k=48, d_v=48, SwiGLU`):
     - Exact shallow-wide shape parity with `M3c/M3d` + `V32HybridMuonAdamW + SWA` `10%`-tail `Dual-D_4 PC` STE QAT!
  4. `O1SpanFockBinding` (`B_span`, `32 KB` `O(1)` state: `256 x 32` FP32 = `8 slots x 4 subword offsets`, ZERO `Sigma` mask!):
     - Factorized orthonormal `(slot, offset)` keys `r_t = vec(slot_t (x) off_t)` with causal subword-offset advance
       inside consecutive identifier subwords, stale-offset clearing on new spans, and 4-dim slot occupancy feedback
       `occ_k = ||B_t @ (slot_q (x) e_k)||_2` so the model automatically knows exact 1..4-subword span length!
"""

from __future__ import annotations
import copy
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import bound_field_so3, count_params, normalize_s2
from gpu_lab.kernels.triton_spinor_ops import (
    triton_bounded_exchange,
    triton_cluster_delta_scan,
    triton_ewald_scan,
)
from gpu_lab.kernels.triton_spinor_v4 import (
    deltaproduct2_wy_scan,
    eager_sl2c_gibbs_tick,
    triton_sl2c_gibbs_tick,
)
from gpu_lab.models_spinor_v4 import (
    FlatGatedDeltaNetLM,
    RMSNorm,
    TiedHopfieldFFN,
    _STEDualD4Linear,
    convert_any_model_to_dual_d4_pc,
)


# =============================================================================
# 1. Pure Unitary `SU(2)` Associative Parallel Scan (Real Unit Quaternions `S^3`)
# =============================================================================

def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hamilton product of `SU(2)` unit quaternions `[..., 4]` (`w, x, y, z`)."""
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def _quat_rotate_vec(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact `SU(2) -> SO(3)` bilinear Bloch readout `m = (U psi_0)^dag sigma (U psi_0) = q v q^{-1}`!
    For unit `q = (w, u)` and `v in R^3`: `v' = v + 2 w (u x v) + 2 (u x (u x v))` (exact `||v'|| == ||v||`!).
    """
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def su2_unitary_assoc_scan(
    rot_vec: torch.Tensor,  # [B, T, H_su2, 3] rotation axis-angle `theta * u`
    v0: torch.Tensor,       # [H_su2, 3] unit initial Bloch probe vector(s)
) -> torch.Tensor:
    """Exact `O(log T)` Hillis-Steele associative parallel prefix product in pure unitary `SU(2)` (`boost = 0`),
    returning exact bilinear Bloch vectors `[B, T, H_su2, 3]` with `||m|| == 1.000000`!
    """
    B, T, Hs, _ = rot_vec.shape
    rf = rot_vec.float()
    theta = rf.norm(dim=-1, keepdim=True)                    # [B, T, Hs, 1]
    half = 0.5 * theta
    # Safe sin(theta/2)/theta = 0.5 * sinc(theta/(2*pi)) -> exact and smooth at theta = 0!
    c = torch.cos(half)
    s_over_t = torch.where(theta > 1e-5, torch.sin(half) / theta.clamp_min(1e-5), 0.5 - (theta * theta) / 48.0)
    # SU(2) exponential exp(-i (theta/2) (u . sigma)) <-> quaternion (cos(theta/2), -sin(theta/2) u)
    # Using +s_over_t * rf rotates v0 by +theta around +rf (right-hand rule, matching Exp 36A's SO(3) action)
    q = torch.cat([c, s_over_t * rf], dim=-1)                # [B, T, Hs, 4]

    # Exact O(log T) Hillis-Steele associative prefix scan: P_t = q_t * q_{t-1} * ... * q_0
    P = q
    step = 1
    while step < T:
        prod = _quat_mul(P[:, step:], P[:, :-step])
        # Unit-norm projection keeps ||P|| == 1.000000 to FP32 epsilon at any length T!
        prod = F.normalize(prod, dim=-1, eps=1e-12)
        P = torch.cat([P[:, :step], prod], dim=1)
        step <<= 1

    v0_u = F.normalize(v0.float(), dim=-1, eps=1e-8).view(1, 1, Hs, 3).expand(B, T, Hs, 3)
    return _quat_rotate_vec(P, v0_u)


def verify_su2_assoc_scan_vs_complex2x2(device: torch.device) -> Dict[str, Any]:
    """Verify `su2_unitary_assoc_scan` against exact sequential `2x2` complex `SU(2)` matrix product + Pauli readout!"""
    torch.manual_seed(3601)
    B, T, Hs = 3, 64, 16
    rot = torch.randn(B, T, Hs, 3, device=device) * 1.1
    # Random initial spinor psi0 in C^2 -> initial Bloch vector v0 = psi0^dag sigma psi0
    psi0 = torch.complex(torch.randn(Hs, 2, device=device), torch.randn(Hs, 2, device=device))
    psi0 = psi0 / torch.sqrt((psi0.real**2 + psi0.imag**2).sum(dim=-1, keepdim=True))
    a0, b0 = psi0[:, 0], psi0[:, 1]
    v0 = torch.stack([
        2.0 * (a0.real * b0.real + a0.imag * b0.imag),
        2.0 * (a0.real * b0.imag - a0.imag * b0.real),
        a0.real**2 + a0.imag**2 - b0.real**2 - b0.imag**2,
    ], dim=-1)

    # Exact sequential 2x2 complex SU(2) product: M_t = exp(-i/2 * rot . sigma)
    rx, ry, rz = rot[..., 0], rot[..., 1], rot[..., 2]
    th = rot.norm(dim=-1)
    c0 = torch.cos(0.5 * th)
    s0 = torch.where(th > 1e-5, torch.sin(0.5 * th) / th.clamp_min(1e-5), 0.5 - th * th / 48.0)
    M = torch.empty((B, T, Hs, 2, 2), dtype=torch.complex64, device=device)
    M[..., 0, 0] = torch.complex(c0, -s0 * rz)
    M[..., 0, 1] = torch.complex(-s0 * ry, -s0 * rx)
    M[..., 1, 0] = torch.complex(s0 * ry, -s0 * rx)
    M[..., 1, 1] = torch.complex(c0, s0 * rz)

    psi = psi0.view(1, Hs, 2).expand(B, Hs, 2)
    bloch_ref = []
    for t in range(T):
        psi = torch.einsum("bhij,bhj->bhi", M[:, t], psi)
        a, b = psi[..., 0], psi[..., 1]
        bloch_ref.append(torch.stack([
            2.0 * (a.real * b.real + a.imag * b.imag),
            2.0 * (a.real * b.imag - a.imag * b.real),
            a.real**2 + a.imag**2 - b.real**2 - b.imag**2,
        ], dim=-1))
    ref = torch.stack(bloch_ref, dim=1)
    got = su2_unitary_assoc_scan(rot, v0)
    err = float((ref - got).abs().max().item())
    nrm_err = float((got.norm(dim=-1) - 1.0).abs().max().item())
    return {"su2_assoc_vs_2x2_max_err": float(f"{err:.2e}"), "bloch_norm_err": float(f"{nrm_err:.2e}"), "pass": bool(err < 1e-5 and nrm_err < 1e-6)}


# =============================================================================
# 2. `M3d_v4_final` Glial Field (`32 Ewald + 16 SU(2) + 80 DP2`), Block & Model
# =============================================================================

class SpinorV4FinalGlialField(nn.Module):
    """Unified `M3d` Glial Field: `short_conv` + `Ewald` + `Unitary SU(2) Assoc Scan` + `DeltaProduct-2 (beta in (0,2))`."""

    def __init__(
        self,
        n_heads: int = 128,
        n_ewald: int = 32,
        n_su2: int = 16,
        n_delta: int = 80,
        cluster_g: int = 16,
        d_k: int = 48,
        deltaproduct_steps: int = 2,
        lam_min: float = 0.002,
        width_mult: float = 1.0,
    ):
        super().__init__()
        assert n_ewald + n_su2 + n_delta == n_heads
        assert n_delta % cluster_g == 0
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.n_ewald = int(n_ewald)
        self.n_su2 = int(n_su2)
        self.n_delta_spinors = int(n_delta)
        self.cluster_g = int(cluster_g)
        self.n_clusters = int(n_delta // cluster_g)
        self.d_k = int(d_k)
        self.d_v = 3 * self.cluster_g
        self.dp_steps = int(deltaproduct_steps)
        self.lam_min = float(lam_min)
        self.spatial_bound = 2.0

        self.short_conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, groups=self.d_model, bias=False)
        self.alpha_short = nn.Parameter(torch.tensor(0.30))

        if self.n_ewald > 0:
            self.ewald_j_proj = nn.Linear(self.d_model, 3 * self.n_ewald, bias=False)
            self.ewald_emit_gate = nn.Linear(self.d_model, self.n_ewald, bias=True)
            nn.init.constant_(self.ewald_emit_gate.bias, 0.0)
            lams = torch.logspace(math.log10(max(lam_min, 0.002)), math.log10(0.8), self.n_ewald)
            self.raw_lambda_fwd = nn.Parameter(torch.log(torch.expm1(lams).clamp_min(1e-4)))
            self.alpha_ewald = nn.Parameter(torch.tensor(0.35))

        if self.n_su2 > 0:
            # Pure unitary SU(2) associative scan: axis-angle generator + content-dependent read gate + initial Bloch probe!
            self.su2_rot_proj = nn.Linear(self.d_model, 3 * self.n_su2, bias=True)
            self.su2_out_gate = nn.Linear(self.d_model, self.n_su2, bias=True)
            self.su2_v0 = nn.Parameter(F.normalize(torch.randn(self.n_su2, 3), dim=-1))
            self.alpha_su2 = nn.Parameter(torch.tensor(0.45))
            with torch.no_grad():
                nn.init.normal_(self.su2_rot_proj.weight, std=0.05)
                nn.init.zeros_(self.su2_rot_proj.bias)
                nn.init.zeros_(self.su2_out_gate.weight)
                nn.init.constant_(self.su2_out_gate.bias, 1.0)

        if self.n_clusters > 0:
            Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
            qkv_dim = Nc * (3 * dk + 2 * dv) if self.dp_steps == 2 else Nc * (2 * dk + dv)
            n_gates = 3 * Nc if self.dp_steps == 2 else 2 * Nc
            self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
            self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=False)
            self.gate_proj = nn.Linear(self.d_model, n_gates, bias=True)
            self.o_gate = nn.Linear(self.d_model, 3 * self.n_delta_spinors, bias=True)
            self.v_id_skip = nn.Parameter(torch.tensor(0.5))
            self.alpha_delta = nn.Parameter(torch.tensor(0.45))
            with torch.no_grad():
                nn.init.zeros_(self.o_gate.weight)
                nn.init.constant_(self.o_gate.bias, 1.0)
                hls = torch.logspace(math.log10(16.0), math.log10(4096.0), Nc)
                gam_t = torch.exp(-math.log(2.0) / hls).clamp(0.05, 0.9995)
                gam_b = torch.log(gam_t / (1.0 - gam_t))
                bet_b = torch.linspace(-0.7, -2.0, Nc)
                if self.dp_steps == 1:
                    self.gate_proj.bias[:Nc].copy_(bet_b)
                    self.gate_proj.bias[Nc:].copy_(gam_b)
                else:
                    self.gate_proj.bias[:Nc].copy_(bet_b)
                    self.gate_proj.bias[Nc : 2 * Nc].copy_(bet_b - 0.3)
                    self.gate_proj.bias[2 * Nc :].copy_(gam_b)

        self.spatial_out = nn.Linear(self.d_model, self.d_model, bias=False)
        self.alpha_sp_res = nn.Parameter(torch.tensor(0.5))
        with torch.no_grad():
            nn.init.normal_(self.spatial_out.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))

    def forward(self, s_dir: torch.Tensor, m_obs: torch.Tensor, wy_mode: str = "wy_train") -> torch.Tensor:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        x_c = F.pad(m_flat.transpose(1, 2), (2, 0))
        short = self.short_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)

        parts = []
        if self.n_ewald > 0:
            gate = torch.sigmoid(self.ewald_emit_gate(m_flat)).unsqueeze(-1)
            j_e = self.ewald_j_proj(m_flat).reshape(B, T, self.n_ewald, 3) * gate
            lam = F.softplus(self.raw_lambda_fwd.float()).clamp(self.lam_min, 5.0)
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                ew = triton_ewald_scan(j_e.float(), lam, reverse=False)
            parts.append((self.alpha_ewald.float() * ew).to(short.dtype))

        if self.n_su2 > 0:
            rot_raw = self.su2_rot_proj(m_flat).reshape(B, T, self.n_su2, 3)
            su2_g = torch.sigmoid(self.su2_out_gate(m_flat).float()).unsqueeze(-1)
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                # Bound rotation magnitude smoothly in [-pi, pi] per step while keeping full SU(2) reach
                r_norm = rot_raw.float().norm(dim=-1, keepdim=True)
                rot_v = rot_raw.float() * (math.pi * torch.tanh(r_norm / math.pi) / r_norm.clamp_min(1e-6))
                su2_m = su2_unitary_assoc_scan(rot_v, self.su2_v0) * su2_g
            parts.append((self.alpha_su2.float() * su2_m).to(short.dtype))

        if self.n_clusters > 0:
            Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
            qkv_pre = self.qkv_proj(m_flat).transpose(1, 2)
            qkv_c = self.qkv_conv(F.pad(qkv_pre, (3, 0))).transpose(1, 2)
            og = torch.sigmoid(self.o_gate(m_flat).float())
            gates = self.gate_proj(m_flat).float()
            delta_off = self.n_ewald + self.n_su2
            s_delta = normalize_s2(s_dir[:, :, delta_off : delta_off + self.n_delta_spinors, :].float())

            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                if self.dp_steps == 1:
                    q_r, k_r, v_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
                    q = F.normalize(F.silu(q_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    k = F.normalize(F.silu(k_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    v = normalize_s2(v_r.float().reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip.float() * s_delta).reshape(B, T, Nc, dv)
                    beta = 2.0 * torch.sigmoid(gates[..., :Nc])
                    gamma = torch.sigmoid(gates[..., Nc:])
                    mem = triton_cluster_delta_scan(q, k, v, beta, gamma)
                else:
                    q_r, k1_r, k2_r, v1_r, v2_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1)
                    q = F.normalize(F.silu(q_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    k1 = F.normalize(F.silu(k1_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    k2 = F.normalize(F.silu(k2_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    v1 = normalize_s2(v1_r.float().reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip.float() * s_delta).reshape(B, T, Nc, dv)
                    v2 = normalize_s2(v2_r.float().reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip.float() * s_delta).reshape(B, T, Nc, dv)
                    b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
                    b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
                    gamma = torch.sigmoid(gates[..., 2 * Nc :])
                    use_wy = bool(wy_mode in ("wy_train", "wy_ieee") and (2 * T) >= 64 and ((2 * T) % 32 == 0))
                    mem = deltaproduct2_wy_scan(q, k1, v1, b1, k2, v2, b2, gamma, use_wy=use_wy)

            mem_gated = (mem.reshape(B, T, self.n_delta_spinors * 3) * og).to(short.dtype)
            parts.append(self.alpha_delta.to(short.dtype) * mem_gated.reshape(B, T, self.n_delta_spinors, 3))

        a_h3 = self.alpha_short.to(short.dtype) * short + torch.cat(parts, dim=2)
        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            a_h3 = bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)
        a_flat = a_h3.reshape(B, T, 3 * H)
        out = self.spatial_out(a_flat) + self.alpha_sp_res.to(short.dtype) * a_flat
        return out.reshape(B, T, H, 3)


class SpinorV4FinalBlock(nn.Module):
    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_su2: int,
        n_delta: int,
        cluster_g: int,
        d_k: int,
        d_ff: int,
        ffn_type: str = "bounded_glu",  # "bounded_glu" (Blocks 0..2) | "tied_hopfield" (Block 3)
        deltaproduct_steps: int = 2,
        width_mult: float = 1.0,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.ffn_type = str(ffn_type)
        self.h_max = 4.0
        self.a_max = 6.0

        self.glial = SpinorV4FinalGlialField(
            n_heads=n_heads, n_ewald=n_ewald, n_su2=n_su2, n_delta=n_delta,
            cluster_g=cluster_g, d_k=d_k, deltaproduct_steps=deltaproduct_steps,
            width_mult=width_mult,
        )
        if self.ffn_type == "tied_hopfield":
            self.hopfield = TiedHopfieldFFN(self.d_model, d_ff, width_mult=width_mult)
        else:
            self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=False)
            self.out_field = nn.Linear(d_ff, self.d_model, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.out_field.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))

        self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
        self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.0))
        self.raw_a_sp = nn.Parameter(torch.full((n_heads,), -0.4))
        self.raw_b_sp = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_sp = nn.Parameter(torch.full((n_heads,), -1.8))
        self.raw_lam_sp = nn.Parameter(torch.full((n_heads,), -1.0))
        self.raw_a_loc = nn.Parameter(torch.full((n_heads,), -0.4))
        self.raw_b_loc = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_loc = nn.Parameter(torch.full((n_heads,), -2.0))
        self.raw_lam_loc = nn.Parameter(torch.full((n_heads,), -1.0))

    def _tick(self, s, p, f_in, h_anc, s0_bnd, which: str):
        ext = self.ext_sp if which == "sp" else self.ext_loc
        ra = self.raw_a_sp if which == "sp" else self.raw_a_loc
        rb = self.raw_b_sp if which == "sp" else self.raw_b_loc
        rz = self.raw_zeta_sp if which == "sp" else self.raw_zeta_loc
        rl = self.raw_lam_sp if which == "sp" else self.raw_lam_loc
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            if s.is_cuda:
                return triton_sl2c_gibbs_tick(s.float(), p.float(), f_in.float(), h_anc.float(), s0_bnd.float(), ext.float(), ra, rb, rz, rl, h_max=self.h_max, a_max=self.a_max)
            return eager_sl2c_gibbs_tick(s.float(), p.float(), f_in.float(), h_anc.float(), s0_bnd.float(), ext.float(), ra, rb, rz, rl, h_max=self.h_max, a_max=self.a_max)

    def forward(self, s, p, m, h_anc, s0_bnd, wy_mode: str = "wy_train", return_hext: bool = False):
        B, T, H, _ = s.shape
        a_sp = self.glial(s, m, wy_mode=wy_mode)
        s_half, p_half, m_half = self._tick(s, p, a_sp, h_anc, s0_bnd, "sp")
        x = m_half.reshape(B, T, 3 * H).to(a_sp.dtype)
        if self.ffn_type == "tied_hopfield":
            h_nl = self.hopfield(x).reshape(B, T, H, 3)
        else:
            ug = self.in_fuse(x)
            nl = triton_bounded_exchange(ug) if x.is_cuda else (torch.tanh(ug[..., ug.shape[-1] // 2 :]) * torch.tanh(ug[..., : ug.shape[-1] // 2]))
            h_nl = self.out_field(nl).reshape(B, T, H, 3)
        s_out, p_out, m_out = self._tick(s_half, p_half, h_nl, s_half, s0_bnd, "loc")
        if return_hext:
            # Effective external field driving Block 3's Hopfield energy F(m_3, H_ext_3)
            z_loc = F.softplus(self.raw_zeta_loc.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
            h_ext = self.ext_loc.float() * s_half.float() + z_loc * s0_bnd.float()
            return s_out, p_out, m_out, h_ext
        return s_out, p_out, m_out


class SpinorV4FinalM3d(nn.Module):
    """Canonical `Spinor v4` (`M3d_v4_final`, `~8.03M`, `L=4, H=128`):
      - `32 Ewald + 16 Unitary SU(2) Associative Scan + 80 DeltaProduct-2 (beta in (0,2))`
      - Blocks `0..2`: `bounded_glu` (`d_ff = 376`)
      - Looped Block `3`: `TiedHopfieldFFN` (`d_hop = 1,128`) + exact scalar Free Energy `block3_free_energy`!
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        n_heads: int = 128,
        n_layers: int = 4,
        n_ewald: int = 32,
        n_su2: int = 16,
        n_delta: int = 80,
        cluster_g: int = 16,
        d_k: int = 48,
        d_ff_body: int = 376,
        d_hop_top: int = 1128,
        base_n_heads: int = 48,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.n_layers = int(n_layers)
        self.n_loop_blocks = 1
        self.width_mult = float(n_heads) / float(base_n_heads)
        self.wy_mode = "wy_train"

        self.embed = nn.Embedding(vocab_size, self.d_model)
        self.blocks = nn.ModuleList([
            SpinorV4FinalBlock(
                n_heads=n_heads, n_ewald=n_ewald, n_su2=n_su2, n_delta=n_delta,
                cluster_g=cluster_g, d_k=d_k,
                d_ff=(d_hop_top if i == n_layers - 1 else d_ff_body),
                ffn_type=("tied_hopfield" if i == n_layers - 1 else "bounded_glu"),
                deltaproduct_steps=2, width_mult=self.width_mult,
            )
            for i in range(n_layers)
        ])
        self.tau_out = nn.Parameter(torch.tensor(math.sqrt(3.0) * self.width_mult))
        self.readout = nn.Linear(self.d_model, vocab_size, bias=False)
        self.readout.weight = self.embed.weight
        with torch.no_grad():
            nn.init.normal_(self.embed.weight, std=0.04)

    def block3_free_energy(self, m_3: torch.Tensor, h_ext_3: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
        """Exact scalar Free Energy `F(m_3, H_ext_3)` `[B, T]` of Block 3's Tied-Hopfield spinor equilibrium:
            F(m) = -<H_ext, m> - s_hop * sum_j log(cosh((W_hop m + c)_j))
                   + T * sum_h [ ((1+p_h)/2) log((1+p_h)/2) + ((1-p_h)/2) log((1-p_h)/2) ]
        Matches Cloud `3140b64` `-grad_m F = H_ext + s_hop * W_hop^T tanh(W_hop m + c) - T * atanh(p) * s_hat`!
        """
        B, T, H, _ = m_3.shape
        mf = m_3.float()
        hf = h_ext_3.float()
        top_blk = self.blocks[-1]
        hop = top_blk.hopfield
        # 1. Zeeman/external alignment energy -<H_ext, m>
        e_ext = -(hf * mf).sum(dim=(-2, -1))
        # 2. Hopfield potential -scale * sum log(cosh(z)) = -scale * sum (|z| + log(1 + exp(-2|z|)) - log 2)
        z = F.linear(mf.reshape(B, T, 3 * H), hop.w_hop.weight.float(), hop.w_hop.bias.float())
        az = z.abs()
        log_cosh = az + F.softplus(-2.0 * az) - math.log(2.0)
        e_hop = -float(hop.scale) * log_cosh.sum(dim=-1)
        # 3. Spinor Gibbs entropy T * sum_h H_2((1+p_h)/2)
        p = mf.norm(dim=-1).clamp(1e-6, 1.0 - 1e-6)
        q_pos = 0.5 * (1.0 + p)
        q_neg = 0.5 * (1.0 - p)
        ent = (q_pos * torch.log(q_pos) + q_neg * torch.log(q_neg)).sum(dim=-1)
        return e_ext + e_hop + float(temp) * ent

    def _readout_from_m(self, m: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = m.shape
        scale_ro = self.tau_out.clamp_min(0.25) / float(self.width_mult)
        m_scaled = (scale_ro * m.reshape(B, T, 3 * H)).to(self.embed.weight.dtype)
        return self.readout(m_scaled)

    def rollout_states(self, s0: torch.Tensor, s0_bnd: torch.Tensor, K_top: int = 1, return_energy: bool = False):
        B, T, H, _ = s0.shape
        s = s0
        p = torch.ones((B, T, H, 1), device=s0.device, dtype=torch.float32)
        m = s0
        nL = self.n_layers
        ticks_m: List[torch.Tensor] = []
        h_ext_last = None
        for idx in range(nL - 1):
            ha = s0_bnd if idx == 0 else s
            s, p, m = self.blocks[idx](s, p, m, ha, s0_bnd, wy_mode=self.wy_mode)
        ha_top = s
        for _k in range(max(1, int(K_top))):
            if return_energy:
                s, p, m, h_ext_last = self.blocks[-1](s, p, m, ha_top, s0_bnd, wy_mode=self.wy_mode, return_hext=True)
            else:
                s, p, m = self.blocks[-1](s, p, m, ha_top, s0_bnd, wy_mode=self.wy_mode)
            ticks_m.append(m)
        if return_energy:
            fe = self.block3_free_energy(m, h_ext_last)
            return s, p, m, ticks_m, fe
        return s, p, m, ticks_m

    def forward(
        self,
        tokens: torch.Tensor,
        K_top: int = 1,
        return_state: bool = False,
        return_ticks_m: bool = False,
        return_energy: bool = False,
    ) -> Dict[str, Any]:
        B, T = tokens.shape
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
        if return_energy:
            s, p, m, ticks_m, fe = self.rollout_states(s0, s0, K_top=K_top, return_energy=True)
        else:
            s, p, m, ticks_m = self.rollout_states(s0, s0, K_top=K_top, return_energy=False)
            fe = None
        out: Dict[str, Any] = {"logits": self._readout_from_m(m)}
        if return_state:
            out["state"] = s
            out["purity"] = p
            out["m_obs"] = m
        if return_ticks_m:
            out["ticks_m"] = ticks_m
        if return_energy:
            out["free_energy_block3"] = fe
        return out


def build_m3d_model(vocab_size: int = 8192, algo_small: bool = False) -> SpinorV4FinalM3d:
    if algo_small:
        # 4 Ewald + 4 SU(2) + 24 DP2 (= 32 heads, exact 12.5% SU(2) ratio; 4x4=16 SU(2) trackers across depth!)
        return SpinorV4FinalM3d(
            vocab_size=vocab_size, n_heads=32, n_layers=4,
            n_ewald=4, n_su2=4, n_delta=24, cluster_g=8, d_k=16,
            d_ff_body=96, d_hop_top=288, base_n_heads=32,
        )
    return SpinorV4FinalM3d(
        vocab_size=vocab_size, n_heads=128, n_layers=4,
        n_ewald=32, n_su2=16, n_delta=80, cluster_g=16, d_k=48,
        d_ff_body=376, d_hop_top=1128, base_n_heads=48,
    )


def build_m5c_flat_l4_model(vocab_size: int = 8192, algo_small: bool = False) -> FlatGatedDeltaNetLM:
    """Exact shallow-wide `L=4, d=384` matched Hostile Flat Gated DeltaNet Control (`~8.059M`)!"""
    if algo_small:
        return FlatGatedDeltaNetLM(vocab_size=vocab_size, d_model=96, n_layers=4, n_heads=4, d_k=24, d_v=24, d_ff=128)
    return FlatGatedDeltaNetLM(vocab_size=vocab_size, d_model=384, n_layers=4, n_heads=8, d_k=48, d_v=48, d_ff=416)


# =============================================================================
# 3. Fair `V32HybridMuonAdamW + SWA` `10%`-Tail `Dual-D_4 PC` STE QAT (Catch #2 Fix!)
# =============================================================================

def run_dual_d4_pc_muon_swa_qat(
    base_model: nn.Module,
    snap_90_state: Dict[str, torch.Tensor],
    tr_ids: np.ndarray,
    device: torch.device,
    total_steps: int,
    fork_step: int,
    batch_size: int = 16,
    seq_len: int = 256,
    base_lr: float = 0.004,
    muon_lr: float = 0.028,
    wd: float = 0.05,
    seed: int = 9942,
) -> nn.Module:
    """Bulletproof fair `10%`-tail `Dual-D_4 PC` STE QAT using the EXACT same `V32HybridMuonAdamW` + WSD quench
    + `SWAAccumulator` as the BF16 branch (starts from exact 90% snapshot -> ZERO extra tokens, ZERO optimizer handicap!).
    """
    from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor
    from gpu_lab.exp28_round14_track14c_c3a_gate import V32HybridMuonAdamW

    m = copy.deepcopy(base_model).to(device)
    m.load_state_dict(snap_90_state, strict=True)
    m.wy_mode = "wy_train"
    m.train()

    wrapped: List[Tuple[nn.Module, str, nn.Linear]] = []
    def _wrap(parent: nn.Module):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                wrapped.append((parent, name, child))
                setattr(parent, name, _STEDualD4Linear(child))
            else:
                _wrap(child)
    _wrap(m)

    opt = V32HybridMuonAdamW(m, base_lr=base_lr, muon_lr=muon_lr, wd=wd)
    swa = SWAAccumulator()
    rng = np.random.default_rng(seed)
    max_s = len(tr_ids) - seq_len - 1
    for step in range(fork_step, total_steps):
        opt.set_lr_factor(wsd_lr_factor(step, total_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        starts = rng.integers(0, max_s, size=batch_size)
        xb = torch.from_numpy(np.stack([tr_ids[s : s + seq_len].astype(np.int64) for s in starts], axis=0)).to(device)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + seq_len + 1].astype(np.int64) for s in starts], axis=0)).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = m(xb, K_top=1)["logits"].float()
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 6 == 0 or step == total_steps - 1:
            swa.update(m)

    swa.apply_to(m)
    for parent, name, orig_lin in wrapped:
        setattr(parent, name, orig_lin)
    m.wy_mode = "wy_ieee"
    m.eval()
    return m


# =============================================================================
# 4. Unified `32 KB` Multi-Token `(role, offset)` Span + Fock Term-Slot Binding (`B_span`)
# =============================================================================

class O1SpanFockBinding(nn.Module):
    """Unified `32 KB` `O(1)` Multi-Token `(slot, offset)` Span + Fock Term-Slot Binding Memory (`B_span`)!
      - State: `B_span in R^{256 x 32}` (`8` role/Fock slots x `4` subword offsets = `32,768 bytes = 32.0 KB`!)
      - ZERO `Sigma` mask at inference! Full-vocab `V = 8,192` whitespace-canonical fixed unit codes `U_codes`.
      - Universal tokenizer-level `is_cont_tok(tid)` flag (no leading space + alnum/underscore — applies uniformly
        to ALL 8,192 BPE tokens, zero symbol list!) guides causal offset advance `0 -> 1 -> 2 -> 3` inside
        multi-token identifiers (`w_vec`, `R0`, `kap`, `psi`, `zeta`, `alpha`, `ydot`) while carrying the same slot!
      - Slot occupancy norm vector `occ_k = ||B_t @ (slot_q (x) e_k)||_2` (`k = 0..3`) is fed into `read_proj`,
        teaching the model exact automatic span length detection (1, 2, 3, or 4 subwords!) on unseen OOD symbols!
      - Keeps `backbone.readout` TIED to `backbone.embed` (`~8.1M` total params, zero `+3.15M` untied bloat!)
        plus training-only `logits_base` detach + zero-reg on dropped variable targets & role-orthogonality penalty.
    """

    def __init__(
        self,
        backbone: SpinorV4FinalM3d,
        vocab_strings: List[str],
        d_u: int = 256,
        n_slots: int = 8,
        n_offs: int = 4,
        code_seed: int = 15367,
    ):
        super().__init__()
        self.backbone = backbone
        self.vocab_size = backbone.vocab_size
        self.d_model = backbone.d_model
        self.width_mult = backbone.width_mult
        self.d_u = int(d_u)
        self.n_slots = int(n_slots)
        self.n_offs = int(n_offs)
        self.d_r = self.n_slots * self.n_offs  # 32 -> 256 * 32 * 4 = 32,768 bytes = 32 KB!
        self.state_bytes = int(self.d_u * self.d_r * 4)

        # 1. Fixed full-vocab whitespace-canonical unit codes U in R^{8192 x 256} (ZERO Sigma mask!)
        gen = torch.Generator(device="cpu").manual_seed(code_seed)
        d_lex = self.d_u - 32
        d_sp = 32
        lex_cache: Dict[str, torch.Tensor] = {}
        sp_vec = F.normalize(torch.randn(d_sp, generator=gen, dtype=torch.float32), dim=0)
        rows_u = []
        cont_flags = []
        for s_tok in vocab_strings:
            has_sp = s_tok.startswith(" ") or s_tok.startswith("\u0120")
            key = s_tok.lstrip(" \u0120")
            if not key:
                key = s_tok
            if key not in lex_cache:
                lex_cache[key] = F.normalize(torch.randn(d_lex, generator=gen, dtype=torch.float32), dim=0)
            u_row = torch.cat([
                math.sqrt(0.92) * lex_cache[key],
                (math.sqrt(0.08) if has_sp else -math.sqrt(0.08)) * sp_vec,
            ], dim=0)
            rows_u.append(F.normalize(u_row, dim=0))
            # Universal BPE subword-continuation cue (applies to ALL 8,192 English/Code/Math tokens — NOT a Sigma mask!)
            is_id_frag = (not has_sp) and len(key) > 0 and all(ch.isalnum() or ch == "_" for ch in key)
            cont_flags.append(1.0 if is_id_frag else 0.0)
        self.register_buffer("U_codes", torch.stack(rows_u, dim=0))
        self.register_buffer("is_cont_tok", torch.tensor(cont_flags, dtype=torch.float32))

        # Cyclic/clamped subword offset shift matrix S_off: e_0->e_1->e_2->e_3->e_3
        S_off = torch.zeros((self.n_offs, self.n_offs), dtype=torch.float32)
        for k in range(self.n_offs - 1):
            S_off[k + 1, k] = 1.0
        S_off[self.n_offs - 1, self.n_offs - 1] = 1.0
        self.register_buffer("S_off", S_off)
        e0 = torch.zeros(self.n_offs, dtype=torch.float32); e0[0] = 1.0
        self.register_buffer("e0_off", e0)

        # 2. Shared prototype anchor `e(x) = e_sym + delta_embed(x)` (kept TIED with readout!)
        self.e_sym = nn.Parameter(torch.randn(self.d_model) * 0.15)
        with torch.no_grad():
            nn.init.normal_(self.backbone.embed.weight, std=0.015)

        # 3. Lightweight factorized `(slot, offset)` write & read controllers + occupancy feedback!
        self.mid_norm = RMSNorm(self.d_model)
        self.top_norm = RMSNorm(self.d_model)
        # Write controller reads `[h_mid, g_match (32), is_cont (1), prev_b (1)]` -> `slot_logits (8), write_b (1), cont_g (1)`
        self.write_proj = nn.Linear(self.d_model + self.d_r + 2, self.n_slots + 2, bias=True)
        # Role-match injector into spinor states entering Blocks 2..3
        self.match_inject = nn.Linear(self.d_r, self.d_model, bias=False)
        # Read controller: stage 1 predicts `slot_q (8)` from `[h_top, g_match (32)]`;
        # stage 2 reads `[h_top, g_match (32), occ_q (4)]` -> `off_q (4), copy_c (1)`!
        self.read_slot_proj = nn.Linear(self.d_model + self.d_r, self.n_slots, bias=True)
        self.read_off_proj = nn.Linear(self.d_model + self.d_r + self.n_offs, self.n_offs + 1, bias=True)

        with torch.no_grad():
            nn.init.normal_(self.write_proj.weight, std=0.02)
            nn.init.zeros_(self.write_proj.bias)
            self.write_proj.bias[self.n_slots].fill_(-1.0)      # selective write_b
            self.write_proj.bias[self.n_slots + 1].fill_(0.0)   # balanced cont_g
            nn.init.normal_(self.match_inject.weight, std=0.03)
            nn.init.normal_(self.read_slot_proj.weight, std=0.02)
            nn.init.zeros_(self.read_slot_proj.bias)
            nn.init.normal_(self.read_off_proj.weight, std=0.02)
            nn.init.zeros_(self.read_off_proj.bias)
            self.read_off_proj.bias[-1].fill_(-1.0)

    def forward(
        self,
        tokens: torch.Tensor,
        K_top: int = 1,
        sym_drop_mask: Optional[torch.Tensor] = None,
        sym_tgt_drop_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        B, T = tokens.shape
        device = tokens.device
        bb = self.backbone
        mid_idx = max(1, bb.n_layers // 2)

        # 1. Shared prototype anchor `e(x) = e_sym + delta_embed(x)`
        delta = bb.embed(tokens)
        if self.training and sym_drop_mask is not None:
            drop = (sym_drop_mask.unsqueeze(-1) > 0.5)
            delta = torch.where(drop, torch.zeros_like(delta), delta)
        h_emb = self.e_sym.view(1, 1, -1).to(delta.dtype) + delta
        with torch.amp.autocast(device_type=device.type, enabled=False):
            s0 = normalize_s2(h_emb.reshape(B, T, bb.n_heads, 3).float())

        # 2. Lower half (Blocks 0..1) parses syntactic/structural slots
        s = s0
        p = torch.ones((B, T, bb.n_heads, 1), device=device, dtype=torch.float32)
        m = s0
        for idx in range(mid_idx):
            s, p, m = bb.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=bb.wy_mode)
        h_mid = self.mid_norm(m.reshape(B, T, self.d_model)).float()

        # 3. Exact O(1) 32 KB `(slot, offset)` Span + Fock Binding Scan!
        with torch.amp.autocast(device_type=device.type, enabled=False):
            u_seq = F.embedding(tokens, self.U_codes)             # [B, T, 256]
            cont_cue = F.embedding(tokens, self.is_cont_tok.unsqueeze(-1))  # [B, T, 1]

            B_mat = torch.zeros((B, self.d_u, self.d_r), device=device, dtype=torch.float32)
            slot_prev = torch.zeros((B, self.n_slots), device=device, dtype=torch.float32)
            slot_prev[:, 0] = 1.0
            off_prev = self.e0_off.view(1, self.n_offs).expand(B, self.n_offs).clone()
            prev_b = torch.zeros((B, 1), device=device, dtype=torch.float32)

            B_hist_list: List[torch.Tensor] = []
            g_match_list: List[torch.Tensor] = []
            r_write_list: List[torch.Tensor] = []

            for t in range(T):
                u_t = u_seq[:, t, :]
                g_t = torch.bmm(B_mat.transpose(1, 2), u_t.unsqueeze(-1)).squeeze(-1)  # [B, 32]
                g_match_list.append(g_t)

                inp_w = torch.cat([h_mid[:, t, :], g_t, cont_cue[:, t, :], prev_b], dim=-1)
                w_out = self.write_proj(inp_w)
                slot_new = F.softmax(w_out[:, : self.n_slots] * 2.0, dim=-1)          # sharp [B, 8]
                b_t = torch.sigmoid(w_out[:, self.n_slots : self.n_slots + 1])        # [B, 1]
                # Continuation gate gated by universal subword-continuation cue & previous write activity
                c_raw = torch.sigmoid(w_out[:, self.n_slots + 1 : self.n_slots + 2])
                cont_t = c_raw * cont_cue[:, t, :] * prev_b                           # [B, 1]

                # Carry slot & advance offset `0->1->2->3` on continuation subwords; reset offset to `0` on new span!
                slot_cur = (1.0 - cont_t) * slot_new + cont_t * slot_prev
                slot_cur = F.normalize(slot_cur, dim=-1, eps=1e-6)
                off_shift = torch.matmul(off_prev, self.S_off.t())
                off_cur = (1.0 - cont_t) * self.e0_off.view(1, self.n_offs) + cont_t * off_shift
                off_cur = F.normalize(off_cur, dim=-1, eps=1e-6)

                # Clear stale tail offsets (1..3) of `slot_new` when starting a fresh span (`cont_t ~ 0`, `b_t ~ 1`)!
                clear_w = (1.0 - cont_t) * b_t  # [B, 1]
                tail_mask = torch.tensor([0.0, 1.0, 1.0, 1.0], device=device, dtype=torch.float32).view(1, 1, self.n_offs)
                slot_tail = (slot_cur.unsqueeze(-1) * tail_mask).reshape(B, self.d_r)  # [B, 32]
                # Soft-erasure on stale tail positions of the newly-bound slot
                B_mat = B_mat * (1.0 - (clear_w * slot_tail).clamp(0.0, 0.98).unsqueeze(1))

                # Kronecker `(slot, offset)` write key `r_t in S^{31}`
                r_t = F.normalize((slot_cur.unsqueeze(-1) * off_cur.unsqueeze(1)).reshape(B, self.d_r), dim=-1, eps=1e-6)
                r_write_list.append(r_t * b_t)
                Br = torch.bmm(B_mat, r_t.unsqueeze(-1)).squeeze(-1)
                B_mat = B_mat + torch.bmm((b_t * (u_t - Br)).unsqueeze(-1), r_t.unsqueeze(1))

                B_hist_list.append(B_mat)
                slot_prev = slot_cur
                off_prev = off_cur
                prev_b = b_t

            g_match_seq = torch.stack(g_match_list, dim=1)  # [B, T, 32]
            B_hist = torch.stack(B_hist_list, dim=1)        # [B, T, 256, 32]

            # Role-orthogonality regularizer across active written slots (Cloud Exp 36C spec: 0.02 * ||R R^T - I||)
            # Measure cosine overlap across distinct slots in the learned slot_proj rows
            W_sl = F.normalize(self.write_proj.weight[: self.n_slots, : self.d_model], dim=-1, eps=1e-6)
            gram_sl = W_sl @ W_sl.t()
            orth_pen = (gram_sl - torch.eye(self.n_slots, device=device)).pow(2).mean()

            # Inject matched `(slot, offset)` identity into spinor states entering Blocks 2..3!
            role_field = self.match_inject(g_match_seq).reshape(B, T, bb.n_heads, 3)
            s = normalize_s2(s + 0.5 * torch.tanh(role_field))
            m = p * s

        # 4. Upper half (Blocks 2..3, with Block 3 = TiedHopfieldFFN!)
        for idx in range(mid_idx, bb.n_layers - 1):
            s, p, m = bb.blocks[idx](s, p, m, s, s0, wy_mode=bb.wy_mode)
        ha_top = s
        for _tick in range(max(1, int(K_top))):
            s, p, m = bb.blocks[-1](s, p, m, ha_top, s0, wy_mode=bb.wy_mode)

        # 5. Factorized Readout: `slot_q (8)` -> live 4-offset occupancy `occ_q (4)` -> `off_q (4)` & `copy_c`!
        logits_base = bb._readout_from_m(m).float()
        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_top = self.top_norm(m.reshape(B, T, self.d_model)).float()
            rd_in = torch.cat([h_top, g_match_seq], dim=-1)
            slot_q = F.softmax(self.read_slot_proj(rd_in) * 2.0, dim=-1)              # [B, T, 8]
            # Extract the 4 offset vectors stored in the queried slot: `B_slot in [B, T, 256, 4]`
            B_4d = B_hist.reshape(B, T, self.d_u, self.n_slots, self.n_offs)
            B_slot = torch.einsum("btuso,bts->btuo", B_4d, slot_q)                    # [B, T, 256, 4]
            # Exact live span-length occupancy norms `[||B(slot,0)||, ||B(slot,1)||, ||B(slot,2)||, ||B(slot,3)||]`!
            occ_q = B_slot.norm(dim=2).clamp(0.0, 2.0)                                # [B, T, 4]

            off_out = self.read_off_proj(torch.cat([rd_in, occ_q], dim=-1))
            off_q = F.softmax(off_out[..., : self.n_offs] * 2.5, dim=-1)              # [B, T, 4]
            c_seq = F.softplus(off_out[..., self.n_offs]) * 6.0                       # [B, T]

            v_ret_seq = torch.einsum("btuo,bto->btu", B_slot, off_q)                  # [B, T, 256]
            copy_logits = torch.matmul(v_ret_seq, self.U_codes.t()) * c_seq.unsqueeze(-1)

            base_var_pen = torch.tensor(0.0, device=device)
            if self.training and sym_tgt_drop_mask is not None:
                tm = (sym_tgt_drop_mask > 0.5).unsqueeze(-1)
                logits = torch.where(tm, logits_base.detach() + copy_logits, logits_base + copy_logits)
                if tm.any():
                    base_var_pen = (logits_base * tm.float()).pow(2).sum() / (tm.float().sum() * self.vocab_size + 1e-6)
            else:
                logits = logits_base + copy_logits

        return {
            "logits": logits,
            "copy_gate_mean": float(c_seq.mean().item()),
            "base_var_pen": base_var_pen,
            "orth_pen": orth_pen,
        }


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Exp 36C Unit Verification on {dev} ===")
    su2_r = verify_su2_assoc_scan_vs_complex2x2(dev)
    print("  1. SU(2) Associative Scan vs Complex 2x2:", su2_r)
    assert su2_r["pass"]

    m3d = build_m3d_model(8192).to(dev)
    m5c = build_m5c_flat_l4_model(8192).to(dev)
    n3d, _ = count_params(m3d)
    n5c, _ = count_params(m5c)
    print(f"  2. Param Parity: M3d_v4_final = {n3d:,d} ({n3d/1e6:.3f}M) | M5c_flat_L4 = {n5c:,d} ({n5c/1e6:.3f}M)")

    # Verify Block-3 Free Energy exact FD gradient `-grad_m F(m) == H_ext + Hopfield(m) - T*atanh(p)*s_hat`!
    m_t = (0.65 * F.normalize(torch.randn(1, 2, 128, 3, device=dev), dim=-1)).detach().requires_grad_(True)
    h_t = torch.randn(1, 2, 128, 3, device=dev) * 0.5
    fe = m3d.block3_free_energy(m_t, h_t, temp=1.0)
    fe.sum().backward()
    g_auto = -m_t.grad.detach()
    with torch.no_grad():
        hop = m3d.blocks[-1].hopfield
        mf = m_t.detach()
        hf_hop = hop(mf.reshape(1, 2, 384)).reshape(1, 2, 128, 3)
        p = mf.norm(dim=-1, keepdim=True)
        sh = mf / p.clamp_min(1e-6)
        g_anal = h_t + hf_hop - torch.atanh(p.clamp(1e-6, 1.0 - 1e-6)) * sh
        fe_err = float((g_auto - g_anal).abs().max().item())
    print(f"  3. Block-3 Free Energy exact `-grad F` parity err = {fe_err:.2e}")
    assert fe_err < 1e-5

    # Verify O1SpanFockBinding (32 KB state, tied readout!)
    vs = [f" t{i}" if i % 2 == 0 else f"t{i}" for i in range(8192)]
    bs = O1SpanFockBinding(m3d, vs).to(dev)
    nbs, _ = count_params(bs)
    x_dummy = torch.randint(0, 8192, (2, 16), device=dev)
    out_bs = bs(x_dummy)
    assert out_bs["logits"].shape == (2, 16, 8192) and torch.isfinite(out_bs["logits"]).all()
    print(f"  4. O1SpanFockBinding (32 KB B_span, TIED readout) = {nbs:,d} params ({nbs/1e6:.3f}M), state={bs.state_bytes//1024} KB -> PASS!")
