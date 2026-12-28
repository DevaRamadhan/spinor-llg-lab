"""
Round 15 (`Exp 36B`) — Unified `Spinor v4` Core Architectures & Hostile `Flat Gated DeltaNet` Control
=====================================================================================================
Implements all `~8.0M`-parameter (`V = 8,192` tied embed/readout) architectures for Phase 36B-2 & 36B-3:
  - `M0_v32_locked`        : Locked `Spinor v3.2` (`H=128, L=4`, `8.01M`)
  - `M1_v4_sl2c_gibbs`     : Frame-free 3D `SL(2, C)` + GENERIC Gibbs purity + `beta in (0, 2)` (`H=128, L=4`)
  - `M1b_v4_exact_rho`     : Exact real-3D `2x2` Bloch density-matrix `SL(2, C)` sub-arm (`H=128, L=4`)
  - `M2_v4_tied_hopfield`  : `M1` + Tied-Transpose Hopfield FFN `-grad U(m) = s * W^T tanh(W m + c)` (`H=128, L=4`)
  - `M3_v4_dp2_deep_thin`  : Deep-and-Thin (`L=12, H=64, d=192`) + `SL(2, C)` + `DeltaProduct-2` (`beta_1,beta_2 in (0,2)`)
                             supporting `ffn_type in {"tied_hopfield", "bounded_glu", "swiglu"}`
  - `M4_v4_rand_depth_loop`: Geiping Random-Depth Looping (`K ~ Uniform{1,2,3,4}`, backprop last 2 ticks, Zeeman `s0`)
  - `M5_flat_gated_deltanet`: Hostile Flat Control (`L=12, d=192`, Pre-RMSNorm + `qkv_conv` + `beta in (0,2)` + `SwiGLU`)

Also provides:
  - `convert_any_model_to_dual_d4_pc`: Universal Per-Channel `Dual-Shell D_4` quantization for ALL models
    (including bit-exact tied-transpose `W_q` / `W_q^T` for `TiedHopfieldFFN` and `DoubleHad32` readout!)
  - `run_dual_d4_pc_ste_qat`: Quick `10%`-tail straight-through `Dual-D_4 PC` QAT for hostile flat control fairness
  - `audit_v4_dual_lyap_all4_domains`: Universal 4-domain True Geodesic `(S^2)^H` (or RMS-normalized flat) Dual-Lyapunov
  - `O1RoleFillerBindingMemory`: Full-Vocab `O(1)` Role-Filler Binding Memory `B` (`U in R^{V x 256}`, `B in R^{256 x 16}`,
    `16 KB` state, ZERO `Sigma` mask at inference) + Opus Hard-`Sigma`-Mask ceiling mode for Phase 36B-3!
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
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6
from cloud_lab.audit_round8_track8c_48m import (
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from gpu_lab.kernels.triton_c3a_llb_zeeman import triton_loxo_ewald_scan
from gpu_lab.kernels.triton_dual_d4_gemv import (
    DualShellD4DoubleHad32Linear,
    DualShellD4Linear,
    pack_dual_shell_d4_u16_matrix,
    quantize_dual_shell_d4_tensor,
    triton_dual_d4_unpack,
)
from gpu_lab.kernels.triton_spinor_ops import (
    triton_bounded_exchange,
    triton_cluster_delta_scan,
    triton_ewald_scan,
)
from gpu_lab.kernels.triton_spinor_v4 import (
    deltaproduct2_wy_scan,
    eager_sl2c_gibbs_tick,
    exact_rho_sl2c_step,
    triton_sl2c_gibbs_tick,
)
from gpu_lab.kernels.triton_wy_prefill import (
    triton_wy_cluster_delta_prefill,
    triton_wy_cluster_delta_train,
)


# =============================================================================
# 1. Tied-Transpose Hopfield FFN (`-grad U(m)` with exact 4-bit Tied Transpose!)
# =============================================================================

class TiedHopfieldFFN(nn.Module):
    """Exact negative gradient of Hopfield free energy:
        U(m) = -scale * sum_j log cosh((W m + b)_j)
       -grad_m U(m) = scale * W^T tanh(W m + b)
    Strictly symmetric Jacobian `W^T diag(sech^2) W >= 0` -> native Lyapunov energy descent!
    """

    def __init__(self, d_model: int, d_hop: int, width_mult: float = 1.0):
        super().__init__()
        self.d_model = int(d_model)
        self.d_hop = int(d_hop)
        self.w_hop = nn.Linear(d_model, d_hop, bias=True)
        # Scale keeps output O(1) across any d_hop while remaining exact -grad U(m)
        self.scale = 1.0 / math.sqrt(max(1.0, float(d_hop) / float(d_model)))
        with torch.no_grad():
            nn.init.normal_(self.w_hop.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))
            nn.init.zeros_(self.w_hop.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.w_hop(x))
        return F.linear(h, self.w_hop.weight.t()) * self.scale


class DualShellD4TiedHopfieldFFN(nn.Module):
    """Bit-exact Per-Channel `Dual-Shell D_4` packed Tied-Transpose Hopfield FFN (`W_q` packed ONCE, applied as `W_q` and `W_q^T`!)."""

    def __init__(self, mod: TiedHopfieldFFN, per_channel: bool = True, qmax: float = 7.0):
        super().__init__()
        self.d_model = mod.d_model
        self.d_hop = mod.d_hop
        self.scale = float(mod.scale)
        self.per_channel = bool(per_channel)
        w_u16, s_w, fine_frac = pack_dual_shell_d4_u16_matrix(mod.w_hop.weight, per_channel=per_channel, qmax=qmax)
        if w_u16.shape[1] % 2 != 0:
            w_u16 = F.pad(w_u16, (0, 1), value=0x4888).contiguous()
        self.register_buffer("w_u16", w_u16)
        self.register_buffer("s_w", s_w)
        self.register_buffer("bias_f", mod.w_hop.bias.detach().float().contiguous())
        self.fine_shell_frac = fine_frac

    def packed_weight_bytes(self) -> int:
        return int(self.w_u16.nbytes + self.s_w.nbytes + self.bias_f.nbytes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_dtype = torch.bfloat16 if x.dtype in (torch.bfloat16, torch.float16) else torch.float32
        w_dec = triton_dual_d4_unpack(self.w_u16, self.s_w, self.d_model, per_channel=self.per_channel, out_dtype=out_dtype)
        h = torch.tanh(F.linear(x.to(out_dtype), w_dec, self.bias_f.to(out_dtype)))
        return (F.linear(h, w_dec.t()) * self.scale).to(x.dtype)


# =============================================================================
# 2. Spinor v4 Glial Field (`beta in (0, 2)` & 2-Step Householder `DeltaProduct-2`)
# =============================================================================

class SpinorV4GlialField(nn.Module):
    """Unified Spinor v4 temporal field:
      - `short_conv` (k=3 depthwise)
      - Optional `Loxo-Ewald` (or plain scalar Ewald)
      - `Cluster-Delta` with `beta in (0, 2)` (`deltaproduct_steps = 1`) OR 2-Step Householder
        `DeltaProduct-2` (`deltaproduct_steps = 2`, `beta_1, beta_2 in (0, 2)`) inside exact WY!
    """

    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta: int,
        cluster_g: int = 16,
        d_k: int = 64,
        deltaproduct_steps: int = 1,
        use_loxo_ewald: bool = True,
        lam_min: float = 0.002,
        width_mult: float = 1.0,
    ):
        super().__init__()
        assert n_ewald + n_delta == n_heads
        assert n_delta % cluster_g == 0
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.n_ewald = int(n_ewald)
        self.n_delta_spinors = int(n_delta)
        self.cluster_g = int(cluster_g)
        self.n_clusters = int(n_delta // cluster_g)
        self.d_k = int(d_k)
        self.d_v = 3 * self.cluster_g
        self.dp_steps = int(deltaproduct_steps)
        assert self.dp_steps in (1, 2)
        self.lam_min = float(lam_min)
        self.k_short = 3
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
            self.ewald_omega0 = nn.Parameter(torch.randn(self.n_ewald, 3) * 0.05) if use_loxo_ewald else None
        else:
            self.ewald_omega0 = None

        if self.n_clusters > 0:
            Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
            if self.dp_steps == 1:
                qkv_dim = Nc * (2 * dk + dv)
                n_gates = 2 * Nc  # beta, gamma
            else:
                # q (1), k1/k2 (2), v1/v2 (2)
                qkv_dim = Nc * (3 * dk + 2 * dv)
                n_gates = 3 * Nc  # beta1, beta2, gamma
            self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
            self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=False)
            self.gate_proj = nn.Linear(self.d_model, n_gates, bias=True)
            self.o_gate = nn.Linear(self.d_model, 3 * self.n_delta_spinors, bias=True)
            self.v_id_skip = nn.Parameter(torch.tensor(0.5))
            self.alpha_delta = nn.Parameter(torch.tensor(0.45))

            with torch.no_grad():
                nn.init.zeros_(self.o_gate.weight)
                nn.init.constant_(self.o_gate.bias, 1.0)
                # RG log-spaced half-lives [16, 4096] for gamma + sparse beta init for beta in (0, 2)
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
                if self.ewald_omega0 is not None and s_dir.is_cuda:
                    ew = triton_loxo_ewald_scan(j_e.float(), lam, self.ewald_omega0.float())
                else:
                    ew = triton_ewald_scan(j_e.float(), lam, reverse=False)
            parts.append((self.alpha_ewald.float() * ew).to(short.dtype))

        if self.n_clusters > 0:
            Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
            qkv_pre = self.qkv_proj(m_flat).transpose(1, 2)
            qkv_c = self.qkv_conv(F.pad(qkv_pre, (3, 0))).transpose(1, 2)
            og = torch.sigmoid(self.o_gate(m_flat).float())
            gates = self.gate_proj(m_flat).float()
            s_delta = normalize_s2(s_dir[:, :, self.n_ewald :, :].float())

            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                if self.dp_steps == 1:
                    q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
                    q = F.normalize(F.silu(q_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    k = F.normalize(F.silu(k_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    v_3d = v_raw.float().reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip.float() * s_delta
                    v = normalize_s2(v_3d).reshape(B, T, Nc, dv)
                    # KEY v4 UPGRADE: beta in (0, 2) enables negative Householder eigenvalues for non-Abelian parity/S_3!
                    beta = 2.0 * torch.sigmoid(gates[..., :Nc])
                    gamma = torch.sigmoid(gates[..., Nc:])
                    if (not torch.is_grad_enabled()) and wy_mode == "wy_ieee" and T >= 64 and s_dir.is_cuda:
                        mem = triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=32, input_precision="ieee")
                    elif wy_mode == "wy_train" and T >= 64 and (T % 32 == 0) and s_dir.is_cuda:
                        mem = triton_wy_cluster_delta_train(q, k, v, beta, gamma, chunk_size=32, input_precision="ieee")
                    else:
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


# =============================================================================
# 3. Spinor v4 Block & Full Model (`M1`, `M1b`, `M2`, `M3`, `M4`)
# =============================================================================

class SpinorV4Block(nn.Module):
    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta: int,
        cluster_g: int,
        d_k: int,
        d_ff: int,
        ffn_type: str = "bounded_glu",  # "bounded_glu" | "tied_hopfield" | "swiglu"
        dynamics: str = "sl2c_gibbs",   # "sl2c_gibbs" | "exact_rho"
        deltaproduct_steps: int = 1,
        use_loxo_ewald: bool = True,
        width_mult: float = 1.0,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.ffn_type = str(ffn_type)
        self.dynamics = str(dynamics)
        self.h_max = 4.0
        self.a_max = 6.0

        self.glial = SpinorV4GlialField(
            n_heads=n_heads, n_ewald=n_ewald, n_delta=n_delta,
            cluster_g=cluster_g, d_k=d_k, deltaproduct_steps=deltaproduct_steps,
            use_loxo_ewald=use_loxo_ewald, width_mult=width_mult,
        )

        # FFN branch
        if self.ffn_type == "tied_hopfield":
            self.hopfield = TiedHopfieldFFN(self.d_model, d_ff, width_mult=width_mult)
        elif self.ffn_type == "swiglu":
            self.w_gate = nn.Linear(self.d_model, d_ff, bias=False)
            self.w_up = nn.Linear(self.d_model, d_ff, bias=False)
            self.out_field = nn.Linear(d_ff, self.d_model, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.out_field.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))
        else:
            # bounded_glu: tanh(g) * tanh(u)
            self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=False)
            self.out_field = nn.Linear(d_ff, self.d_model, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.out_field.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))

        # Clean SL(2, C) + Gibbs parameters (ZERO Cayley/Aberration double-boost, ZERO Eq.7 constants, ZERO tripartite!)
        self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
        self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.0))
        self.raw_a_sp = nn.Parameter(torch.full((n_heads,), -0.4))
        self.raw_b_sp = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_sp = nn.Parameter(torch.full((n_heads,), -1.8))
        self.raw_a_loc = nn.Parameter(torch.full((n_heads,), -0.4))
        self.raw_b_loc = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_loc = nn.Parameter(torch.full((n_heads,), -2.0))

        if self.dynamics == "sl2c_gibbs":
            self.raw_lam_sp = nn.Parameter(torch.full((n_heads,), -1.0))
            self.raw_lam_loc = nn.Parameter(torch.full((n_heads,), -1.0))
        else:
            self.raw_depol_sp = nn.Parameter(torch.full((n_heads,), -2.5))
            self.raw_depol_loc = nn.Parameter(torch.full((n_heads,), -2.5))

    def _apply_tick(self, s, p, m, f_in, h_anc, s0_bnd, which: str):
        ext = self.ext_sp if which == "sp" else self.ext_loc
        ra = self.raw_a_sp if which == "sp" else self.raw_a_loc
        rb = self.raw_b_sp if which == "sp" else self.raw_b_loc
        rz = self.raw_zeta_sp if which == "sp" else self.raw_zeta_loc
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            if self.dynamics == "sl2c_gibbs":
                rl = self.raw_lam_sp if which == "sp" else self.raw_lam_loc
                if s.is_cuda:
                    return triton_sl2c_gibbs_tick(s.float(), p.float(), f_in.float(), h_anc.float(), s0_bnd.float(), ext.float(), ra, rb, rz, rl, h_max=self.h_max, a_max=self.a_max)
                return eager_sl2c_gibbs_tick(s.float(), p.float(), f_in.float(), h_anc.float(), s0_bnd.float(), ext.float(), ra, rb, rz, rl, h_max=self.h_max, a_max=self.a_max)
            rd = self.raw_depol_sp if which == "sp" else self.raw_depol_loc
            return exact_rho_sl2c_step(m.float(), f_in.float(), h_anc.float(), s0_bnd.float(), ext.float(), ra, rb, rz, rd, h_max=self.h_max, a_max=self.a_max)

    def _apply_ffn(self, m_half: torch.Tensor, ref_dtype: torch.dtype) -> torch.Tensor:
        B, T, H, _ = m_half.shape
        x = m_half.reshape(B, T, 3 * H).to(ref_dtype)
        if self.ffn_type == "tied_hopfield":
            h_nl = self.hopfield(x)
        elif self.ffn_type == "swiglu":
            h_nl = self.out_field(F.silu(self.w_gate(x)) * self.w_up(x))
        else:
            ug = self.in_fuse(x)
            nl = triton_bounded_exchange(ug) if x.is_cuda else (torch.tanh(ug[..., ug.shape[-1] // 2 :]) * torch.tanh(ug[..., : ug.shape[-1] // 2]))
            h_nl = self.out_field(nl)
        return h_nl.reshape(B, T, H, 3)

    def forward(self, s, p, m, h_anc, s0_bnd, wy_mode: str = "wy_train"):
        a_sp = self.glial(s, m, wy_mode=wy_mode)
        s_half, p_half, m_half = self._apply_tick(s, p, m, a_sp, h_anc, s0_bnd, "sp")
        h_nl = self._apply_ffn(m_half, a_sp.dtype)
        s_out, p_out, m_out = self._apply_tick(s_half, p_half, m_half, h_nl, s_half, s0_bnd, "loc")
        return s_out, p_out, m_out


class SpinorV4LM(nn.Module):
    """Unified `Spinor v4` Language Model (`M1`, `M1b`, `M2`, `M3`, `M4`)."""

    def __init__(
        self,
        vocab_size: int = 8192,
        n_heads: int = 128,
        n_layers: int = 4,
        n_ewald: int = 48,
        n_delta: int = 80,
        cluster_g: int = 16,
        d_k: int = 64,
        d_ff: int = 480,
        ffn_type: str = "bounded_glu",
        dynamics: str = "sl2c_gibbs",
        deltaproduct_steps: int = 1,
        use_loxo_ewald: bool = True,
        base_n_heads: int = 48,
        n_loop_blocks: int = 1,  # Number of top blocks forming the recurrent thinking loop
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.n_layers = int(n_layers)
        self.width_mult = float(n_heads) / float(base_n_heads)
        self.n_loop_blocks = max(1, min(int(n_loop_blocks), int(n_layers)))
        self.wy_mode = "wy_train"
        self.ffn_type = str(ffn_type)
        self.dynamics = str(dynamics)

        self.embed = nn.Embedding(vocab_size, self.d_model)
        self.blocks = nn.ModuleList([
            SpinorV4Block(
                n_heads=n_heads, n_ewald=n_ewald, n_delta=n_delta,
                cluster_g=cluster_g, d_k=d_k, d_ff=d_ff,
                ffn_type=ffn_type, dynamics=dynamics,
                deltaproduct_steps=deltaproduct_steps,
                use_loxo_ewald=use_loxo_ewald,
                width_mult=self.width_mult,
            )
            for _ in range(n_layers)
        ])
        self.tau_out = nn.Parameter(torch.tensor(math.sqrt(3.0) * self.width_mult))
        self.readout = nn.Linear(self.d_model, vocab_size, bias=False)
        self.readout.weight = self.embed.weight
        with torch.no_grad():
            nn.init.normal_(self.embed.weight, std=0.04)

    def _readout_from_m(self, m: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = m.shape
        scale_ro = self.tau_out.clamp_min(0.25) / float(self.width_mult)
        m_scaled = (scale_ro * m.reshape(B, T, 3 * H)).to(self.embed.weight.dtype)
        return self.readout(m_scaled)

    def rollout_states(
        self,
        s0: torch.Tensor,
        s0_bnd: torch.Tensor,
        K_top: int = 1,
        backprop_last_k: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        B, T, H, _ = s0.shape
        s = s0
        p = torch.ones((B, T, H, 1), device=s0.device, dtype=torch.float32)
        m = s0
        n_stem = self.n_layers - self.n_loop_blocks
        kt = max(1, int(K_top))

        for idx in range(n_stem):
            h_anc = s0_bnd if idx == 0 else s
            s, p, m = self.blocks[idx](s, p, m, h_anc, s0_bnd, wy_mode=self.wy_mode)

        h_anc_loop = s0_bnd if n_stem == 0 else s
        ticks_m: List[torch.Tensor] = []
        detach_before = 0 if backprop_last_k is None else max(0, kt - int(backprop_last_k))

        for tick in range(kt):
            if tick < detach_before:
                with torch.no_grad():
                    for idx in range(n_stem, self.n_layers):
                        ha = h_anc_loop.detach() if idx == n_stem else s
                        s, p, m = self.blocks[idx](s, p, m, ha, s0_bnd.detach(), wy_mode=self.wy_mode)
                s, p, m = s.detach(), p.detach(), m.detach()
            else:
                # Keep `h_anc_loop` and `s0_bnd` ATTACHED so lower stem & embeddings receive 100% gradients on every tick!
                for idx in range(n_stem, self.n_layers):
                    ha = h_anc_loop if idx == n_stem else s
                    s, p, m = self.blocks[idx](s, p, m, ha, s0_bnd, wy_mode=self.wy_mode)
            ticks_m.append(m)
        return s, p, m, ticks_m

    def forward(
        self,
        tokens: torch.Tensor,
        K_top: int = 1,
        backprop_last_k: Optional[int] = None,
        return_state: bool = False,
        return_ticks_m: bool = False,
    ) -> Dict[str, Any]:
        B, T = tokens.shape
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
        s, p, m, ticks_m = self.rollout_states(s0, s0, K_top=K_top, backprop_last_k=backprop_last_k)
        logits = self._readout_from_m(m)
        out: Dict[str, Any] = {"logits": logits}
        if return_state:
            out["state"] = s
            out["purity"] = p
            out["m_obs"] = m
        if return_ticks_m:
            out["ticks_m"] = ticks_m
        return out


# =============================================================================
# 4. Hostile Flat Control: Matched Pre-RMSNorm `Flat Gated DeltaNet` (`M5`, `~8.0M`)
# =============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class FlatGatedDeltaNetBlock(nn.Module):
    """Strong modern flat Gated DeltaNet block:
      Pre-RMSNorm + `qkv_conv (k=4)` + L2-norm `q,k` + `beta in (0, 2)` + `gamma in (0, 1)` + `o_gate` + `SwiGLU`.
    """

    def __init__(self, d_model: int, n_heads: int = 6, d_k: int = 48, d_v: int = 32, d_ff: int = 544, n_layers: int = 12):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        assert n_heads * d_v == d_model

        self.norm1 = RMSNorm(d_model)
        qkv_dim = n_heads * (2 * d_k + d_v)
        self.qkv_proj = nn.Linear(d_model, qkv_dim, bias=False)
        self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=False)
        self.gate_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        self.o_gate = nn.Linear(d_model, d_model, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        with torch.no_grad():
            hls = torch.logspace(math.log10(16.0), math.log10(4096.0), n_heads)
            gam_t = torch.exp(-math.log(2.0) / hls).clamp(0.05, 0.9995)
            self.gate_proj.bias[:n_heads].copy_(torch.linspace(-0.5, -1.8, n_heads))
            self.gate_proj.bias[n_heads:].copy_(torch.log(gam_t / (1.0 - gam_t)))
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            res_std = 0.02 / math.sqrt(2.0 * n_layers)
            nn.init.normal_(self.o_proj.weight, std=res_std)
            nn.init.normal_(self.w_down.weight, std=res_std)

    def forward(self, x: torch.Tensor, wy_mode: str = "wy_train") -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv_pre = self.qkv_proj(h).transpose(1, 2)
        qkv_c = self.qkv_conv(F.pad(qkv_pre, (3, 0))).transpose(1, 2)
        Nh, dk, dv = self.n_heads, self.d_k, self.d_v
        q_r, k_r, v_r = torch.split(qkv_c, [Nh * dk, Nh * dk, Nh * dv], dim=-1)
        gates = self.gate_proj(h).float()
        og = torch.sigmoid(self.o_gate(h).float())
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q = F.normalize(F.silu(q_r.float()).reshape(B, T, Nh, dk), dim=-1, eps=1e-6)
            k = F.normalize(F.silu(k_r.float()).reshape(B, T, Nh, dk), dim=-1, eps=1e-6)
            v = F.silu(v_r.float()).reshape(B, T, Nh, dv)
            beta = 2.0 * torch.sigmoid(gates[..., :Nh])
            gamma = torch.sigmoid(gates[..., Nh:])
            if (not torch.is_grad_enabled()) and wy_mode == "wy_ieee" and T >= 64 and x.is_cuda:
                mem = triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=32, input_precision="ieee")
            elif wy_mode == "wy_train" and T >= 64 and (T % 32 == 0) and x.is_cuda:
                mem = triton_wy_cluster_delta_train(q, k, v, beta, gamma, chunk_size=32, input_precision="ieee")
            else:
                mem = triton_cluster_delta_scan(q, k, v, beta, gamma)
        y = (mem.reshape(B, T, D) * og).to(x.dtype)
        x = x + self.o_proj(y)
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class FlatGatedDeltaNetLM(nn.Module):
    """Hostile Flat Gated DeltaNet Control (`~8.0M`, `L=12, d=192`, tied embed/readout, `beta in (0, 2)` + `SwiGLU`)."""

    def __init__(
        self,
        vocab_size: int = 8192,
        d_model: int = 192,
        n_layers: int = 12,
        n_heads: int = 6,
        d_k: int = 48,
        d_v: int = 32,
        d_ff: int = 544,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.width_mult = float(d_model) / 144.0
        self.wy_mode = "wy_train"

        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            FlatGatedDeltaNetBlock(d_model, n_heads=n_heads, d_k=d_k, d_v=d_v, d_ff=d_ff, n_layers=n_layers)
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, vocab_size, bias=False)
        self.readout.weight = self.embed.weight
        with torch.no_grad():
            nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, tokens: torch.Tensor, K_top: int = 1, return_state: bool = False) -> Dict[str, Any]:
        x = self.embed(tokens)
        for blk in self.blocks:
            x = blk(x, wy_mode=self.wy_mode)
        xf = self.norm_f(x)
        logits = self.readout(xf)
        out: Dict[str, Any] = {"logits": logits}
        if return_state:
            out["state"] = xf
        return out


# =============================================================================
# 5. Model Factory (~8.01M Param-Matched Builders for Phase 36B-2 & 36B-3)
# =============================================================================

def build_phase2_model(
    model_id: str,
    vocab_size: int = 8192,
    algo_small: bool = False,
) -> nn.Module:
    """Construct exact parameter-matched `~8.01M` LM models (or matched small `~300K` algo models for S_3/KV)."""
    from gpu_lab.models_c3a_v32 import SpinorC3aV32GPU

    class _SpinorV32WithTicks(SpinorC3aV32GPU):
        def rollout_states(self, s0, s0_bnd, K_top: int = 1, return_block_purities: bool = False):
            B, T, H, _ = s0.shape
            s = s0
            p = torch.ones((B, T, H, 1), device=s0.device, dtype=torch.float32)
            m = s0
            nL = len(self.blocks)
            kt = max(1, int(K_top))
            p_blocks: List[torch.Tensor] = []
            ts, tm = [], []
            for idx, blk in enumerate(self.blocks):
                h_anc = s0_bnd if idx == 0 else s
                if idx < nL - 1:
                    s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd)
                    if return_block_purities:
                        p_blocks.append(p.detach())
                else:
                    for _k in range(kt):
                        s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd)
                        ts.append(s)
                        tm.append(m)
                    if return_block_purities:
                        p_blocks.append(p.detach())
            self._last_ticks_s = ts if (kt >= 2 and torch.is_grad_enabled()) else []
            self._last_ticks_m = tm if (kt >= 2 and torch.is_grad_enabled()) else []
            return s, p, m, p_blocks

    if algo_small:
        if model_id == "M0_v32_locked":
            return _SpinorV32WithTicks(vocab_size=vocab_size, n_heads=32, n_layers=4, cluster_g=8, d_k=16, base_n_heads=32)
        if model_id == "M1_v4_sl2c_gibbs":
            return SpinorV4LM(vocab_size=vocab_size, n_heads=32, n_layers=4, n_ewald=8, n_delta=24, cluster_g=8, d_k=16, d_ff=120, ffn_type="bounded_glu", dynamics="sl2c_gibbs", deltaproduct_steps=1, use_loxo_ewald=False, base_n_heads=32)
        if model_id == "M1b_v4_exact_rho":
            return SpinorV4LM(vocab_size=vocab_size, n_heads=32, n_layers=4, n_ewald=8, n_delta=24, cluster_g=8, d_k=16, d_ff=120, ffn_type="bounded_glu", dynamics="exact_rho", deltaproduct_steps=1, use_loxo_ewald=False, base_n_heads=32)
        if model_id == "M2_v4_tied_hopfield":
            return SpinorV4LM(vocab_size=vocab_size, n_heads=32, n_layers=4, n_ewald=8, n_delta=24, cluster_g=8, d_k=16, d_ff=360, ffn_type="tied_hopfield", dynamics="sl2c_gibbs", deltaproduct_steps=1, use_loxo_ewald=False, base_n_heads=32)
        if model_id in ("M3_v4_dp2_deep_thin", "M4_v4_rand_depth_loop"):
            return SpinorV4LM(vocab_size=vocab_size, n_heads=24, n_layers=8, n_ewald=8, n_delta=16, cluster_g=8, d_k=16, d_ff=240, ffn_type="tied_hopfield", dynamics="sl2c_gibbs", deltaproduct_steps=2, use_loxo_ewald=False, base_n_heads=24, n_loop_blocks=2)
        if model_id == "M3b_v4_dp2_swiglu":
            return SpinorV4LM(vocab_size=vocab_size, n_heads=24, n_layers=8, n_ewald=8, n_delta=16, cluster_g=8, d_k=16, d_ff=80, ffn_type="swiglu", dynamics="sl2c_gibbs", deltaproduct_steps=2, use_loxo_ewald=False, base_n_heads=24, n_loop_blocks=2)
        if model_id == "M3c_v4_dp2_shallow":
        # Champion Phase 2b backbone: L=4, H=128 (d=384=12*32), DeltaProduct-2 (Nc=5, g=16, d_k=48, d_v=48), bounded_glu -> 8.028M!
        return SpinorV4LM(vocab_size=vocab_size, n_heads=128, n_layers=4, n_ewald=48, n_delta=80, cluster_g=16, d_k=48, d_ff=376, ffn_type="bounded_glu", dynamics="sl2c_gibbs", deltaproduct_steps=2, use_loxo_ewald=False, base_n_heads=48, n_loop_blocks=1)
    if model_id == "M5_flat_gated_deltanet":
            return FlatGatedDeltaNetLM(vocab_size=vocab_size, d_model=96, n_layers=8, n_heads=4, d_k=24, d_v=24, d_ff=256)
        raise ValueError(f"Unknown model_id: {model_id}")

    if model_id == "M0_v32_locked":
        return _SpinorV32WithTicks(vocab_size=vocab_size, n_heads=128, n_layers=4, cluster_g=16, d_k=64, base_n_heads=48)
    if model_id == "M1_v4_sl2c_gibbs":
        return SpinorV4LM(vocab_size=vocab_size, n_heads=128, n_layers=4, n_ewald=48, n_delta=80, cluster_g=16, d_k=64, d_ff=480, ffn_type="bounded_glu", dynamics="sl2c_gibbs", deltaproduct_steps=1, use_loxo_ewald=False, base_n_heads=48, n_loop_blocks=1)
    if model_id == "M1b_v4_exact_rho":
        return SpinorV4LM(vocab_size=vocab_size, n_heads=128, n_layers=4, n_ewald=48, n_delta=80, cluster_g=16, d_k=64, d_ff=480, ffn_type="bounded_glu", dynamics="exact_rho", deltaproduct_steps=1, use_loxo_ewald=False, base_n_heads=48, n_loop_blocks=1)
    if model_id == "M2_v4_tied_hopfield":
        return SpinorV4LM(vocab_size=vocab_size, n_heads=128, n_layers=4, n_ewald=48, n_delta=80, cluster_g=16, d_k=64, d_ff=1440, ffn_type="tied_hopfield", dynamics="sl2c_gibbs", deltaproduct_steps=1, use_loxo_ewald=False, base_n_heads=48, n_loop_blocks=1)
    if model_id == "M3_v4_dp2_deep_thin":
        # Deep-and-Thin L=12, H=64 (d=192=6*32), DeltaProduct-2 (Nc=3, g=16, d_k=48, d_v=48), Tied-Hopfield d_hop=1648 -> ~8.04M!
        return SpinorV4LM(vocab_size=vocab_size, n_heads=64, n_layers=12, n_ewald=16, n_delta=48, cluster_g=16, d_k=48, d_ff=1648, ffn_type="tied_hopfield", dynamics="sl2c_gibbs", deltaproduct_steps=2, use_loxo_ewald=False, base_n_heads=48, n_loop_blocks=2)
    if model_id == "M3b_v4_dp2_swiglu":
        # Exact same Deep-and-Thin L=12, H=64 DP2 backbone with SwiGLU (d_ff=552, 2.875x) -> ~8.04M!
        return SpinorV4LM(vocab_size=vocab_size, n_heads=64, n_layers=12, n_ewald=16, n_delta=48, cluster_g=16, d_k=48, d_ff=552, ffn_type="swiglu", dynamics="sl2c_gibbs", deltaproduct_steps=2, use_loxo_ewald=False, base_n_heads=48, n_loop_blocks=2)
    if model_id == "M3c_v4_dp2_shallow":
        # Champion Phase 2b backbone: L=4, H=128 (d=384=12*32), DeltaProduct-2 (Nc=5, g=16, d_k=48, d_v=48), bounded_glu -> 8.028M!
        return SpinorV4LM(vocab_size=vocab_size, n_heads=128, n_layers=4, n_ewald=48, n_delta=80, cluster_g=16, d_k=48, d_ff=376, ffn_type="bounded_glu", dynamics="sl2c_gibbs", deltaproduct_steps=2, use_loxo_ewald=False, base_n_heads=48, n_loop_blocks=1)
    if model_id == "M5_flat_gated_deltanet":
        # Hostile Flat Control: exact L=12, d=192 (6*32), Pre-RMSNorm, qkv_conv, beta in (0,2), SwiGLU 2.83x -> ~8.06M!
        return FlatGatedDeltaNetLM(vocab_size=vocab_size, d_model=192, n_layers=12, n_heads=6, d_k=48, d_v=32, d_ff=544)
    raise ValueError(f"Unknown model_id: {model_id}")


# =============================================================================
# 6. Universal Per-Channel `Dual-Shell D_4` Quantizer + Quick `10%`-Tail STE QAT
# =============================================================================

def convert_any_model_to_dual_d4_pc(
    base_model: nn.Module,
    use_double_had32_readout: bool = True,
    had_seed: int = 2301,
    per_channel: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Quantize EVERY `nn.Linear` and `TiedHopfieldFFN` in ANY `Spinor v3.2 / v4 / Flat DeltaNet` model
    into exact Per-Channel `Dual-Shell D_4` (`uint16` packed, 4.00 b/w, bit-exact tied transpose for Hopfield!).
    """
    m = copy.deepcopy(base_model).eval()
    packed_bytes = 0
    n_linears = 0
    n_tied_hop = 0

    def _replace(parent: nn.Module, prefix: str = ""):
        nonlocal packed_bytes, n_linears, n_tied_hop
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, TiedHopfieldFFN):
                mod = DualShellD4TiedHopfieldFFN(child, per_channel=per_channel)
                packed_bytes += mod.packed_weight_bytes()
                n_tied_hop += 1
                setattr(parent, name, mod)
            elif isinstance(child, nn.Linear):
                n_linears += 1
                can_had = bool(full == "readout" and use_double_had32_readout and (child.in_features % 32 == 0))
                if can_had:
                    mod = DualShellD4DoubleHad32Linear(child, per_channel=per_channel, quant_act=False, seed=had_seed)
                else:
                    mod = DualShellD4Linear(child, per_channel=per_channel, quant_act=False)
                packed_bytes += mod.packed_weight_bytes()
                setattr(parent, name, mod)
            else:
                _replace(child, full)

    _replace(m)
    return m, {
        "n_linears_packed": n_linears,
        "n_tied_hopfield_packed": n_tied_hop,
        "packed_mb": round(packed_bytes / (1024.0 ** 2), 3),
    }


def _ste_dual_d4_pc_weight(w: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        wq, _ = quantize_dual_shell_d4_tensor(w.detach().float(), mode="per_out_channel", qmax=7.0)
    return w + (wq.to(w.dtype) - w).detach()


class _STEDualD4Linear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.weight = lin.weight
        self.bias = lin.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, _ste_dual_d4_pc_weight(self.weight), self.bias)


def run_dual_d4_pc_ste_qat(
    base_model: nn.Module,
    tr_ids,
    device: torch.device,
    qat_steps: int = 75,
    batch_size: int = 16,
    seq_len: int = 256,
    lr: float = 1.5e-3,
    seed: int = 9942,
) -> nn.Module:
    """Quick `10%`-tail Per-Channel `Dual-Shell D_4` Straight-Through QAT for hostile flat control fairness."""
    m = copy.deepcopy(base_model).to(device).train()
    # Wrap every non-readout Linear (and keep readout tied via embed.weight -> STE applied on forward!)
    wrapped: List[Tuple[nn.Module, str, nn.Linear]] = []

    def _wrap(parent: nn.Module, prefix: str = ""):
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                wrapped.append((parent, name, child))
                setattr(parent, name, _STEDualD4Linear(child))
            else:
                _wrap(child, full)

    _wrap(m)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = torch.Generator(device="cpu").manual_seed(seed)
    max_s = len(tr_ids) - seq_len - 1
    for step in range(qat_steps):
        prog = step / max(1, qat_steps - 1)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        starts = torch.randint(0, max_s, (batch_size,), generator=rng).tolist()
        xb = torch.from_numpy(np.stack([tr_ids[s : s + seq_len].astype(np.int64) for s in starts], axis=0)).to(device)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + seq_len + 1].astype(np.int64) for s in starts], axis=0)).to(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = m(xb, K_top=1)["logits"].float()
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    # Unwrap back to clean nn.Linear modules with updated QAT weights
    for parent, name, orig_lin in wrapped:
        setattr(parent, name, orig_lin)
    m.eval()
    return m


# =============================================================================
# 7. Universal 4-Domain Dual-Lyapunov Evaluator (`Spinor v4` & `Flat DeltaNet`)
# =============================================================================

@torch.no_grad()
def compute_v4_or_flat_lyap(
    model: nn.Module,
    tokens: torch.Tensor,
    eps: float = 0.05,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute True Geodesic `(S^2)^H` Dual-Lyapunov for `SpinorV4LM` (both `fixed_s0` & `perturbed_s0`),
    or normalized Euclidean state Lyapunov for `FlatGatedDeltaNetLM`!
    """
    model.eval()
    B, T = tokens.shape
    L = len(model.blocks)
    if isinstance(model, SpinorV4LM):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
            with torch.amp.autocast("cuda", enabled=False):
                s0 = normalize_s2(h_emb.float())
                gen = torch.Generator(device="cpu").manual_seed(seed)
                noise = torch.randn(s0.shape, generator=gen, dtype=torch.float32).to(s0.device)
                s0_k = normalize_s2(s0 + noise * float(eps))
                d0 = float((s0_k - s0).norm(dim=-1).mean().item())
            s_clean, _, _, _ = model.rollout_states(s0, s0, K_top=1)
            s_fix, _, _, _ = model.rollout_states(s0_k, s0, K_top=1)
            s_pert, _, _, _ = model.rollout_states(s0_k, s0_k, K_top=1)
        d_fix = float((normalize_s2(s_fix.float()) - normalize_s2(s_clean.float())).norm(dim=-1).mean().item())
        d_pert = float((normalize_s2(s_pert.float()) - normalize_s2(s_clean.float())).norm(dim=-1).mean().item())
        return {
            "fixed_s0": round(math.log(max(d_fix, 1e-12) / max(d0, 1e-12)) / float(L), 4),
            "perturbed_s0": round(math.log(max(d_pert, 1e-12) / max(d0, 1e-12)) / float(L), 4),
        }

    # FlatGatedDeltaNetLM: perturb input embedding by unit-RMS-scaled eps, measure RMS-normalized final state divergence
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x0 = model.embed(tokens).float()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(x0.shape, generator=gen, dtype=torch.float32).to(x0.device)
        x_rms = x0.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        x0_k = x0 + noise * (float(eps) * x_rms)
        d0 = float(((x0_k - x0) / x_rms).norm(dim=-1).mean().item())
        xc, xk = x0.to(torch.bfloat16), x0_k.to(torch.bfloat16)
        for blk in model.blocks:
            xc = blk(xc, wy_mode=model.wy_mode)
            xk = blk(xk, wy_mode=model.wy_mode)
        fc = model.norm_f(xc).float()
        fk = model.norm_f(xk).float()
        f_rms = fc.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        d_out = float(((fk - fc) / f_rms).norm(dim=-1).mean().item())
    val = round(math.log(max(d_out, 1e-12) / max(d0, 1e-12)) / float(L), 4)
    return {"fixed_s0": val, "perturbed_s0": val}


@torch.no_grad()
def audit_v4_dual_lyap_all4_domains(
    model: nn.Module, tok_pure: PureByteLevelBPE, device: torch.device, T_slice: int = 64
) -> Dict[str, Any]:
    from gpu_lab.models_c3a_v32 import SpinorC3aV32GPU
    from gpu_lab.exp28_round14_track14c_c3a_gate import audit_dual_lyap_all4_domains

    if isinstance(model, SpinorC3aV32GPU):
        dl = audit_dual_lyap_all4_domains(model, tok_pure, device, T_slice=T_slice)
        return {
            "worst_fixed_s0": dl["worst_fixed_s0_eps005"],
            "worst_perturbed_s0": dl["worst_perturbed_s0_eps005"],
            "by_domain": {
                d: {
                    "fixed_s0": v["eps005"]["true_geodesic_s2_fixed_s0"],
                    "perturbed_s0": v["eps005"]["true_geodesic_s2_perturbed_s0"],
                }
                for d, v in dl["by_domain"].items()
            },
        }

    def _enc(txts: List[str]) -> torch.Tensor:
        return torch.tensor([tok_pure.encode_ids(t)[:T_slice] for t in txts if len(tok_pure.encode_ids(t)) >= T_slice], dtype=torch.long, device=device)

    domains = {
        "wiki_4blk": _enc(WIKI_BLOCKS_R6[:4]),
        "stem": _enc(ENGLISH_STEM_BLOCKS),
        "math": _enc(MATH_BLOCKS),
        "python_code": _enc(PYTHON_CODE_BLOCKS),
    }
    by_dom = {d: compute_v4_or_flat_lyap(model, xb, eps=0.05, seed=2026) for d, xb in domains.items()}
    return {
        "worst_fixed_s0": max(v["fixed_s0"] for v in by_dom.values()),
        "worst_perturbed_s0": max(v["perturbed_s0"] for v in by_dom.values()),
        "by_domain": by_dom,
    }


# =============================================================================
# 8. O(1) Full-Vocab Role-Filler Binding Memory `B` (`16 KB` state, ZERO `Sigma` Mask!)
# =============================================================================

class O1RoleFillerBindingWrapper(nn.Module):
    """Wraps ANY `SpinorV4LM` with an exact `O(1)` Full-Vocab Role-Filler Binding Memory `B`:
      - Fixed random unit-norm vocabulary codes `U in R^{V x d_u}` (`V = 8,192, d_u = 256`) for ALL tokens!
      - Per-sequence `O(1)` binding matrix `B in R^{d_u x R}` (`256 x 16 = 4,096` FP32 floats = **`16.0 KB`** state!)
      - Exact causal recurrence at each token `t`:
          1. Match existing role of input token `x_t`: `g_t = B_{t-1}^T u(x_t) in R^R`
          2. Project `[h_t, g_t]` -> write role `r_t in S^{R-1}`, write gate `b_t in (0, 1)`,
             read role query `q_b,t in S^{R-1}`, copy gate `c_t >= 0`
          3. Delta-rule role-filler write (with optional `hard_sigma_mask` ONLY in Arm C ceiling!):
             `B_t = B_{t-1} (I - b_t r_t r_t^T) + b_t u(x_t) r_t^T`
          4. Full-vocab copy logits across ALL `V = 8,192` tokens (ZERO `Sigma` mask in Arm B!):
             `logits_t = logits_backbone_t + c_t * (U @ (B_t @ q_b,t))`
    Training regularization (Arm B): stochastic symbol-slot embedding dropout (`sym_embed_drop_p`) drops
    token embeddings on variable slots during training so the backbone learns to read/write arbitrary unseen
    symbols through `B` while preserving FULL pretrained/semantic embeddings at inference!
    """

    def __init__(
        self,
        backbone: SpinorV4LM,
        d_u: int = 256,
        n_roles: int = 16,
        hard_sigma_token_ids: Optional[List[int]] = None,
        vocab_strings: Optional[List[str]] = None,
        code_seed: int = 15363,
    ):
        super().__init__()
        self.backbone = backbone
        self.vocab_size = backbone.vocab_size
        self.d_model = backbone.d_model
        self.d_u = int(d_u)
        self.n_roles = int(n_roles)
        self.state_bytes = int(d_u * n_roles * 4)  # 256 * 16 * 4 = 16,384 bytes = 16 KB!

        # Fixed unit-norm random vocabulary codes U in R^{V x 256} for ALL V = 8,192 tokens (ZERO Sigma mask!).
        # When `vocab_strings` is provided, tokens differing only by BPE leading whitespace (e.g. `"X"` vs `" X"`)
        # share the same 224D lexical code (dot = +0.84 vs +/-0.06 noise) + 32D space indicator, still 100% full-vocab!
        gen = torch.Generator(device="cpu").manual_seed(code_seed)
        if vocab_strings is not None and len(vocab_strings) == self.vocab_size and self.d_u >= 64:
            d_lex = self.d_u - 32
            d_sp = 32
            lex_cache: Dict[str, torch.Tensor] = {}
            sp_vec = F.normalize(torch.randn(d_sp, generator=gen, dtype=torch.float32), dim=0)
            rows_u = []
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
            U = torch.stack(rows_u, dim=0)
        else:
            U = F.normalize(torch.randn((self.vocab_size, self.d_u), generator=gen, dtype=torch.float32), dim=-1)
        self.register_buffer("U_codes", U)

        # Optional Arm C ceiling: explicit hard Sigma token mask (None for Arm B Full-Vocab!)
        if hard_sigma_token_ids is not None:
            sm = torch.zeros(self.vocab_size, dtype=torch.float32)
            for tid in hard_sigma_token_ids:
                if 0 <= int(tid) < self.vocab_size:
                    sm[int(tid)] = 1.0
            self.register_buffer("hard_sigma_mask", sm)
        else:
            self.hard_sigma_mask = None

        # Shared prototype anchor `e(x) = e_sym + delta_embed(x)` (Cloud Exp 36A verified fix!):
        # Unseen OOD symbols start at `delta_embed ~ 0` -> automatically land on `e_sym` with ZERO Sigma mask!
        self.e_sym = nn.Parameter(torch.randn(self.d_model) * 0.15)
        with torch.no_grad():
            nn.init.normal_(self.backbone.embed.weight, std=0.015)

        # Mid-network role-writer + match injector (into upper L/2 layers!) + top-network role-reader
        self.mid_norm = RMSNorm(self.d_model)
        self.top_norm = RMSNorm(self.d_model)
        self.write_proj = nn.Linear(self.d_model + self.n_roles, self.n_roles + 1, bias=True)
        self.read_proj = nn.Linear(self.d_model + self.n_roles, self.n_roles + 1, bias=True)
        self.match_inject = nn.Linear(self.n_roles, self.d_model, bias=False)

        with torch.no_grad():
            nn.init.normal_(self.write_proj.weight, std=0.02)
            nn.init.zeros_(self.write_proj.bias)
            self.write_proj.bias[-1].fill_(-1.0)
            nn.init.normal_(self.read_proj.weight, std=0.02)
            nn.init.zeros_(self.read_proj.bias)
            self.read_proj.bias[-1].fill_(-1.0)
            nn.init.normal_(self.match_inject.weight, std=0.03)

    def forward(
        self,
        tokens: torch.Tensor,
        K_top: int = 1,
        sym_drop_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        B, T = tokens.shape
        device = tokens.device
        bb = self.backbone
        n_layers = bb.n_layers
        mid_idx = max(1, n_layers // 2)

        # 1. Shared Prototype Anchor `e(x) = e_sym + delta_embed(x)`
        delta = bb.embed(tokens)
        if self.hard_sigma_mask is not None:
            # Arm C ceiling: hard-zero delta on all Sigma tokens at both train & inference
            is_sig = (F.embedding(tokens, self.hard_sigma_mask.unsqueeze(-1)) > 0.5)
            delta = torch.where(is_sig, torch.zeros_like(delta), delta)
        elif self.training and sym_drop_mask is not None:
            # Arm B Full-Vocab: stochastic variable-slot dropout zeros `delta` during training ONLY!
            drop = (sym_drop_mask.unsqueeze(-1) > 0.5)
            delta = torch.where(drop, torch.zeros_like(delta), delta)
        h_emb = self.e_sym.view(1, 1, -1).to(delta.dtype) + delta

        h_emb_3 = h_emb.reshape(B, T, bb.n_heads, 3)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            s0 = normalize_s2(h_emb_3.float())

        # 2. Lower half of Spinor v4 parses syntactic/structural slots
        s = s0
        p = torch.ones((B, T, bb.n_heads, 1), device=device, dtype=torch.float32)
        m = s0
        for idx in range(mid_idx):
            h_anc = s0 if idx == 0 else s
            s, p, m = bb.blocks[idx](s, p, m, h_anc, s0, wy_mode=bb.wy_mode)
        h_mid = self.mid_norm(m.reshape(B, T, self.d_model)).float()

        # 3. Exact O(1) causal Role-Filler Binding Memory scan (16 KB state: B in R^{256 x 16})
        with torch.amp.autocast(device_type=device.type, enabled=False):
            u_seq = F.embedding(tokens, self.U_codes)  # [B, T, d_u]
            sig_m = F.embedding(tokens, self.hard_sigma_mask.unsqueeze(-1)).squeeze(-1) if self.hard_sigma_mask is not None else None

            B_mat = torch.zeros((B, self.d_u, self.n_roles), device=device, dtype=torch.float32)
            B_hist_list: List[torch.Tensor] = []
            g_match_list: List[torch.Tensor] = []

            for t in range(T):
                u_t = u_seq[:, t, :]
                g_t = torch.bmm(B_mat.transpose(1, 2), u_t.unsqueeze(-1)).squeeze(-1)  # [B, R]
                g_match_list.append(g_t)
                inp_w = torch.cat([h_mid[:, t, :], g_t], dim=-1)
                w_out = self.write_proj(inp_w)
                r_t = F.normalize(w_out[:, : self.n_roles], dim=-1, eps=1e-6)
                b_t = torch.sigmoid(w_out[:, self.n_roles])
                if sig_m is not None:
                    b_t = b_t * sig_m[:, t]
                Br = torch.bmm(B_mat, r_t.unsqueeze(-1)).squeeze(-1)
                B_mat = B_mat + torch.bmm((b_t.unsqueeze(-1) * (u_t - Br)).unsqueeze(-1), r_t.unsqueeze(1))
                B_hist_list.append(B_mat)

            g_match_seq = torch.stack(g_match_list, dim=1)  # [B, T, R]
            B_hist = torch.stack(B_hist_list, dim=1)        # [B, T, d_u, R]

            # Inject matched role identities `g_t` into spinor state entering upper half of Spinor v4!
            role_field = self.match_inject(g_match_seq).reshape(B, T, bb.n_heads, 3)
            s = normalize_s2(s + 0.5 * torch.tanh(role_field))
            m = p * s

        # 4. Upper half of Spinor v4 reasons over role-invariant states (with optional K_top loop)
        n_stem_top = n_layers - bb.n_loop_blocks
        for idx in range(mid_idx, max(mid_idx, n_stem_top)):
            s, p, m = bb.blocks[idx](s, p, m, s, s0, wy_mode=bb.wy_mode)
        loop_start = max(mid_idx, n_stem_top)
        h_anc_loop = s
        for _tick in range(max(1, int(K_top))):
            for idx in range(loop_start, n_layers):
                ha = h_anc_loop if idx == loop_start else s
                s, p, m = bb.blocks[idx](s, p, m, ha, s0, wy_mode=bb.wy_mode)

        # 5. Top readout + Full-Vocab O(1) copy logits: logits_base + c_t * (U @ (B_t @ q_b,t))
        logits_base = bb._readout_from_m(m).float()
        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_top = self.top_norm(m.reshape(B, T, self.d_model)).float()
            rd_out = self.read_proj(torch.cat([h_top, g_match_seq], dim=-1))
            q_seq = F.normalize(rd_out[..., : self.n_roles], dim=-1, eps=1e-6)
            c_seq = F.softplus(rd_out[..., self.n_roles]) * 6.0
            v_ret_seq = torch.einsum("btur,btr->btu", B_hist, q_seq)
            copy_logits = torch.matmul(v_ret_seq, self.U_codes.t()) * c_seq.unsqueeze(-1)
            if self.hard_sigma_mask is not None:
                sm = self.hard_sigma_mask.view(1, 1, -1)
                sym_base = torch.matmul(h_top, self.e_sym.float()).unsqueeze(-1)
                logits = torch.where(sm > 0.5, sym_base + copy_logits, logits_base)
            else:
                logits = logits_base + copy_logits

        return {"logits": logits, "copy_gate_mean": float(c_seq.mean().item())}


if __name__ == "__main__":
    print("=== Spinor v4 & Hostile Flat Control Parameter-Parity Check (V = 8,192) ===")
    for mid in [
        "M0_v32_locked",
        "M1_v4_sl2c_gibbs",
        "M1b_v4_exact_rho",
        "M2_v4_tied_hopfield",
        "M3_v4_dp2_deep_thin",
        "M3b_v4_dp2_swiglu",
        "M5_flat_gated_deltanet",
    ]:
        mdl = build_phase2_model(mid, vocab_size=8192)
        np_tot, _ = count_params(mdl)
        print(f"  {mid:24s}: {np_tot:10,d} params ({np_tot / 1e6:.3f}M)")
