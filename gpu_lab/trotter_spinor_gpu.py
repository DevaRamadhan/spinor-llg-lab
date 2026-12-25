"""
Round 5 Track 5A — Triton-Fused `TrotterSpinor-28M` (Exact 1.0x FLOP Parity, Zero LayerNorm).

Implements Cloud Phase 5.0's winning `TrotterSpinor 4x1` & `6x1` architecture (`exp14c_trotter_spinor.py`
+ `reports/round5_phase50_results.md` §3) with 100% strict `state_dict` compatibility with Cloud's
`TrotterSpinorModel`:
  1. Keeps v1's exact proven physics:
       - `dt = 0.55`, `h_max = 4.0`
       - Midpoint restoring tether `+ ext_loc * s_half` in local exchange sub-step
       - Signed bounded hyperbolic exchange `tanh(g) * tanh(u)` (half-width `in_fuse`: `3H -> 2*d_ff`!)
       - Bounded 4-tap depthwise `tanh(qkv_conv)` + bounded `tanh(o_gate)`
       - RG timescale-separated Ewald (`lam_min = 0.05` for `T_train = 512`, 0 dropout)
  2. Applies Cloud's surgical Phase 5.0 §3 quant-tightening addition:
       - `bound_field_so3(a_h3, h_spatial_bound=2.0)` directly before `spatial_out` (zero extra params!)
  3. Wires ALL register-resident SM 8.9 Triton kernels:
       - `triton_ewald_scan`, `triton_cluster_delta_scan` (d_k=16, d_v=12), `triton_su2_gauge_scan`,
         `triton_bounded_exchange`, and `triton_cayley_llg_tick` (for BOTH spatial & local Cayley sub-steps!)
  4. Returns `state` (final `(S^2)^H` spinors) and `h_last` (final effective field) when `return_state=True`
     so both `ConvexHashFusionWrapper` (with RMSNorm fix!) and `CarbonBrain v4` Torque/SimHash plug right in!
"""

from __future__ import annotations
import math
import os
import sys
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import (  # noqa: E402
    bound_field_so3,
    cayley_rotate_s2,
    count_params,
    cross3,
    llg_angular_velocity,
    normalize_s2,
)
from gpu_lab.kernels.chunk_delta import chunk_delta_polarizability  # noqa: E402
from gpu_lab.kernels.ewald_scan import chunk_ewald_conv  # noqa: E402
from gpu_lab.kernels.gauge_scan import chunk_su2_gauge_sweep  # noqa: E402
from gpu_lab.models_gpu import AnalyticF0Conv1dGPU  # noqa: E402

try:
    from gpu_lab.kernels.triton_spinor_ops import (
        triton_bounded_exchange,
        triton_cayley_llg_tick,
        triton_cluster_delta_scan,
        triton_ewald_scan,
        triton_su2_gauge_scan,
    )
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


class TrotterGlialFieldGPU(nn.Module):
    """Triton-accelerated Trotter-Strang Glial Medium (strict state_dict parity with Cloud TrotterGlialField)."""

    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta_spinors: int,
        n_gauge: int,
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.05,
        spatial_bound: float = 2.0,
        use_triton: bool = True,
    ):
        super().__init__()
        assert n_ewald + n_delta_spinors + n_gauge == n_heads
        assert n_delta_spinors % cluster_g == 0
        self.n_heads = n_heads
        self.n_ewald = n_ewald
        self.n_delta_spinors = n_delta_spinors
        self.n_gauge = n_gauge
        self.cluster_g = cluster_g
        self.n_clusters = n_delta_spinors // cluster_g
        self.d_v = 3 * cluster_g
        self.d_k = d_k
        self.lam_min = float(lam_min)
        self.spatial_bound = float(spatial_bound)
        self.use_triton = bool(use_triton and _HAS_TRITON)
        d = 3 * n_heads

        # 0-param analytical short stencil
        self.k_short = 4
        self.short_conv = AnalyticF0Conv1dGPU(d)
        self.alpha_short = nn.Parameter(torch.tensor(0.4))

        # 1. RG Timescale-Separated Ewald
        if n_ewald > 0:
            self.ewald_j_proj = nn.Linear(d, 3 * n_ewald, bias=False)
            self.ewald_emit_gate = nn.Linear(d, n_ewald, bias=True)
            nn.init.zeros_(self.ewald_emit_gate.bias)
            init_lam = torch.logspace(math.log10(max(0.01, lam_min * 1.25)), math.log10(2.5), n_ewald)
            self.raw_lambda_fwd = nn.Parameter(torch.log(torch.expm1(init_lam).clamp_min(1e-4)))
            self.alpha_ewald = nn.Parameter(torch.tensor(0.8))
        else:
            self.ewald_j_proj = self.ewald_emit_gate = self.raw_lambda_fwd = self.alpha_ewald = None

        # 2. (S^2)^g Cluster-Delta with 4-tap causal qkv conv + bounded tanh output gate
        if self.n_clusters > 0:
            Nc = self.n_clusters
            qkv_dim = Nc * (2 * d_k + self.d_v)
            self.qkv_proj = nn.Linear(d, qkv_dim, bias=False)
            self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=True)
            self.gate_proj = nn.Linear(d, Nc * 2, bias=True)
            with torch.no_grad():
                self.gate_proj.bias[:Nc].fill_(-0.5)
                self.gate_proj.bias[Nc:].fill_(3.8)
            self.o_gate = nn.Linear(d, n_delta_spinors * 3, bias=True)
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            self.alpha_delta = nn.Parameter(torch.tensor(1.0))
        else:
            self.qkv_proj = self.qkv_conv = self.gate_proj = self.o_gate = self.alpha_delta = None

        # 3. Non-Abelian SU(2) Gauge Holonomy
        if n_gauge > 0:
            self.gauge_proj = nn.Linear(d, 5 * n_gauge, bias=True)
            with torch.no_grad():
                self.gauge_proj.bias.zero_()
                if n_gauge == 1:
                    self.gauge_proj.bias[4 * n_gauge : 5 * n_gauge].fill_(2.5)
                else:
                    self.gauge_proj.bias[4 * n_gauge : 5 * n_gauge] = torch.linspace(-0.5, 3.0, n_gauge)
            self.gauge_j_proj = nn.Linear(d, 3 * n_gauge, bias=False)
            self.a_init = nn.Parameter(torch.randn(1, 1, n_gauge, 3) * 0.5)
            self.alpha_gauge = nn.Parameter(torch.tensor(0.8))
        else:
            self.gauge_proj = self.gauge_j_proj = self.a_init = self.alpha_gauge = None

        # Cross-head spatial output mixer
        self.spatial_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.spatial_out.weight, std=0.05)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_flat = s.reshape(B, T, 3 * H)
        x_c = F.pad(s_flat.transpose(1, 2), (self.k_short - 1, 0))
        short_flat = self.short_conv(x_c).transpose(1, 2)
        short = short_flat.reshape(B, T, H, 3)

        use_tri = self.use_triton and _HAS_TRITON and s.is_cuda
        parts = []

        if self.n_ewald > 0:
            gate = torch.sigmoid(self.ewald_emit_gate(s_flat)).unsqueeze(-1)
            j_e = self.ewald_j_proj(s_flat).reshape(B, T, self.n_ewald, 3) * gate
            lam = F.softplus(self.raw_lambda_fwd.float()).clamp(self.lam_min, 5.0)
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                ew = triton_ewald_scan(j_e.float(), lam, reverse=False) if use_tri else chunk_ewald_conv(j_e.float(), lam, reverse=False, chunk_size=64)
            parts.append((self.alpha_ewald.float() * ew).to(short.dtype))

        if self.n_clusters > 0:
            Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
            qkv = self.qkv_proj(s_flat).transpose(1, 2)
            qkv = torch.tanh(self.qkv_conv(F.pad(qkv, (3, 0))).transpose(1, 2))
            q_raw, k_raw, v_raw = torch.split(qkv, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            q = F.normalize(q_raw.reshape(B, T, Nc, dk).float(), dim=-1, eps=1e-6)
            k = F.normalize(k_raw.reshape(B, T, Nc, dk).float(), dim=-1, eps=1e-6)
            v = normalize_s2(v_raw.reshape(B, T, Nc, self.cluster_g, 3).float()).reshape(B, T, Nc, dv)
            gates = self.gate_proj(s_flat).float()
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                if use_tri and dk <= 32 and dv <= 16:
                    mem = triton_cluster_delta_scan(q, k, v, beta, gamma)
                else:
                    mem = chunk_delta_polarizability(q, k, v, beta, gamma, chunk_size=32, variant="spinor_exact")
            og = torch.tanh(self.o_gate(s_flat).float())
            mem_gated = (mem.reshape(B, T, self.n_delta_spinors * 3) * og).to(short.dtype)
            parts.append(self.alpha_delta.to(short.dtype) * mem_gated.reshape(B, T, self.n_delta_spinors, 3))

        if self.n_gauge > 0:
            Hg = self.n_gauge
            p = self.gauge_proj(s_flat).float()
            omega = 3.0 * torch.tanh(p[..., : 3 * Hg].reshape(B, T, Hg, 3))
            emit = torch.sigmoid(p[..., 3 * Hg : 4 * Hg]).unsqueeze(-1)
            decay = torch.sigmoid(p[..., 4 * Hg : 5 * Hg]).unsqueeze(-1)
            j_g = normalize_s2(self.gauge_j_proj(s_flat).reshape(B, T, Hg, 3).float()) * emit
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_vac = normalize_s2(self.a_init.float())
                g_out = triton_su2_gauge_scan(j_g, omega, decay, a_vac, reverse=False) if use_tri else chunk_su2_gauge_sweep(j_g, omega, decay, a_vac, reverse=False, chunk_size=16)
            parts.append((self.alpha_gauge.float() * g_out).to(short.dtype))

        a_h3 = self.alpha_short.to(short.dtype) * short + torch.cat(parts, dim=2)
        if self.spatial_bound > 0.0:
            # Cloud Phase 5.0 §3 surgical quant-tightening addition before spatial_out!
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_h3 = bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)
        return self.spatial_out(a_h3.reshape(B, T, 3 * H)).reshape(B, T, H, 3)


class TrotterSpinorBlockGPU(nn.Module):
    """Trotter-Strang Split-Operator Block on (S^2)^H: Spatial Cayley -> Local Exchange Cayley."""

    def __init__(
        self,
        n_heads: int,
        d_ff: int,
        layer_split: Tuple[int, int, int],
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.05,
        dt: float = 0.55,
        h_max: float = 4.0,
        spatial_bound: float = 2.0,
        use_triton: bool = True,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.dt = float(dt)
        self.h_max = float(h_max)
        self.use_triton = bool(use_triton and _HAS_TRITON)
        ne, nd, ng = layer_split

        self.glial = TrotterGlialFieldGPU(
            n_heads, ne, nd, ng, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min,
            spatial_bound=spatial_bound, use_triton=use_triton,
        )
        self.raw_alpha_sp = nn.Parameter(torch.full((n_heads,), 0.6))
        self.ext_sp = nn.Parameter(torch.tensor(0.4))

        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        self.raw_alpha_loc = nn.Parameter(torch.full((n_heads,), 0.6))
        self.ext_loc = nn.Parameter(torch.tensor(0.4))

    def _cayley_overdamped_ref(self, s: torch.Tensor, h_raw: torch.Tensor, raw_alpha: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            s_f = s.float()
            h = bound_field_so3(h_raw.float(), self.h_max)
            alpha = F.softplus(raw_alpha.float()).clamp(0.05, 4.0)[None, None, :, None]
            gamma = torch.zeros_like(alpha)
            om0 = llg_angular_velocity(s_f, h, gamma, alpha, torque_gated=False)
            s_mid = cayley_rotate_s2(s_f, om0, dt=0.5 * self.dt)
            om_mid = llg_angular_velocity(s_mid, h, gamma, alpha, torque_gated=False)
            return cayley_rotate_s2(s_f, om_mid, dt=self.dt), h

    def step_tick(self, s: torch.Tensor, h_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        use_tri = self.use_triton and _HAS_TRITON and s.is_cuda

        # Sub-step 1: Spatial Glial Transport on (S^2)^H
        a_sp = self.glial(s)
        if use_tri:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_sp_alpha = F.softplus(self.raw_alpha_sp.float()).clamp(0.05, 4.0)
                zeros = torch.zeros_like(a_sp_alpha)
                s_half, _ = triton_cayley_llg_tick(
                    s.float(), a_sp, None, h_anchor, self.ext_sp, a_sp_alpha, zeros,
                    dt=self.dt, h_max=self.h_max, torque_gated=False,
                )
        else:
            s_half, _ = self._cayley_overdamped_ref(s, a_sp + self.ext_sp * h_anchor, self.raw_alpha_sp)

        # Sub-step 2: Local Bounded Exchange on ALREADY-MIXED s_half in (S^2)^H (3H width!)
        ug = self.in_fuse(s_half.reshape(B, T, 3 * H).to(a_sp.dtype))
        if use_tri:
            nl = triton_bounded_exchange(ug)
            h_nl = self.out_field(nl).reshape(B, T, H, 3)
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_loc_alpha = F.softplus(self.raw_alpha_loc.float()).clamp(0.05, 4.0)
                zeros = torch.zeros_like(a_loc_alpha)
                s_next, h_loc = triton_cayley_llg_tick(
                    s_half, h_nl, None, s_half, self.ext_loc, a_loc_alpha, zeros,
                    dt=self.dt, h_max=self.h_max, torque_gated=False,
                )
        else:
            u, g = ug.chunk(2, dim=-1)
            h_nl = self.out_field(torch.tanh(g) * torch.tanh(u)).reshape(B, T, H, 3)
            s_next, h_loc = self._cayley_overdamped_ref(s_half, h_nl + self.ext_loc * s_half, self.raw_alpha_loc)

        return s_next, h_loc


class TrotterSpinorGPU(nn.Module):
    """Triton-Fused Stacked Trotter-Strang Spinor-LLG (100% strict state_dict parity with Cloud TrotterSpinorModel)."""

    def __init__(
        self,
        vocab_size: int = 256,
        num_classes: int = 256,
        n_heads: int = 288,
        d_ff: int = 1244,
        layer_splits: Optional[List[Tuple[int, int, int]]] = None,
        K_per_layer: int = 1,
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.05,
        dt: float = 0.55,
        h_max: float = 4.0,
        spatial_bound: float = 2.0,
        use_triton: bool = True,
    ):
        super().__init__()
        if layer_splits is None:
            layer_splits = [(64, 224, 0), (64, 224, 0), (48, 192, 48), (64, 224, 0)]
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.d_ff = d_ff
        self.layer_splits = list(layer_splits)
        self.n_layers = len(layer_splits)
        self.K_per_layer = K_per_layer
        self.K = K_per_layer
        self.spatial_bound = float(spatial_bound)
        self.use_triton = bool(use_triton and _HAS_TRITON)
        self.looped = (K_per_layer > 1)

        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.6)
        self.blocks = nn.ModuleList([
            TrotterSpinorBlockGPU(
                n_heads, d_ff, sp, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min,
                dt=dt, h_max=h_max, spatial_bound=spatial_bound, use_triton=use_triton,
            )
            for sp in layer_splits
        ])
        self.readout = nn.Linear(self.d_model, num_classes)
        self.delta_state_floats = sum((nd // cluster_g) * d_k * (3 * cluster_g) for _, nd, _ in layer_splits)

    def enable_triton(self, enabled: bool = True) -> "TrotterSpinorGPU":
        flag = bool(enabled and _HAS_TRITON)
        self.use_triton = flag
        for mod in self.modules():
            if mod is not self and hasattr(mod, "use_triton"):
                mod.use_triton = flag
        return self

    def forward(
        self,
        tokens: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        # Ignore K=4 passed by legacy eval loops when model is stacked K_per_layer=1 unless explicit override
        kt = self.K_per_layer if (K is None or (self.K_per_layer == 1 and K == 4)) else K
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s = normalize_s2(h_emb.float())
            rho_sum = torch.tensor(0.0, device=s.device, dtype=torch.float32)

        h_last = h_emb.float()
        for idx, blk in enumerate(self.blocks):
            h_anc = h_emb if idx == 0 else s
            for _ in range(kt):
                s, h_last = blk.step_tick(s, h_anc)
            with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
                rho_sum = rho_sum + (cross3(s.float(), h_last.float()) ** 2).mean()

        s_flat = s.reshape(B, T, self.d_model)
        logits = self.readout(s_flat)
        res: Dict[str, torch.Tensor] = {
            "logits": logits,
            "rho_term": rho_sum / float(self.n_layers),
        }
        if return_state:
            res["state"] = s
            res["state_flat"] = s_flat
            res["h_last"] = h_last
            res["h_ext"] = h_emb
        return res


# Exact 28.00M Parameter-Parity TrotterSpinor Presets (< 0.01% spread vs Track 4B 28.00M baselines!)
ROUND5_TROTTER_28M_PRESET = {
    # L=4 x K=1 (exact Cloud 4x1 proportional split: 20% Ewald / 75% Cluster-Delta / 5% total Gauge)
    "trotter_4x1_28m": dict(
        n_heads=288, d_ff=1208,
        layer_splits=[(64, 224, 0), (64, 224, 0), (48, 192, 48), (64, 224, 0)],
        K_per_layer=1, cluster_g=4, d_k=16, lam_min=0.05, dt=0.55, h_max=4.0, spatial_bound=2.0,
    ),
    # L=6 x K=1 (deeper 12-substep stacked TrotterSpinor testing depth scaling at identical 1.0x FLOPs!)
    "trotter_6x1_28m": dict(
        n_heads=240, d_ff=910,
        layer_splits=[
            (48, 192, 0), (48, 192, 0), (32, 160, 48),
            (48, 192, 0), (32, 160, 48), (48, 192, 0),
        ],
        K_per_layer=1, cluster_g=4, d_k=16, lam_min=0.05, dt=0.55, h_max=4.0, spatial_bound=2.0,
    ),
}


def build_trotter_28m(name: str, use_triton: bool = True) -> TrotterSpinorGPU:
    cfg = dict(ROUND5_TROTTER_28M_PRESET[name])
    return TrotterSpinorGPU(vocab_size=256, num_classes=256, use_triton=use_triton, **cfg)
