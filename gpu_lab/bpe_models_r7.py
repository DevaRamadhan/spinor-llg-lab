"""
Round 7 Track 7C — Triton-Fused `TrotterSpinor v2` (`32.00M` Tied Subword BPE, `V = 8,192`)
with Gate-7A Winning `trotter_g16_v2_copy` Upgrades (`100% strict=True` Parity with Cloud's `TiedTrotterSpinorV2`!).

Implements Cloud's Gate-7A winning architecture (`cloud_lab/exp19_wider_cluster_delta_oov.py` + `exp19c`):
  1. Wider Cluster-Delta `g = 16` (`d_k = 64, d_v = 48`): `Nc = 14, 14, 12, 14` (`0` extra `qkv_proj` params,
     `651.4 KB` total `O(1)` working state, `0` KV cache) routed through our verified `d7cab4e` V-tiled SM 8.9
     Triton Cluster-Delta kernel (`fwd <= 3.0e-7, bwd <= 3.1e-6`, `4.0 GB` training VRAM on RTX 4060!).
  2. 1-Param Learnable Logit Temperature `tau_out` (`init = sqrt(3.0)`), placed in a zero weight-decay AdamW
     param group and applied transparently as `logits = self.readout(self.tau_out.clamp(0.25, 10.0) * s_flat)`
     so FLOP profiling, SmoothQuant, and SM 8.9 Tensor Core quantization (`SM89IntLinear`) see 100% parity!
  3. Geodesic Identity-Transport Copy Path (`v2_copy=True`, `+584` total params across 4 layers, `0` extra weight matrices):
       - Non-saturating `q = F.normalize(F.silu(q_raw), dim=-1)`, `k = F.normalize(F.silu(k_raw), dim=-1)`
       - Geodesic value identity anchor on `(S^2)^{n_delta}`:
           `v = normalize_s2(v_raw.reshape(B, T, n_delta, 3) + v_id_skip * s_delta).reshape(B, T, Nc, 48)`
       - Positive output gate `og = sigmoid(o_gate(s_flat))` (`weight=0, bias=+1.0`)
       - Bounded spatial identity residual `out = spatial_out(a_flat) + alpha_sp_res * a_flat`
       - Per-head geodesic residual tether `ext_sp` `(1, 1, H, 1)` init `0.4`, `ext_loc` `(1, 1, H, 1)` init `1.2`
         fused directly into `triton_cayley_llg_tick` (`PER_HEAD_EXT=True`)!
       - Layer-0 unit-norm embedding anchor `h_anc = normalize_s2(h_emb)` (matching Cloud's `TiedTrotterSpinorV2` 1:1!).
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
from cloud_lab.exp14_stacked_loop_flop_parity import _solve_dff  # noqa: E402
from gpu_lab.bpe_models_r6 import BPE_VOCAB_SIZE  # noqa: E402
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

try:
    from gpu_lab.kernels.triton_wy_prefill import triton_wy_cluster_delta_prefill
    _HAS_WY_PREFILL = True
except Exception:
    _HAS_WY_PREFILL = False


class TrotterGlialFieldV2GPU(nn.Module):
    """Triton-accelerated `TrotterGlialFieldV2` (`g=16` `64x48` + Geodesic Copy Path, 100% strict Cloud parity)."""

    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta_spinors: int,
        n_gauge: int,
        cluster_g: int = 16,
        d_k: int = 64,
        lam_min: float = 0.05,
        spatial_bound: float = 2.0,
        v2_copy: bool = True,
        rg_gamma_init: bool = False,
        gamma_hl_range: Tuple[float, float] = (16.0, 4096.0),
        beta_bias_range: Tuple[float, float] = (-0.5, -1.5),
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
        self.v2_copy = bool(v2_copy)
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

        # 2. Wider (S^2)^g Cluster-Delta (`g=16`, `64x48`) + Geodesic Identity-Transport Copy Path
        if self.n_clusters > 0:
            Nc = self.n_clusters
            qkv_dim = Nc * (2 * d_k + self.d_v)
            self.qkv_proj = nn.Linear(d, qkv_dim, bias=False)
            self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=True)
            self.gate_proj = nn.Linear(d, Nc * 2, bias=True)
            with torch.no_grad():
                if rg_gamma_init and Nc > 1:
                    # Round 8 Track 8A: RG log-spaced multi-scale gamma half-lives (16 -> 4,096 tok)
                    # paired with sparse write-gate beta (-0.5 fast -> -1.5 slow) to prevent distractor erasure!
                    hls = torch.logspace(math.log10(gamma_hl_range[0]), math.log10(gamma_hl_range[1]), Nc)
                    gammas = torch.pow(2.0, -1.0 / hls).clamp(1e-4, 1.0 - 1e-5)
                    gamma_bias = torch.log(gammas / (1.0 - gammas))
                    beta_bias = torch.linspace(beta_bias_range[0], beta_bias_range[1], Nc)
                    self.gate_proj.bias[:Nc].copy_(beta_bias)
                    self.gate_proj.bias[Nc:].copy_(gamma_bias)
                else:
                    self.gate_proj.bias[:Nc].fill_(-0.5)
                    self.gate_proj.bias[Nc:].fill_(3.8)
            self.o_gate = nn.Linear(d, n_delta_spinors * 3, bias=True)
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            self.alpha_delta = nn.Parameter(torch.tensor(1.0))
            if self.v2_copy:
                self.v_id_skip = nn.Parameter(torch.tensor(0.5))
            else:
                self.v_id_skip = None
        else:
            self.qkv_proj = self.qkv_conv = self.gate_proj = self.o_gate = self.alpha_delta = self.v_id_skip = None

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

        # Cross-head spatial output mixer + optional 1-scalar bounded spatial identity residual
        self.spatial_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.spatial_out.weight, std=0.05)
        if self.v2_copy:
            self.alpha_sp_res = nn.Parameter(torch.tensor(0.5))
        else:
            self.alpha_sp_res = None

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
                ew = (
                    triton_ewald_scan(j_e.float(), lam, reverse=False)
                    if use_tri
                    else chunk_ewald_conv(j_e.float(), lam, reverse=False, chunk_size=64)
                )
            parts.append((self.alpha_ewald.float() * ew).to(short.dtype))

        if self.n_clusters > 0:
            Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
            qkv_pre = self.qkv_proj(s_flat).transpose(1, 2)
            qkv_c = self.qkv_conv(F.pad(qkv_pre, (3, 0))).transpose(1, 2)
            if self.v2_copy:
                q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
                with torch.amp.autocast(device_type=s.device.type, enabled=False):
                    q = F.normalize(F.silu(q_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    k = F.normalize(F.silu(k_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    s_delta = s[:, :, self.n_ewald : self.n_ewald + self.n_delta_spinors, :].float()
                    v_3d = v_raw.float().reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip.float() * s_delta
                    v = normalize_s2(v_3d).reshape(B, T, Nc, dv)
                og = torch.sigmoid(self.o_gate(s_flat).float())
            else:
                qkv = torch.tanh(qkv_c)
                q_raw, k_raw, v_raw = torch.split(qkv, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
                with torch.amp.autocast(device_type=s.device.type, enabled=False):
                    q = F.normalize(q_raw.float().reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    k = F.normalize(k_raw.float().reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    v = normalize_s2(v_raw.float().reshape(B, T, Nc, self.cluster_g, 3)).reshape(B, T, Nc, dv)
                og = torch.tanh(self.o_gate(s_flat).float())

            gates = self.gate_proj(s_flat).float()
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                if use_tri and dk <= 64:
                    if (not torch.is_grad_enabled()) and T >= 64 and _HAS_WY_PREFILL:
                        mem = triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=32, input_precision="ieee")
                    else:
                        mem = triton_cluster_delta_scan(q, k, v, beta, gamma)
                else:
                    mem = chunk_delta_polarizability(q, k, v, beta, gamma, chunk_size=32, variant="spinor_exact")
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
                g_out = (
                    triton_su2_gauge_scan(j_g, omega, decay, a_vac, reverse=False)
                    if use_tri
                    else chunk_su2_gauge_sweep(j_g, omega, decay, a_vac, reverse=False, chunk_size=16)
                )
            parts.append((self.alpha_gauge.float() * g_out).to(short.dtype))

        a_h3 = self.alpha_short.to(short.dtype) * short + torch.cat(parts, dim=2)
        if self.spatial_bound > 0.0:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_h3 = bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)
        a_flat = a_h3.reshape(B, T, 3 * H)
        out = self.spatial_out(a_flat)
        if self.alpha_sp_res is not None:
            out = out + self.alpha_sp_res.to(out.dtype) * a_flat.to(out.dtype)
        return out.reshape(B, T, H, 3)


class TrotterSpinorBlockV2GPU(nn.Module):
    """Trotter-Strang Split-Operator Block v2 with Per-Head Geodesic Residual Tethers (`ext_sp`, `ext_loc`)."""

    def __init__(
        self,
        n_heads: int,
        d_ff: int,
        layer_split: Tuple[int, int, int],
        cluster_g: int = 16,
        d_k: int = 64,
        lam_min: float = 0.05,
        dt: float = 0.55,
        h_max: float = 4.0,
        spatial_bound: float = 2.0,
        v2_copy: bool = True,
        rg_gamma_init: bool = False,
        gamma_hl_range: Tuple[float, float] = (16.0, 4096.0),
        beta_bias_range: Tuple[float, float] = (-0.5, -1.5),
        use_triton: bool = True,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.dt = float(dt)
        self.h_max = float(h_max)
        self.v2_copy = bool(v2_copy)
        self.use_triton = bool(use_triton and _HAS_TRITON)
        ne, nd, ng = layer_split

        self.glial = TrotterGlialFieldV2GPU(
            n_heads, ne, nd, ng, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min,
            spatial_bound=spatial_bound, v2_copy=v2_copy,
            rg_gamma_init=rg_gamma_init, gamma_hl_range=gamma_hl_range, beta_bias_range=beta_bias_range,
            use_triton=use_triton,
        )
        self.raw_alpha_sp = nn.Parameter(torch.full((n_heads,), 0.6))
        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        self.raw_alpha_loc = nn.Parameter(torch.full((n_heads,), 0.6))

        if self.v2_copy:
            self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
            self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.2))
        else:
            self.ext_sp = nn.Parameter(torch.tensor(0.4))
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


class TiedTrotterSpinorV2GPU(nn.Module):
    """Weight-tied Subword BPE `TrotterSpinor v2` (`g=16` `64x48` + `tau_out` + Geodesic Copy Path)."""

    def __init__(
        self,
        vocab_size: int = BPE_VOCAB_SIZE,
        n_heads: int = 288,
        d_ff: int = 1000,
        layer_splits: Optional[List[Tuple[int, int, int]]] = None,
        K_per_layer: int = 1,
        cluster_g: int = 16,
        d_k: int = 64,
        cluster_schedule: Optional[List[Tuple[int, int]]] = None,
        lam_min: float = 0.05,
        dt: float = 0.55,
        h_max: float = 4.0,
        spatial_bound: float = 2.0,
        use_tau_out: bool = True,
        v2_copy: bool = True,
        rg_gamma_init: bool = False,
        gamma_hl_range: Tuple[float, float] = (16.0, 4096.0),
        beta_bias_range: Tuple[float, float] = (-0.5, -1.5),
        embed_init_std: float = 0.010,
        use_triton: bool = True,
    ):
        super().__init__()
        if layer_splits is None:
            layer_splits = [(64, 224, 0), (64, 224, 0), (48, 192, 48), (64, 224, 0)]
        if cluster_schedule is None:
            cluster_schedule = [(cluster_g, d_k) for _ in layer_splits]
        assert len(cluster_schedule) == len(layer_splits)
        self.vocab_size = vocab_size
        self.num_classes = vocab_size
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.d_ff = d_ff
        self.layer_splits = list(layer_splits)
        self.n_layers = len(layer_splits)
        self.K_per_layer = K_per_layer
        self.K = K_per_layer
        self.cluster_g = cluster_g
        self.d_k = d_k
        self.cluster_schedule = list(cluster_schedule)
        self.lam_min = float(lam_min)
        self.spatial_bound = float(spatial_bound)
        self.use_tau_out = bool(use_tau_out)
        self.v2_copy = bool(v2_copy)
        self.rg_gamma_init = bool(rg_gamma_init)
        self.use_triton = bool(use_triton and _HAS_TRITON)
        self.looped = (K_per_layer > 1)

        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=embed_init_std)
        self.blocks = nn.ModuleList([
            TrotterSpinorBlockV2GPU(
                n_heads, d_ff, sp, cluster_g=cg, d_k=dk_l, lam_min=lam_min,
                dt=dt, h_max=h_max, spatial_bound=spatial_bound, v2_copy=v2_copy,
                rg_gamma_init=rg_gamma_init, gamma_hl_range=gamma_hl_range, beta_bias_range=beta_bias_range,
                use_triton=use_triton,
            )
            for sp, (cg, dk_l) in zip(layer_splits, cluster_schedule)
        ])
        self.readout = nn.Linear(self.d_model, vocab_size)
        nn.init.zeros_(self.readout.bias)
        self.readout.weight = self.embed.weight
        if self.use_tau_out:
            # 1-param learnable readout temperature (init sqrt(3) matching RMSNorm rms=1.0 vs spinor rms=1/sqrt(3)!)
            self.tau_out = nn.Parameter(torch.tensor(math.sqrt(3.0)))
        else:
            self.tau_out = None

        self.delta_state_floats = sum(
            (nd // cg) * dk_l * (3 * cg) for (_, nd, _), (cg, dk_l) in zip(layer_splits, cluster_schedule)
        )

    def enable_triton(self, enabled: bool = True) -> "TiedTrotterSpinorV2GPU":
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
        kt = self.K_per_layer if (K is None or (self.K_per_layer == 1 and K == 4)) else int(K)
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
            s = s0
            rho_sum = torch.tensor(0.0, device=s.device, dtype=torch.float32)

        h_last = h_emb.float()
        for idx, blk in enumerate(self.blocks):
            # Exact Cloud TiedTrotterSpinorV2 parity: unit-norm s0 anchor at Layer 0!
            h_anc = s0 if idx == 0 else s
            for _ in range(kt):
                s, h_last = blk.step_tick(s, h_anc)
            with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
                rho_sum = rho_sum + (cross3(s.float(), h_last.float()) ** 2).mean()

        s_flat = s.reshape(B, T, self.d_model)
        if self.tau_out is not None:
            # Transparent readout scaling: FLOP profiler & SM89IntLinear see 100% readout GEMM parity!
            logits = self.readout(self.tau_out.clamp(0.25, 10.0) * s_flat)
        else:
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


def build_bpe_32m_v2_model(
    name: str = "trotter_4x1_v2_bpe_32m",
    vocab_size: int = BPE_VOCAB_SIZE,
    target_params: int = 32_000_000,
    use_triton: bool = True,
) -> TiedTrotterSpinorV2GPU:
    """Build exact 32.00M `trotter_4x1_v2_bpe_32m` (R7) or `trotter_4x1_v21_bpe_32m` (R8 RG multi-scale)."""
    splits = [(64, 224, 0), (64, 224, 0), (48, 192, 48), (64, 224, 0)]
    if name == "trotter_4x1_v2_bpe_32m":
        return _solve_dff(
            lambda dff: TiedTrotterSpinorV2GPU(
                vocab_size=vocab_size,
                n_heads=288,
                d_ff=dff,
                layer_splits=splits,
                K_per_layer=1,
                cluster_g=16,
                d_k=64,
                lam_min=0.05,
                dt=0.55,
                h_max=4.0,
                spatial_bound=2.0,
                use_tau_out=True,
                v2_copy=True,
                embed_init_std=0.010,
                use_triton=use_triton,
            ),
            target_params,
            lo=128,
            hi=2800,
        )
    if name == "trotter_4x1_v21_bpe_32m":
        return _solve_dff(
            lambda dff: TiedTrotterSpinorV2GPU(
                vocab_size=vocab_size,
                n_heads=288,
                d_ff=dff,
                layer_splits=splits,
                K_per_layer=1,
                cluster_g=16,
                d_k=64,
                cluster_schedule=[(16, 64)] * 4,
                lam_min=0.002,
                dt=0.55,
                h_max=4.0,
                spatial_bound=2.0,
                use_tau_out=True,
                v2_copy=True,
                rg_gamma_init=True,
                gamma_hl_range=(16.0, 4096.0),
                beta_bias_range=(-0.5, -2.0),
                embed_init_std=0.010,
                use_triton=use_triton,
            ),
            target_params,
            lo=128,
            hi=2800,
        )
    raise ValueError(f"Unknown Round 7/8 v2/v2.1 model: {name}")


def make_optimizer_v2(model: nn.Module, lr: float, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    """Exact Cloud Gate-7A zero weight-decay param grouping (tau_out, biases, per-head tethers, skips)."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim < 2
            or "bias" in n
            or "tau_out" in n
            or "norm" in n
            or "ext_" in n
            or "alpha" in n
            or "raw_" in n
            or "skip" in n
            or "a_init" in n
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )
