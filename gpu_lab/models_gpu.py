"""
GPU-Accelerated Spinor-LLG, Flat Gated DeltaNet, and FlashAttention Transformer Models.

Key properties:
  1. `SpinorLLGGPU` maintains 100% state_dict key compatibility with `code/models.py:SpinorLLGModel`
     so checkpoints transfer seamlessly between Local PC (RTX 4060) and Cloud CPU diagnostics.
  2. Replaces O(T^2) Ewald matrix with O(T) chunkwise/parallel-scan `chunk_ewald_conv`
     and sequential Delta-Rule loop with exact O(T*C) WY-form `chunk_delta_polarizability`.
  3. Keeps all S^2/SO(3)/SU(2) Cayley & quaternion geometry in fp32 even under bf16 AMP autocast.
  4. Provides fair Sprint-1 flat-R^D modern baselines:
       - `LoopedTransformerGPU`: Pre-RMSNorm + SwiGLU + PyTorch SDPA (FlashAttention) with
         selectable positional scheme (`rope`, `alibi`, `nope`).
       - `FlatGatedDeltaNetGPU`: Flat R^D Pre-RMSNorm + SwiGLU + chunkwise Gated DeltaNet
         (Yang et al. 2024/2025) — the primary rival isolating whether (S^2)^H LLG + SU(2)
         gauge geometry adds real value over modern linear-attention SOTA.
"""

from __future__ import annotations
import math
import os
import sys
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import shared exact primitives from frozen baseline code/models.py
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from models import (  # noqa: E402
    RMSNorm,
    apply_rope,
    bound_field_so3,
    cayley_rotate_s2,
    count_params,
    cross3,
    llg_angular_velocity,
    normalize_s2,
    NonAbelianGaugeGlialField,
)
from gpu_lab.kernels.chunk_delta import chunk_delta_polarizability  # noqa: E402
from gpu_lab.kernels.ewald_scan import chunk_ewald_conv  # noqa: E402
from gpu_lab.kernels.gauge_scan import chunk_su2_gauge_sweep  # noqa: E402
from cloud_lab.s3_spinor_ops import build_analytic_f0_causal_stencil  # noqa: E402

try:
    from gpu_lab.kernels.triton_spinor_ops import (
        triton_bounded_exchange,
        triton_cayley_llg_tick,
        triton_ewald_scan,
        triton_spinor_delta_scan,
        triton_su2_gauge_scan,
    )
    _HAS_TRITON_OPS = True
except Exception:
    _HAS_TRITON_OPS = False


class AnalyticF0Conv1dGPU(nn.Module):
    """0-param analytical English causal shift + finite-difference stencil (exact match to Cloud Exp 8)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("kernel", build_analytic_f0_causal_stencil(d_model))
        self.scale = nn.Parameter(torch.tensor(0.4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale.to(x.dtype) * F.conv1d(x, self.kernel.to(x.dtype), groups=self.d_model)


# =============================================================================
# GPU-Accelerated Glial Operators (Exact state_dict parity with code/models.py)
# =============================================================================

class EwaldGlialFieldGPU(nn.Module):
    """O(T) memory / O(T*C) compute GPU Ewald Glial Field (state_dict-compatible with EwaldGlialField)."""

    def __init__(self, n_heads: int, causal: bool = False, chunk_size: int = 64, use_triton: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.causal = causal
        self.chunk_size = chunk_size
        self.use_triton = bool(use_triton and _HAS_TRITON_OPS)
        d = 3 * n_heads

        self.k_short = 4 if causal else 5
        self.short_conv = nn.Conv1d(d, d, kernel_size=self.k_short, groups=d, bias=False)
        nn.init.normal_(self.short_conv.weight, std=0.15)

        init_rates = torch.logspace(-2.2, 0.2, n_heads)
        init_inv_sp = torch.log(torch.expm1(init_rates).clamp_min(1e-4))
        self.raw_lambda_fwd = nn.Parameter(init_inv_sp.clone())
        if not causal:
            self.raw_lambda_bwd = nn.Parameter(init_inv_sp.clone())

        self.j_proj = nn.Linear(d, d, bias=False)
        self.emit_gate = nn.Linear(d, n_heads, bias=True)
        nn.init.zeros_(self.emit_gate.bias)

        n_branches = 2 if causal else 3
        self.branch_mix = nn.Parameter(torch.full((n_heads, n_branches), 1.0 / n_branches))

    def forward(self, s: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_m = s * mask[:, :, None, None] if mask is not None else s
        s_flat = s_m.reshape(B, T, 3 * H)

        x_c = s_flat.transpose(1, 2)
        if self.causal:
            x_c = F.pad(x_c, (self.k_short - 1, 0))
        else:
            x_c = F.pad(x_c, (self.k_short // 2, self.k_short // 2))
        short = self.short_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)

        gate = torch.sigmoid(self.emit_gate(s_flat)).unsqueeze(-1)
        j = self.j_proj(s_flat).reshape(B, T, H, 3) * gate
        if mask is not None:
            j = j * mask[:, :, None, None]

        lam_fwd = F.softplus(self.raw_lambda_fwd.float()).clamp(1e-3, 5.0)
        if self.use_triton and _HAS_TRITON_OPS and j.is_cuda:
            fwd = triton_ewald_scan(j, lam_fwd, reverse=False).to(short.dtype)
        else:
            fwd = chunk_ewald_conv(j, lam_fwd, reverse=False, chunk_size=self.chunk_size).to(short.dtype)

        if self.causal:
            w = self.branch_mix.to(short.dtype)
            out = w[None, None, :, 0:1] * short + w[None, None, :, 1:2] * fwd
        else:
            lam_bwd = F.softplus(self.raw_lambda_bwd.float()).clamp(1e-3, 5.0)
            if self.use_triton and _HAS_TRITON_OPS and j.is_cuda:
                bwd = triton_ewald_scan(j, lam_bwd, reverse=True).to(short.dtype)
            else:
                bwd = chunk_ewald_conv(j, lam_bwd, reverse=True, chunk_size=self.chunk_size).to(short.dtype)
            w = self.branch_mix.to(short.dtype)
            out = (
                w[None, None, :, 0:1] * short
                + w[None, None, :, 1:2] * fwd
                + w[None, None, :, 2:3] * bwd
            )

        if mask is not None:
            out = out * mask[:, :, None, None]
        return out


class NonAbelianGaugeGlialFieldGPU(NonAbelianGaugeGlialField):
    """2-level chunkwise SU(2) quaternion scan with custom analytical adjoint (state_dict-compatible)."""

    def __init__(self, n_heads: int, causal: bool = False, chunk_size: int = 16, use_triton: bool = False):
        super().__init__(n_heads=n_heads, causal=causal)
        self.gauge_chunk_size = chunk_size
        self.use_triton = bool(use_triton and _HAS_TRITON_OPS)

    def _gauge_sweep(
        self,
        j: torch.Tensor,
        omega: torch.Tensor,
        decay: torch.Tensor,
        reverse: bool = False,
    ) -> torch.Tensor:
        orig_dtype = j.dtype
        with torch.amp.autocast(device_type=j.device.type, enabled=False):
            a_vac = normalize_s2(self.a_init.float())
            if self.use_triton and _HAS_TRITON_OPS and j.is_cuda:
                out = triton_su2_gauge_scan(j.float(), omega.float(), decay.float(), a_vac, reverse=reverse)
            else:
                out = chunk_su2_gauge_sweep(
                    j.float(), omega.float(), decay.float(), a_vac,
                    reverse=reverse, chunk_size=self.gauge_chunk_size,
                )
        return out.to(orig_dtype)


class DeltaPolarizabilityGlialFieldGPU(nn.Module):
    """Exact Chunkwise-Parallel WY-Form Delta-Rule Polarizability Medium (state_dict-compatible)."""

    def __init__(
        self,
        n_heads: int,
        d_k: int = 8,
        causal: bool = True,
        use_gauge: bool = False,
        chunk_size: int = 32,
        use_triton: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        self.causal = causal
        self.use_gauge = use_gauge
        self.chunk_size = chunk_size
        self.use_triton = bool(use_triton and _HAS_TRITON_OPS)
        d = 3 * n_heads

        self.k_short = 4 if causal else 5
        self.short_conv = nn.Conv1d(d, d, kernel_size=self.k_short, groups=d, bias=False)
        nn.init.normal_(self.short_conv.weight, std=0.15)

        self.n_mem_heads = max(4, n_heads // 4)
        self.q_proj = nn.Linear(d, self.n_mem_heads * d_k, bias=False)
        self.k_proj = nn.Linear(d, self.n_mem_heads * d_k, bias=False)
        self.v_proj = nn.Linear(d, self.n_mem_heads * 3, bias=False)
        self.gate_proj = nn.Linear(d, self.n_mem_heads * 2, bias=True)
        with torch.no_grad():
            self.gate_proj.bias[: self.n_mem_heads].fill_(-1.0)
            self.gate_proj.bias[self.n_mem_heads :].fill_(4.5)
        self.mem_out = nn.Linear(self.n_mem_heads * 3, d, bias=False)

        if use_gauge:
            self.gauge = NonAbelianGaugeGlialFieldGPU(n_heads, causal=causal)
        else:
            self.gauge = None

        self.alpha_short = nn.Parameter(torch.tensor(0.5))
        self.alpha_mem = nn.Parameter(torch.tensor(0.8))

    def forward(self, s: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_m = s * mask[:, :, None, None] if mask is not None else s
        s_flat = s_m.reshape(B, T, 3 * H)

        x_c = s_flat.transpose(1, 2)
        if self.causal:
            x_c = F.pad(x_c, (self.k_short - 1, 0))
        else:
            x_c = F.pad(x_c, (self.k_short // 2, self.k_short // 2))
        short_flat = self.short_conv(x_c).transpose(1, 2)
        short = short_flat.reshape(B, T, H, 3)
        dip_flat = s_flat + short_flat

        Hm = self.n_mem_heads
        q = F.normalize(self.q_proj(s_flat).reshape(B, T, Hm, self.d_k).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(dip_flat).reshape(B, T, Hm, self.d_k).float(), dim=-1, eps=1e-6)
        v = normalize_s2(self.v_proj(dip_flat).reshape(B, T, Hm, 3).float())
        gates = self.gate_proj(dip_flat).float()
        beta = torch.sigmoid(gates[..., :Hm])
        gamma = torch.sigmoid(gates[..., Hm:])

        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            if self.use_triton and _HAS_TRITON_OPS and q.is_cuda and self.d_k <= 64:
                mem_r = triton_spinor_delta_scan(q, k, v, beta, gamma)
            else:
                mem_r = chunk_delta_polarizability(
                    q, k, v, beta, gamma, chunk_size=self.chunk_size, variant="spinor_exact"
                )

        mem = mem_r.to(s_flat.dtype).reshape(B, T, Hm * 3)
        mem_field = self.mem_out(mem).reshape(B, T, H, 3)

        out = self.alpha_short * short + self.alpha_mem * mem_field
        if self.gauge is not None:
            out = out + self.gauge(s, mask=mask)
        if mask is not None:
            out = out * mask[:, :, None, None]
        return out


# =============================================================================
# GPU-Accelerated Spinor-LLG Model (100% state_dict compatible with SpinorLLGModel)
# =============================================================================

class SpinorLLGGPU(nn.Module):
    """GPU-ready SU(2) Spinor-LLG + Glial Network with chunkwise WY Delta & O(T) Ewald."""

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
        glial_type: str = "hybrid",
        causal: bool = True,
        buried_mlp: bool = False,
        buried_hidden: int = 256,
        pool_mode: str = "seq",
        d_k_delta: int = 8,
        chunk_size: int = 32,
        ewald_chunk_size: int = 64,
        bounded_exchange: bool = False,
        analytic_f0: bool = False,
        use_triton: bool = False,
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
        self.bounded_exchange = bounded_exchange
        self.analytic_f0 = analytic_f0
        self.use_triton = bool(use_triton and _HAS_TRITON_OPS)
        self.looped = True

        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.5)

        if glial_type == "ewald":
            self.glial = EwaldGlialFieldGPU(n_heads, causal=causal, chunk_size=ewald_chunk_size)
        elif glial_type == "gauge":
            self.glial = NonAbelianGaugeGlialFieldGPU(n_heads, causal=causal)
        elif glial_type == "delta":
            self.glial = DeltaPolarizabilityGlialFieldGPU(
                n_heads, d_k=d_k_delta, causal=causal, use_gauge=False, chunk_size=chunk_size
            )
        elif glial_type == "hybrid":
            self.glial = DeltaPolarizabilityGlialFieldGPU(
                n_heads, d_k=d_k_delta, causal=causal, use_gauge=True, chunk_size=chunk_size
            )
        elif glial_type == "local":
            self.glial = None
            self.k_short = 4 if causal else 5
            self.local_conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=self.k_short, groups=self.d_model, bias=False)
        else:
            raise ValueError(f"Unknown glial_type: {glial_type}")

        if analytic_f0 and self.glial is not None and hasattr(self.glial, "short_conv"):
            # Upgrade B: replace learned 4-tap short_conv with 0-param analytical delta_{t-1}/nabla_1/nabla_2
            self.glial.short_conv = AnalyticF0Conv1dGPU(self.d_model)

        self.in_fuse = nn.Linear(2 * self.d_model, d_ff * 2, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        self.linear_ex = nn.Linear(2 * self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        nn.init.normal_(self.linear_ex.weight, std=0.05)

        self.raw_alpha = nn.Parameter(torch.full((n_heads,), 0.4))
        if use_precession:
            init_g = torch.linspace(0.2, 1.2, n_heads)
            self.raw_gamma = nn.Parameter(init_g)
        else:
            self.register_buffer("raw_gamma", torch.zeros(n_heads))

        self.ext_scale = nn.Parameter(torch.tensor(0.6))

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
        B, T, H, _ = s.shape
        if a_field is None:
            a_field = self._compute_glial(s, mask=mask)
        cat = torch.cat([s.reshape(B, T, 3 * H), a_field.reshape(B, T, 3 * H)], dim=-1)

        u, g = self.in_fuse(cat).chunk(2, dim=-1)
        if self.bounded_exchange:
            # Upgrade A: bounded hyperbolic exchange in [-1, 1] -> kills out_field S_act outlier spike!
            h_nl = self.out_field(torch.tanh(g) * torch.tanh(u))
        else:
            h_nl = self.out_field(F.silu(g) * u)
        h_lin = self.linear_ex(cat)
        h_raw = (h_nl + h_lin).reshape(B, T, H, 3) + self.ext_scale * h_ext

        # Exact SO(3)-equivariant radial saturation in fp32
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            h_bnd = bound_field_so3(h_raw.float(), self.h_max)
            if mask is not None:
                h_bnd = h_bnd * mask[:, :, None, None].float()
        return h_bnd

    def enable_triton(self, enabled: bool = True) -> "SpinorLLGGPU":
        """Toggle register-resident SM 8.9 Triton kernels on this model & all glial submodules."""
        flag = bool(enabled and _HAS_TRITON_OPS)
        self.use_triton = flag
        for mod in self.modules():
            if mod is not self and hasattr(mod, "use_triton"):
                mod.use_triton = flag
        return self

    def step_tick(
        self,
        s: torch.Tensor,
        h_ext: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_triton and _HAS_TRITON_OPS and s.is_cuda and mask is None:
            B, T, H, _ = s.shape
            a_field = self._compute_glial(s, mask=None)
            cat = torch.cat([s.reshape(B, T, 3 * H), a_field.reshape(B, T, 3 * H)], dim=-1)
            ug = self.in_fuse(cat)
            if self.bounded_exchange:
                act = triton_bounded_exchange(ug)
            else:
                u, g = ug.chunk(2, dim=-1)
                act = F.silu(g) * u
            h_nl = self.out_field(act)
            h_lin = self.linear_ex(cat)
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                alpha = F.softplus(self.raw_alpha.float()).clamp(0.05, 4.0)
                gamma = F.softplus(self.raw_gamma.float()).clamp(0.0, 4.0) if self.use_precession else torch.zeros_like(alpha)
                return triton_cayley_llg_tick(
                    s.float(), h_nl, h_lin, h_ext, self.ext_scale, alpha, gamma,
                    dt=self.dt, h_max=self.h_max, torque_gated=self.torque_gated,
                )

        h = self.compute_effective_field(s, h_ext, mask=mask)  # fp32
        # Keep exact Cayley-midpoint S^2 transport strictly in fp32
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            s_f = s.float()
            alpha = F.softplus(self.raw_alpha.float()).clamp(0.05, 4.0)[None, None, :, None]
            if self.use_precession:
                gamma = F.softplus(self.raw_gamma.float()).clamp(0.0, 4.0)[None, None, :, None]
            else:
                gamma = torch.zeros_like(alpha)

            om0 = llg_angular_velocity(s_f, h, gamma, alpha, torque_gated=self.torque_gated)
            s_mid = cayley_rotate_s2(s_f, om0, dt=0.5 * self.dt)
            om_mid = llg_angular_velocity(s_mid, h, gamma, alpha, torque_gated=self.torque_gated)
            s_next = cayley_rotate_s2(s_f, om_mid, dt=self.dt)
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

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            s = normalize_s2(h_ext.float())
            if init_perturb is not None:
                s = normalize_s2(s + init_perturb.float())

        s_prev = s
        h_last = h_ext.float()
        for i in range(n_ticks):
            if i == n_ticks - 1:
                s_prev = s
            s, h_last = self.step_tick(s, h_ext, mask=mask)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            torque_vec = cross3(s.float(), h_last.float())
            if mask is not None:
                m = mask[:, :, None, None].float()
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
# Fair Modern Baseline #1: FlashAttention Looped Transformer (RoPE / ALiBi / NoPE)
# =============================================================================

def _build_alibi_slopes(n_heads: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Standard Press et al. (ICLR 2022) ALiBi geometric head slopes."""
    def _pow2_slopes(n: int):
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
        return [start * (start ** i) for i in range(n)]

    if (n_heads & (n_heads - 1)) == 0:
        slopes = _pow2_slopes(n_heads)
    else:
        closest = 2 ** math.floor(math.log2(n_heads))
        slopes = _pow2_slopes(closest) + _pow2_slopes(2 * closest)[0::2][: n_heads - closest]
    return torch.tensor(slopes, device=device, dtype=dtype)


class LoopedTransformerGPU(nn.Module):
    """Modern Pre-RMSNorm + SwiGLU Looped Transformer using PyTorch SDPA (FlashAttention).

    Supports pos_mode:
      - 'rope':  standard Rotary Positional Embeddings
      - 'alibi': ALiBi linear relative distance bias (extrapolates cleanly 1x -> 8x!)
      - 'nope':  No Positional Embeddings (causal mask provides implicit position)
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 96,
        n_heads: int = 4,
        d_ff: int = 216,
        K: int = 6,
        causal: bool = True,
        pool_mode: str = "seq",
        pos_mode: str = "alibi",
        use_input_inject: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.K = K
        self.causal = causal
        self.pool_mode = pool_mode
        self.pos_mode = pos_mode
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

        if pos_mode == "alibi":
            self.register_buffer("alibi_slopes", _build_alibi_slopes(n_heads, torch.device("cpu"), torch.float32))
        else:
            self.alibi_slopes = None

    def _build_attn_bias(self, T: int, device: torch.device, dtype: torch.dtype, mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if self.pos_mode != "alibi" and mask is None:
            return None
        bias = torch.zeros((1, self.n_heads, T, T), device=device, dtype=dtype)
        if self.pos_mode == "alibi":
            idx = torch.arange(T, device=device, dtype=torch.float32)
            rel = (idx[None, :] - idx[:, None])  # j - i (<= 0 for causal j <= i)
            alibi = self.alibi_slopes.to(device=device, dtype=torch.float32)[:, None, None] * rel[None, :, :]
            bias = bias + alibi[None].to(dtype)
        if self.causal:
            causal_mask = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
            bias = bias.masked_fill(causal_mask[None, None, :, :], float("-inf"))
        if mask is not None:
            pad_mask = (mask < 0.5)[:, None, None, :]
            bias = bias.masked_fill(pad_mask, float("-inf"))
        return bias

    def step_tick(
        self,
        x: torch.Tensor,
        x_emb: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if self.pos_mode == "rope":
            q = apply_rope(q)
            k = apply_rope(k)

        if attn_bias is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, is_causal=False)

        out = out.transpose(1, 2).reshape(B, T, D)
        x = x + self.o_proj(out)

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

        attn_bias = self._build_attn_bias(T, x.device, x.dtype, mask)
        x_prev = x
        for _ in range(n_ticks):
            x_prev = x
            x = self.step_tick(x, x_emb, mask=mask, attn_bias=attn_bias)

        diff_fp = (x - x_prev).float()
        if mask is not None:
            m = mask[:, :, None].float()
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
# Fair Modern Baseline #2: Flat R^D Gated DeltaNet (+ Pre-RMSNorm + SwiGLU)
# =============================================================================

class FlatGatedDeltaNetBlock(nn.Module):
    """Single Pre-RMSNorm + Short-Conv + Chunkwise Gated DeltaNet + SwiGLU block in flat R^D."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_ff: int = 256,
        k_short: int = 4,
        chunk_size: int = 32,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.k_short = k_short
        self.chunk_size = chunk_size

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.short_conv = nn.Conv1d(3 * d_model, 3 * d_model, kernel_size=k_short, groups=3 * d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        with torch.no_grad():
            self.gate_proj.bias[:n_heads].fill_(-1.0)
            self.gate_proj.bias[n_heads:].fill_(3.5)
        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_norm = RMSNorm(self.head_dim)

        self.norm2 = RMSNorm(d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        h = self.norm1(x)

        # Short causal depthwise conv on QKV (standard Gated DeltaNet / Mamba2 pattern)
        qkv = self.qkv(h).transpose(1, 2)  # [B, 3D, T]
        qkv = F.silu(self.short_conv(F.pad(qkv, (self.k_short - 1, 0)))).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        q = F.normalize(q.reshape(B, T, H, dh).float(), dim=-1, eps=1e-6)
        k = F.normalize(k.reshape(B, T, H, dh).float(), dim=-1, eps=1e-6)
        v = v.reshape(B, T, H, dh).float()

        gates = self.gate_proj(h).float()
        beta = torch.sigmoid(gates[..., :H])
        gamma = torch.sigmoid(gates[..., H:])

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            r = chunk_delta_polarizability(
                q, k, v, beta, gamma, chunk_size=self.chunk_size, variant="gated_deltanet"
            )
        r = self.o_norm(r.to(x.dtype)).reshape(B, T, D)
        r = r * F.silu(self.o_gate(h))
        x = x + self.o_proj(r)

        h2 = self.norm2(x)
        u, g = self.w_gate_up(h2).chunk(2, dim=-1)
        x = x + self.w_down(F.silu(g) * u)
        if mask is not None:
            x = x * mask[:, :, None]
        return x


class FlatGatedDeltaNetGPU(nn.Module):
    """Flat-R^D Gated DeltaNet rival (supports looped weight-tied K ticks OR distinct depth L)."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 128,
        n_heads: int = 8,
        d_ff: int = 256,
        K: int = 4,
        n_layers: int = 1,
        pool_mode: str = "seq",
        use_input_inject: bool = True,
        chunk_size: int = 32,
    ):
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.n_layers = n_layers
        self.pool_mode = pool_mode
        self.use_input_inject = use_input_inject

        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)

        self.blocks = nn.ModuleList([
            FlatGatedDeltaNetBlock(d_model, n_heads=n_heads, d_ff=d_ff, chunk_size=chunk_size)
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, num_classes)
        if use_input_inject and n_layers == 1:
            self.inject_scale = nn.Parameter(torch.tensor(0.2))
        else:
            self.inject_scale = None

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
        x_emb = self.embed(x_ids)
        x = x_emb.clone()
        if init_perturb is not None:
            x = x + init_perturb

        x_prev = x
        if self.n_layers == 1:
            n_ticks = self.K if K is None else K
            for _ in range(n_ticks):
                x_prev = x
                x = self.blocks[0](x, mask=mask)
                if self.inject_scale is not None:
                    x = x + self.inject_scale * x_emb
        else:
            for blk in self.blocks:
                x_prev = x
                x = blk(x, mask=mask)

        diff_fp = (x - x_prev).float()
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
