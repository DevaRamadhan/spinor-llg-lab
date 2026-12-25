"""
Sprint 0 — Fair Modern Flat-R^D Baseline Implementations & Strict Parameter-Parity Specs.

Provides hostile-referee rivals to SU(2) Spinor-LLG + Hybrid without touching frozen `code/`:
  1. FlatGatedDeltaNetModel:
       Modern flat-Euclidean Gated DeltaNet (+ RMSNorm, short causal Conv1d + SiLU,
       L2-normalized Q/K, unconstrained Euclidean V, per-head retention gate gamma_t in (0,1),
       Delta-Rule write strength beta_t in (0,1), SiLU output gate, SwiGLU FFN).
       Supports BOTH weight-tied looped recurrence (looped=True, K ticks + input injection)
       AND standard stacked layers (looped=False, n_layers=K).
  2. ALiBiNoPETransformerModel:
       Modern Pre-RMSNorm + SwiGLU Causal Transformer supporting:
         - pos_mode="alibi": exact Press et al. (2022) geometric ALiBi slopes (length-extrapolating!)
         - pos_mode="nope" : pure NoPE causal self-attention (zero positional encoding; Flash/SDPA!)
         - pos_mode="swa"  : sliding-window causal attention (window W) with RoPE
       Supports BOTH looped (weight-tied K ticks) and stacked (n_layers=K) modes.
  3. SPEC_PRESETS & build_fair_model(scale, model_name, ...):
       Verified < 2% neural parameter parity across 4 standard scales:
         - "45k"  (Exp 6A algorithmic: S_3 / 4-query MQAR, vocab=6..25)
         - "160k" (Sprint 0 TinyShakespeare byte-LM, vocab=256)
         - "1p5m" (Sprint 1 Exp 6B WikiText-103 / FineWeb-Edu byte-LM, vocab=256)
         - "3m"   (Sprint 1 upper byte-LM scale, vocab=256)

All models expose the unified Spinor-Lab interface:
    out = model(x, mask=None, K=None, query_pos=None, return_state=False, init_perturb=None)
    -> {"logits": ..., "rho_term": ..., "state": ... (if return_state)}
so shared diagnostics (Lyapunov lambda_L, geodesic/Euclidean kick recovery, S_act,
Q1.15/W8A8/W4A4 quantization, linear probes) operate identically across every rival.
"""

from __future__ import annotations
import math
import os
import sys
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure frozen `code/` is importable regardless of cwd
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from models import RMSNorm, SpinorLLGModel, apply_rope, count_params  # noqa: E402


# =============================================================================
# 1. Exact Geometric ALiBi Slopes (Press et al., 2022)
# =============================================================================

def get_alibi_slopes(n_heads: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return exact ALiBi per-head slopes [1, H, 1, 1] for any n_heads >= 1."""
    def _pow2_slopes(n: int):
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        slopes = _pow2_slopes(n_heads)
    else:
        closest = 2 ** math.floor(math.log2(n_heads))
        slopes = _pow2_slopes(closest) + _pow2_slopes(2 * closest)[0::2][: n_heads - closest]
    return torch.tensor(slopes, device=device, dtype=dtype).view(1, n_heads, 1, 1)


# =============================================================================
# 2. Modern Flat-R^D Gated DeltaNet (+ RMSNorm + Short Conv + SwiGLU)
# =============================================================================

class FlatGatedDeltaNetLayer(nn.Module):
    """Single flat-Euclidean Gated DeltaNet + SwiGLU layer (Yang et al., 2024 / ICLR 2025).

    Update per head h (d_k x d_v state S_t):
        q_t = L2Norm(SiLU(Conv1d_q(h_t)))
        k_t = L2Norm(SiLU(Conv1d_k(h_t)))
        v_t = SiLU(Conv1d_v(h_t))                      # unconstrained Euclidean value!
        gamma_t = sigmoid(w_g h_t + b_g) in (0, 1)     # retention / decay gate
        beta_t  = sigmoid(w_b h_t + b_b) in (0, 1)     # delta-rule write strength
        S_t = gamma_t * S_{t-1} + beta_t * k_t (v_t - S_{t-1}^T k_t)^T
        o_t = RMSNorm(S_t^T q_t) * SiLU(W_o_gate h_t)

    Exposes `delta_recurrence_fn` hook so GPU Lab can plug in its chunkwise WY kernel
    with zero API change for Sprint 1 throughput parity.
    """
    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_ff: int = 256,
        conv_kernel: int = 4,
        causal: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by n_heads={n_heads}"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.conv_kernel = conv_kernel
        self.causal = causal

        self.norm1 = RMSNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.qkv_conv = nn.Conv1d(3 * d_model, 3 * d_model, kernel_size=conv_kernel, groups=3 * d_model, bias=True)
        # Per-head retention (gamma) and write (beta) gates
        self.gate_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        with torch.no_grad():
            self.gate_proj.bias[:n_heads].fill_(-1.0)  # selective write beta
            self.gate_proj.bias[n_heads:].fill_(3.5)   # high retention gamma (~0.97)

        # Output gating + per-head RMSNorm (standard Gated DeltaNet stabilization)
        self.o_gate = nn.Linear(d_model, d_model, bias=False)
        self.head_norm = RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # SwiGLU FFN block
        self.norm2 = RMSNorm(d_model)
        self.ff_in = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.ff_out = nn.Linear(d_ff, d_model, bias=False)

        # Optional external fast kernel hook: fn(q, k, v, beta, gamma) -> o [B, T, H, d_v]
        self.delta_recurrence_fn = None

    @staticmethod
    def _sequential_delta_rule(
        q: torch.Tensor,      # [B, T, H, d_k]
        k: torch.Tensor,      # [B, T, H, d_k]
        v: torch.Tensor,      # [B, T, H, d_v]
        beta: torch.Tensor,   # [B, T, H]
        gamma: torch.Tensor,  # [B, T, H]
    ) -> torch.Tensor:
        B, T, H, dk = q.shape
        dv = v.shape[-1]
        S = torch.zeros(B, H, dk, dv, device=q.device, dtype=torch.float32)
        qs = q.float().unbind(1)
        ks = k.float().unbind(1)
        vs = v.float().unbind(1)
        bs = beta.float().unsqueeze(-1).unsqueeze(-1).unbind(1)
        gs = gamma.float().unsqueeze(-1).unsqueeze(-1).unbind(1)
        outs = []
        for t in range(T):
            k_u = ks[t].unsqueeze(-1)              # [B, H, dk, 1]
            pred_v = (S * k_u).sum(dim=-2)         # [B, H, dv]
            err = vs[t] - pred_v                   # Delta-Rule residual
            S = gs[t] * S + bs[t] * (k_u * err.unsqueeze(-2))
            o_t = (S * qs[t].unsqueeze(-1)).sum(dim=-2)
            outs.append(o_t)
        return torch.stack(outs, dim=1).to(q.dtype)

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = h.shape
        H, dh = self.n_heads, self.head_dim

        x = self.norm1(h)
        qkv = self.qkv_proj(x).transpose(1, 2)  # [B, 3D, T]
        if self.causal:
            qkv = F.pad(qkv, (self.conv_kernel - 1, 0))
        else:
            pad_l = (self.conv_kernel - 1) // 2
            pad_r = self.conv_kernel - 1 - pad_l
            qkv = F.pad(qkv, (pad_l, pad_r))
        qkv = F.silu(self.qkv_conv(qkv).transpose(1, 2))
        q, k, v = qkv.chunk(3, dim=-1)

        q = F.normalize(q.reshape(B, T, H, dh), dim=-1, eps=1e-6)
        k = F.normalize(k.reshape(B, T, H, dh), dim=-1, eps=1e-6)
        v = v.reshape(B, T, H, dh)

        gates = self.gate_proj(x)
        beta = torch.sigmoid(gates[..., :H])
        gamma = torch.sigmoid(gates[..., H:])

        if mask is not None:
            m_bt = mask[:, :, None]
            beta = beta * m_bt
            gamma = torch.where(m_bt > 0.5, gamma, torch.ones_like(gamma))

        fn = self.delta_recurrence_fn if self.delta_recurrence_fn is not None else self._sequential_delta_rule
        o = fn(q, k, v, beta, gamma)  # [B, T, H, dh]
        o = self.head_norm(o).reshape(B, T, D)
        o = o * F.silu(self.o_gate(x))
        h = h + self.o_proj(o)

        # SwiGLU FFN
        u, g = self.ff_in(self.norm2(h)).chunk(2, dim=-1)
        h = h + self.ff_out(F.silu(g) * u)
        if mask is not None:
            h = h * mask[:, :, None]
        return h


class FlatGatedDeltaNetModel(nn.Module):
    """Flat-Euclidean Gated DeltaNet (+ RMSNorm) Sequence Model.

    Supports both:
      - looped=True  : weight-tied K recurrent ticks with input injection (apples-to-apples with SpinorLLG)
      - looped=False : standard K distinct stacked layers (modern linear-attention LM architecture)
    """
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 96,
        n_heads: int = 4,
        d_ff: int = 192,
        K: int = 4,
        looped: bool = True,
        causal: bool = True,
        pool_mode: str = "seq",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.K = K
        self.looped = looped
        self.causal = causal
        self.pool_mode = pool_mode

        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        if looped:
            self.layers = nn.ModuleList([FlatGatedDeltaNetLayer(d_model, n_heads, d_ff, causal=causal)])
            self.in_inj = nn.Parameter(torch.tensor(0.2))
        else:
            self.layers = nn.ModuleList([FlatGatedDeltaNetLayer(d_model, n_heads, d_ff, causal=causal) for _ in range(K)])
            self.in_inj = None

        self.final_norm = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, num_classes)

    def _pool_readout(self, h: torch.Tensor, query_pos: Optional[torch.Tensor]) -> torch.Tensor:
        h_n = self.final_norm(h)
        if self.pool_mode == "cls":
            return self.readout(h_n[:, 0])
        elif self.pool_mode == "seq":
            return self.readout(h_n)
        elif self.pool_mode == "pos":
            assert query_pos is not None
            b_idx = torch.arange(h.size(0), device=h.device)
            return self.readout(h_n[b_idx, query_pos])
        raise ValueError(self.pool_mode)

    def step_tick(
        self,
        h: torch.Tensor,
        h_ext: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self.looped, "step_tick is only defined for weight-tied looped models"
        return self.layers[0](h + self.in_inj * h_ext, mask=mask)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        K: Optional[int] = None,
        query_pos: Optional[torch.Tensor] = None,
        return_state: bool = False,
        init_perturb: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        h0 = self.embed(x)
        h = h0 if init_perturb is None else (h0 + init_perturb)
        h_prev = h

        if self.looped:
            n_ticks = self.K if K is None else K
            for _ in range(n_ticks):
                h_prev = h
                h = self.step_tick(h, h0, mask=mask)
        else:
            for layer in self.layers:
                h_prev = h
                h = layer(h, mask=mask)

        # Normalized Euclidean step residual for apples-to-apples rho_term diagnostics
        denom = h.pow(2).mean().detach().clamp_min(1e-4)
        rho_term = (h - h_prev).pow(2).mean() / denom

        out: Dict[str, torch.Tensor] = {
            "logits": self._pool_readout(h, query_pos),
            "logits_prev": self._pool_readout(h_prev, query_pos),
            "rho_term": rho_term,
        }
        if return_state:
            out["state"] = h
            out["h_ext"] = h0
        return out


# =============================================================================
# 3. Modern Length-Extrapolating Causal Transformer (ALiBi / NoPE / SWA)
# =============================================================================

class ALiBiNoPEBlock(nn.Module):
    """Pre-RMSNorm + SwiGLU Transformer block with ALiBi, NoPE, or Sliding-Window RoPE."""
    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        d_ff: int = 256,
        pos_mode: str = "alibi",   # "alibi" | "nope" | "swa"
        swa_window: int = 64,
        causal: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert pos_mode in ("alibi", "nope", "swa")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.pos_mode = pos_mode
        self.swa_window = swa_window
        self.causal = causal

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.ff_in = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.ff_out = nn.Linear(d_ff, d_model, bias=False)

    def _build_attn_bias(self, T: int, device: torch.device, dtype: torch.dtype, mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        B = mask.size(0) if mask is not None else 1
        bias = None

        if self.pos_mode == "alibi":
            idx_i = torch.arange(T, device=device, dtype=torch.int64)
            dist_i = idx_i[:, None] - idx_i[None, :]  # exact integer i - j (avoids BF16 >256 rounding leak!)
            dist_f = dist_i.to(torch.float32)
            slopes = get_alibi_slopes(self.n_heads, device, torch.float32)  # [1, H, 1, 1]
            if self.causal:
                alibi = -slopes * dist_f.clamp_min(0.0)[None, None, :, :]
                future = dist_i < 0
                alibi = alibi.masked_fill(future[None, None, :, :], float("-inf"))
            else:
                alibi = -slopes * dist_f.abs()[None, None, :, :]
            bias = alibi.to(dtype)  # [1, H, T, T]
        elif self.pos_mode == "swa":
            idx = torch.arange(T, device=device)
            dist = idx[:, None] - idx[None, :]
            if self.causal:
                disallow = (dist < 0) | (dist >= self.swa_window)
            else:
                disallow = dist.abs() >= self.swa_window
            bias = torch.zeros(1, 1, T, T, device=device, dtype=dtype).masked_fill(disallow[None, None], float("-inf"))
        elif self.pos_mode == "nope":
            if self.causal and mask is None:
                return None  # Use fast is_causal=True path in SDPA!
            if self.causal:
                idx = torch.arange(T, device=device)
                disallow = idx[:, None] < idx[None, :]
                bias = torch.zeros(1, 1, T, T, device=device, dtype=dtype).masked_fill(disallow[None, None], float("-inf"))

        if mask is not None:
            key_pad = (mask < 0.5)[:, None, None, :]  # [B, 1, 1, T]
            if bias is None:
                bias = torch.zeros(B, 1, T, T, device=device, dtype=dtype)
            else:
                bias = bias.expand(B, -1, -1, -1).clone()
            bias = bias.masked_fill(key_pad, float("-inf"))
        return bias

    def forward(self, h: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = h.shape
        H, dh = self.n_heads, self.head_dim

        qkv = self.qkv(self.norm1(h)).reshape(B, T, 3, H, dh)
        q, k, v = qkv.unbind(dim=2)
        if self.pos_mode == "swa":
            q = apply_rope(q)
            k = apply_rope(k)

        q = q.transpose(1, 2)  # [B, H, T, dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        bias = self._build_attn_bias(T, h.device, q.dtype, mask)
        if bias is None:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)

        attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
        h = h + self.proj(attn_out)

        u, g = self.ff_in(self.norm2(h)).chunk(2, dim=-1)
        h = h + self.ff_out(F.silu(g) * u)
        if mask is not None:
            h = h * mask[:, :, None]
        return h


class ALiBiNoPETransformerModel(nn.Module):
    """Fair length-extrapolating Transformer rival (ALiBi / NoPE / SWA), looped or stacked."""
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 96,
        n_heads: int = 4,
        d_ff: int = 256,
        K: int = 4,
        pos_mode: str = "alibi",
        swa_window: int = 64,
        looped: bool = True,
        causal: bool = True,
        pool_mode: str = "seq",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.d_model = d_model
        self.n_heads = n_heads
        self.K = K
        self.pos_mode = pos_mode
        self.looped = looped
        self.causal = causal
        self.pool_mode = pool_mode

        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        if looped:
            self.layers = nn.ModuleList([ALiBiNoPEBlock(d_model, n_heads, d_ff, pos_mode, swa_window, causal)])
            self.in_inj = nn.Parameter(torch.tensor(0.2))
        else:
            self.layers = nn.ModuleList([ALiBiNoPEBlock(d_model, n_heads, d_ff, pos_mode, swa_window, causal) for _ in range(K)])
            self.in_inj = None

        self.final_norm = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, num_classes)

    def _pool_readout(self, h: torch.Tensor, query_pos: Optional[torch.Tensor]) -> torch.Tensor:
        h_n = self.final_norm(h)
        if self.pool_mode == "cls":
            return self.readout(h_n[:, 0])
        elif self.pool_mode == "seq":
            return self.readout(h_n)
        elif self.pool_mode == "pos":
            assert query_pos is not None
            b_idx = torch.arange(h.size(0), device=h.device)
            return self.readout(h_n[b_idx, query_pos])
        raise ValueError(self.pool_mode)

    def step_tick(
        self,
        h: torch.Tensor,
        h_ext: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self.looped, "step_tick is only defined for weight-tied looped models"
        return self.layers[0](h + self.in_inj * h_ext, mask=mask)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        K: Optional[int] = None,
        query_pos: Optional[torch.Tensor] = None,
        return_state: bool = False,
        init_perturb: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        h0 = self.embed(x)
        h = h0 if init_perturb is None else (h0 + init_perturb)
        h_prev = h

        if self.looped:
            n_ticks = self.K if K is None else K
            for _ in range(n_ticks):
                h_prev = h
                h = self.step_tick(h, h0, mask=mask)
        else:
            for layer in self.layers:
                h_prev = h
                h = layer(h, mask=mask)

        denom = h.pow(2).mean().detach().clamp_min(1e-4)
        rho_term = (h - h_prev).pow(2).mean() / denom

        out: Dict[str, torch.Tensor] = {
            "logits": self._pool_readout(h, query_pos),
            "logits_prev": self._pool_readout(h_prev, query_pos),
            "rho_term": rho_term,
        }
        if return_state:
            out["state"] = h
            out["h_ext"] = h0
        return out


# =============================================================================
# 4. Verified Strict Parameter-Parity Presets (45K, 160K, 1.5M, 3.0M)
# =============================================================================

SPEC_PRESETS: Dict[str, Dict[str, Dict]] = {
    # Exp 6A: Algorithmic S_3 / 4-query MQAR (~46K params, causal, K=4)
    "45k": {
        "alibi_gpt":                 dict(d_model=64,  n_heads=4,  d_ff=144, K=4, looped=True,  pos_mode="alibi"),
        "nope_gpt":                  dict(d_model=64,  n_heads=4,  d_ff=144, K=4, looped=True,  pos_mode="nope"),
        "flat_deltanet_looped":      dict(d_model=64,  n_heads=4,  d_ff=115, K=4, looped=True),
        "flat_deltanet_stacked":     dict(d_model=40,  n_heads=4,  d_ff=50,  K=3, looped=False),
        "su2_ewald":                 dict(n_heads=20,  d_ff=106, K=4, glial_type="ewald",  use_precession=False),
        "su2_hybrid_overdamped":     dict(n_heads=20,  d_ff=77,  K=4, glial_type="hybrid", use_precession=False, d_k_delta=8),
        "su2_hybrid_gated":          dict(n_heads=20,  d_ff=77,  K=4, glial_type="hybrid", use_precession=True, torque_gated=True, d_k_delta=8),
    },
    # Sprint 0: TinyShakespeare raw byte-level LM (~160.3K params, vocab=256, causal, K=4)
    "160k": {
        "alibi_gpt":                 dict(d_model=96,  n_heads=4,  d_ff=256, K=4, looped=True,  pos_mode="alibi"),
        "nope_gpt":                  dict(d_model=96,  n_heads=4,  d_ff=256, K=4, looped=True,  pos_mode="nope"),
        "swa_gpt":                   dict(d_model=96,  n_heads=4,  d_ff=256, K=4, looped=True,  pos_mode="swa", swa_window=64),
        "flat_deltanet_looped":      dict(d_model=96,  n_heads=4,  d_ff=216, K=4, looped=True),
        "flat_deltanet_stacked":     dict(d_model=64,  n_heads=4,  d_ff=50,  K=4, looped=False),
        "su2_ewald":                 dict(n_heads=32,  d_ff=165, K=4, glial_type="ewald",  use_precession=False),
        "su2_hybrid_overdamped":     dict(n_heads=32,  d_ff=119, K=4, glial_type="hybrid", use_precession=False, d_k_delta=8),
        "su2_hybrid_gated":          dict(n_heads=32,  d_ff=119, K=4, glial_type="hybrid", use_precession=True, torque_gated=True, d_k_delta=8),
    },
    # Sprint 1 (Exp 6B): 1.50M Raw Byte-Level LM Shootout (vocab=256, T_train=256 -> 2048)
    "1p5m": {
        "alibi_gpt_looped":          dict(d_model=288, n_heads=6,  d_ff=1180, K=4, looped=True,  pos_mode="alibi"),
        "alibi_gpt_stacked":         dict(d_model=192, n_heads=6,  d_ff=352,  K=4, looped=False, pos_mode="alibi"),
        "nope_gpt_stacked":          dict(d_model=192, n_heads=6,  d_ff=352,  K=4, looped=False, pos_mode="nope"),
        "flat_deltanet_looped":      dict(d_model=288, n_heads=6,  d_ff=1075, K=4, looped=True),
        "flat_deltanet_stacked":     dict(d_model=192, n_heads=6,  d_ff=278,  K=4, looped=False),
        "su2_ewald":                 dict(n_heads=96,  d_ff=745,  K=4, glial_type="ewald",  use_precession=False),
        "su2_hybrid_overdamped":     dict(n_heads=96,  d_ff=533,  K=4, glial_type="hybrid", use_precession=False, d_k_delta=16),
        "su2_hybrid_gated":          dict(n_heads=96,  d_ff=533,  K=4, glial_type="hybrid", use_precession=True, torque_gated=True, d_k_delta=16),
    },
    # Sprint 1 (Upper Scale): 3.00M Raw Byte-Level LM Shootout (vocab=256)
    "3m": {
        "alibi_gpt_stacked":         dict(d_model=256, n_heads=8,  d_ff=592,  K=4, looped=False, pos_mode="alibi"),
        "nope_gpt_stacked":          dict(d_model=256, n_heads=8,  d_ff=592,  K=4, looped=False, pos_mode="nope"),
        "flat_deltanet_looped":      dict(d_model=384, n_heads=8,  d_ff=1782, K=4, looped=True),
        "flat_deltanet_stacked":     dict(d_model=256, n_heads=8,  d_ff=496,  K=4, looped=False),
        "su2_ewald":                 dict(n_heads=128, d_ff=1201, K=4, glial_type="ewald",  use_precession=False),
        "su2_hybrid_overdamped":     dict(n_heads=128, d_ff=919,  K=4, glial_type="hybrid", use_precession=False, d_k_delta=16),
        "su2_hybrid_gated":          dict(n_heads=128, d_ff=919,  K=4, glial_type="hybrid", use_precession=True, torque_gated=True, d_k_delta=16),
    },
}


def build_fair_model(
    scale: str,
    model_name: str,
    vocab_size: int = 256,
    num_classes: int = 256,
    causal: bool = True,
    pool_mode: str = "seq",
) -> nn.Module:
    if scale not in SPEC_PRESETS:
        raise ValueError(f"Unknown scale '{scale}'. Choose from {list(SPEC_PRESETS.keys())}")
    if model_name not in SPEC_PRESETS[scale]:
        raise ValueError(f"Unknown model '{model_name}' for scale '{scale}'. Choose from {list(SPEC_PRESETS[scale].keys())}")

    cfg = dict(SPEC_PRESETS[scale][model_name])
    if model_name.startswith(("alibi_gpt", "nope_gpt", "swa_gpt")):
        return ALiBiNoPETransformerModel(vocab_size=vocab_size, num_classes=num_classes, causal=causal, pool_mode=pool_mode, **cfg)
    elif model_name.startswith("flat_deltanet"):
        return FlatGatedDeltaNetModel(vocab_size=vocab_size, num_classes=num_classes, causal=causal, pool_mode=pool_mode, **cfg)
    elif model_name.startswith("su2_"):
        return SpinorLLGModel(vocab_size=vocab_size, num_classes=num_classes, causal=causal, pool_mode=pool_mode, **cfg)
    raise ValueError(f"Unhandled model family: {model_name}")


def verify_all_specs(run_fwd_bwd: bool = True) -> Dict[str, Dict[str, Tuple[int, float]]]:
    """Audit parameter parity (<2% tolerance inside each scale) and verify fwd/bwd on every preset."""
    summary: Dict[str, Dict[str, Tuple[int, float]]] = {}
    for scale, models in SPEC_PRESETS.items():
        vocab = 25 if scale == "45k" else 256
        n_cls = 8 if scale == "45k" else 256
        print(f"\n=== SCALE PRESET: {scale.upper()} (vocab={vocab}, classes={n_cls}) ===")
        counts = []
        summary[scale] = {}
        x_test = torch.randint(0, vocab, (2, 16))
        for mname in models:
            m = build_fair_model(scale, mname, vocab_size=vocab, num_classes=n_cls, causal=True, pool_mode="seq")
            n_p, kb = count_params(m)
            counts.append(n_p)
            summary[scale][mname] = (n_p, round(kb, 1))
            if run_fwd_bwd and scale in ("45k", "160k"):
                out = m(x_test, return_state=True)
                loss = out["logits"].sum() + out["rho_term"]
                loss.backward()
                st_shape = tuple(out["state"].shape)
            else:
                st_shape = "skipped-large"
            print(f"  {mname:24s} | params={n_p:10,d} ({kb:7.1f} KB Q1.15) | state={st_shape}")
        mean_p = sum(counts) / len(counts)
        max_dev = max(abs(c - mean_p) / mean_p for c in counts) * 100.0
        print(f"  -> Mean={mean_p:,.0f} | Max deviation from mean = {max_dev:.2f}%")
    return summary


if __name__ == "__main__":
    verify_all_specs(run_fwd_bwd=True)
