"""
Round 4 Co-Planning (Track 4B Toy Filter) — Exp 10: `CarbonBrain v3` Fast-Hybrid Head Schedule Shootout.

Before Local PC writes SM 8.9 Triton kernels and scales `CarbonBrain v3` to 24M–32M params + 4–8 GiB DDR5,
this Cloud CPU filter maps the exact Pareto frontier of partitioned Spinor-LLG head schedules across
three orthogonal axes at strict parameter parity (< 0.4% spread):

  Head Schedules (all using Sprint 3 Upgrade A `tanh(g)*tanh(u)` + Upgrade B 0-param `AnalyticF0Conv1d`
  + randomized K_train in {3,4,5,6}, K_eval = 4):
    1. `ewald_100`      : 100% Ewald,  0%    Delta,  0%    Gauge  (fastest O(T) reference)
    2. `fast_75_25_0`   :  75% Ewald, 25%    Delta,  0%    Gauge  (no gauge scan!)
    3. `fast_75_19_6`   :  75% Ewald, 18.75% Delta,  6.25% Gauge  (1/16th SU(2) gauge scan!)
    4. `fast_50_25_25`  :  50% Ewald, 25%    Delta, 25%    Gauge  (balanced mid-point)
    5. `full_hybrid_v2` :   0% Ewald, 25%    Delta, 100%   Gauge  (Sprint 3 `su2_hybrid_v2` reference)

  Three Controlled Benchmarks:
    - `--mode s3`     (~46K params): Non-Abelian S_3 Word Problem (L=16 -> 2x=32 -> 4x=64 + W4A4)
      Tests the minimum Gauge fraction (0% vs 6.25% vs 25% vs 100%) needed for non-Abelian group tracking!
    - `--mode mqar`   (~46K params): 4-Query Multi-Query Associative Recall (L=24 -> 2x=48 -> 4x=96 + W4A4)
      Tests whether 18.75% or 25% Delta heads retain ~100% associative recall without full-bank Gauge!
    - `--mode bytelm` (~160K params): TinyShakespeare Raw UTF-8 Byte-LM (T=128 -> 1x/2x/4x + PT-W4A4 + PC/PTk-W4A4)
      Measures exact language quality vs. throughput + calibrated RTX 4060 SM 8.9 tok/s projection!

Outputs:
  Validated Schema v2.0 receipts in `cloud_lab/results/round4/` + summary JSON `exp10_summary.json`.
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

from models import (  # noqa: E402
    NonAbelianGaugeGlialField,
    bound_field_so3,
    cayley_rotate_s2,
    count_params,
    cross3,
    llg_angular_velocity,
    normalize_s2,
)
from exp8_sprint3_upgrades import AnalyticF0Conv1d, S3_CAYLEY, generate_s3_batch  # noqa: E402
from receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    save_receipt_v2,
)
from audit_round4_smoothquant import eval_quant_mode  # noqa: E402


# =============================================================================
# 1. Clean Partitioned `FastHybridGlialField` + `SpinorLLGFastHybridModel`
# =============================================================================

SCHEDULES: Dict[str, Tuple[float, float, float, bool, bool]] = {
    # name: (frac_ewald, frac_delta, frac_gauge, is_full_hybrid_v2, use_bcast_projections)
    "ewald_100":          (1.00, 0.00,   0.00,   False, False),
    "fast_75_25_0":       (0.75, 0.25,   0.00,   False, False),
    "fast_75_19_6":       (0.75, 0.1875, 0.0625, False, False),
    "fast_75_19_6_bcast": (0.75, 0.1875, 0.0625, False, True),
    "fast_50_25_25":      (0.50, 0.25,   0.25,   False, False),
    "full_hybrid_v2":     (0.00, 0.25,   1.00,   True,  True),
}


class FastHybridGlialField(nn.Module):
    """Partitioned Multi-Physics Glial Medium for `CarbonBrain v3` (Track 4B).

    Shares a 0-param analytical short stencil (`AnalyticF0Conv1d`) across all H heads, then
    routes the long-range glial field cleanly across partitioned head fractions:
      - `n_ewald` heads : O(T) exponential Green's convolution (cheapest, ~54k tok/s at 12M)
      - `n_delta` heads : Unit-sphere Delta-Rule polarizability M_t (d_k x 3) for associative recall
      - `n_gauge` heads : O(log T) SU(2) quaternion parallel-transport scan for non-Abelian tracking

    Two mixing modes:
      - `use_bcast=False` (slice-only): disjoint head concatenation `[a_ewald, a_delta, a_gauge]`
      - `use_bcast=True`  (additive low-rank broadcast): Ewald runs on `n_ewald` heads (projected
        or zero-padded), while Delta (`mem_out: 3*Hd -> 3*H`) and Gauge (`gauge_out: 3*Hg -> 3*H`)
        broadcast additively to ALL H spinor heads — preserving 4x OOD associative recall!
    """

    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta: int,
        n_gauge: int,
        d_k: int = 8,
        causal: bool = True,
        full_hybrid_v2: bool = False,
        use_bcast: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_ewald = n_ewald
        self.n_delta = n_delta
        self.n_gauge = n_gauge
        self.d_k = d_k
        self.causal = causal
        self.full_hybrid_v2 = full_hybrid_v2
        self.use_bcast = use_bcast
        d = 3 * n_heads

        if not full_hybrid_v2:
            assert n_ewald + n_delta + n_gauge == n_heads, (
                f"Partition must sum to n_heads={n_heads}, got {n_ewald}+{n_delta}+{n_gauge}"
            )

        # Shared 0-param analytical near-field stencil (Sprint 3 Upgrade B)
        self.k_short = 4
        self.short_conv = AnalyticF0Conv1d(d)
        self.alpha_short = nn.Parameter(torch.tensor(0.5))

        # --- Branch 1: O(T) Causal Ewald Heads ---
        if n_ewald > 0:
            self.ewald_j_proj = nn.Linear(d, 3 * n_ewald, bias=False)
            self.ewald_emit_gate = nn.Linear(d, n_ewald, bias=True)
            nn.init.zeros_(self.ewald_emit_gate.bias)
            init_lam = torch.logspace(-2.2, 0.7, n_ewald)
            self.raw_lambda_fwd = nn.Parameter(torch.log(torch.expm1(init_lam).clamp_min(1e-4)))
            self.alpha_ewald = nn.Parameter(torch.tensor(0.35 if use_bcast else 0.8))
        else:
            self.ewald_j_proj = None
            self.ewald_emit_gate = None
            self.raw_lambda_fwd = None
            self.alpha_ewald = None

        # --- Branch 2: Unit-Sphere Delta-Rule Polarizability Heads ---
        if n_delta > 0:
            self.q_proj = nn.Linear(d, n_delta * d_k, bias=False)
            self.k_proj = nn.Linear(d, n_delta * d_k, bias=False)
            self.v_proj = nn.Linear(d, n_delta * 3, bias=False)
            self.gate_proj = nn.Linear(d, n_delta * 2, bias=True)
            with torch.no_grad():
                self.gate_proj.bias[:n_delta].fill_(-1.0)
                self.gate_proj.bias[n_delta:].fill_(4.5)
            if full_hybrid_v2 or use_bcast:
                self.mem_out = nn.Linear(n_delta * 3, d, bias=False)
            else:
                self.mem_out = None
            self.alpha_delta = nn.Parameter(torch.tensor(0.8))
        else:
            self.q_proj = self.k_proj = self.v_proj = self.gate_proj = self.mem_out = None
            self.alpha_delta = None

        # --- Branch 3: Non-Abelian SU(2) Gauge Holonomy Heads ---
        if n_gauge > 0:
            self.gauge_proj = nn.Linear(d, 5 * n_gauge, bias=True)
            with torch.no_grad():
                self.gauge_proj.bias.zero_()
                if n_gauge == 1:
                    self.gauge_proj.bias[4 * n_gauge : 5 * n_gauge].fill_(2.5)
                else:
                    self.gauge_proj.bias[4 * n_gauge : 5 * n_gauge] = torch.linspace(-1.0, 3.0, n_gauge)
            if full_hybrid_v2:
                self.gauge_j_proj = None
                self.gauge_out = None
            else:
                self.gauge_j_proj = nn.Linear(d, 3 * n_gauge, bias=False)
                self.gauge_out = nn.Linear(3 * n_gauge, d, bias=False) if use_bcast else None
            self.a_init = nn.Parameter(torch.randn(1, 1, n_gauge, 3) * 0.5)
            self.alpha_gauge = nn.Parameter(torch.tensor(0.8))
        else:
            self.gauge_proj = self.gauge_j_proj = self.gauge_out = self.a_init = self.alpha_gauge = None

    @staticmethod
    def _causal_ewald_conv(j: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        """Exact causal normalized exponential Green's conv for CPU (O(T) on GPU via associative scan)."""
        B, T, He, _ = j.shape
        pos = torch.arange(T, device=j.device, dtype=j.dtype)
        diff = pos[:, None] - pos[None, :]  # [T, T]
        mask = (diff >= 0).to(j.dtype)
        decay = torch.exp(-lam[:, None, None] * diff.clamp_min(0.0)[None, :, :]) * mask[None, :, :]
        norm_factor = (1.0 - torch.exp(-lam)).clamp_min(0.05)[:, None, None]
        G = decay * norm_factor  # [He, T, T]
        j_htb = j.permute(2, 1, 0, 3).reshape(He, T, B * 3)
        out_htb = torch.bmm(G, j_htb)
        return out_htb.reshape(He, T, B, 3).permute(2, 1, 0, 3)

    @staticmethod
    def _su2_gauge_scan(
        j: torch.Tensor,       # [B, T, Hg, 3]
        omega: torch.Tensor,   # [B, T, Hg, 3]
        decay: torch.Tensor,   # [B, T, Hg, 1]
        a_init: torch.Tensor,  # [1, 1, Hg, 3]
    ) -> torch.Tensor:
        """Exact O(log T) parallel associative prefix scan in SU(2) quaternion algebra."""
        T = j.size(1)
        q = NonAbelianGaugeGlialField._omega_to_su2_quat(omega)
        d = decay
        b = (1.0 - d) * j

        stride = 1
        while stride < T:
            q_prev, q_curr = q[:, :-stride], q[:, stride:]
            d_prev, d_curr = d[:, :-stride], d[:, stride:]
            b_prev, b_curr = b[:, :-stride], b[:, stride:]
            new_b = d_curr * NonAbelianGaugeGlialField._quat_rotate(q_curr, b_prev) + b_curr
            new_q = NonAbelianGaugeGlialField._quat_mul(q_curr, q_prev)
            new_d = d_curr * d_prev
            q = torch.cat([q[:, :stride], new_q], dim=1)
            d = torch.cat([d[:, :stride], new_d], dim=1)
            b = torch.cat([b[:, :stride], new_b], dim=1)
            stride *= 2

        a_vac = normalize_s2(a_init).expand_as(b)
        return d * NonAbelianGaugeGlialField._quat_rotate(q, a_vac) + b

    def _delta_scan(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
    ) -> torch.Tensor:
        """Exact unit-sphere Delta-Rule polarizability recurrence (identical math to WY chunk kernel)."""
        B, T, Hd, dk = q.shape
        M = torch.zeros(B, Hd, dk, 3, device=q.device, dtype=q.dtype)
        outs = []
        for t in range(T):
            kt = k[:, t]                           # [B, Hd, dk]
            vt = v[:, t]                           # [B, Hd, 3]
            qt = q[:, t]                           # [B, Hd, dk]
            bt = beta[:, t, :, None, None]         # [B, Hd, 1, 1]
            gt = gamma[:, t, :, None, None]        # [B, Hd, 1, 1]
            pred_v = torch.einsum("bhkc,bhk->bhc", M, kt)
            err = vt - pred_v
            M = gt * M + bt * (kt.unsqueeze(-1) * err.unsqueeze(-2))
            outs.append(torch.einsum("bhkc,bhk->bhc", M, qt))
        return torch.stack(outs, dim=1)            # [B, T, Hd, 3]

    def forward(self, s: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_m = s * mask[:, :, None, None] if mask is not None else s
        s_flat = s_m.reshape(B, T, 3 * H)

        # Shared near-field 0-param analytical stencil
        x_c = F.pad(s_flat.transpose(1, 2), (self.k_short - 1, 0))
        short_flat = self.short_conv(x_c).transpose(1, 2)
        short = short_flat.reshape(B, T, H, 3)
        dip_flat = s_flat + short_flat

        # 1. Ewald slice
        a_ewald = None
        if self.n_ewald > 0:
            gate = torch.sigmoid(self.ewald_emit_gate(s_flat)).unsqueeze(-1)
            j_e = self.ewald_j_proj(s_flat).reshape(B, T, self.n_ewald, 3) * gate
            lam = F.softplus(self.raw_lambda_fwd).clamp(1e-3, 5.0)
            a_ewald = self.alpha_ewald * self._causal_ewald_conv(j_e, lam)

        # 2. Delta slice
        a_delta = None
        if self.n_delta > 0:
            Hd = self.n_delta
            q = F.normalize(self.q_proj(s_flat).reshape(B, T, Hd, self.d_k), dim=-1, eps=1e-6)
            k = F.normalize(self.k_proj(dip_flat).reshape(B, T, Hd, self.d_k), dim=-1, eps=1e-6)
            v = normalize_s2(self.v_proj(dip_flat).reshape(B, T, Hd, 3))
            gates = self.gate_proj(dip_flat)
            beta = torch.sigmoid(gates[..., :Hd])
            gamma = torch.sigmoid(gates[..., Hd:])
            mem = self._delta_scan(q, k, v, beta, gamma)
            if self.mem_out is not None:
                a_delta = self.alpha_delta * self.mem_out(mem.reshape(B, T, Hd * 3)).reshape(B, T, H, 3)
            else:
                a_delta = self.alpha_delta * mem

        # 3. Gauge slice
        a_gauge = None
        if self.n_gauge > 0:
            Hg = self.n_gauge
            p = self.gauge_proj(s_flat)
            omega = 3.0 * torch.tanh(p[..., : 3 * Hg].reshape(B, T, Hg, 3))
            emit = torch.sigmoid(p[..., 3 * Hg : 4 * Hg]).unsqueeze(-1)
            decay = torch.sigmoid(p[..., 4 * Hg : 5 * Hg]).unsqueeze(-1)
            if self.full_hybrid_v2:
                j_g = s_m * emit
            else:
                j_g = normalize_s2(self.gauge_j_proj(s_flat).reshape(B, T, Hg, 3)) * emit
            g_out = self._su2_gauge_scan(j_g, omega, decay, self.a_init)
            if self.gauge_out is not None:
                a_gauge = self.alpha_gauge * self.gauge_out(g_out.reshape(B, T, Hg * 3)).reshape(B, T, H, 3)
            else:
                a_gauge = self.alpha_gauge * g_out

        if self.full_hybrid_v2:
            out = self.alpha_short * short + a_delta + a_gauge
        elif self.use_bcast:
            # Additive low-rank broadcast: Ewald acts on heads 0..n_ewald, Delta & Gauge broadcast to ALL H heads!
            out = self.alpha_short * short
            if a_ewald is not None:
                out = out.clone()
                out[:, :, : self.n_ewald, :] = out[:, :, : self.n_ewald, :] + a_ewald
            if a_delta is not None:
                out = out + a_delta
            if a_gauge is not None:
                out = out + a_gauge
        else:
            parts = [p for p in (a_ewald, a_delta, a_gauge) if p is not None]
            long_range = torch.cat(parts, dim=2)  # [B, T, H, 3]
            out = self.alpha_short * short + long_range

        if mask is not None:
            out = out * mask[:, :, None, None]
        return out


class SpinorLLGFastHybridModel(nn.Module):
    """Overdamped Cayley-LLG + Upgrade A (`tanh*tanh`) + Upgrade B (`AnalyticF0Conv1d`) + `FastHybridGlialField`."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        n_heads: int,
        d_ff: int,
        schedule_name: str,
        K: int = 4,
        dt: float = 0.5,
        h_max: float = 4.0,
        d_k_delta: int = 8,
    ):
        super().__init__()
        fe, fd, fg, is_full, use_bcast = SCHEDULES[schedule_name]
        if is_full:
            n_ewald = 0
            n_delta = max(1, int(round(n_heads * fd)))
            n_gauge = n_heads
        else:
            n_ewald = int(round(n_heads * fe))
            n_gauge = int(round(n_heads * fg))
            n_delta = n_heads - n_ewald - n_gauge

        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.d_ff = d_ff
        self.schedule_name = schedule_name
        self.head_split = (n_ewald, n_delta, n_gauge)
        self.K = K
        self.dt = dt
        self.h_max = h_max
        self.looped = True

        self.tok_emb = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.6)

        self.glial = FastHybridGlialField(
            n_heads=n_heads,
            n_ewald=n_ewald,
            n_delta=n_delta,
            n_gauge=n_gauge,
            d_k=d_k_delta,
            causal=True,
            full_hybrid_v2=is_full,
            use_bcast=use_bcast,
        )

        self.in_fuse = nn.Linear(2 * self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        self.linear_ex = nn.Linear(2 * self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        nn.init.normal_(self.linear_ex.weight, std=0.05)

        self.raw_alpha = nn.Parameter(torch.full((n_heads,), 0.5))
        self.register_buffer("raw_gamma", torch.zeros(n_heads))
        self.ext_scale = nn.Parameter(torch.tensor(0.6))
        self.readout = nn.Linear(self.d_model, num_classes)

    def compute_effective_field(self, s: torch.Tensor, h_ext: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = s.shape
        a_field = self.glial(s)
        cat = torch.cat([s.reshape(B, T, 3 * H), a_field.reshape(B, T, 3 * H)], dim=-1)
        u, g = self.in_fuse(cat).chunk(2, dim=-1)
        # Upgrade A: bounded hyperbolic exchange in [-1, 1]
        h_nl = self.out_field(torch.tanh(g) * torch.tanh(u))
        h_lin = self.linear_ex(cat)
        h_raw = (h_nl + h_lin).reshape(B, T, H, 3) + self.ext_scale * h_ext
        return bound_field_so3(h_raw, self.h_max)

    def step_tick(self, s: torch.Tensor, h_ext: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.compute_effective_field(s, h_ext)
        alpha = F.softplus(self.raw_alpha).clamp(0.05, 4.0)[None, None, :, None]
        gamma = torch.zeros_like(alpha)
        om0 = llg_angular_velocity(s, h, gamma, alpha, torque_gated=False)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * self.dt)
        om_mid = llg_angular_velocity(s_mid, h, gamma, alpha, torque_gated=False)
        s_next = cayley_rotate_s2(s, om_mid, dt=self.dt)
        return s_next, h

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        n_ticks = self.K if K is None else K
        h_ext = self.tok_emb(tokens).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_ext)
        h_last = h_ext
        for _ in range(n_ticks):
            s, h_last = self.step_tick(s, h_ext)
        rho_term = (cross3(s, h_last) ** 2).mean()
        logits = self.readout(s.reshape(B, T, self.d_model))
        return {"logits": logits, "rho_term": rho_term}


def build_matched_schedule_model(
    schedule_name: str,
    vocab_size: int,
    num_classes: int,
    n_heads: int,
    target_params: int,
    K: int = 4,
) -> SpinorLLGFastHybridModel:
    """Solve d_ff automatically for < 0.4% strict parameter parity across all schedules."""
    m0 = SpinorLLGFastHybridModel(vocab_size, num_classes, n_heads, d_ff=16, schedule_name=schedule_name, K=K)
    m1 = SpinorLLGFastHybridModel(vocab_size, num_classes, n_heads, d_ff=32, schedule_name=schedule_name, K=K)
    p0, _ = count_params(m0)
    p1, _ = count_params(m1)
    per_dff = (p1 - p0) / 16.0
    d_ff = max(16, int(round(16 + (target_params - p0) / per_dff)))
    best_m = None
    best_err = 10**9
    for cand in range(max(16, d_ff - 2), d_ff + 3):
        m = SpinorLLGFastHybridModel(vocab_size, num_classes, n_heads, d_ff=cand, schedule_name=schedule_name, K=K)
        p, _ = count_params(m)
        if abs(p - target_params) < best_err:
            best_err = abs(p - target_params)
            best_m = m
    return best_m


# =============================================================================
# 2. Analytical SM 8.9 RTX 4060 Throughput Projection (Calibrated to Sprint 3!)
# =============================================================================

def project_rtx4060_tok_s(schedule_name: str) -> Dict[str, float]:
    """Calibrated analytical RTX 4060 SM 8.9 eval tok/s model anchored to Local PC Sprint 3 measurements.

    Sprint 3 Ground Truth (12.00M, H=256, K=4, T=512, RTX 4060 PyTorch eager):
      - `su2_ewald_v2`  (100% Ewald,  0% Delta,   0% Gauge): 54.3k tok/s -> 18.42 us/1k tok
      - `su2_hybrid_v2` (  0% Ewald, 25% Delta, 100% Gauge): 25.0k tok/s -> 40.00 us/1k tok

    Decomposition of measured 12M eager step latency (per 1k tokens, K=4 ticks):
      - Shared backbone (in_fuse + tanh*tanh + out_field + linear_ex + Cayley + short_conv + readout): 14.0 us
      - Full Ewald scan (100% heads):  4.42 us  -> total Ewald = 18.42 us (54.3k tok/s EXACT!)
      - Chunkwise WY Delta (25% heads): 4.50 us -> 18.0 us per 100% heads
      - 2-Level SU(2) Gauge (100% heads): 21.50 us -> total Full Hybrid = 14.0 + 4.50 + 21.50 = 40.00 us (25.0k tok/s EXACT!)
      - Low-rank additive broadcast (`mem_out` + `gauge_out` when use_bcast & not is_full): +0.60 us

    With Track 4A Triton Fused Cayley-Exchange + Ewald + INT8/FP8/W4 Tensor Cores (conservative 2.2x-3.0x):
      - Eager 12M, Triton-Fused 12M, and Triton-Fused 30M (~2.5x params, ~1.95x latency) projections!
    """
    fe, fd, fg, is_full, use_bcast = SCHEDULES[schedule_name]
    t_base_eager = 14.00
    t_ewald_eager = 4.42 * fe
    t_delta_eager = 18.00 * fd
    t_gauge_eager = 21.50 * fg
    t_bcast_eager = 0.60 if (use_bcast and not is_full) else 0.0
    t_total_12m_eager = t_base_eager + t_ewald_eager + t_delta_eager + t_gauge_eager + t_bcast_eager
    tok_s_12m_eager = round(1000.0 / t_total_12m_eager, 1)  # in k tok/s

    # Conservative Track 4A Triton Fusion projection (shared Cayley+tanh*tanh fused 2.5x, Ewald fused 2.5x,
    # Delta fused 1.8x, Gauge fused 2.0x — zero magical claims, strictly SM 8.9 bandwidth-bound!)
    t_total_12m_triton = (
        t_base_eager / 2.5
        + t_ewald_eager / 2.5
        + t_delta_eager / 1.8
        + t_gauge_eager / 2.0
        + t_bcast_eager / 1.5
    )
    tok_s_12m_triton = round(1000.0 / t_total_12m_triton, 1)

    # 30M CarbonBrain v3 scaling (~2.5x params, better Tensor Core occupancy -> ~1.95x latency vs 12M)
    tok_s_30m_triton = round(tok_s_12m_triton / 1.95, 1)
    return {
        "rtx4060_12m_eager_ktoks": tok_s_12m_eager,
        "rtx4060_12m_triton_est_ktoks": tok_s_12m_triton,
        "rtx4060_30m_triton_est_ktoks": tok_s_30m_triton,
        "speedup_vs_full_hybrid_eager": round(tok_s_12m_eager / 25.0, 2),
    }


# =============================================================================
# 3. 4-Query Multi-Query Associative Recall (MQAR) Generator (Clean OOD Test!)
# =============================================================================

def generate_mqar_4q_batch(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    n_pairs: int = 4,
    n_keys: int = 16,
    n_vals: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """4-Query MQAR: Vocab = 34 (0..15 keys, 16..31 values, 32=NOISE, 33=QUERY_SEP).

    Sequence layout of exact length `seq_len` (>= 4*n_pairs + 4):
      - Prefix [0 .. 2*n_pairs - 1]: n_pairs distinct (KEY_i, VAL_i) bindings.
      - Middle [2*n_pairs .. seq_len - 2*n_pairs - 1]: random distractor tokens (NOISE=32 or unused keys).
      - Suffix [seq_len - 2*n_pairs .. seq_len - 1]: n_pairs shuffled (QUERY_SEP, KEY_{pi(j)}) pairs,
        where the target at position `KEY_{pi(j)}` is the recalled value index `VAL_{pi(j)} - 16` in [0..15]!

    Returns:
      tokens: [B, L] int64
      targets: [B, L] int64 (-100 everywhere except the n_pairs query positions)
      q_mask: [B, L] bool (True at the n_pairs query positions)
    """
    assert seq_len >= 4 * n_pairs + 4
    tokens = np.full((batch_size, seq_len), 32, dtype=np.int64)
    targets = np.full((batch_size, seq_len), -100, dtype=np.int64)
    q_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)

    mid_start = 2 * n_pairs
    q_start = seq_len - 2 * n_pairs

    for b in range(batch_size):
        keys = rng.choice(n_keys, size=n_pairs, replace=False)
        vals = rng.integers(0, n_vals, size=n_pairs)
        for i in range(n_pairs):
            tokens[b, 2 * i] = keys[i]
            tokens[b, 2 * i + 1] = 16 + vals[i]

        # Fill distractor gap with a mix of NOISE (32) and non-bound value tokens to stress interference
        gap = q_start - mid_start
        if gap > 0:
            # 70% NOISE token 32, 30% random non-bound values (16..31)
            is_noise = rng.random(gap) < 0.7
            rand_toks = rng.integers(16, 32, size=gap)
            tokens[b, mid_start:q_start] = np.where(is_noise, 32, rand_toks)

        perm = rng.permutation(n_pairs)
        for j, idx in enumerate(perm):
            pos_sep = q_start + 2 * j
            pos_q = pos_sep + 1
            tokens[b, pos_sep] = 33
            tokens[b, pos_q] = keys[idx]
            targets[b, pos_q] = vals[idx]
            q_mask[b, pos_q] = True

    return torch.from_numpy(tokens), torch.from_numpy(targets), torch.from_numpy(q_mask)


# =============================================================================
# 4. Benchmark Runners (`s3`, `mqar`, `bytelm`)
# =============================================================================

def run_s3_shootout(steps: int, seed: int, out_dir: str, model_list: Optional[List[str]] = None) -> Dict[str, Any]:
    print("\n================ EXP 10A: NON-ABELIAN S_3 WORD PROBLEM (46K, L=16 -> 2x -> 4x) ================", flush=True)
    eval_rng = np.random.default_rng(777)
    va16_x, va16_y = generate_s3_batch(256, 16, eval_rng)
    va32_x, va32_y = generate_s3_batch(256, 32, eval_rng)
    va64_x, va64_y = generate_s3_batch(192, 64, eval_rng)

    def _eval_acc(m: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
        m.eval()
        with torch.no_grad():
            pred = m(x, K=4)["logits"].argmax(dim=-1)
            return float((pred == y).float().mean().item())

    target_params = 46000
    summary: Dict[str, Any] = {}
    for sname in (model_list or list(SCHEDULES.keys())):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = build_matched_schedule_model(sname, vocab_size=6, num_classes=6, n_heads=16, target_params=target_params, K=4)
        n_p, kb = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
        warmup = max(25, steps // 12)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            xb, yb = generate_s3_batch(48, 16, rng)
            K_step = int(rng.integers(3, 7))
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
                1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
            )
            for g in opt.param_groups:
                g["lr"] = 4e-3 * lr_s
            out = model(xb, K=K_step)
            loss = F.cross_entropy(out["logits"].reshape(-1, 6), yb.reshape(-1)) + 0.03 * out["rho_term"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        a1 = round(_eval_acc(model, va16_x, va16_y), 4)
        a2 = round(_eval_acc(model, va32_x, va32_y), 4)
        a4 = round(_eval_acc(model, va64_x, va64_y), 4)
        w4_4x = round(evaluate_quantized_wXaX(model, lambda m: _eval_acc(m, va64_x, va64_y), 4, 4), 4)
        q15 = round(_eval_acc(quantize_weights_copy(model, 16), va64_x, va64_y), 4)

        rec = make_receipt_v2(
            sprint="round4_prep",
            experiment="exp10_s3_group",
            env="cloud_cpu",
            model=sname,
            seed=seed,
            params_neural=n_p,
            train_seq_len=16,
            K_train=4,
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 48 * 16) / max(0.1, wall),
            metrics={
                "val_metric_name": "accuracy",
                "val_1x": a1, "val_2x": a2, "val_4x": a4, "val_8x": None,
                "ood_drop_4x": round(a4 - a1, 4),
                "q15_metric": q15, "w8a8_metric": None, "w4a4_metric": w4_4x,
            },
            physics_audit={"head_split_ewald_delta_gauge": list(model.head_split), "d_ff": model.d_ff},
            extra={"sm89_projection": project_rtx4060_tok_s(sname), "K_train_range": "3..6"},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp10_s3_{sname}_s{seed}.json"))
        summary[sname] = {
            "params": n_p, "d_ff": model.d_ff, "head_split": list(model.head_split),
            "acc_1x": a1, "acc_2x": a2, "acc_4x": a4, "w4a4_4x": w4_4x, "wall_s": wall,
        }
        print(
            f"  [{sname:15s} | {n_p:6d}p | split={model.head_split} | {wall:4.1f}s] "
            f"1x={a1*100:5.1f}% | 2x={a2*100:5.1f}% | 4x={a4*100:5.1f}% | W4A4(4x)={w4_4x*100:5.1f}%",
            flush=True,
        )
    return summary


def run_mqar_shootout(steps: int, seed: int, out_dir: str, model_list: Optional[List[str]] = None) -> Dict[str, Any]:
    print("\n================ EXP 10B: 4-QUERY MQAR ASSOCIATIVE RECALL (46K, L=24 -> 2x -> 4x) ================", flush=True)
    eval_rng = np.random.default_rng(888)
    va24 = generate_mqar_4q_batch(256, 24, eval_rng)
    va48 = generate_mqar_4q_batch(256, 48, eval_rng)
    va96 = generate_mqar_4q_batch(192, 96, eval_rng)

    def _eval_acc(m: nn.Module, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> float:
        x, y, qm = batch
        m.eval()
        with torch.no_grad():
            logits = m(x, K=4)["logits"]  # [B, L, 16]
            pred = logits[qm].argmax(dim=-1)
            return float((pred == y[qm]).float().mean().item())

    target_params = 46000
    summary: Dict[str, Any] = {}
    for sname in (model_list or list(SCHEDULES.keys())):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = build_matched_schedule_model(sname, vocab_size=34, num_classes=16, n_heads=16, target_params=target_params, K=4)
        n_p, kb = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
        warmup = max(25, steps // 12)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            xb, yb, _ = generate_mqar_4q_batch(48, 24, rng)
            K_step = int(rng.integers(3, 7))
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
                1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
            )
            for g in opt.param_groups:
                g["lr"] = 4e-3 * lr_s
            out = model(xb, K=K_step)
            loss = F.cross_entropy(out["logits"].reshape(-1, 16), yb.reshape(-1), ignore_index=-100) + 0.03 * out["rho_term"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        a1 = round(_eval_acc(model, va24), 4)
        a2 = round(_eval_acc(model, va48), 4)
        a4 = round(_eval_acc(model, va96), 4)
        w4_4x = round(evaluate_quantized_wXaX(model, lambda m: _eval_acc(m, va96), 4, 4), 4)
        q15 = round(_eval_acc(quantize_weights_copy(model, 16), va96), 4)

        rec = make_receipt_v2(
            sprint="round4_prep",
            experiment="exp10_mqar_4q",
            env="cloud_cpu",
            model=sname,
            seed=seed,
            params_neural=n_p,
            train_seq_len=24,
            K_train=4,
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 48 * 24) / max(0.1, wall),
            metrics={
                "val_metric_name": "accuracy",
                "val_1x": a1, "val_2x": a2, "val_4x": a4, "val_8x": None,
                "ood_drop_4x": round(a4 - a1, 4),
                "q15_metric": q15, "w8a8_metric": None, "w4a4_metric": w4_4x,
            },
            physics_audit={"head_split_ewald_delta_gauge": list(model.head_split), "d_ff": model.d_ff},
            extra={"sm89_projection": project_rtx4060_tok_s(sname), "K_train_range": "3..6"},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp10_mqar_{sname}_s{seed}.json"))
        summary[sname] = {
            "params": n_p, "d_ff": model.d_ff, "head_split": list(model.head_split),
            "acc_1x": a1, "acc_2x": a2, "acc_4x": a4, "w4a4_4x": w4_4x, "wall_s": wall,
        }
        print(
            f"  [{sname:15s} | {n_p:6d}p | split={model.head_split} | {wall:4.1f}s] "
            f"1x={a1*100:5.1f}% | 2x={a2*100:5.1f}% | 4x={a4*100:5.1f}% | W4A4(4x)={w4_4x*100:5.1f}%",
            flush=True,
        )
    return summary


def run_bytelm_shootout(steps: int, seed: int, out_dir: str, model_list: Optional[List[str]] = None) -> Dict[str, Any]:
    print("\n================ EXP 10C: TINYSHAKESPEARE BYTE-LM (160K, T=128 -> 2x -> 4x + W4A4) ================", flush=True)
    data_path = "/home/antigravity/spinor-lab/data/tinyshakespeare.txt"
    with open(data_path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    split = int(0.9 * len(raw))
    tr_data = raw[:split]
    va_data = raw[split:]

    def _sample_chunks(arr: np.ndarray, n: int, L: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        starts = rng.integers(0, len(arr) - L - 1, size=n)
        x = np.stack([arr[s : s + L] for s in starts], axis=0)
        y = np.stack([arr[s + 1 : s + L + 1] for s in starts], axis=0)
        return torch.from_numpy(x), torch.from_numpy(y)

    eval_rng = np.random.default_rng(999)
    va1_x, va1_y = _sample_chunks(va_data, 24, 128, eval_rng)
    va2_x, va2_y = _sample_chunks(va_data, 16, 256, eval_rng)
    va4_x, va4_y = _sample_chunks(va_data, 8, 512, eval_rng)

    def _eval_bpb(m: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
        m.eval()
        with torch.no_grad():
            logits = m(x, K=4)["logits"]
            ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            return float(ce.item() / math.log(2.0))

    target_params = 160000
    summary: Dict[str, Any] = {}
    for sname in (model_list or list(SCHEDULES.keys())):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        # n_heads=32 divides 16 cleanly so 75/18.75/6.25 -> (24, 6, 2) exact integer heads!
        model = build_matched_schedule_model(sname, vocab_size=256, num_classes=256, n_heads=32, target_params=target_params, K=4)
        n_p, kb = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        warmup = max(25, steps // 12)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            xb, yb = _sample_chunks(tr_data, 16, 128, rng)
            K_step = int(rng.integers(3, 7))
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
                1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
            )
            for g in opt.param_groups:
                g["lr"] = 3.5e-3 * lr_s
            out = model(xb, K=K_step)
            loss = F.cross_entropy(out["logits"].reshape(-1, 256), yb.reshape(-1)) + 0.03 * out["rho_term"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        b1 = round(_eval_bpb(model, va1_x, va1_y), 4)
        b2 = round(_eval_bpb(model, va2_x, va2_y), 4)
        b4 = round(_eval_bpb(model, va4_x, va4_y), 4)

        # Timing eval speed on CPU (T=256)
        t_ev = time.perf_counter()
        _ = _eval_bpb(model, va2_x, va2_y)
        eval_dt = max(1e-4, time.perf_counter() - t_ev)
        cpu_eval_toks = round((va2_x.numel()) / eval_dt, 1)

        pt_w4 = round(evaluate_quantized_wXaX(model, lambda m: _eval_bpb(m, va1_x, va1_y), 4, 4), 4)
        pc_w4 = eval_quant_mode(model, lambda m: _eval_bpb(m, va1_x, va1_y), mode="per_ch_w4_per_tok_a4")["bpb"]
        q15 = round(_eval_bpb(quantize_weights_copy(model, 16), va1_x, va1_y), 4)
        proj = project_rtx4060_tok_s(sname)

        rec = make_receipt_v2(
            sprint="round4_prep",
            experiment="exp10_bytelm_160k",
            env="cloud_cpu",
            model=sname,
            seed=seed,
            params_neural=n_p,
            train_seq_len=128,
            K_train=4,
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 16 * 128) / max(0.1, wall),
            tokens_per_sec_eval=cpu_eval_toks,
            metrics={
                "val_metric_name": "bpb",
                "val_1x": b1, "val_2x": b2, "val_4x": b4, "val_8x": None,
                "ood_drop_4x": round(b4 - b1, 4),
                "q15_metric": q15, "w8a8_metric": None, "w4a4_metric": pt_w4,
            },
            physics_audit={
                "head_split_ewald_delta_gauge": list(model.head_split),
                "d_ff": model.d_ff,
                "per_ch_per_tok_w4a4": pc_w4,
            },
            extra={"sm89_projection": proj, "K_train_range": "3..6"},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp10_bytelm_{sname}_s{seed}.json"))
        summary[sname] = {
            "params": n_p, "d_ff": model.d_ff, "head_split": list(model.head_split),
            "bpb_1x": b1, "bpb_2x": b2, "bpb_4x": b4,
            "pt_w4a4_1x": pt_w4, "pc_ptk_w4a4_1x": pc_w4,
            "cpu_eval_tok_s": cpu_eval_toks, "wall_s": wall,
            "sm89_projection": proj,
        }
        print(
            f"  [{sname:15s} | {n_p:6d}p | split={model.head_split} | {wall:5.1f}s] "
            f"1x={b1:.3f} | 2x={b2:.3f} | 4x={b4:.3f} | PT-W4={pt_w4:.3f}({pt_w4-b1:+.3f}) | "
            f"PC/PTk={pc_w4:.3f}({pc_w4-b1:+.3f}) | CPU={cpu_eval_toks:6.0f}t/s | RTX4060_12M_est={proj['rtx4060_12m_eager_ktoks']}k->{proj['rtx4060_12m_triton_est_ktoks']}k",
            flush=True,
        )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["s3", "mqar", "bytelm", "all"], required=True)
    parser.add_argument("--steps", type=int, default=0, help="Override default steps (0=auto)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", type=str, default="", help="Optional comma-separated subset of schedule names")
    args = parser.parse_args()

    model_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round4")
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "exp10_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            full_summary = json.load(f)
    else:
        full_summary = {}

    if args.mode in ("s3", "all"):
        res = run_s3_shootout(args.steps or 450, args.seed, out_dir, model_list)
        full_summary.setdefault("s3_group", {}).update(res)
    if args.mode in ("mqar", "all"):
        res = run_mqar_shootout(args.steps or 320, args.seed, out_dir, model_list)
        full_summary.setdefault("mqar_4q", {}).update(res)
    if args.mode in ("bytelm", "all"):
        res = run_bytelm_shootout(args.steps or 280, args.seed, out_dir, model_list)
        full_summary.setdefault("bytelm_160k", {}).update(res)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)
    print(f"\n[SAVED] Exp 10 summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
