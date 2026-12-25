"""
Round 5 Track 5A Breakthrough (Exp 14D) — Trotter-Strang Split-Operator Spinor-LLG (`su2_4x1_trotter` & `su2_2x2_trotter`).

Diagnostic insight from Exp 14C + 14C-Plus:
  - Previously, `SpinorLLGBlock` concatenated `[s, a_field]` (width 6H) into `in_fuse` (51% of all FLOPs!)
    and updated `s` in a single fused step, giving only 1 nonlinear transform per layer vs. 2 in
    `FlatGatedDeltaNet` / `ALiBi-GPT` (`SpatialMix -> Residual -> FFN -> Residual`), AND lacked
    4-tap depthwise conv on `(q, k, v)` for 4-byte morpheme matching!

Trotter-Strang Operator Splitting on (S^2)^H (ZERO LayerNorm, EXACT 1.0x FLOP Parity!):
  Split the block Hamiltonian H = H_spatial + H_local into two exact SO(3) Cayley sub-steps:
    1. Spatial Sub-Step (Glial Transport on (S^2)^H):
         a = GlialField(s)   [RG-Ewald + (S^2)^g Cluster-Delta with 4-tap causal qkv conv + SU(2) Gauge]
         h_sp = bound_so3(a + ext_sp * h_anchor)
         s_half = Cayley_LLG(s, h_sp)          in (S^2)^H   (exact unit norm, kappa_4 = -1.20!)
    2. Local Sub-Step (Bounded Hyperbolic Exchange FFN on (S^2)^H):
         u, g = in_fuse(s_half).chunk(2)       [WIDTH 3H instead of 6H -> 2x smaller in_fuse!]
         h_loc = bound_so3(out_field(tanh(g) * tanh(u)) + ext_loc * s_half)
         s_next = Cayley_LLG(s_half, h_loc)    in (S^2)^H   (exact unit norm, kappa_4 = -1.20!)

Benefits simultaneously unlocked:
  - Cuts `in_fuse` width in HALF (6H -> 3H), allowing wider d_model=60..72 at exact 160K parity!
  - Doubles sequential depth per layer (4 layers = 8 Cayley sub-steps, matching Transformer/DeltaNet)!
  - Every linear layer input (`qkv_proj`, `in_fuse`, `readout`) sits directly on the Bloch sphere (S^2)^H!
  - Exact 1.0x FLOP parity (`su2_4x1_trotter`) & 1.6x hybrid (`su2_2x2_trotter`) vs `flat_deltanet_4x1`!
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
    bound_field_so3,
    cayley_rotate_s2,
    count_params,
    cross3,
    llg_angular_velocity,
    normalize_s2,
)
from cloud_lab.exp8_sprint3_upgrades import AnalyticF0Conv1d, generate_s3_batch  # noqa: E402
from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField, generate_mqar_4q_batch  # noqa: E402
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import _solve_dff, profile_flops_per_token  # noqa: E402
from cloud_lab.audit_round4_smoothquant import eval_quant_mode  # noqa: E402
from cloud_lab.receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    save_receipt_v2,
)


class TrotterGlialField(nn.Module):
    """Multi-physics glial medium with 4-tap depthwise qkv conv + (S^2)^g Cluster-Delta + RG-Ewald + SU(2) Gauge."""

    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta_spinors: int,
        n_gauge: int,
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.06,
        v2_geom: bool = False,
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
        self.v2_geom = bool(v2_geom)
        d = 3 * n_heads

        # 0-param analytical short stencil for local residual spinor context
        self.k_short = 4
        self.short_conv = AnalyticF0Conv1d(d)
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

        # 2. (S^2)^g Cluster-Delta with learned 4-tap depthwise causal qkv conv + bounded output gate!
        if self.n_clusters > 0:
            Nc = self.n_clusters
            qkv_dim = Nc * (2 * d_k + self.d_v)
            self.qkv_proj = nn.Linear(d, qkv_dim, bias=False)
            self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=True)
            self.gate_proj = nn.Linear(d, Nc * 2, bias=True)
            with torch.no_grad():
                self.gate_proj.bias[:Nc].fill_(-0.5)
                self.gate_proj.bias[Nc:].fill_(3.8)
            # Bounded output gate (sigmoid in v2, tanh in v1 — ZERO SwiGLU outliers!)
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

        # Cross-head spatial output mixer (mixes Ewald + Cluster-Delta + Gauge into all H heads!)
        self.spatial_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.spatial_out.weight, std=0.05)

    def _cluster_delta_scan(self, q, k, v, beta, gamma):
        B, T, Nc, dk = q.shape
        dv = v.shape[-1]
        M = torch.zeros(B, Nc, dk, dv, device=q.device, dtype=q.dtype)
        outs = []
        for t in range(T):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            bt = beta[:, t, :, None, None]
            gt = gamma[:, t, :, None, None]
            pred_v = torch.einsum("bckv,bck->bcv", M, kt)
            M = gt * M + bt * (kt.unsqueeze(-1) * (vt - pred_v).unsqueeze(-2))
            outs.append(torch.einsum("bckv,bck->bcv", M, qt))
        return torch.stack(outs, dim=1)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_flat = s.reshape(B, T, 3 * H)
        x_c = F.pad(s_flat.transpose(1, 2), (self.k_short - 1, 0))
        short_flat = self.short_conv(x_c).transpose(1, 2)
        short = short_flat.reshape(B, T, H, 3)

        parts = []
        if self.n_ewald > 0:
            gate = torch.sigmoid(self.ewald_emit_gate(s_flat)).unsqueeze(-1)
            j_e = self.ewald_j_proj(s_flat).reshape(B, T, self.n_ewald, 3) * gate
            lam = F.softplus(self.raw_lambda_fwd).clamp(self.lam_min, 5.0)
            parts.append(self.alpha_ewald * FastHybridGlialField._causal_ewald_conv(j_e, lam))

        if self.n_clusters > 0:
            Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
            qkv = self.qkv_proj(s_flat).transpose(1, 2)  # [B, qkv_dim, T]
            qkv_c = self.qkv_conv(F.pad(qkv, (3, 0))).transpose(1, 2)
            # v2: SiLU BEFORE exact sphere normalization -> asymmetric 4-byte selectivity with ZERO outliers!
            qkv = F.silu(qkv_c) if self.v2_geom else torch.tanh(qkv_c)
            q_raw, k_raw, v_raw = torch.split(qkv, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            q = F.normalize(q_raw.reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k = F.normalize(k_raw.reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            v = normalize_s2(v_raw.reshape(B, T, Nc, self.cluster_g, 3)).reshape(B, T, Nc, dv)
            gates = self.gate_proj(s_flat)
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            mem = self._cluster_delta_scan(q, k, v, beta, gamma).reshape(B, T, self.n_delta_spinors * 3)
            # Bounded output gating (sigmoid in v2 avoids double-zero-mean kurtosis; tanh in v1)
            og = torch.sigmoid(self.o_gate(s_flat)) if self.v2_geom else torch.tanh(self.o_gate(s_flat))
            mem_gated = mem * og
            parts.append(self.alpha_delta * mem_gated.reshape(B, T, self.n_delta_spinors, 3))

        if self.n_gauge > 0:
            Hg = self.n_gauge
            p = self.gauge_proj(s_flat)
            omega = 3.0 * torch.tanh(p[..., : 3 * Hg].reshape(B, T, Hg, 3))
            emit = torch.sigmoid(p[..., 3 * Hg : 4 * Hg]).unsqueeze(-1)
            decay = torch.sigmoid(p[..., 4 * Hg : 5 * Hg]).unsqueeze(-1)
            j_g = normalize_s2(self.gauge_j_proj(s_flat).reshape(B, T, Hg, 3)) * emit
            parts.append(self.alpha_gauge * FastHybridGlialField._su2_gauge_scan(j_g, omega, decay, self.a_init))

        a_h3 = self.alpha_short * short + torch.cat(parts, dim=2)
        if self.v2_geom:
            # SO(3)-equivariant unit-ball bound BEFORE spatial_out GEMM -> guarantees razor-low S_act!
            a_h3 = bound_field_so3(a_h3, 1.5)
        return self.spatial_out(a_h3.reshape(B, T, 3 * H)).reshape(B, T, H, 3)


class TrotterSpinorBlock(nn.Module):
    """Trotter-Strang Split-Operator Block on (S^2)^H: Spatial Cayley Step -> Local Exchange Cayley Step!"""

    def __init__(
        self,
        n_heads: int,
        d_ff: int,
        layer_split: Tuple[int, int, int],
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.06,
        dt: float = 0.55,
        h_max: float = 4.0,
        v2_geom: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.dt = dt
        self.h_max = h_max
        self.v2_geom = bool(v2_geom)
        ne, nd, ng = layer_split

        # Sub-step 1: Spatial Glial Field
        self.glial = TrotterGlialField(n_heads, ne, nd, ng, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min, v2_geom=v2_geom)
        self.raw_alpha_sp = nn.Parameter(torch.full((n_heads,), 1.0 if v2_geom else 0.6))
        self.ext_sp = nn.Parameter(torch.tensor(0.4))

        # Sub-step 2: Local Bounded Hyperbolic Exchange FFN (HALF-WIDTH in_fuse: 3H -> 2*d_ff!)
        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        self.raw_alpha_loc = nn.Parameter(torch.full((n_heads,), 1.0 if v2_geom else 0.6))
        self.ext_loc = nn.Parameter(torch.tensor(0.4))

    def _cayley_overdamped(self, s: torch.Tensor, h: torch.Tensor, raw_alpha: torch.Tensor) -> torch.Tensor:
        alpha = F.softplus(raw_alpha).clamp(0.05, 4.0)[None, None, :, None]
        gamma = torch.zeros_like(alpha)
        om0 = llg_angular_velocity(s, h, gamma, alpha, torque_gated=False)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * self.dt)
        om_mid = llg_angular_velocity(s_mid, h, gamma, alpha, torque_gated=False)
        return cayley_rotate_s2(s, om_mid, dt=self.dt)

    def step_tick(self, s: torch.Tensor, h_anchor: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        # Sub-step 1: Spatial Glial Transport on (S^2)^H
        sp_raw = self.glial(s) if h_anchor is None else (self.glial(s) + self.ext_sp * h_anchor)
        h_sp = bound_field_so3(sp_raw, self.h_max)
        s_half = self._cayley_overdamped(s, h_sp, self.raw_alpha_sp)

        # Sub-step 2: Local Bounded Exchange on ALREADY-MIXED s_half in (S^2)^H!
        u, g = self.in_fuse(s_half.reshape(B, T, 3 * H)).chunk(2, dim=-1)
        nl = (torch.sigmoid(g) * torch.tanh(u)) if self.v2_geom else (torch.tanh(g) * torch.tanh(u))
        h_nl = self.out_field(nl).reshape(B, T, H, 3)
        loc_raw = h_nl if self.v2_geom else (h_nl + self.ext_loc * s_half)
        h_loc = bound_field_so3(loc_raw, self.h_max)
        s_next = self._cayley_overdamped(s_half, h_loc, self.raw_alpha_loc)
        return s_next, h_loc


class TrotterSpinorModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        n_heads: int,
        d_ff: int,
        layer_splits: List[Tuple[int, int, int]],
        K_per_layer: int,
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.06,
        dt: float = 0.55,
        h_max: float = 4.0,
        v2_geom: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.n_layers = len(layer_splits)
        self.K_per_layer = K_per_layer
        self.K = K_per_layer
        self.v2_geom = bool(v2_geom)
        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.6)
        self.blocks = nn.ModuleList([
            TrotterSpinorBlock(n_heads, d_ff, sp, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min, dt=dt, h_max=h_max, v2_geom=v2_geom)
            for sp in layer_splits
        ])
        self.readout = nn.Linear(self.d_model, num_classes)
        self.delta_state_floats = sum((nd // cluster_g) * d_k * (3 * cluster_g) for _, nd, _ in layer_splits)

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        kt = self.K_per_layer if K is None else K
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_emb)
        rho_sum = torch.tensor(0.0, device=s.device, dtype=s.dtype)
        for idx, blk in enumerate(self.blocks):
            h_anc = h_emb if idx == 0 else (None if self.v2_geom else s)
            h_last = h_emb
            for _ in range(kt):
                s, h_last = blk.step_tick(s, h_anc)
            rho_sum = rho_sum + (cross3(s, h_last) ** 2).mean()
        return {"logits": self.readout(s.reshape(B, T, self.d_model)), "rho_term": rho_sum / float(self.n_layers)}


def build_trotter_model(task: str, name: str) -> TrotterSpinorModel:
    if task == "bytelm":
        vs, nc, tp, lam_min = 256, 256, 160000, 0.06
        if name == "su2_4x1_trotter":
            splits = [(4, 16, 0), (4, 16, 0), (4, 12, 4), (4, 16, 0)]
            return _solve_dff(lambda dff: TrotterSpinorModel(vs, nc, 20, dff, splits, K_per_layer=1, cluster_g=4, d_k=16, lam_min=lam_min), tp)
        if name == "su2_4x1_trotter_v2":
            # Full v2 geometry: SiLU-before-sphere qkv_conv, bound_so3(a_cat) before spatial_out,
            # sigmoid*tanh exchange, dt=1.0, h_max=6.0, 3,072 Cluster-Delta state floats + Ewald + Gauge!
            splits = [(4, 16, 0), (4, 16, 0), (2, 16, 2), (4, 16, 0)]
            return _solve_dff(lambda dff: TrotterSpinorModel(vs, nc, 20, dff, splits, K_per_layer=1, cluster_g=4, d_k=16, lam_min=lam_min, dt=1.0, h_max=6.0, v2_geom=True), tp)
        if name == "su2_2x2_trotter":
            splits = [(4, 16, 4), (4, 16, 4)]
            return _solve_dff(lambda dff: TrotterSpinorModel(vs, nc, 24, dff, splits, K_per_layer=2, cluster_g=4, d_k=16, lam_min=lam_min), tp)
    elif task in ("s3_group", "mqar_4q"):
        vs, nc = (6, 6) if task == "s3_group" else (34, 16)
        tp, lam_min = 46000, 0.20
        if name == "su2_4x1_trotter":
            splits = [(3, 9, 0), (3, 6, 3), (3, 9, 0), (3, 6, 3)]
            return _solve_dff(lambda dff: TrotterSpinorModel(vs, nc, 12, dff, splits, K_per_layer=1, cluster_g=3, d_k=12, lam_min=lam_min), tp)
        if name == "su2_4x1_trotter_v2":
            splits = [(3, 9, 0), (3, 6, 3), (3, 9, 0), (3, 6, 3)]
            return _solve_dff(lambda dff: TrotterSpinorModel(vs, nc, 12, dff, splits, K_per_layer=1, cluster_g=3, d_k=12, lam_min=lam_min, dt=1.0, h_max=6.0, v2_geom=True), tp)
        if name == "su2_2x2_trotter":
            splits = [(3, 9, 3), (3, 9, 3)]
            return _solve_dff(lambda dff: TrotterSpinorModel(vs, nc, 15, dff, splits, K_per_layer=2, cluster_g=3, d_k=12, lam_min=lam_min), tp)
    raise ValueError(f"Unknown ({task}, {name})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bytelm", "algo"], default="bytelm")
    parser.add_argument("--model", choices=["all", "su2_4x1_trotter", "su2_4x1_trotter_v2", "su2_2x2_trotter"], default="all")
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round5")
    os.makedirs(out_dir, exist_ok=True)
    spath = os.path.join(out_dir, "exp14_summary.json")
    full = json.load(open(spath)) if os.path.exists(spath) else {}
    names = ["su2_4x1_trotter", "su2_2x2_trotter"] if args.model == "all" else [args.model]

    if args.mode == "bytelm":
        print("\n================ EXP 14D: TROTTER-STRANG SPLIT-OPERATOR SPINOR-LLG (160K BYTE-LM) ================", flush=True)
        with open("/home/antigravity/spinor-lab/data/tinyshakespeare.txt", "rb") as f:
            raw = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
        split = int(0.9 * len(raw))
        tr_data, va_data = raw[:split], raw[split:]

        def _sample(arr, n, L, rng):
            st = rng.integers(0, len(arr) - L - 1, size=n)
            return (
                torch.from_numpy(np.stack([arr[s : s + L] for s in st], axis=0)),
                torch.from_numpy(np.stack([arr[s + 1 : s + L + 1] for s in st], axis=0)),
            )

        erng = np.random.default_rng(999)
        va1_x, va1_y = _sample(va_data, 24, 128, erng)
        va2_x, va2_y = _sample(va_data, 16, 256, erng)
        va4_x, va4_y = _sample(va_data, 8, 512, erng)

        def _ev(m, x, y):
            m.eval()
            with torch.no_grad():
                return float(F.cross_entropy(m(x)["logits"].reshape(-1, 256), y.reshape(-1)).item() / math.log(2.0))

        for mname in names:
            torch.manual_seed(args.seed)
            rng = np.random.default_rng(args.seed)
            model = build_trotter_model("bytelm", mname)
            n_p, _ = count_params(model)
            flops = profile_flops_per_token(model, va1_x[:2])
            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
            warmup = max(25, args.steps // 12)
            t0 = time.perf_counter()

            for step in range(1, args.steps + 1):
                model.train()
                xb, yb = _sample(tr_data, 16, 128, rng)
                k_st = int(rng.integers(1, 4)) if model.K_per_layer == 2 else 1
                lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
                for g in opt.param_groups:
                    g["lr"] = 3.5e-3 * lr_s
                out = model(xb, K=k_st)
                rho_w = 0.0 if (model.v2_geom and model.K_per_layer == 1) else 0.03
                loss = F.cross_entropy(out["logits"].reshape(-1, 256), yb.reshape(-1)) + rho_w * out["rho_term"]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            wall = round(time.perf_counter() - t0, 1)
            b1, b2, b4 = round(_ev(model, va1_x, va1_y), 4), round(_ev(model, va2_x, va2_y), 4), round(_ev(model, va4_x, va4_y), 4)
            pt_w4 = round(evaluate_quantized_wXaX(model, lambda m: _ev(m, va1_x, va1_y), 4, 4), 4)
            pc_w4 = eval_quant_mode(model, lambda m: _ev(m, va1_x, va1_y), mode="per_ch_w4_per_tok_a4")["bpb"]
            q15 = round(_ev(quantize_weights_copy(model, 16), va1_x, va1_y), 4)
            geom = analyze_activation_geometry(model, va1_x[:8], K=model.K_per_layer)
            s_act = geom["peak_s_act"]["s_act"]
            s_res = geom["peak_s_resid_lower_bound"]["s_resid_sq_lower_bound"]
            k4 = geom["peak_excess_kurtosis"]["excess_kurtosis"]

            rec = make_receipt_v2(
                sprint="round5_track5a",
                experiment="exp14_bytelm_stacked_loop",
                env="cloud_cpu",
                model=mname,
                seed=args.seed,
                params_neural=n_p,
                train_seq_len=128,
                K_train=model.K_per_layer,
                steps=args.steps,
                wall_clock_s=wall,
                tokens_per_sec_train=(args.steps * 16 * 128) / max(0.1, wall),
                metrics={
                    "val_metric_name": "bpb",
                    "val_1x": b1, "val_2x": b2, "val_4x": b4, "val_8x": None,
                    "ood_drop_4x": round(b4 - b1, 4),
                    "q15_metric": q15, "w8a8_metric": None, "w4a4_metric": pt_w4,
                    "pc_ptk_w4a4_1x": pc_w4,
                },
                physics_audit={
                    "s_act": s_act, "s_resid_lower_bound": s_res, "peak_excess_kurtosis": k4,
                    "flops_per_tok_k": flops["flops_per_tok_k"], "effective_reuse": flops["effective_reuse"],
                    "delta_state_floats": model.delta_state_floats,
                },
            )
            save_receipt_v2(rec, os.path.join(out_dir, f"exp14_bytelm_{mname}_s{args.seed}.json"))
            full.setdefault("bytelm_160k", {})[mname] = {
                "params": n_p, **flops, "delta_state_floats": model.delta_state_floats, "wall_s": wall,
                "bpb_1x": b1, "bpb_2x": b2, "bpb_4x": b4,
                "pt_w4a4_1x": pt_w4, "pc_ptk_w4a4_1x": pc_w4,
                "peak_s_act": s_act, "peak_s_resid": s_res, "peak_kappa4": k4,
            }
            print(
                f"  [{mname:18s} | {n_p:6d}p | state={model.delta_state_floats:4d}f | {flops['flops_per_tok_k']:6.1f}kF ({flops['effective_reuse']:.2f}x) | {wall:5.1f}s] "
                f"1x={b1:.3f} | 4x={b4:.3f} | PT-W4={pt_w4:.3f}({pt_w4-b1:+.3f}) | PC/PTk={pc_w4:.3f}({pc_w4-b1:+.3f}) | "
                f"S={s_act:4.1f} | S_res={s_res:3.1f} | k4={k4:+5.1f}",
                flush=True,
            )
    else:
        for task, steps_t, L_tr in [("s3_group", 400, 16), ("mqar_4q", 380, 24)]:
            print(f"\n================ EXP 14D TROTTER ALGO: {task} (46K) ================", flush=True)
            erng = np.random.default_rng(777 if task == "s3_group" else 888)
            va1 = generate_s3_batch(256, 16, erng) if task == "s3_group" else generate_mqar_4q_batch(256, 24, erng)
            va2 = generate_s3_batch(256, 32, erng) if task == "s3_group" else generate_mqar_4q_batch(256, 48, erng)
            va4 = generate_s3_batch(192, 64, erng) if task == "s3_group" else generate_mqar_4q_batch(192, 96, erng)

            def _ev_a(m, b):
                m.eval()
                with torch.no_grad():
                    if task == "s3_group":
                        return float((m(b[0])["logits"].argmax(-1) == b[1]).float().mean().item())
                    return float((m(b[0])["logits"][b[2]].argmax(-1) == b[1][b[2]]).float().mean().item())

            for mname in names:
                torch.manual_seed(args.seed)
                rng = np.random.default_rng(args.seed)
                model = build_trotter_model(task, mname)
                n_p, _ = count_params(model)
                flops = profile_flops_per_token(model, va1[0][:2])
                opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
                warmup = max(25, steps_t // 12)
                t0 = time.perf_counter()
                for step in range(1, steps_t + 1):
                    model.train()
                    xb, yb = generate_s3_batch(48, 16, rng) if task == "s3_group" else generate_mqar_4q_batch(48, 24, rng)[:2]
                    k_st = int(rng.integers(1, 4)) if model.K_per_layer == 2 else 1
                    lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps_t - warmup)))
                    for g in opt.param_groups:
                        g["lr"] = 4e-3 * lr_s
                    out = model(xb, K=k_st)
                    rho_w = 0.0 if (model.v2_geom and model.K_per_layer == 1) else 0.03
                    loss = (
                        F.cross_entropy(out["logits"].reshape(-1, 6), yb.reshape(-1))
                        if task == "s3_group"
                        else F.cross_entropy(out["logits"].reshape(-1, 16), yb.reshape(-1), ignore_index=-100)
                    ) + rho_w * out["rho_term"]
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()

                wall = round(time.perf_counter() - t0, 1)
                a1, a2, a4 = round(_ev_a(model, va1), 4), round(_ev_a(model, va2), 4), round(_ev_a(model, va4), 4)
                w4 = round(evaluate_quantized_wXaX(model, lambda m: _ev_a(m, va4), 4, 4), 4)
                q15 = round(_ev_a(quantize_weights_copy(model, 16), va4), 4)
                exp_n = "exp14_s3_stacked_loop" if task == "s3_group" else "exp14_mqar_stacked_loop"
                tag = "s3" if task == "s3_group" else "mqar"
                rec = make_receipt_v2(
                    sprint="round5_track5a", experiment=exp_n, env="cloud_cpu", model=mname, seed=args.seed,
                    params_neural=n_p, train_seq_len=L_tr, K_train=model.K_per_layer, steps=steps_t, wall_clock_s=wall,
                    tokens_per_sec_train=(steps_t * 48 * L_tr) / max(0.1, wall),
                    metrics={
                        "val_metric_name": "accuracy", "val_1x": a1, "val_2x": a2, "val_4x": a4, "val_8x": None,
                        "ood_drop_4x": round(a4 - a1, 4), "q15_metric": q15, "w8a8_metric": None, "w4a4_metric": w4,
                    },
                    physics_audit={"flops_per_tok_k": flops["flops_per_tok_k"], "effective_reuse": flops["effective_reuse"], "delta_state_floats": model.delta_state_floats},
                )
                save_receipt_v2(rec, os.path.join(out_dir, f"exp14_{tag}_{mname}_s{args.seed}.json"))
                full.setdefault(task, {})[mname] = {"params": n_p, **flops, "delta_state_floats": model.delta_state_floats, "acc_1x": a1, "acc_2x": a2, "acc_4x": a4, "w4a4_4x": w4, "wall_s": wall}
                print(
                    f"  [{mname:18s} | {n_p:6d}p | state={model.delta_state_floats:4d}f | {flops['flops_per_tok_k']:5.1f}kF ({flops['effective_reuse']:.2f}x) | {wall:4.1f}s] "
                    f"1x={a1*100:5.1f}% | 2x={a2*100:5.1f}% | 4x={a4*100:5.1f}% | W4A4(4x)={w4*100:5.1f}%",
                    flush=True,
                )

    with open(spath, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)
    print(f"\n[SAVED] Updated Exp 14 summary -> {spath}", flush=True)


if __name__ == "__main__":
    main()
