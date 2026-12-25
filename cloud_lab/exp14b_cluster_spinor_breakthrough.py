"""
Round 5 Track 5A-Plus (Exp 14B-Cluster) — Breaking the Pure-FP32 Expressivity Gap via
Spherical Spinor-Cluster Polarizability ((S^2)^g Matrix Memory, d_k=16, d_v=3g) + Heterogeneous Stack!

Diagnostic discovery from Exp 14C Batch 1 & 2:
  - `su2_4x1_stack` (0.91x FLOPs) ALREADY beat `alibi_gpt_4x1` (0.99x FLOPs) on ALL metrics
    (4x BPB 3.068 vs 3.083, PT-W4 3.183 vs 3.440, PC/PTk 3.165 vs 3.216).
  - `su2_2x2_stack` (1.64x FLOPs) beat both `alibi_gpt` and `su2_4x1_stack` (4x BPB 3.021,
    S_act=4.5, S_res=2.4, k4=-0.2, PC/PTk=+0.010).
  - Why did `flat_deltanet_4x1` still lead in FP32 (2.841 vs 3.021)?
    STATE CAPACITY ASYMMETRY: `flat_deltanet_4x1` holds 4 layers x 4 heads x (16 x 16) = 4,096
    associative state floats, whereas `su2_2x2_stack` (d_k=8, d_v=3) held only 288 floats (14.2x smaller!).

Mathematical Invention — Spherical Spinor-Cluster Polarizability on (S^2)^g:
  Group g=4 unit spinors into a single associative cluster value v_t in (S^2)^4 subset [-1, 1]^12
  (each 3-coord triplet strictly normalized to S^2!), paired with a unit-sphere key k_t in S^{15}
  (d_k=16):
      M_t = gamma_t * M_{t-1} + beta_t * k_t (v_t - M_{t-1}^T k_t)^T   in R^{16 x 12}
      a_cluster_t = M_t^T q_t   in R^{12} -> reshaped to [g=4, 3] bounded spinor fields!
  Because ||k_t||_2 = 1 and every 3-coord triplet of v_t lies on S^2, (I - beta k k^T) remains
  provably contractive with compact Bloch-sphere statistics, while multiplying recurrent state
  capacity 6x-10x at ZERO LayerNorm and 1.0x-1.7x FLOP parity!

Tests two architectures at exact 160K Byte-LM parity (identical eval & 220-step budget to Exp 14C!)
plus 46K S_3 & 4-Query MQAR verification:
  1. `su2_2x2_cluster`     : L=2 x K=2, H=24 (8 Ewald + 12 Cluster-Delta [3x(16x12)] + 4 Gauge), ~1.6x FLOPs
  2. `su2_4x1_cluster_het` : L=4 x K=1, H=20 (Heterogeneous Multi-Physics Stack:
                              L0: 8 Ewald + 12 Cluster-Delta [3x(16x12)]
                              L1: 4 Ewald + 16 Cluster-Delta [4x(16x12)]
                              L2: 8 Ewald +  8 Cluster-Delta [2x(16x12)] + 4 Gauge
                              L3: 4 Ewald + 16 Cluster-Delta [4x(16x12)]), exact ~1.0x FLOP parity!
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


class ClusterSpinorGlialField(nn.Module):
    """Multi-physics glial medium with Spherical Spinor-Cluster Polarizability M_t in R^{d_k x (3g)}."""

    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta_spinors: int,
        n_gauge: int,
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.06,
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
        d = 3 * n_heads

        # 0-param analytical short stencil (Upgrade B)
        self.k_short = 4
        self.short_conv = AnalyticF0Conv1d(d)
        self.alpha_short = nn.Parameter(torch.tensor(0.5))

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

        # 2. Spherical Spinor-Cluster Delta-Rule Polarizability (M_t in R^{d_k x 3g}, v_t in (S^2)^g!)
        if self.n_clusters > 0:
            Nc = self.n_clusters
            self.q_proj = nn.Linear(d, Nc * d_k, bias=False)
            self.k_proj = nn.Linear(d, Nc * d_k, bias=False)
            self.v_proj = nn.Linear(d, Nc * self.d_v, bias=False)
            self.gate_proj = nn.Linear(d, Nc * 2, bias=True)
            with torch.no_grad():
                self.gate_proj.bias[:Nc].fill_(-0.5)
                self.gate_proj.bias[Nc:].fill_(4.0)
            self.alpha_delta = nn.Parameter(torch.tensor(0.9))
        else:
            self.q_proj = self.k_proj = self.v_proj = self.gate_proj = self.alpha_delta = None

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

    def _cluster_delta_scan(
        self,
        q: torch.Tensor,      # [B, T, Nc, dk]
        k: torch.Tensor,      # [B, T, Nc, dk]
        v: torch.Tensor,      # [B, T, Nc, dv]  (every 3-triplet normalized on S^2!)
        beta: torch.Tensor,   # [B, T, Nc]
        gamma: torch.Tensor,  # [B, T, Nc]
    ) -> torch.Tensor:
        B, T, Nc, dk = q.shape
        dv = v.shape[-1]
        M = torch.zeros(B, Nc, dk, dv, device=q.device, dtype=q.dtype)
        outs = []
        for t in range(T):
            kt = k[:, t]
            vt = v[:, t]
            qt = q[:, t]
            bt = beta[:, t, :, None, None]
            gt = gamma[:, t, :, None, None]
            pred_v = torch.einsum("bckv,bck->bcv", M, kt)
            err = vt - pred_v
            M = gt * M + bt * (kt.unsqueeze(-1) * err.unsqueeze(-2))
            outs.append(torch.einsum("bckv,bck->bcv", M, qt))
        return torch.stack(outs, dim=1)  # [B, T, Nc, dv]

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_flat = s.reshape(B, T, 3 * H)
        x_c = F.pad(s_flat.transpose(1, 2), (self.k_short - 1, 0))
        short_flat = self.short_conv(x_c).transpose(1, 2)
        short = short_flat.reshape(B, T, H, 3)
        dip_flat = s_flat + short_flat

        parts = []
        if self.n_ewald > 0:
            gate = torch.sigmoid(self.ewald_emit_gate(s_flat)).unsqueeze(-1)
            j_e = self.ewald_j_proj(s_flat).reshape(B, T, self.n_ewald, 3) * gate
            lam = F.softplus(self.raw_lambda_fwd).clamp(self.lam_min, 5.0)
            parts.append(self.alpha_ewald * FastHybridGlialField._causal_ewald_conv(j_e, lam))

        if self.n_clusters > 0:
            Nc = self.n_clusters
            q = F.normalize(self.q_proj(s_flat).reshape(B, T, Nc, self.d_k), dim=-1, eps=1e-6)
            k = F.normalize(self.k_proj(dip_flat).reshape(B, T, Nc, self.d_k), dim=-1, eps=1e-6)
            # Enforce exact Bloch-sphere (S^2)^g unit norm on EVERY 3-coord triplet of v!
            v_s2 = normalize_s2(self.v_proj(dip_flat).reshape(B, T, Nc, self.cluster_g, 3))
            v = v_s2.reshape(B, T, Nc, self.d_v)
            gates = self.gate_proj(dip_flat)
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            mem = self._cluster_delta_scan(q, k, v, beta, gamma)  # [B, T, Nc, 3*g]
            parts.append(self.alpha_delta * mem.reshape(B, T, self.n_delta_spinors, 3))

        if self.n_gauge > 0:
            Hg = self.n_gauge
            p = self.gauge_proj(s_flat)
            omega = 3.0 * torch.tanh(p[..., : 3 * Hg].reshape(B, T, Hg, 3))
            emit = torch.sigmoid(p[..., 3 * Hg : 4 * Hg]).unsqueeze(-1)
            decay = torch.sigmoid(p[..., 4 * Hg : 5 * Hg]).unsqueeze(-1)
            j_g = normalize_s2(self.gauge_j_proj(s_flat).reshape(B, T, Hg, 3)) * emit
            parts.append(self.alpha_gauge * FastHybridGlialField._su2_gauge_scan(j_g, omega, decay, self.a_init))

        return self.alpha_short * short + torch.cat(parts, dim=2)


class ClusterSpinorBlock(nn.Module):
    def __init__(
        self,
        n_heads: int,
        d_ff: int,
        layer_split: Tuple[int, int, int],
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.06,
        dt: float = 0.5,
        h_max: float = 4.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.dt = dt
        self.h_max = h_max
        ne, nd, ng = layer_split
        self.glial = ClusterSpinorGlialField(n_heads, ne, nd, ng, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min)
        self.in_fuse = nn.Linear(2 * self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        self.linear_ex = nn.Linear(2 * self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        nn.init.normal_(self.linear_ex.weight, std=0.05)
        self.raw_alpha = nn.Parameter(torch.full((n_heads,), 0.5))
        self.ext_scale = nn.Parameter(torch.tensor(0.6))

    def step_tick(self, s: torch.Tensor, h_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        a_field = self.glial(s)
        cat = torch.cat([s.reshape(B, T, 3 * H), a_field.reshape(B, T, 3 * H)], dim=-1)
        u, g = self.in_fuse(cat).chunk(2, dim=-1)
        h_nl = self.out_field(torch.tanh(g) * torch.tanh(u))
        h_lin = self.linear_ex(cat)
        h_raw = (h_nl + h_lin).reshape(B, T, H, 3) + self.ext_scale * h_anchor
        h = bound_field_so3(h_raw, self.h_max)
        alpha = F.softplus(self.raw_alpha).clamp(0.05, 4.0)[None, None, :, None]
        gamma = torch.zeros_like(alpha)
        om0 = llg_angular_velocity(s, h, gamma, alpha, torque_gated=False)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * self.dt)
        om_mid = llg_angular_velocity(s_mid, h, gamma, alpha, torque_gated=False)
        return cayley_rotate_s2(s, om_mid, dt=self.dt), h


class ClusterStackedSpinorModel(nn.Module):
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
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.n_layers = len(layer_splits)
        self.K_per_layer = K_per_layer
        self.K = K_per_layer
        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.6)
        self.blocks = nn.ModuleList([
            ClusterSpinorBlock(n_heads, d_ff, sp, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min)
            for sp in layer_splits
        ])
        self.readout = nn.Linear(self.d_model, num_classes)
        # Count total recurrent Delta state floats across all layers
        self.delta_state_floats = sum((nd // cluster_g) * d_k * (3 * cluster_g) for _, nd, _ in layer_splits)

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        kt = self.K_per_layer if K is None else K
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_emb)
        rho_sum = torch.tensor(0.0, device=s.device, dtype=s.dtype)
        for idx, blk in enumerate(self.blocks):
            h_anc = h_emb if idx == 0 else s
            h_last = h_anc
            for _ in range(kt):
                s, h_last = blk.step_tick(s, h_anc)
            rho_sum = rho_sum + (cross3(s, h_last) ** 2).mean()
        return {"logits": self.readout(s.reshape(B, T, self.d_model)), "rho_term": rho_sum / float(self.n_layers)}


def build_cluster_model(task: str, name: str) -> ClusterStackedSpinorModel:
    if task == "bytelm":
        vs, nc, tp, lam_min = 256, 256, 160000, 0.06
        if name == "su2_2x2_cluster":
            # H=24 (d=72): 8 Ewald + 12 Cluster-Delta (3 clusters x 16x12 = 576/layer -> 1,152 floats!) + 4 Gauge
            splits = [(8, 12, 4), (8, 12, 4)]
            return _solve_dff(lambda dff: ClusterStackedSpinorModel(vs, nc, 24, dff, splits, K_per_layer=2, cluster_g=4, d_k=16, lam_min=lam_min), tp)
        if name == "su2_4x1_cluster_het":
            # H=16 (d=48): Heterogeneous 4-layer exact 1.0x FLOP parity!
            # L0: 4 Ewald + 12 ClusterDelta (3x16x12), L1: 4 Ewald + 12 ClusterDelta,
            # L2: 4 Ewald + 8 ClusterDelta + 4 Gauge, L3: 4 Ewald + 12 ClusterDelta -> 2,112 Delta floats!
            splits = [(4, 12, 0), (4, 12, 0), (4, 8, 4), (4, 12, 0)]
            return _solve_dff(lambda dff: ClusterStackedSpinorModel(vs, nc, 16, dff, splits, K_per_layer=1, cluster_g=4, d_k=16, lam_min=lam_min), tp)
    elif task in ("s3_group", "mqar_4q"):
        vs, nc = (6, 6) if task == "s3_group" else (34, 16)
        tp, lam_min = 46000, 0.20
        if name == "su2_2x2_cluster":
            # H=12: 4 Ewald + 6 Cluster-Delta (2 clusters x 12x9) + 2 Gauge
            splits = [(4, 6, 2), (4, 6, 2)]
            return _solve_dff(lambda dff: ClusterStackedSpinorModel(vs, nc, 12, dff, splits, K_per_layer=2, cluster_g=3, d_k=12, lam_min=lam_min), tp)
        if name == "su2_4x1_cluster_het":
            # H=8: L0:(2,6,0), L1:(2,6,0), L2:(2,3,3), L3:(2,6,0)
            splits = [(2, 6, 0), (2, 6, 0), (2, 3, 3), (2, 6, 0)]
            return _solve_dff(lambda dff: ClusterStackedSpinorModel(vs, nc, 8, dff, splits, K_per_layer=1, cluster_g=3, d_k=12, lam_min=lam_min), tp)
    raise ValueError(f"Unknown ({task}, {name})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bytelm", "algo"], default="bytelm")
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round5")
    os.makedirs(out_dir, exist_ok=True)
    spath = os.path.join(out_dir, "exp14_summary.json")
    full = json.load(open(spath)) if os.path.exists(spath) else {}

    names = ["su2_2x2_cluster", "su2_4x1_cluster_het"]

    if args.mode == "bytelm":
        print("\n================ EXP 14C-PLUS: SPHERICAL CLUSTER-DELTA SPINOR (160K BYTE-LM) ================", flush=True)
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
            model = build_cluster_model("bytelm", mname)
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
                loss = F.cross_entropy(out["logits"].reshape(-1, 256), yb.reshape(-1)) + 0.03 * out["rho_term"]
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
                f"  [{mname:20s} | {n_p:6d}p | state={model.delta_state_floats:4d}f | {flops['flops_per_tok_k']:6.1f}kF ({flops['effective_reuse']:.2f}x) | {wall:5.1f}s] "
                f"1x={b1:.3f} | 4x={b4:.3f} | PT-W4={pt_w4:.3f}({pt_w4-b1:+.3f}) | PC/PTk={pc_w4:.3f}({pc_w4-b1:+.3f}) | "
                f"S={s_act:4.1f} | S_res={s_res:3.1f} | k4={k4:+5.1f}",
                flush=True,
            )
    else:
        # Algo check on both S_3 & MQAR for both cluster models!
        for task, steps_t, L_tr in [("s3_group", 400, 16), ("mqar_4q", 380, 24)]:
            print(f"\n================ EXP 14B-CLUSTER ALGO: {task} (46K) ================", flush=True)
            erng = np.random.default_rng(777 if task == "s3_group" else 888)
            if task == "s3_group":
                va1 = generate_s3_batch(256, 16, erng)
                va2 = generate_s3_batch(256, 32, erng)
                va4 = generate_s3_batch(192, 64, erng)
            else:
                va1 = generate_mqar_4q_batch(256, 24, erng)
                va2 = generate_mqar_4q_batch(256, 48, erng)
                va4 = generate_mqar_4q_batch(192, 96, erng)

            def _ev_a(m, b):
                m.eval()
                with torch.no_grad():
                    if task == "s3_group":
                        x, y = b
                        return float((m(x)["logits"].argmax(-1) == y).float().mean().item())
                    x, y, qm = b
                    return float((m(x)["logits"][qm].argmax(-1) == y[qm]).float().mean().item())

            for mname in names:
                torch.manual_seed(args.seed)
                rng = np.random.default_rng(args.seed)
                model = build_cluster_model(task, mname)
                n_p, _ = count_params(model)
                flops = profile_flops_per_token(model, va1[0][:2])
                opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
                warmup = max(25, steps_t // 12)
                t0 = time.perf_counter()
                for step in range(1, steps_t + 1):
                    model.train()
                    if task == "s3_group":
                        xb, yb = generate_s3_batch(48, 16, rng)
                    else:
                        xb, yb, _ = generate_mqar_4q_batch(48, 24, rng)
                    k_st = int(rng.integers(1, 4)) if model.K_per_layer == 2 else 1
                    lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps_t - warmup)))
                    for g in opt.param_groups:
                        g["lr"] = 4e-3 * lr_s
                    out = model(xb, K=k_st)
                    if task == "s3_group":
                        loss = F.cross_entropy(out["logits"].reshape(-1, 6), yb.reshape(-1)) + 0.03 * out["rho_term"]
                    else:
                        loss = F.cross_entropy(out["logits"].reshape(-1, 16), yb.reshape(-1), ignore_index=-100) + 0.03 * out["rho_term"]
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
                    f"  [{mname:20s} | {n_p:6d}p | state={model.delta_state_floats:4d}f | {flops['flops_per_tok_k']:5.1f}kF ({flops['effective_reuse']:.2f}x) | {wall:4.1f}s] "
                    f"1x={a1*100:5.1f}% | 2x={a2*100:5.1f}% | 4x={a4*100:5.1f}% | W4A4(4x)={w4*100:5.1f}%",
                    flush=True,
                )

    with open(spath, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)
    print(f"\n[SAVED] Updated Exp 14 summary -> {spath}", flush=True)


if __name__ == "__main__":
    main()
