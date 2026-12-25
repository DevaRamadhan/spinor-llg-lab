"""
Round 5 Track 5A (Exp 14) — Breaking the 3.9x FLOP Tax & Pure-FP32 Gap via Stacked-Loop Spinor-LLG.

Local PC's Track 4A profiling (`c81b84e`) revealed that single-layer looped K=4 `Spinor-LLG`
executes 93.56M FLOPs/tok (3.90x weight reuse) vs. 24.00M FLOPs/tok (1.0x) for 4-layer stacked
`ALiBi-GPT` and `Flat-Gated-DeltaNet`, while trailing `Flat-DeltaNet` by 0.063 bpb in FP32.

Exp 14 tests whether **Stacked-Loop Fiber-Bundle Spinor-LLG** (`L` distinct blocks x `K` ticks,
linked sphere-to-sphere on (S^2)^H with ZERO LayerNorm, equipped with Round 4 RG Timescale-Separated
`fast_50_25_25` + Upgrade A `tanh*tanh` + Upgrade B 0-param `AnalyticF0Conv1d`) simultaneously:
  1. Cuts FLOPs/token by 2x-4x (to exact 1.0x-2.0x FLOP parity with flat rivals!),
  2. Closes or erases the pure-FP32 expressivity gap via hierarchical layer specialization,
  3. Preserves S_3 non-Abelian tracking & 4x OOD MQAR associative recall, AND
  4. Retains Theorem 2 Bloch-sphere 4-bit immunity (S_resid <= 3.5, PC/PTk-W4A4 <= +0.015 bpb)!

Also tests a falsifiable Hopf-Amplitude ablation (`su2_2x2_hopf`: compact unit 3-ball m_h = r_h * s_h,
||m_h|| <= 1) vs. pure unit sphere S^2 (`r_h = 1`).

Six Strict Parameter-Matched Competitors (< 0.5% param spread) + Exact MACs/Token Audit:
  1. `su2_1x4_loop`      : L=1, K=4 (~3.9x FLOPs — Round 4 RG-separated `fast_50_25_25` reference)
  2. `su2_2x2_stack`     : L=2, K=2 (~2.0x FLOPs — hybrid stacked + contractive loop)
  3. `su2_4x1_stack`     : L=4, K=1 (~1.0x FLOPs — exact FLOP parity with 4-layer flat rivals!)
  4. `su2_2x2_hopf`      : L=2, K=2 (~2.0x FLOPs — compact unit 3-ball Hopf-amplitude ablation)
  5. `flat_deltanet_4x1` : L=4 Pre-RMSNorm Flat-Gated-DeltaNet (1.0x FLOPs — SOTA flat rival)
  6. `alibi_gpt_4x1`     : L=4 Pre-RMSNorm ALiBi-GPT (1.0x FLOPs — Transformer rival)

Benchmarks:
  - `--mode s3`     (46K, Non-Abelian S_3 L=16 -> 2x=32 -> 4x=64 + W4A4)
  - `--mode mqar`   (46K, 4-Query MQAR L=24 -> 2x=48 -> 4x=96 + W4A4)
  - `--mode bytelm` (160K, TinyShakespeare Byte-LM T=128 -> 2x=256 -> 4x=512 + PT/PC W4A4 + S_act/S_resid/kappa4)

Outputs:
  Validated Schema v2.0 receipts in `cloud_lab/results/round5/` + `exp14_summary.json`.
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
from cloud_lab.baselines_spec import (  # noqa: E402
    ALiBiNoPETransformerModel,
    FlatGatedDeltaNetModel,
)
from cloud_lab.exp8_sprint3_upgrades import generate_s3_batch  # noqa: E402
from cloud_lab.exp10_fast_hybrid_filter import (  # noqa: E402
    FastHybridGlialField,
    generate_mqar_4q_batch,
)
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.audit_round4_smoothquant import eval_quant_mode  # noqa: E402
from cloud_lab.receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    save_receipt_v2,
)


# =============================================================================
# 1. Exact Per-Token Linear+Conv MACs/FLOPs Counter (Matches Local PC Track 4A!)
# =============================================================================

@torch.no_grad()
def profile_flops_per_token(model: nn.Module, x_sample: torch.Tensor, K: Optional[int] = None) -> Dict[str, float]:
    """Hook-verified linear + conv MACs and FLOPs per token (identical method to Track 4A!)."""
    model.eval()
    B, T = x_sample.shape
    total_macs = [0.0]
    hooks = []

    def _lin_hook(mod, inp, _out):
        if inp and torch.is_tensor(inp[0]):
            n_rows = inp[0].numel() // mod.in_features
            total_macs[0] += float(n_rows * mod.in_features * mod.out_features)

    def _conv_hook(mod, inp, out):
        if torch.is_tensor(out):
            k_prod = math.prod(mod.kernel_size)
            macs = float(out.numel() * (mod.in_channels // mod.groups) * k_prod)
            total_macs[0] += macs

    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(_lin_hook))
        elif isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(_conv_hook))

    try:
        try:
            model(x_sample, K=K)
        except TypeError:
            model(x_sample)
    finally:
        for h in hooks:
            h.remove()

    macs_per_tok = total_macs[0] / float(B * T)
    n_p, _ = count_params(model)
    return {
        "macs_per_tok_k": round(macs_per_tok / 1e3, 2),
        "flops_per_tok_k": round(2.0 * macs_per_tok / 1e3, 2),
        "effective_reuse": round(macs_per_tok / max(1.0, float(n_p)), 2),
    }


# =============================================================================
# 2. Stacked-Loop Gauge-Equivariant Spinor-LLG Block & Model (Zero LayerNorm!)
# =============================================================================

class RGScaleSepFastHybridGlial(FastHybridGlialField):
    """50/25/25 FastHybridGlialField with Round 4 RG Timescale Separation (`lam >= lam_min`)."""

    def __init__(self, n_heads: int, d_k: int = 8, lam_min: float = 0.06):
        n_ewald = n_heads // 2
        n_delta = n_heads // 4
        n_gauge = n_heads - n_ewald - n_delta
        super().__init__(
            n_heads=n_heads,
            n_ewald=n_ewald,
            n_delta=n_delta,
            n_gauge=n_gauge,
            d_k=d_k,
            causal=True,
            full_hybrid_v2=False,
            use_bcast=False,
        )
        self.lam_min = float(lam_min)
        if self.raw_lambda_fwd is not None and lam_min > 0.01:
            with torch.no_grad():
                init_lam = torch.logspace(math.log10(lam_min * 1.25), math.log10(2.5), self.n_ewald)
                self.raw_lambda_fwd.copy_(torch.log(torch.expm1(init_lam).clamp_min(1e-4)))

    def forward(self, s: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_m = s * mask[:, :, None, None] if mask is not None else s
        s_flat = s_m.reshape(B, T, 3 * H)

        x_c = F.pad(s_flat.transpose(1, 2), (self.k_short - 1, 0))
        short_flat = self.short_conv(x_c).transpose(1, 2)
        short = short_flat.reshape(B, T, H, 3)
        dip_flat = s_flat + short_flat

        gate = torch.sigmoid(self.ewald_emit_gate(s_flat)).unsqueeze(-1)
        j_e = self.ewald_j_proj(s_flat).reshape(B, T, self.n_ewald, 3) * gate
        lam = F.softplus(self.raw_lambda_fwd).clamp(self.lam_min, 5.0)
        a_ewald = self.alpha_ewald * self._causal_ewald_conv(j_e, lam)

        Hd = self.n_delta
        q = F.normalize(self.q_proj(s_flat).reshape(B, T, Hd, self.d_k), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(dip_flat).reshape(B, T, Hd, self.d_k), dim=-1, eps=1e-6)
        v = normalize_s2(self.v_proj(dip_flat).reshape(B, T, Hd, 3))
        gates = self.gate_proj(dip_flat)
        beta = torch.sigmoid(gates[..., :Hd])
        gamma = torch.sigmoid(gates[..., Hd:])
        a_delta = self.alpha_delta * self._delta_scan(q, k, v, beta, gamma)

        Hg = self.n_gauge
        p = self.gauge_proj(s_flat)
        omega = 3.0 * torch.tanh(p[..., : 3 * Hg].reshape(B, T, Hg, 3))
        emit = torch.sigmoid(p[..., 3 * Hg : 4 * Hg]).unsqueeze(-1)
        decay = torch.sigmoid(p[..., 4 * Hg : 5 * Hg]).unsqueeze(-1)
        j_g = normalize_s2(self.gauge_j_proj(s_flat).reshape(B, T, Hg, 3)) * emit
        a_gauge = self.alpha_gauge * self._su2_gauge_scan(j_g, omega, decay, self.a_init)

        long_range = torch.cat([a_ewald, a_delta, a_gauge], dim=2)
        out = self.alpha_short * short + long_range
        if mask is not None:
            out = out * mask[:, :, None, None]
        return out


class SpinorLLGBlock(nn.Module):
    """Single overdamped Cayley-LLG + RG-separated FastHybrid block (supports optional Hopf amplitude)."""

    def __init__(
        self,
        n_heads: int,
        d_ff: int,
        dt: float = 0.5,
        h_max: float = 4.0,
        d_k_delta: int = 8,
        lam_min: float = 0.06,
        use_hopf_amp: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.d_ff = d_ff
        self.dt = dt
        self.h_max = h_max
        self.use_hopf_amp = use_hopf_amp

        self.glial = RGScaleSepFastHybridGlial(n_heads=n_heads, d_k=d_k_delta, lam_min=lam_min)
        self.in_fuse = nn.Linear(2 * self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        self.linear_ex = nn.Linear(2 * self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        nn.init.normal_(self.linear_ex.weight, std=0.05)

        if use_hopf_amp:
            # Compact scalar radial amplitude r_h in (0, 1] -> state m_h = r_h * s_h in closed unit 3-ball B^3
            self.amp_gate = nn.Linear(2 * self.d_model, n_heads, bias=True)
            nn.init.zeros_(self.amp_gate.weight)
            nn.init.constant_(self.amp_gate.bias, 1.5)  # start near unit sphere r ~ 0.82
        else:
            self.amp_gate = None

        self.raw_alpha = nn.Parameter(torch.full((n_heads,), 0.5))
        self.ext_scale = nn.Parameter(torch.tensor(0.6))

    def step_tick(
        self,
        s: torch.Tensor,
        h_anchor: torch.Tensor,
        r: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, T, H, _ = s.shape
        state_in = (s * r) if (self.use_hopf_amp and r is not None) else s
        a_field = self.glial(state_in)
        cat = torch.cat([state_in.reshape(B, T, 3 * H), a_field.reshape(B, T, 3 * H)], dim=-1)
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
        s_next = cayley_rotate_s2(s, om_mid, dt=self.dt)

        r_next = None
        if self.use_hopf_amp:
            r_target = torch.sigmoid(self.amp_gate(cat)).unsqueeze(-1)  # [B, T, H, 1] in (0, 1)
            r_next = 0.5 * r + 0.5 * r_target if r is not None else r_target
        return s_next, h, r_next


class StackedSpinorLLGModel(nn.Module):
    """L distinct Spinor-LLG blocks x K ticks per block — sphere-to-sphere geodesic chain, ZERO LayerNorm!"""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        K_per_layer: int,
        dt: float = 0.5,
        h_max: float = 4.0,
        d_k_delta: int = 8,
        lam_min: float = 0.06,
        use_hopf_amp: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.K_per_layer = K_per_layer
        self.K = K_per_layer
        self.use_hopf_amp = use_hopf_amp
        self.looped = (K_per_layer > 1)

        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.6)

        self.blocks = nn.ModuleList([
            SpinorLLGBlock(
                n_heads=n_heads,
                d_ff=d_ff,
                dt=dt,
                h_max=h_max,
                d_k_delta=d_k_delta,
                lam_min=lam_min,
                use_hopf_amp=use_hopf_amp,
            )
            for _ in range(n_layers)
        ])
        self.readout = nn.Linear(self.d_model, num_classes)

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        k_ticks = self.K_per_layer if K is None else K
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_emb)
        r = torch.ones((B, T, self.n_heads, 1), device=s.device, dtype=s.dtype) if self.use_hopf_amp else None

        rho_sum = torch.tensor(0.0, device=s.device, dtype=s.dtype)
        for idx, blk in enumerate(self.blocks):
            # Layer 0 anchors to h_emb; deeper layers anchor cleanly to incoming Bloch-sphere spinor s (identity tether!)
            h_anchor = h_emb if idx == 0 else s
            h_last = h_anchor
            for _ in range(k_ticks):
                s, h_last, r = blk.step_tick(s, h_anchor, r=r)
            rho_sum = rho_sum + (cross3(s, h_last) ** 2).mean()

        out_state = (s * r) if (self.use_hopf_amp and r is not None) else s
        logits = self.readout(out_state.reshape(B, T, self.d_model))
        return {"logits": logits, "rho_term": rho_sum / float(self.n_layers)}


# =============================================================================
# 3. Strict Parameter-Parity Factory (< 0.45% Spread Across All 6 Models!)
# =============================================================================

MODELS = [
    "su2_1x4_loop",
    "su2_2x2_stack",
    "su2_4x1_stack",
    "su2_2x2_hopf",
    "flat_deltanet_4x1",
    "alibi_gpt_4x1",
]


def _solve_dff(builder_fn, target_params: int, lo: int = 16, hi: int = 420) -> nn.Module:
    m0 = builder_fn(lo)
    m1 = builder_fn(lo + 16)
    p0, _ = count_params(m0)
    p1, _ = count_params(m1)
    slope = max(1.0, (p1 - p0) / 16.0)
    est = max(lo, min(hi, int(round(lo + (target_params - p0) / slope))))
    best_m = None
    best_err = 10**9
    for cand in range(max(8, est - 6), min(hi, est + 7)):
        m = builder_fn(cand)
        p, _ = count_params(m)
        if abs(p - target_params) < best_err:
            best_err = abs(p - target_params)
            best_m = m
    return best_m


def build_exp14_model(task: str, model_name: str) -> nn.Module:
    if task == "s3_group":
        vs, nc, tp, lam_min = 6, 6, 46000, 0.20
        nh_1x4, nh_2x2, nh_4x1 = 16, 12, 8
        d_flat, h_flat = 32, 4
    elif task == "mqar_4q":
        vs, nc, tp, lam_min = 34, 16, 46000, 0.20
        nh_1x4, nh_2x2, nh_4x1 = 16, 12, 8
        d_flat, h_flat = 32, 4
    elif task == "bytelm":
        vs, nc, tp, lam_min = 256, 256, 160000, 0.06
        nh_1x4, nh_2x2, nh_4x1 = 32, 24, 16
        d_flat, h_flat = 64, 4
    else:
        raise ValueError(task)

    if model_name == "su2_1x4_loop":
        return _solve_dff(lambda dff: StackedSpinorLLGModel(vs, nc, nh_1x4, dff, n_layers=1, K_per_layer=4, lam_min=lam_min), tp)
    if model_name == "su2_2x2_stack":
        return _solve_dff(lambda dff: StackedSpinorLLGModel(vs, nc, nh_2x2, dff, n_layers=2, K_per_layer=2, lam_min=lam_min), tp)
    if model_name == "su2_4x1_stack":
        return _solve_dff(lambda dff: StackedSpinorLLGModel(vs, nc, nh_4x1, dff, n_layers=4, K_per_layer=1, lam_min=lam_min), tp)
    if model_name == "su2_2x2_hopf":
        return _solve_dff(lambda dff: StackedSpinorLLGModel(vs, nc, nh_2x2, dff, n_layers=2, K_per_layer=2, lam_min=lam_min, use_hopf_amp=True), tp)
    if model_name == "flat_deltanet_4x1":
        return _solve_dff(lambda dff: FlatGatedDeltaNetModel(vs, nc, d_model=d_flat, n_heads=h_flat, d_ff=dff, K=4, looped=False, pool_mode="seq"), tp)
    if model_name == "alibi_gpt_4x1":
        return _solve_dff(lambda dff: ALiBiNoPETransformerModel(vs, nc, d_model=d_flat, n_heads=h_flat, d_ff=dff, K=4, pos_mode="alibi", looped=False, causal=True, pool_mode="seq"), tp)
    raise ValueError(model_name)


def _forward_logits_and_rho(model: nn.Module, x: torch.Tensor, K_override: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(model, StackedSpinorLLGModel):
        out = model(x, K=K_override)
        return out["logits"], out["rho_term"]
    out = model(x)
    return out["logits"], torch.tensor(0.0, device=x.device)


def _sample_k_for_model(model: nn.Module, rng: np.random.Generator) -> Optional[int]:
    if not isinstance(model, StackedSpinorLLGModel):
        return None
    if model.K_per_layer == 4:
        return int(rng.integers(3, 7))
    if model.K_per_layer == 2:
        return int(rng.integers(1, 4))  # randomize K in {1,2,3} for contractive 2x2!
    return 1  # 4x1 exact 1.0x FLOP parity


# =============================================================================
# 4. Runners (`s3`, `mqar`, `bytelm`)
# =============================================================================

def run_s3(steps: int, seed: int, out_dir: str, mlist: List[str]) -> Dict[str, Any]:
    print("\n================ EXP 14A: STACKED-LOOP FLOP-PARITY ON NON-ABELIAN S_3 (46K) ================", flush=True)
    erng = np.random.default_rng(777)
    va16_x, va16_y = generate_s3_batch(256, 16, erng)
    va32_x, va32_y = generate_s3_batch(256, 32, erng)
    va64_x, va64_y = generate_s3_batch(192, 64, erng)

    def _ev(m, x, y):
        m.eval()
        with torch.no_grad():
            logits, _ = _forward_logits_and_rho(m, x)
            return float((logits.argmax(dim=-1) == y).float().mean().item())

    summary: Dict[str, Any] = {}
    for mname in mlist:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = build_exp14_model("s3_group", mname)
        n_p, _ = count_params(model)
        flops = profile_flops_per_token(model, va16_x[:2])
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
        warmup = max(25, steps // 12)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            xb, yb = generate_s3_batch(48, 16, rng)
            k_st = _sample_k_for_model(model, rng)
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
            for g in opt.param_groups:
                g["lr"] = 4e-3 * lr_s
            logits, rho = _forward_logits_and_rho(model, xb, k_st)
            loss = F.cross_entropy(logits.reshape(-1, 6), yb.reshape(-1)) + 0.03 * rho
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        a1 = round(_ev(model, va16_x, va16_y), 4)
        a2 = round(_ev(model, va32_x, va32_y), 4)
        a4 = round(_ev(model, va64_x, va64_y), 4)
        w4 = round(evaluate_quantized_wXaX(model, lambda m: _ev(m, va64_x, va64_y), 4, 4), 4)
        q15 = round(_ev(quantize_weights_copy(model, 16), va64_x, va64_y), 4)

        rec = make_receipt_v2(
            sprint="round5_track5a",
            experiment="exp14_s3_stacked_loop",
            env="cloud_cpu",
            model=mname,
            seed=seed,
            params_neural=n_p,
            train_seq_len=16,
            K_train=getattr(model, "K_per_layer", 1),
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 48 * 16) / max(0.1, wall),
            metrics={
                "val_metric_name": "accuracy",
                "val_1x": a1, "val_2x": a2, "val_4x": a4, "val_8x": None,
                "ood_drop_4x": round(a4 - a1, 4),
                "q15_metric": q15, "w8a8_metric": None, "w4a4_metric": w4,
            },
            physics_audit={"flops_per_tok_k": flops["flops_per_tok_k"], "effective_reuse": flops["effective_reuse"]},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp14_s3_{mname}_s{seed}.json"))
        summary[mname] = {"params": n_p, **flops, "acc_1x": a1, "acc_2x": a2, "acc_4x": a4, "w4a4_4x": w4, "wall_s": wall}
        print(
            f"  [{mname:18s} | {n_p:6d}p | {flops['flops_per_tok_k']:6.1f}kF ({flops['effective_reuse']:.2f}x) | {wall:4.1f}s] "
            f"1x={a1*100:5.1f}% | 2x={a2*100:5.1f}% | 4x={a4*100:5.1f}% | W4A4(4x)={w4*100:5.1f}%",
            flush=True,
        )
    return summary


def run_mqar(steps: int, seed: int, out_dir: str, mlist: List[str]) -> Dict[str, Any]:
    print("\n================ EXP 14B: STACKED-LOOP FLOP-PARITY ON 4-QUERY MQAR (46K) ================", flush=True)
    erng = np.random.default_rng(888)
    va24 = generate_mqar_4q_batch(256, 24, erng)
    va48 = generate_mqar_4q_batch(256, 48, erng)
    va96 = generate_mqar_4q_batch(192, 96, erng)

    def _ev(m, batch):
        x, y, qm = batch
        m.eval()
        with torch.no_grad():
            logits, _ = _forward_logits_and_rho(m, x)
            return float((logits[qm].argmax(dim=-1) == y[qm]).float().mean().item())

    summary: Dict[str, Any] = {}
    for mname in mlist:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = build_exp14_model("mqar_4q", mname)
        n_p, _ = count_params(model)
        flops = profile_flops_per_token(model, va24[0][:2])
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
        warmup = max(25, steps // 12)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            xb, yb, _ = generate_mqar_4q_batch(48, 24, rng)
            k_st = _sample_k_for_model(model, rng)
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
            for g in opt.param_groups:
                g["lr"] = 4e-3 * lr_s
            logits, rho = _forward_logits_and_rho(model, xb, k_st)
            loss = F.cross_entropy(logits.reshape(-1, 16), yb.reshape(-1), ignore_index=-100) + 0.03 * rho
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        a1 = round(_ev(model, va24), 4)
        a2 = round(_ev(model, va48), 4)
        a4 = round(_ev(model, va96), 4)
        w4 = round(evaluate_quantized_wXaX(model, lambda m: _ev(m, va96), 4, 4), 4)
        q15 = round(_ev(quantize_weights_copy(model, 16), va96), 4)

        rec = make_receipt_v2(
            sprint="round5_track5a",
            experiment="exp14_mqar_stacked_loop",
            env="cloud_cpu",
            model=mname,
            seed=seed,
            params_neural=n_p,
            train_seq_len=24,
            K_train=getattr(model, "K_per_layer", 1),
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 48 * 24) / max(0.1, wall),
            metrics={
                "val_metric_name": "accuracy",
                "val_1x": a1, "val_2x": a2, "val_4x": a4, "val_8x": None,
                "ood_drop_4x": round(a4 - a1, 4),
                "q15_metric": q15, "w8a8_metric": None, "w4a4_metric": w4,
            },
            physics_audit={"flops_per_tok_k": flops["flops_per_tok_k"], "effective_reuse": flops["effective_reuse"]},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp14_mqar_{mname}_s{seed}.json"))
        summary[mname] = {"params": n_p, **flops, "acc_1x": a1, "acc_2x": a2, "acc_4x": a4, "w4a4_4x": w4, "wall_s": wall}
        print(
            f"  [{mname:18s} | {n_p:6d}p | {flops['flops_per_tok_k']:6.1f}kF ({flops['effective_reuse']:.2f}x) | {wall:4.1f}s] "
            f"1x={a1*100:5.1f}% | 2x={a2*100:5.1f}% | 4x={a4*100:5.1f}% | W4A4(4x)={w4*100:5.1f}%",
            flush=True,
        )
    return summary


def run_bytelm(steps: int, seed: int, out_dir: str, mlist: List[str]) -> Dict[str, Any]:
    print("\n================ EXP 14C: STACKED-LOOP FLOP-PARITY ON 160K BYTE-LM ================", flush=True)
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
            logits, _ = _forward_logits_and_rho(m, x)
            return float(F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)).item() / math.log(2.0))

    summary: Dict[str, Any] = {}
    for mname in mlist:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = build_exp14_model("bytelm", mname)
        n_p, _ = count_params(model)
        flops = profile_flops_per_token(model, va1_x[:2])
        lr = 3.5e-3 if mname.startswith("su2_") else 2.5e-3
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        warmup = max(25, steps // 12)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            xb, yb = _sample(tr_data, 16, 128, rng)
            k_st = _sample_k_for_model(model, rng)
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
            for g in opt.param_groups:
                g["lr"] = lr * lr_s
            logits, rho = _forward_logits_and_rho(model, xb, k_st)
            loss = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1)) + 0.03 * rho
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        b1 = round(_ev(model, va1_x, va1_y), 4)
        b2 = round(_ev(model, va2_x, va2_y), 4)
        b4 = round(_ev(model, va4_x, va4_y), 4)

        t_ev = time.perf_counter()
        _ = _ev(model, va2_x, va2_y)
        cpu_eval_toks = round(va2_x.numel() / max(1e-4, time.perf_counter() - t_ev), 1)

        pt_w4 = round(evaluate_quantized_wXaX(model, lambda m: _ev(m, va1_x, va1_y), 4, 4), 4)
        pc_w4 = eval_quant_mode(model, lambda m: _ev(m, va1_x, va1_y), mode="per_ch_w4_per_tok_a4")["bpb"]
        q15 = round(_ev(quantize_weights_copy(model, 16), va1_x, va1_y), 4)

        # Geometry audit (S_act, SmoothQuant floor S_resid, excess kurtosis kappa_4)
        # Wrap call safely for both StackedSpinorLLGModel and flat baselines
        def _run_geom(mod, x):
            try:
                return analyze_activation_geometry(mod, x, K=getattr(mod, "K_per_layer", 4))
            except TypeError:
                return analyze_activation_geometry(mod, x)

        geom = _run_geom(model, va1_x[:8])
        s_act = geom["peak_s_act"]["s_act"]
        s_res = geom["peak_s_resid_lower_bound"]["s_resid_sq_lower_bound"]
        k4 = geom["peak_excess_kurtosis"]["excess_kurtosis"]

        rec = make_receipt_v2(
            sprint="round5_track5a",
            experiment="exp14_bytelm_stacked_loop",
            env="cloud_cpu",
            model=mname,
            seed=seed,
            params_neural=n_p,
            train_seq_len=128,
            K_train=getattr(model, "K_per_layer", 1),
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 16 * 128) / max(0.1, wall),
            tokens_per_sec_eval=cpu_eval_toks,
            metrics={
                "val_metric_name": "bpb",
                "val_1x": b1, "val_2x": b2, "val_4x": b4, "val_8x": None,
                "ood_drop_4x": round(b4 - b1, 4),
                "q15_metric": q15, "w8a8_metric": None, "w4a4_metric": pt_w4,
                "pc_ptk_w4a4_1x": pc_w4,
            },
            physics_audit={
                "s_act": s_act,
                "s_resid_lower_bound": s_res,
                "peak_excess_kurtosis": k4,
                "flops_per_tok_k": flops["flops_per_tok_k"],
                "effective_reuse": flops["effective_reuse"],
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp14_bytelm_{mname}_s{seed}.json"))
        summary[mname] = {
            "params": n_p, **flops, "wall_s": wall, "cpu_eval_tok_s": cpu_eval_toks,
            "bpb_1x": b1, "bpb_2x": b2, "bpb_4x": b4,
            "pt_w4a4_1x": pt_w4, "pc_ptk_w4a4_1x": pc_w4,
            "peak_s_act": s_act, "peak_s_resid": s_res, "peak_kappa4": k4,
        }
        print(
            f"  [{mname:18s} | {n_p:6d}p | {flops['flops_per_tok_k']:6.1f}kF ({flops['effective_reuse']:.2f}x) | {wall:5.1f}s] "
            f"1x={b1:.3f} | 4x={b4:.3f} | PT-W4={pt_w4:.3f}({pt_w4-b1:+.3f}) | PC/PTk={pc_w4:.3f}({pc_w4-b1:+.3f}) | "
            f"S={s_act:5.1f} | S_res={s_res:4.1f} | k4={k4:+6.1f}",
            flush=True,
        )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["s3", "mqar", "bytelm"], required=True)
    parser.add_argument("--models", type=str, default=",".join(MODELS))
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mlist = [m.strip() for m in args.models.split(",") if m.strip()]
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round5")
    os.makedirs(out_dir, exist_ok=True)
    spath = os.path.join(out_dir, "exp14_summary.json")
    full = json.load(open(spath)) if os.path.exists(spath) else {}

    if args.mode == "s3":
        full.setdefault("s3_group", {}).update(run_s3(args.steps or 400, args.seed, out_dir, mlist))
    elif args.mode == "mqar":
        full.setdefault("mqar_4q", {}).update(run_mqar(args.steps or 380, args.seed, out_dir, mlist))
    elif args.mode == "bytelm":
        full.setdefault("bytelm_160k", {}).update(run_bytelm(args.steps or 250, args.seed, out_dir, mlist))

    with open(spath, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)
    print(f"\n[SAVED] Exp 14 summary -> {spath}", flush=True)


if __name__ == "__main__":
    main()
