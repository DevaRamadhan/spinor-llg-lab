"""
Sprint 3 (Cloud) — Exp 8: Toy-Scale Architecture Upgrades Ahead of 10M–15M GPU Scaling.

Tests three high-impact architectural hypotheses at strict parameter parity (< 0.5% spread):
  - Upgrade A (`su2_hybrid_bounded_ex`):
      Replaces unbounded SwiGLU `F.silu(g) * u` (which our Sprint 1 audit proved was the SOLE
      remaining S_act=35-50 outlier bottleneck inside SpinorLLGModel) with bounded hyperbolic
      exchange `tanh(g) * tanh(u)` -> testing true near-lossless zero-calibration W4A4!
  - Upgrade B (`su2_hybrid_f0_stripped`):
      Deletes learned 4-tap `short_conv` weights into 0-param analytical English causal shift +
      finite-difference basis (delta_{t-1}, nabla_1, nabla_2) + bounded exchange.
  - Upgrade C (`s3_quat_braket_hybrid` / `s3_quat_overdamped`):
      4D S^3 ~= SU(2) complex Pauli spinors + Complex Bra-Ket Delta-Rule M_t = sum |v_j><k_j|
      + isometric SU(2) quaternion left-multiplication gauge transport + bounded exchange!

Two Controlled Benchmarks:
  1. `--mode algo` (~47K params):
       - `s3_group`  : Non-Abelian S_3 Word Problem (L=16 -> 2x=32 -> 4x=64 + W4A4)
       - `phase_osc` : Modular SO(2) Phase Oscillator (L=16 -> 2x=32 -> 4x=64 -> 8x=128 + W4A4)
  2. `--mode bytelm` (~160K params, TinyShakespeare raw UTF-8 bytes, T_train=128 -> 1x/2x/4x):
       Compares `su2_hybrid_baseline`, `su2_hybrid_bounded_ex`, `su2_hybrid_f0_stripped`,
       and `s3_quat_braket_hybrid` with full causal W4A16 / W16A4 / W4A4 breakdown +
       per-module S_act crest profiling!

Every run emits a validated Schema v2.0 receipt to `cloud_lab/results/sprint3/`.
"""

from __future__ import annotations
import argparse
import copy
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

from models import SpinorLLGModel, bound_field_so3, count_params, normalize_s2  # noqa: E402
from exp6c_precession_filter import ContinuousSpinorLLG, eval_phase_osc, generate_phase_osc_batch  # noqa: E402
from s3_spinor_ops import (  # noqa: E402
    SpinorS3Model,
    build_analytic_f0_causal_stencil,
    normalize_s3,
)
from receipt_v2 import (  # noqa: E402
    _sym_fake_quant,
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    save_receipt_v2,
)


# =============================================================================
# 1. Clean Non-Invasive Subclass Adding Bounded Exchange & 0-Param f0 Stripping
# =============================================================================

class AnalyticF0Conv1d(nn.Module):
    """Drop-in 0-param analytical delta_{t-1} / nabla_1 / nabla_2 causal stencil (1 scalar gain)."""
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("kernel", build_analytic_f0_causal_stencil(d_model))
        self.scale = nn.Parameter(torch.tensor(0.4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * F.conv1d(x, self.kernel.to(x.dtype), groups=self.d_model)


class SpinorLLGUpgradeModel(SpinorLLGModel):
    """Exact SpinorLLGModel (zero edits to frozen `code/`) with Sprint 3 Upgrade A & B flags."""
    def __init__(
        self,
        *args,
        bounded_exchange: bool = False,
        analytic_f0: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.bounded_exchange = bounded_exchange
        self.analytic_f0 = analytic_f0
        if analytic_f0 and hasattr(self, "glial") and self.glial is not None and hasattr(self.glial, "short_conv"):
            # Delete learned 4-tap conv weights into 0-param analytical English shift basis!
            self.glial.short_conv = AnalyticF0Conv1d(self.d_model)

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
            # Upgrade A: bounded hyperbolic exchange in [-1, 1] -> kills out_field S_act spike!
            h_nl = self.out_field(torch.tanh(g) * torch.tanh(u))
        else:
            h_nl = self.out_field(F.silu(g) * u)
        h_lin = self.linear_ex(cat)
        h_raw = (h_nl + h_lin).reshape(B, T, H, 3) + self.ext_scale * h_ext
        h_bnd = bound_field_so3(h_raw, self.h_max)
        if mask is not None:
            h_bnd = h_bnd * mask[:, :, None, None]
        return h_bnd


class ContinuousSpinorLLGUpgrade(ContinuousSpinorLLG):
    """Continuous-input Spinor-LLG with bounded_exchange flag for SO(2) phase shootout."""
    def __init__(self, *args, bounded_exchange: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.bounded_exchange = bounded_exchange

    def compute_effective_field(self, s: torch.Tensor, h_ext: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = s.shape
        a_field = self.glial(s, mask=None)
        cat = torch.cat([s.reshape(B, T, 3 * H), a_field.reshape(B, T, 3 * H)], dim=-1)
        u, g = self.in_fuse(cat).chunk(2, dim=-1)
        if self.bounded_exchange:
            h_nl = self.out_field(torch.tanh(g) * torch.tanh(u))
        else:
            h_nl = self.out_field(F.silu(g) * u)
        h_lin = self.linear_ex(cat)
        h_raw = (h_nl + h_lin).reshape(B, T, H, 3) + self.ext_scale * h_ext
        return bound_field_so3(h_raw, self.h_max)


# =============================================================================
# 2. Strict Parameter-Parity Model Factories (Algo 47K & Byte-LM 160K)
# =============================================================================

ALGO_MODELS = [
    "su2_hybrid_baseline",
    "su2_hybrid_bounded_ex",
    "s3_quat_overdamped",
    "s3_quat_braket_hybrid",
]

BYTELM_MODELS = [
    "su2_hybrid_baseline",
    "su2_hybrid_bounded_ex",
    "su2_hybrid_f0_stripped",
    "s3_quat_overdamped",
    "s3_quat_braket_hybrid",
]


def build_algo_model(task: str, model_name: str) -> nn.Module:
    if task == "s3_group":
        # Non-Abelian S_3 word problem: vocab=6, num_classes=6, seq output, K=4, ~45.2K params
        if model_name == "su2_hybrid_baseline":
            return SpinorLLGUpgradeModel(
                vocab_size=6, num_classes=6, n_heads=16, d_ff=128, K=4, dt=0.5,
                use_precession=False, glial_type="hybrid", causal=True, pool_mode="seq", d_k_delta=8,
                bounded_exchange=False,
            )
        if model_name == "su2_hybrid_bounded_ex":
            return SpinorLLGUpgradeModel(
                vocab_size=6, num_classes=6, n_heads=16, d_ff=128, K=4, dt=0.5,
                use_precession=False, glial_type="hybrid", causal=True, pool_mode="seq", d_k_delta=8,
                bounded_exchange=True,
            )
        if model_name == "s3_quat_overdamped":
            return SpinorS3Model(
                vocab_size=6, num_classes=6, n_heads=12, d_ff=84, K=4, dt=0.5, d_k_complex=4,
                use_precession=False, use_gauge=True, bounded_exchange=True, pool_mode="seq",
            )
        if model_name == "s3_quat_braket_hybrid":
            return SpinorS3Model(
                vocab_size=6, num_classes=6, n_heads=12, d_ff=84, K=4, dt=0.5, d_k_complex=4,
                use_precession=True, use_gauge=True, bounded_exchange=True, pool_mode="seq",
            )
    elif task == "phase_osc":
        # Continuous SO(2) phase tracking: in_dim=4, out_dim=2, K=4, ~46.9K params
        if model_name == "su2_hybrid_baseline":
            return ContinuousSpinorLLGUpgrade(
                in_dim=4, out_dim=2, n_heads=16, d_ff=136, K=4, dt=0.45,
                use_precession=False, glial_type="hybrid", causal=True, d_k_delta=8, bounded_exchange=False,
            )
        if model_name == "su2_hybrid_bounded_ex":
            return ContinuousSpinorLLGUpgrade(
                in_dim=4, out_dim=2, n_heads=16, d_ff=136, K=4, dt=0.45,
                use_precession=False, glial_type="hybrid", causal=True, d_k_delta=8, bounded_exchange=True,
            )
        if model_name == "s3_quat_overdamped":
            return SpinorS3Model(
                vocab_size=None, num_classes=2, in_dim=4, n_heads=12, d_ff=92, K=4, dt=0.45, d_k_complex=4,
                use_precession=False, use_gauge=True, bounded_exchange=True, pool_mode="seq",
            )
        if model_name == "s3_quat_braket_hybrid":
            return SpinorS3Model(
                vocab_size=None, num_classes=2, in_dim=4, n_heads=12, d_ff=92, K=4, dt=0.45, d_k_complex=4,
                use_precession=True, use_gauge=True, bounded_exchange=True, pool_mode="seq",
            )
    raise ValueError(f"Unknown (task={task}, model={model_name})")


def build_bytelm_model(model_name: str) -> nn.Module:
    """Exact ~160K neural parameter parity matching Sprint 0 SPEC_PRESETS['160k']!"""
    if model_name == "su2_hybrid_baseline":
        return SpinorLLGUpgradeModel(
            vocab_size=256, num_classes=256, n_heads=28, d_ff=180, K=4, dt=0.5,
            use_precession=False, glial_type="hybrid", causal=True, pool_mode="seq", d_k_delta=8,
            bounded_exchange=False, analytic_f0=False,
        )
    if model_name == "su2_hybrid_bounded_ex":
        return SpinorLLGUpgradeModel(
            vocab_size=256, num_classes=256, n_heads=28, d_ff=180, K=4, dt=0.5,
            use_precession=False, glial_type="hybrid", causal=True, pool_mode="seq", d_k_delta=8,
            bounded_exchange=True, analytic_f0=False,
        )
    if model_name == "su2_hybrid_f0_stripped":
        # Deletes all 336 learned 4-tap conv weights into 0-param analytical delta_{t-1}/d1/d2 + 1 scalar!
        return SpinorLLGUpgradeModel(
            vocab_size=256, num_classes=256, n_heads=28, d_ff=180, K=4, dt=0.5,
            use_precession=False, glial_type="hybrid", causal=True, pool_mode="seq", d_k_delta=8,
            bounded_exchange=True, analytic_f0=True,
        )
    if model_name == "s3_quat_overdamped":
        # n_heads=21 -> d_model = 4*21 = 84 (IDENTICAL d_model = 84 to 3*28!)
        return SpinorS3Model(
            vocab_size=256, num_classes=256, n_heads=21, d_ff=101, K=4, dt=0.5, d_k_complex=4,
            use_precession=False, use_gauge=True, analytic_f0=False, bounded_exchange=True, pool_mode="seq",
        )
    if model_name == "s3_quat_braket_hybrid":
        return SpinorS3Model(
            vocab_size=256, num_classes=256, n_heads=21, d_ff=101, K=4, dt=0.5, d_k_complex=4,
            use_precession=True, use_gauge=True, analytic_f0=False, bounded_exchange=True, pool_mode="seq",
        )
    raise ValueError(f"Unknown Byte-LM model: {model_name}")


# =============================================================================
# 3. Non-Abelian S_3 Word Problem Generator & Shared Diagnostics
# =============================================================================

# Exact Cayley multiplication table of S_3 (order 6: e, r, r2, s, sr, sr2)
S3_CAYLEY = np.array([
    [0, 1, 2, 3, 4, 5],
    [1, 2, 0, 5, 3, 4],
    [2, 0, 1, 4, 5, 3],
    [3, 4, 5, 0, 1, 2],
    [4, 5, 3, 2, 0, 1],
    [5, 3, 4, 1, 2, 0],
], dtype=np.int64)


def generate_s3_batch(batch_size: int, seq_len: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    x = rng.integers(0, 6, size=(batch_size, seq_len), dtype=np.int64)
    y = np.empty_like(x)
    state = np.zeros(batch_size, dtype=np.int64)
    for t in range(seq_len):
        state = S3_CAYLEY[state, x[:, t]]
        y[:, t] = state
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def run_sphere_physics_audit(model: nn.Module, x_probe: torch.Tensor) -> Dict[str, Any]:
    """Canonical K_base tangent-kick Lyapunov, kick recovery, S_act, sphere norm err, and per-module max S_act."""
    model.eval()
    is_s3 = bool(getattr(model, "is_spinor_s3", False))
    out = model(x_probe, return_state=True)
    state = out["state"]  # [B, T, H, 3 or 4]
    h_ext = out["h_ext"]
    rho_term = float(out["rho_term"].item())

    rms = state.pow(2).mean().sqrt().clamp_min(1e-8).item()
    s_act = float(state.abs().amax().item() / rms)
    sphere_err = float((state.norm(dim=-1) - 1.0).abs().amax().item())

    # Per-module input crest factor profiling (directly checks whether Upgrade A killed out_field S_act!)
    mod_crests: Dict[str, float] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            def _h(_m, inp, _n=name):
                t = inp[0]
                if torch.is_tensor(t) and t.is_floating_point():
                    r = t.float().pow(2).mean().sqrt().clamp_min(1e-8).item()
                    sa = float(t.float().abs().amax().item() / r)
                    mod_crests[_n] = max(mod_crests.get(_n, 0.0), sa)
            hooks.append(mod.register_forward_pre_hook(_h))
    try:
        model(x_probe)
    finally:
        for h in hooks:
            h.remove()
    worst_mod, worst_s = max(mod_crests.items(), key=lambda kv: kv[1]) if mod_crests else ("none", 0.0)
    out_field_s = mod_crests.get("out_field", 0.0)

    # Canonical K_base tangent kick on S^2 or S^3
    norm_fn = normalize_s3 if is_s3 else normalize_s2
    eps_l, eps_k, eval_ticks = 1e-3, 0.25, 4
    torch.manual_seed(0)
    noise = torch.randn_like(state)
    t_dir = noise - (noise * state).sum(dim=-1, keepdim=True) * state
    t_dir = t_dir / t_dir.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    s_ref = state.clone()
    s_ly = norm_fn(state + eps_l * t_dir)
    s_ki = norm_fn(state + eps_k * t_dir)
    d0_l = (s_ly - s_ref).norm(dim=-1).mean().item()
    d0_k = (s_ki - s_ref).norm(dim=-1).mean().item()
    for _ in range(eval_ticks):
        s_ref, _ = model.step_tick(s_ref, h_ext)
        s_ly, _ = model.step_tick(s_ly, h_ext)
        s_ki, _ = model.step_tick(s_ki, h_ext)
    d1_l = (s_ly - s_ref).norm(dim=-1).mean().item()
    d1_k = (s_ki - s_ref).norm(dim=-1).mean().item()

    lyap = math.log(max(d1_l, 1e-12) / max(d0_l, 1e-12)) / float(eval_ticks)
    kick_rec = (1.0 - d1_k / max(d0_k, 1e-12)) * 100.0

    return {
        "lyap_lambda": round(lyap, 4),
        "kick_recovery_pct": round(kick_rec, 2),
        "s_act": round(s_act, 4),
        "probe_r2": None,
        "rho_term": round(rho_term, 5),
        "sphere_norm_err": float(f"{sphere_err:.2e}"),
        "out_field_s_act": round(out_field_s, 3),
        "max_module_s_act": round(worst_s, 3),
        "worst_module": worst_mod,
        "manifold": "S3_C2" if is_s3 else "S2_R3",
    }


@torch.no_grad()
def eval_decomposed_quant_fn(model: nn.Module, eval_fn, w_bits: int, a_bits: int):
    m = copy.deepcopy(model)
    m.eval()
    hooks = []
    for _, mod in m.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            if w_bits < 16:
                mod.weight.data.copy_(_sym_fake_quant(mod.weight.data, bits=w_bits))
                if mod.bias is not None:
                    mod.bias.data.copy_(_sym_fake_quant(mod.bias.data, bits=max(8, w_bits)))
            if a_bits < 16:
                def _pre(_m, inp, _ab=a_bits):
                    t = inp[0]
                    if torch.is_tensor(t) and t.is_floating_point():
                        return (_sym_fake_quant(t, bits=_ab),) + inp[1:]
                    return inp
                hooks.append(mod.register_forward_pre_hook(_pre))
    try:
        return eval_fn(m)
    finally:
        for h in hooks:
            h.remove()


# =============================================================================
# 4. Runners: Part A (Algorithmic S_3 & SO(2) Phase) & Part B (160K Byte-LM)
# =============================================================================

@torch.no_grad()
def eval_s3_sets(model: nn.Module, sets: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, float]:
    model.eval()
    res = {}
    for tag, (x, y) in sets.items():
        logits = model(x)["logits"]
        acc = float((logits.argmax(dim=-1) == y).float().mean().item() * 100.0)
        res[f"acc_{tag}"] = round(acc, 2)
    return res


def run_algo(task: str, model_name: str, steps: int, batch_size: int, lr: float, seed: int, out_dir: str):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_tr = np.random.default_rng(seed * 1000 + 73)
    rng_te = np.random.default_rng(888123)

    model = build_algo_model(task, model_name)
    n_params, _ = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    if task == "s3_group":
        test_sets = {tag: generate_s3_batch(128, L, rng_te) for tag, L in [("1x_16", 16), ("2x_32", 32), ("4x_64", 64)]}
        probe_x = test_sets["1x_16"][0][:32]
    else:
        test_sets = {}
        for tag, L in [("1x_16", 16), ("2x_32", 32), ("4x_64", 64), ("8x_128", 128)]:
            ix, ty = generate_phase_osc_batch(128, L, rng=rng_te)
            test_sets[tag] = (torch.from_numpy(ix), torch.from_numpy(ty))
        probe_x = test_sets["1x_16"][0][:32]

    t0 = time.perf_counter()
    total_tok = 0
    model.train()
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        if task == "s3_group":
            x, y = generate_s3_batch(batch_size, 16, rng_tr)
            out = model(x)
            loss = F.cross_entropy(out["logits"].reshape(-1, 6), y.reshape(-1)) + 0.05 * out["rho_term"]
        else:
            ix, ty = generate_phase_osc_batch(batch_size, 16, rng=rng_tr)
            out = model(torch.from_numpy(ix))
            loss = F.mse_loss(out["pred"], torch.from_numpy(ty))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        total_tok += batch_size * 16
        if step in (steps // 4, steps // 2, (3 * steps) // 4, steps):
            print(f"  [{task:9s} | {model_name:22s} | s{seed}] step {step:4d}/{steps} | loss={loss.item():.5f} | {time.perf_counter()-t0:.1f}s", flush=True)

    wall_s = time.perf_counter() - t0
    t_ev0 = time.perf_counter()
    if task == "s3_group":
        metrics = eval_s3_sets(model, test_sets)
        q15 = eval_s3_sets(quantize_weights_copy(model, 16), {"4x_64": test_sets["4x_64"]})
        w8 = eval_decomposed_quant_fn(model, lambda m: eval_s3_sets(m, {"4x_64": test_sets["4x_64"]}), 8, 8)
        w4 = eval_decomposed_quant_fn(model, lambda m: eval_s3_sets(m, {"4x_64": test_sets["4x_64"]}), 4, 4)
        metrics["acc_4x_64_q15"] = q15["acc_4x_64"]
        metrics["acc_4x_64_w8a8"] = w8["acc_4x_64"]
        metrics["acc_4x_64_w4a4"] = w4["acc_4x_64"]
        eval_tok = 128 * (16 + 32 + 64)
    else:
        metrics = eval_phase_osc(model, test_sets)
        q15 = eval_phase_osc(quantize_weights_copy(model, 16), {"4x_64": test_sets["4x_64"]})
        w8 = eval_decomposed_quant_fn(model, lambda m: eval_phase_osc(m, {"4x_64": test_sets["4x_64"]}), 8, 8)
        w4 = eval_decomposed_quant_fn(model, lambda m: eval_phase_osc(m, {"4x_64": test_sets["4x_64"]}), 4, 4)
        metrics["ang_err_deg_4x_64_q15"] = q15["ang_err_deg_4x_64"]
        metrics["ang_err_deg_4x_64_w8a8"] = w8["ang_err_deg_4x_64"]
        metrics["ang_err_deg_4x_64_w4a4"] = w4["ang_err_deg_4x_64"]
        eval_tok = 128 * (16 + 32 + 64 + 128)
    eval_s = time.perf_counter() - t_ev0
    audit = run_sphere_physics_audit(model, probe_x)

    rec = make_receipt_v2(
        sprint="sprint3",
        experiment=f"exp8_algo_{task}",
        env="cloud_cpu_4c",
        model=model_name,
        seed=seed,
        params_neural=n_params,
        train_seq_len=16,
        K_train=4,
        steps=steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=total_tok / max(wall_s, 1e-6),
        tokens_per_sec_eval=eval_tok / max(eval_s, 1e-6),
        metrics=metrics,
        physics_audit=audit,
    )
    out_path = os.path.join(out_dir, f"exp8_{task}_{model_name}_s{seed}.result_v2.json")
    save_receipt_v2(rec, out_path)
    print(f"==> SAVED {out_path} | params={n_params} | {wall_s:.1f}s\n    metrics={metrics}\n    audit={audit}\n", flush=True)


@torch.no_grad()
def eval_bytelm_bpb(model: nn.Module, val_bytes: np.ndarray, seq_len: int, n_seqs: int = 16) -> float:
    model.eval()
    stride = max(1, (len(val_bytes) - seq_len - 1) // n_seqs)
    xs, ys = [], []
    for i in range(n_seqs):
        s = i * stride
        xs.append(val_bytes[s : s + seq_len])
        ys.append(val_bytes[s + 1 : s + seq_len + 1])
    x = torch.from_numpy(np.stack(xs, axis=0).astype(np.int64))
    y = torch.from_numpy(np.stack(ys, axis=0).astype(np.int64))
    half = seq_len // 2
    total_nll, total_tok = 0.0, 0
    for i in range(0, len(xs), 4):
        logits = model(x[i : i + 4])["logits"]
        total_nll += F.cross_entropy(logits[:, half:].reshape(-1, 256), y[i : i + 4, half:].reshape(-1), reduction="sum").item()
        total_tok += y[i : i + 4, half:].numel()
    return (total_nll / max(total_tok, 1)) / math.log(2.0)


def run_bytelm(
    model_name: str,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    out_dir: str,
    ckpt_path: str = "",
    max_steps_this_run: int = 0,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed * 1000 + 55)

    with open("/home/antigravity/spinor-lab/data/tinyshakespeare.txt", "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    split = int(len(raw) * 0.90)
    tr_bytes, va_bytes = raw[:split], raw[split:]

    model = build_bytelm_model(model_name)
    n_params, _ = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    start_step = 1
    prior_wall_s = 0.0
    total_tok = 0
    if ckpt_path and os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng_state"]
        start_step = int(st["next_step"])
        prior_wall_s = float(st["wall_s"])
        total_tok = int(st["total_tok"])
        print(f"  [RESUME {model_name}] from step {start_step}/{steps} (prior={prior_wall_s:.1f}s)", flush=True)

    end_step = steps if max_steps_this_run <= 0 else min(steps, start_step + max_steps_this_run - 1)
    T_train = 128
    max_start = len(tr_bytes) - T_train - 1
    t0 = time.perf_counter()
    model.train()
    for step in range(start_step, end_step + 1):
        opt.zero_grad(set_to_none=True)
        starts = rng.integers(0, max_start, size=batch_size)
        xb = torch.from_numpy(np.stack([tr_bytes[s : s + T_train] for s in starts], axis=0).astype(np.int64))
        yb = torch.from_numpy(np.stack([tr_bytes[s + 1 : s + T_train + 1] for s in starts], axis=0).astype(np.int64))
        out = model(xb)
        loss_ce = F.cross_entropy(out["logits"].reshape(-1, 256), yb.reshape(-1))
        loss = loss_ce + 0.05 * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        total_tok += batch_size * T_train
        if step in (steps // 4, steps // 2, (3 * steps) // 4, end_step, steps):
            el = prior_wall_s + (time.perf_counter() - t0)
            print(
                f"  [bytelm160k | {model_name:22s} | s{seed}] step {step:4d}/{steps} | "
                f"bpb={loss_ce.item()/math.log(2):.4f} | rho={out['rho_term'].item():.4f} | {el:.1f}s",
                flush=True,
            )

    wall_s = prior_wall_s + (time.perf_counter() - t0)
    if end_step < steps:
        assert ckpt_path, "Provide --ckpt_path when using --max_steps_this_run"
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "rng_state": rng.bit_generator.state,
                "next_step": end_step + 1,
                "wall_s": wall_s,
                "total_tok": total_tok,
            },
            ckpt_path,
        )
        print(f"==> CHECKPOINT SAVED at step {end_step}/{steps} -> {ckpt_path} ({wall_s:.1f}s)", flush=True)
        return

    t_ev0 = time.perf_counter()
    b1 = eval_bytelm_bpb(model, va_bytes, 128, n_seqs=24)
    b2 = eval_bytelm_bpb(model, va_bytes, 256, n_seqs=16)
    b4 = eval_bytelm_bpb(model, va_bytes, 512, n_seqs=12)

    # Full causal quantization breakdown at 4x (512 B): Q1.15, W8A8, W4A16, W16A4, W4A4!
    b4_q15 = eval_bytelm_bpb(quantize_weights_copy(model, 16), va_bytes, 512, n_seqs=12)
    b4_w8 = eval_decomposed_quant_fn(model, lambda m: eval_bytelm_bpb(m, va_bytes, 512, n_seqs=12), 8, 8)
    b4_w4a16 = eval_decomposed_quant_fn(model, lambda m: eval_bytelm_bpb(m, va_bytes, 512, n_seqs=12), 4, 16)
    b4_w16a4 = eval_decomposed_quant_fn(model, lambda m: eval_bytelm_bpb(m, va_bytes, 512, n_seqs=12), 16, 4)
    b4_w4a4 = eval_decomposed_quant_fn(model, lambda m: eval_bytelm_bpb(m, va_bytes, 512, n_seqs=12), 4, 4)
    eval_s = time.perf_counter() - t_ev0

    probe_x = torch.from_numpy(np.stack([va_bytes[i * 256 : i * 256 + 64] for i in range(4)], axis=0).astype(np.int64))
    audit = run_sphere_physics_audit(model, probe_x)

    metrics = {
        "bpb_1x": round(b1, 4),
        "bpb_2x": round(b2, 4),
        "bpb_4x": round(b4, 4),
        "bpb_4x_q15": round(b4_q15, 4),
        "bpb_4x_w8a8": round(b4_w8, 4),
        "bpb_4x_w4a16": round(b4_w4a16, 4),
        "bpb_4x_w16a4": round(b4_w16a4, 4),
        "bpb_4x_w4a4": round(b4_w4a4, 4),
        "delta_4x_w4a16": round(b4_w4a16 - b4, 4),
        "delta_4x_w16a4": round(b4_w16a4 - b4, 4),
        "delta_4x_w4a4": round(b4_w4a4 - b4, 4),
    }

    rec = make_receipt_v2(
        sprint="sprint3",
        experiment="exp8_bytelm_160k_upgrades",
        env="cloud_cpu_4c",
        model=model_name,
        seed=seed,
        params_neural=n_params,
        train_seq_len=T_train,
        K_train=4,
        steps=steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=total_tok / max(wall_s, 1e-6),
        tokens_per_sec_eval=(24 * 128 + 16 * 256 + 12 * 512) / max(eval_s, 1e-6),
        metrics=metrics,
        physics_audit=audit,
    )
    out_path = os.path.join(out_dir, f"exp8_bytelm160k_{model_name}_s{seed}.result_v2.json")
    save_receipt_v2(rec, out_path)
    print(
        f"==> SAVED {out_path} | params={n_params} | {wall_s:.1f}s\n"
        f"    BPB: 1x={b1:.4f} 2x={b2:.4f} 4x={b4:.4f} | W8={b4_w8:.4f} | "
        f"dW4A16={b4_w4a16-b4:+.4f} dW16A4={b4_w16a4-b4:+.4f} dW4A4={b4_w4a4-b4:+.4f} (W4A4={b4_w4a4:.4f})\n"
        f"    Audit: S_act={audit['s_act']} out_field_S={audit['out_field_s_act']} worst={audit['worst_module']}({audit['max_module_s_act']}) lyap={audit['lyap_lambda']}\n",
        flush=True,
    )
    if ckpt_path and os.path.exists(ckpt_path):
        os.remove(ckpt_path)


def main():
    ap = argparse.ArgumentParser(description="Sprint 3 Cloud — Exp 8 Upgrades (Bounded Exchange, f0 Stripping, 4D S^3 Complex Spinors)")
    ap.add_argument("--mode", choices=["check_parity", "s3_group", "phase_osc", "bytelm"], required=True)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ckpt_path", default="")
    ap.add_argument("--max_steps_this_run", type=int, default=0)
    ap.add_argument("--out_dir", default=os.path.join(_REPO_ROOT, "cloud_lab", "results", "sprint3"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.mode == "check_parity":
        print("=== Exp 8 Sprint 3 Parameter Parity Check ===")
        for t in ("s3_group", "phase_osc"):
            cs = {m: count_params(build_algo_model(t, m))[0] for m in ALGO_MODELS}
            sp = (max(cs.values()) - min(cs.values())) / min(cs.values()) * 100.0
            print(f"  {t:10s}: {cs} | spread={sp:.2f}%")
        cb = {m: count_params(build_bytelm_model(m))[0] for m in BYTELM_MODELS}
        learned = [v for k, v in cb.items() if "stripped" not in k]
        spb = (max(learned) - min(learned)) / min(learned) * 100.0
        print(f"  {'bytelm160k':10s}: {cb} | non-stripped spread={spb:.2f}%")
        return

    if args.mode in ("s3_group", "phase_osc"):
        ms = args.models or ALGO_MODELS
        for m in ms:
            run_algo(args.mode, m, args.steps, args.batch_size, args.lr, args.seed, args.out_dir)
    elif args.mode == "bytelm":
        ms = args.models or BYTELM_MODELS
        for m in ms:
            run_bytelm(m, args.steps, args.batch_size, args.lr, args.seed, args.out_dir, args.ckpt_path, args.max_steps_this_run)


if __name__ == "__main__":
    main()
