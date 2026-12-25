"""
Sprint 0 — Standardized `result_v2.json` Receipt Validator & Shared Post-Hoc Diagnostics Engine.

Implements the exact JSON contract defined in RESEARCH_PLAN.md plus universal zero-GPU
auditing for checkpoints uploaded by either Cloud or Local PC (RTX 4060):
  1. `make_receipt_v2(...)` & `validate_receipt_v2(...)`: strict schema 2.0 validation.
  2. Zero-calibration fake quantization evaluators:
       - Q1.15 (16-bit symmetric fixed-point weights)
       - W8A8  (per-tensor symmetric INT8 weights + INT8 activations)
       - W4A4  (per-tensor symmetric INT4 weights [-7,7] + INT4 activations [-7,7])
     Works uniformly across SpinorLLGModel, FlatGatedDeltaNetModel, and ALiBi/NoPE GPT!
  3. Universal physics & spectral auditor (`run_physics_audit`):
       - Lyapunov exponent lambda_L & kick recovery % (for looped/recurrent models)
       - Activation outlier ratio S_act = max(|x|) / RMS(x)
       - S^2 unit-sphere conservation error (for SpinorLLGModel)
       - Core weight effective spectral rank r_eff / d & spatial stencil SVD spectroscopy
"""

from __future__ import annotations
import argparse
import copy
import json
import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from models import SpinorLLGModel, count_params  # noqa: E402


# =============================================================================
# 1. Standardized Receipt v2.0 Builder & Validator
# =============================================================================

REQUIRED_TOP_FIELDS = {
    "schema_version": str,
    "sprint": str,
    "experiment": str,
    "env": str,
    "model": str,
    "seed": int,
    "params_neural": int,
    "params_q15_kb": (int, float),
    "external_ram_mb": (int, float),
    "train_seq_len": int,
    "K_train": int,
    "steps": int,
    "wall_clock_s": (int, float),
    "tokens_per_sec_train": (int, float),
    "tokens_per_sec_eval": (int, float),
    "peak_vram_mb": (int, float),
    "metrics": dict,
    "physics_audit": dict,
    "checkpoint_path": (str, type(None)),
}

REQUIRED_PHYSICS_KEYS = ("lyap_lambda", "kick_recovery_pct", "s_act", "probe_r2")


def make_receipt_v2(
    *,
    sprint: str,
    experiment: str,
    env: str,
    model: str,
    seed: int,
    params_neural: int,
    train_seq_len: int,
    K_train: int,
    steps: int,
    wall_clock_s: float,
    tokens_per_sec_train: float,
    tokens_per_sec_eval: float = 0.0,
    peak_vram_mb: float = 0.0,
    external_ram_mb: float = 0.0,
    metrics: Optional[Dict[str, Any]] = None,
    physics_audit: Optional[Dict[str, Any]] = None,
    checkpoint_path: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    pa = {k: None for k in REQUIRED_PHYSICS_KEYS}
    if physics_audit:
        pa.update(physics_audit)
    rec: Dict[str, Any] = {
        "schema_version": "2.0",
        "sprint": str(sprint),
        "experiment": str(experiment),
        "env": str(env),
        "model": str(model),
        "seed": int(seed),
        "params_neural": int(params_neural),
        "params_q15_kb": round((int(params_neural) * 2.0) / 1024.0, 2),
        "external_ram_mb": round(float(external_ram_mb), 3),
        "train_seq_len": int(train_seq_len),
        "K_train": int(K_train),
        "steps": int(steps),
        "wall_clock_s": round(float(wall_clock_s), 2),
        "tokens_per_sec_train": round(float(tokens_per_sec_train), 1),
        "tokens_per_sec_eval": round(float(tokens_per_sec_eval), 1),
        "peak_vram_mb": round(float(peak_vram_mb), 2),
        "metrics": dict(metrics or {}),
        "physics_audit": pa,
        "checkpoint_path": checkpoint_path,
    }
    if extra:
        rec["extra"] = extra
    ok, errs = validate_receipt_v2(rec)
    if not ok:
        raise ValueError("Invalid receipt_v2 constructed: " + "; ".join(errs))
    return rec


def validate_receipt_v2(data: Union[str, Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """Validate a receipt dict or JSON file path against the RESEARCH_PLAN.md v2.0 contract."""
    errors: List[str] = []
    if isinstance(data, str):
        if not os.path.exists(data):
            return False, [f"File not found: {data}"]
        with open(data, "r", encoding="utf-8") as f:
            obj = json.load(f)
    else:
        obj = data

    if not isinstance(obj, dict):
        return False, ["Top-level receipt must be a JSON object"]

    for k, expected in REQUIRED_TOP_FIELDS.items():
        if k not in obj:
            errors.append(f"Missing required field '{k}'")
            continue
        v = obj[k]
        # bool is subclass of int in Python; reject booleans for numeric fields
        if isinstance(v, bool) and expected is not bool:
            errors.append(f"Field '{k}' has bool value {v}, expected {expected}")
            continue
        if not isinstance(v, expected):
            errors.append(f"Field '{k}' has type {type(v).__name__}, expected {expected}")

    if obj.get("schema_version") != "2.0":
        errors.append(f"schema_version must be '2.0', got {obj.get('schema_version')!r}")

    for nonneg in ("params_neural", "params_q15_kb", "external_ram_mb", "train_seq_len", "K_train", "steps", "wall_clock_s", "peak_vram_mb"):
        val = obj.get(nonneg)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val < 0:
            errors.append(f"Field '{nonneg}' must be >= 0, got {val}")

    pa = obj.get("physics_audit")
    if isinstance(pa, dict):
        for pk in REQUIRED_PHYSICS_KEYS:
            if pk not in pa:
                errors.append(f"physics_audit missing key '{pk}'")
            else:
                pv = pa[pk]
                if pv is not None and (isinstance(pv, bool) or not isinstance(pv, (int, float))):
                    errors.append(f"physics_audit['{pk}'] must be float or null, got {type(pv).__name__}")

    metrics = obj.get("metrics")
    if isinstance(metrics, dict) and len(metrics) == 0:
        errors.append("metrics dict must contain at least one metric")

    return (len(errors) == 0), errors


def save_receipt_v2(receipt: Dict[str, Any], path: str) -> None:
    ok, errs = validate_receipt_v2(receipt)
    if not ok:
        raise ValueError("Refusing to save invalid receipt_v2: " + "; ".join(errs))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)


# =============================================================================
# 2. Zero-Calibration Quantization Engine (Q1.15, W8A8, W4A4)
# =============================================================================

def _sym_fake_quant(t: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1  # 16->32767, 8->127, 4->7
    amax = t.abs().amax().clamp_min(1e-8)
    scale = amax / float(qmax)
    return torch.clamp(torch.round(t / scale), -qmax, qmax) * scale


def quantize_weights_copy(model: nn.Module, bits: int = 16, skip_embed_readout: bool = False) -> nn.Module:
    """Return a deep copy with per-tensor symmetric fixed-point quantized parameters."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if skip_embed_readout and ("embed" in name or "readout" in name):
                continue
            p.data.copy_(_sym_fake_quant(p.data, bits=bits))
    return m


@torch.no_grad()
def evaluate_quantized_wXaX(
    model: nn.Module,
    eval_fn: Callable[[nn.Module], Any],
    w_bits: int = 8,
    a_bits: int = 8,
    quantize_embed_readout: bool = False,
) -> Any:
    """Zero-calibration per-tensor symmetric W{w_bits}A{a_bits} evaluation.

    Quantizes Linear/Conv1d weights to `w_bits` and hooks every Linear/Conv1d input
    activation with per-tensor symmetric `a_bits` fake quantization (exact hardware test
    exposing activation outlier vulnerability S_act!).
    """
    m = copy.deepcopy(model)
    m.eval()

    hooks = []
    with torch.no_grad():
        for name, mod in m.named_modules():
            if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                if not quantize_embed_readout and ("readout" in name):
                    pass
                mod.weight.data.copy_(_sym_fake_quant(mod.weight.data, bits=w_bits))
                if mod.bias is not None:
                    mod.bias.data.copy_(_sym_fake_quant(mod.bias.data, bits=max(8, w_bits)))

                def _pre_hook(_mod, inp, _ab=a_bits):
                    x = inp[0]
                    if torch.is_tensor(x) and x.is_floating_point():
                        return (_sym_fake_quant(x, bits=_ab),) + inp[1:]
                    return inp

                hooks.append(mod.register_forward_pre_hook(_pre_hook))
            elif isinstance(mod, nn.Embedding) and quantize_embed_readout:
                mod.weight.data.copy_(_sym_fake_quant(mod.weight.data, bits=w_bits))

    try:
        return eval_fn(m)
    finally:
        for h in hooks:
            h.remove()


# =============================================================================
# 3. Universal Post-Hoc Physics & Spectral Auditor
# =============================================================================

def _effective_rank(s: torch.Tensor) -> float:
    p = s.pow(2)
    p = p / p.sum().clamp_min(1e-12)
    h = -(p * p.clamp_min(1e-12).log()).sum().item()
    return math.exp(h)


@torch.no_grad()
def run_physics_audit(
    model: nn.Module,
    x_sample: torch.Tensor,
    mask_sample: Optional[torch.Tensor] = None,
    K_base: int = 4,
    K_extra: int = 4,
    eps: float = 0.05,
    probe_r2: Optional[float] = None,
) -> Dict[str, Any]:
    """Universal physics + spectral audit compatible with SpinorLLG, FlatGatedDeltaNet, and ALiBi/NoPE GPT."""
    model.eval()
    core = model.core if hasattr(model, "core") and isinstance(model.core, nn.Module) else model
    is_spinor = isinstance(core, SpinorLLGModel)
    is_looped = is_spinor or bool(getattr(core, "looped", True))

    out_base = core(x_sample, mask=mask_sample, K=K_base, return_state=True)
    st_base = out_base["state"].detach().float()

    # Activation outlier ratio S_act = max(|x|) / RMS(x)
    s_act = float((st_base.abs().amax() / st_base.pow(2).mean().sqrt().clamp_min(1e-8)).item())

    # S^2 unit-sphere conservation error (spinors only)
    s2_norm_err = 0.0
    if is_spinor and st_base.ndim == 4 and st_base.shape[-1] == 3:
        norms = torch.linalg.vector_norm(st_base, dim=-1)
        s2_norm_err = float((norms - 1.0).abs().amax().item())

    # Lyapunov exponent & geodesic/Euclidean kick recovery AT tick K_base
    # (100% consistent with frozen code/diagnostics.py!)
    lyap_lambda: Optional[float] = None
    kick_recovery_pct: Optional[float] = None
    if is_looped and hasattr(core, "step_tick") and "h_ext" in out_base:
        h_ext = out_base["h_ext"]

        def _advance(st: torch.Tensor, n_steps: int) -> torch.Tensor:
            cur = st.clone()
            for _ in range(n_steps):
                if is_spinor:
                    cur, _ = core.step_tick(cur, h_ext, mask=mask_sample)
                else:
                    cur = core.step_tick(cur, h_ext, mask=mask_sample)
            return cur

        def _tangent_kick(st: torch.Tensor, mag: float, seed: int) -> torch.Tensor:
            gen = torch.Generator(device=st.device).manual_seed(seed)
            noise = torch.randn(st.shape, generator=gen, device=st.device, dtype=st.dtype)
            if is_spinor:
                dot = (noise * st).sum(dim=-1, keepdim=True)
                tan = noise - dot * st
                tan = tan / tan.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                st_p = st + mag * tan
                st_p = st_p / st_p.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            else:
                rms_s = st.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                tan = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                st_p = st + (mag * rms_s) * tan
            return st_p

        def _dist(a: torch.Tensor, b: torch.Tensor) -> float:
            return float((a - b).float().pow(2).mean().sqrt().clamp_min(1e-10).item())

        st0 = out_base["state"]
        st_clean_end = _advance(st0, K_extra)

        # Infinitesimal tangent Lyapunov exponent (eps = 1e-3)
        st_lyap0 = _tangent_kick(st0, mag=1e-3, seed=12345)
        d0_l = _dist(st_lyap0, st0)
        d1_l = _dist(_advance(st_lyap0, K_extra), st_clean_end)
        lyap_lambda = round(math.log(d1_l / d0_l) / float(K_extra), 4)

        # Finite geodesic / Euclidean kick recovery (mag = 0.25)
        st_kick0 = _tangent_kick(st0, mag=0.25, seed=54321)
        d0_k = _dist(st_kick0, st0)
        d1_k = _dist(_advance(st_kick0, K_extra), st_clean_end)
        kick_recovery_pct = round(100.0 * (1.0 - d1_k / d0_k), 2)

    # Core spectral rank audit
    r_norms = []
    for name, mod in core.named_modules():
        if isinstance(mod, nn.Linear) and min(mod.weight.shape) >= 16 and "readout" not in name:
            S = torch.linalg.svdvals(mod.weight.detach().cpu().float())
            r_norms.append(_effective_rank(S) / float(min(mod.weight.shape)))
    mean_rnorm = round(float(np.mean(r_norms)), 4) if r_norms else None

    # Spatial stencil Mode-0 spectroscopy if present
    stencil_mode0 = None
    conv_w = None
    if hasattr(core, "glial") and core.glial is not None and hasattr(core.glial, "short_conv"):
        sc = core.glial.short_conv
        raw_w = getattr(sc, "weight", None)
        if raw_w is None:
            raw_w = getattr(sc, "kernel", None)
        if raw_w is not None:
            conv_w = raw_w.detach().cpu().float().squeeze(1)
    elif hasattr(core, "layers") and len(core.layers) > 0 and hasattr(core.layers[0], "qkv_conv"):
        raw_w = getattr(core.layers[0].qkv_conv, "weight", None)
        if raw_w is not None:
            conv_w = raw_w.detach().cpu().float().squeeze(1)
    if conv_w is not None and conv_w.ndim == 2:
        _, S_c, Vh_c = torch.linalg.svd(conv_w, full_matrices=False)
        v0 = Vh_c[0]
        if v0[v0.abs().argmax()] < 0:
            v0 = -v0
        var0 = float((S_c[0].pow(2) / S_c.pow(2).sum().clamp_min(1e-12)).item())
        stencil_mode0 = {
            "var_pct": round(100.0 * var0, 2),
            "r_eff": round(_effective_rank(S_c), 3),
            "vec": [round(float(z), 4) for z in v0.tolist()],
        }

    return {
        "lyap_lambda": lyap_lambda,
        "kick_recovery_pct": kick_recovery_pct,
        "s_act": round(s_act, 4),
        "probe_r2": None if probe_r2 is None else round(float(probe_r2), 4),
        "s2_norm_err": float(f"{s2_norm_err:.2e}"),
        "core_r_norm": mean_rnorm,
        "stencil_mode0": stencil_mode0,
    }


def _self_test():
    from cloud_lab.baselines_spec import build_fair_model

    print("=== Running receipt_v2 + W4A4/W8A8/Q1.15 + universal audit self-test ===")
    x = torch.randint(0, 256, (4, 32))
    for mname in ("alibi_gpt", "flat_deltanet_looped", "flat_deltanet_stacked", "su2_hybrid_overdamped"):
        m = build_fair_model("160k", mname, vocab_size=256, num_classes=256)
        n_p, _ = count_params(m)
        pa = run_physics_audit(m, x, K_base=4, K_extra=2)

        def _dummy_loss(mod):
            logits = mod(x, K=4)["logits"]
            return float(logits.abs().mean().item())

        v_fp = _dummy_loss(m)
        v_q15 = _dummy_loss(quantize_weights_copy(m, bits=16))
        v_w8 = evaluate_quantized_wXaX(m, _dummy_loss, w_bits=8, a_bits=8)
        v_w4 = evaluate_quantized_wXaX(m, _dummy_loss, w_bits=4, a_bits=4)

        rec = make_receipt_v2(
            sprint="sprint0",
            experiment="self_test",
            env="cloud_cpu",
            model=mname,
            seed=42,
            params_neural=n_p,
            train_seq_len=32,
            K_train=4,
            steps=1,
            wall_clock_s=0.1,
            tokens_per_sec_train=1000.0,
            metrics={"fp32": round(v_fp, 4), "q15": round(v_q15, 4), "w8a8": round(v_w8, 4), "w4a4": round(v_w4, 4)},
            physics_audit=pa,
        )
        ok, errs = validate_receipt_v2(rec)
        assert ok, f"Receipt validation failed: {errs}"
        print(f"  OK {mname:22s} | S_act={pa['s_act']:.3f} lyap={pa['lyap_lambda']} s2err={pa['s2_norm_err']:.1e} | W4A4={v_w4:.4f} (fp32={v_fp:.4f})")

    # Negative test: corrupt receipt must fail validation
    bad = {"schema_version": "1.0", "model": "x"}
    ok_bad, errs_bad = validate_receipt_v2(bad)
    assert not ok_bad and len(errs_bad) > 5
    print(f"  OK negative validator caught {len(errs_bad)} schema errors cleanly.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--validate", type=str, default="", help="Validate a result_v2.json file path")
    p.add_argument("--self_test", action="store_true", help="Run full receipt_v2 + quant + audit self-test")
    args = p.parse_args()
    if args.validate:
        ok, errs = validate_receipt_v2(args.validate)
        print("VALID" if ok else "INVALID")
        for e in errs:
            print(" -", e)
        sys.exit(0 if ok else 1)
    _self_test()


if __name__ == "__main__":
    main()
