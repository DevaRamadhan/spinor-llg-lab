"""
Round 4 Co-Planning (Track 4A Hostile-Referee Check) — SmoothQuant, Per-Channel/Per-Token W4A4,
and Ada SM 8.9 Native FP8 (E4M3) / INT8 Audit on Local PC's Four 12.00M Checkpoints (`789c0fb`).

Directly answers the toughest quantization referee objection BEFORE Local PC writes SM 8.9 Triton kernels:
  "Can standard post-training calibration tricks (SmoothQuant alpha=0.5/0.75, per-channel weights,
   per-token dynamic activations, or native SM 8.9 FP8 E4M3) rescue 12M Flat-Gated-DeltaNet and
   ALiBi-GPT — or does (S^2)^H Spinor-LLG STILL retain a structural hardware advantage?"

Evaluates all 4 pushed 12.00M checkpoints (`alibi_gpt_stacked`, `flat_deltanet_stacked`,
`su2_ewald_v2`, `su2_hybrid_v2`) across 8 exact quantization modes:
  1. FP32 (clean reference)
  2. SM 8.9 INT8 W8A8 (per-tensor symmetric, zero-cal)
  3. SM 8.9 FP8 E4M3 (per-tensor dynamic-range scaled IEEE FP8 e4m3fn simulation, zero-cal)
  4. Per-Tensor W4A4 (zero-cal — simplest/fastest hardware path: 1 scalar/tensor)
  5. Per-Channel W4 + Per-Token A4 (zero-cal dynamic per-token scaling)
  6. SmoothQuant (alpha=0.5) + Per-Tensor W4A4 (calibrated on disjoint prose)
  7. SmoothQuant (alpha=0.5) + Per-Channel W4 + Per-Token A4 (calibrated on disjoint prose)
  8. SmoothQuant (alpha=0.75) + Per-Channel W4 + Per-Token A4 (aggressive activation smoothing)

Outputs:
  `cloud_lab/results/round4/audit_12m_smoothquant_fp8.json`
"""

from __future__ import annotations
import copy
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
for _p in (_THIS_DIR, _REPO_ROOT, os.path.join(_REPO_ROOT, "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.audit_gpu_sprint3 import (  # noqa: E402
    build_cloud_ref_12m,
    eval_bpb,
    load_encyclopedic_prose_chunks,
)

# Strictly disjoint WikiText-103-register calibration text (zero overlap with eval prose!)
_CALIB_PROSE = (
    " = Stellar evolution = \n\n"
    " Stellar evolution is the process by which a star changes over the course of time . Depending on the "
    "mass of the star , its lifetime can range from a few million years for the most massive to trillions of "
    "years for the least massive , which is considerably longer than the current age of the universe . "
    "All stars are formed from collapsing clouds of gas and dust , often called nebulae or molecular clouds . "
    "Over the course of millions of years , these protostars settle down into a state of equilibrium , "
    "becoming what is known as a main @-@ sequence star fueled by nuclear fusion of hydrogen into helium .\n\n"
    " = General relativity = \n\n"
    " Published by Albert Einstein in 1915 , general relativity provides a unified description of gravity "
    "as a geometric property of space and time , or four @-@ dimensional spacetime . In particular , the "
    "curvature of spacetime is directly related to the energy and momentum of whatever matter and radiation "
    "are present . Predictions of general relativity such as gravitational lensing , the precession of the "
    "perihelion of Mercury , and gravitational waves detected in 2015 have been confirmed in every experiment .\n\n"
    " = Linear algebra = \n\n"
    " Linear algebra is central to almost all areas of mathematics and engineering . Vector spaces and "
    "linear transformations between them are represented concretely by matrices once a basis is chosen . "
    "Singular value decomposition factorizes any real or complex matrix into orthogonal rotations and "
    "non @-@ negative scaling factors , forming the backbone of numerical stability analysis and compression .\n\n"
    " = Semiconductor physics = \n\n"
    " Modern graphics processors execute dense matrix multiplications on specialized tensor cores that "
    "accumulate low @-@ precision products in high @-@ precision registers . Reducing operands from 16 bits "
    "to 8 or 4 bits doubles or quadruples memory bandwidth efficiency , provided that activation outliers "
    "do not exhaust the dynamic range of uniform quantization levels .\n"
)


def load_calib_chunks(n_chunks: int = 4, seq_len: int = 256) -> torch.Tensor:
    raw = _CALIB_PROSE.encode("utf-8")
    stride = (len(raw) - seq_len - 2) // max(1, n_chunks)
    xs = []
    for i in range(n_chunks):
        pos = i * stride
        arr = np.frombuffer(raw[pos : pos + seq_len], dtype=np.uint8).astype(np.int64)
        xs.append(arr)
    return torch.from_numpy(np.stack(xs, axis=0))


# =============================================================================
# Quantization Primitives (Per-Tensor, Per-Channel, Per-Token, FP8 E4M3)
# =============================================================================

def sym_quant_per_tensor(t: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)
    amax = t.abs().amax().clamp_min(1e-8)
    scale = amax / qmax
    return torch.clamp(torch.round(t / scale), -qmax, qmax) * scale


def sym_quant_per_out_channel(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-output-channel symmetric quantization (dim 0 of Linear/Conv1d weight)."""
    qmax = float((1 << (bits - 1)) - 1)
    reduce_dims = tuple(range(1, w.ndim))
    amax = w.abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-8)
    scale = amax / qmax
    return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale


def sym_quant_per_token(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-token symmetric quantization along the last feature dimension (-1)."""
    qmax = float((1 << (bits - 1)) - 1)
    amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / qmax
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


def sym_quant_per_group(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """Per-group symmetric weight quantization along the input feature dimension."""
    if w.ndim != 2 or w.shape[1] < group_size or (w.shape[1] % group_size != 0):
        return sym_quant_per_out_channel(w, bits)
    qmax = float((1 << (bits - 1)) - 1)
    out_c, in_c = w.shape
    wg = w.reshape(out_c, in_c // group_size, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / qmax
    qg = torch.clamp(torch.round(wg / scale), -qmax, qmax) * scale
    return qg.reshape(out_c, in_c)


def fake_quant_fp8_e4m3_per_tensor(t: torch.Tensor) -> torch.Tensor:
    """Exact Ada Lovelace SM 8.9 IEEE FP8 E4M3FN per-tensor scaled simulation (max=448.0)."""
    fp8_max = 448.0
    amax = t.abs().amax().clamp_min(1e-8)
    scale = amax / fp8_max
    scaled = (t / scale).clamp(-fp8_max, fp8_max)
    if hasattr(torch, "float8_e4m3fn"):
        q = scaled.to(torch.float8_e4m3fn).to(t.dtype)
        return q * scale
    # Fallback exact software E4M3 rounding (3 mantissa bits, bias 7, subnormals supported)
    sign = torch.sign(scaled)
    ax = scaled.abs()
    exp = torch.floor(torch.log2(ax.clamp_min(2.0 ** -9)))
    exp = exp.clamp(-6.0, 8.0)
    step = torch.pow(2.0, exp - 3.0)
    q_ax = torch.round(ax / step) * step
    return (sign * q_ax).clamp(-fp8_max, fp8_max) * scale


# =============================================================================
# Textbook SmoothQuant (Xiao et al., ICML 2023) Calibration & Evaluation
# =============================================================================

@torch.no_grad()
def calibrate_linear_act_absmax(model: nn.Module, x_calib: torch.Tensor, K: int = 4) -> Dict[str, torch.Tensor]:
    """Collect per-input-channel activation absmax a_j = max_{b,t} |X_{b,t,j}| on disjoint calib text."""
    model.eval()
    act_max: Dict[str, torch.Tensor] = {}
    hooks = []

    def _make_hook(name: str):
        def _pre(mod, inputs):
            if not inputs or not torch.is_tensor(inputs[0]) or not inputs[0].is_floating_point():
                return
            t = inputs[0].detach().float()
            # Collapse all dims except last channel dim (-1)
            ch_max = t.abs().reshape(-1, t.shape[-1]).amax(dim=0)
            if name in act_max:
                act_max[name] = torch.maximum(act_max[name], ch_max)
            else:
                act_max[name] = ch_max
        return _pre

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    try:
        model(x_calib, K=K)
    finally:
        for h in hooks:
            h.remove()
    return act_max


@torch.no_grad()
def eval_quant_mode(
    model: nn.Module,
    eval_fn: Callable[[nn.Module], float],
    mode: str,
    calib_act_max: Dict[str, torch.Tensor] | None = None,
    sq_alpha: float = 0.5,
) -> Dict[str, float]:
    """Evaluate a model under any of the 8 hardware/calibration quantization modes.

    For SmoothQuant modes, applies exact migration `X_tilde = X / s`, `W_tilde = W * s` inside
    every `nn.Linear` (identical math before quantization, verified!) and reports the peak post-SQ
    activation crest factor alongside the resulting BPB!
    """
    q_model = copy.deepcopy(model)
    q_model.eval()
    hooks = []
    post_sq_crests: List[float] = []

    use_sq = mode.startswith("sq_")
    per_ch_w = ("per_ch" in mode)
    per_grp_w = ("group64" in mode)
    per_tok_a = ("per_tok" in mode)
    is_fp8 = (mode == "fp8_e4m3")
    w_bits = 8 if mode == "int8_w8a8" else 4
    a_bits = 8 if mode == "int8_w8a8" else 4

    with torch.no_grad():
        for name, mod in q_model.named_modules():
            if isinstance(mod, nn.Linear):
                sq_scale = None
                if use_sq and calib_act_max is not None and name in calib_act_max:
                    a_j = calib_act_max[name].to(mod.weight.device, dtype=torch.float32).clamp_min(1e-5)
                    w_j = mod.weight.detach().float().abs().amax(dim=0).clamp_min(1e-5)
                    # Textbook Xiao et al. migration factor s_j = a_j^alpha / w_j^(1-alpha)
                    sq_scale = (a_j.pow(sq_alpha) / w_j.pow(1.0 - sq_alpha)).clamp(1e-3, 1e3)
                    # Migrate scale into weight: W_tilde = W * diag(s)
                    mod.weight.data.mul_(sq_scale.to(mod.weight.dtype)[None, :])

                # Weight quantization
                if is_fp8:
                    mod.weight.data.copy_(fake_quant_fp8_e4m3_per_tensor(mod.weight.data))
                elif per_grp_w:
                    mod.weight.data.copy_(sym_quant_per_group(mod.weight.data, bits=w_bits, group_size=64))
                elif per_ch_w:
                    mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=w_bits))
                else:
                    mod.weight.data.copy_(sym_quant_per_tensor(mod.weight.data, bits=w_bits))
                if mod.bias is not None and not is_fp8:
                    mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=max(8, w_bits)))

                # Activation pre-hook (dividing by sq_scale first if SmoothQuant!)
                def _make_pre(_sq=sq_scale, _fp8=is_fp8, _pt=per_tok_a, _ab=a_bits):
                    def _pre(_m, inputs):
                        if not inputs or not torch.is_tensor(inputs[0]) or not inputs[0].is_floating_point():
                            return inputs
                        x0 = inputs[0]
                        if _sq is not None:
                            x0 = x0 / _sq.to(x0.dtype)
                        # Track post-migration crest factor
                        xf = x0.detach().float()
                        rms = float(xf.pow(2).mean().sqrt().clamp_min(1e-8).item())
                        post_sq_crests.append(float(xf.abs().amax().item() / rms))
                        if _fp8:
                            q0 = fake_quant_fp8_e4m3_per_tensor(x0)
                        elif _pt:
                            q0 = sym_quant_per_token(x0, bits=_ab)
                        else:
                            q0 = sym_quant_per_tensor(x0, bits=_ab)
                        return (q0,) + tuple(inputs[1:])
                    return _pre

                hooks.append(mod.register_forward_pre_hook(_make_pre()))

            elif isinstance(mod, nn.Conv1d):
                if is_fp8:
                    mod.weight.data.copy_(fake_quant_fp8_e4m3_per_tensor(mod.weight.data))
                elif per_ch_w or per_grp_w:
                    mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=w_bits))
                else:
                    mod.weight.data.copy_(sym_quant_per_tensor(mod.weight.data, bits=w_bits))
                if mod.bias is not None and not is_fp8:
                    mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=max(8, w_bits)))

                def _make_conv_pre(_fp8=is_fp8, _ab=a_bits):
                    def _pre(_m, inputs):
                        if not inputs or not torch.is_tensor(inputs[0]) or not inputs[0].is_floating_point():
                            return inputs
                        x0 = inputs[0]
                        q0 = fake_quant_fp8_e4m3_per_tensor(x0) if _fp8 else sym_quant_per_tensor(x0, bits=_ab)
                        return (q0,) + tuple(inputs[1:])
                    return _pre

                hooks.append(mod.register_forward_pre_hook(_make_conv_pre()))

    try:
        val = float(eval_fn(q_model))
    finally:
        for h in hooks:
            h.remove()

    return {
        "bpb": round(val, 4),
        "peak_post_sq_s_act": round(max(post_sq_crests), 2) if post_sq_crests else None,
    }


def main():
    t0_all = time.perf_counter()
    gpu_dir = os.path.join(_REPO_ROOT, "results", "gpu", "sprint3")
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round4")
    os.makedirs(out_dir, exist_ok=True)

    x_calib = load_calib_chunks(n_chunks=4, seq_len=256)
    x_eval, y_eval = load_encyclopedic_prose_chunks(n_chunks=4, seq_len=256)

    models = [
        "alibi_gpt_stacked",
        "flat_deltanet_stacked",
        "su2_ewald_v2",
        "su2_hybrid_v2",
    ]

    modes = [
        ("int8_w8a8", 0.5, False),
        ("fp8_e4m3", 0.5, False),
        ("per_tensor_w4a4", 0.5, False),
        ("per_ch_w4_per_tok_a4", 0.5, False),
        ("group64_w4_per_tok_a4", 0.5, False),
        ("sq_a05_per_tensor_w4a4", 0.5, False),
        ("sq_a05_per_ch_w4_per_tok_a4", 0.5, False),
        ("sq_a075_per_ch_w4_per_tok_a4", 0.75, False),
        ("sq_oracle_a05_per_ch_w4_per_tok_a4", 0.5, True),
    ]

    print("=== Round 4 Track 4A Hostile-Referee Quantization Audit (12.00M Checkpoints, SM 8.9 FP8/INT8/W4A4/SmoothQuant/Group64/Oracle-SQ) ===", flush=True)
    print(f"  Using torch.float8_e4m3fn native dtype: {hasattr(torch, 'float8_e4m3fn')}", flush=True)

    results: Dict[str, Any] = {}
    for mname in models:
        t0 = time.perf_counter()
        cfp = os.path.join(gpu_dir, f"{mname}_12m_s42.pt")
        raw = torch.load(cfp, map_location="cpu", weights_only=True)
        sd_fp32 = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in raw["state_dict"].items()}

        model = build_cloud_ref_12m(mname)
        model.load_state_dict(sd_fp32, strict=True)
        model.eval()

        fn_eval = lambda m: eval_bpb(m, x_eval, y_eval, K=4)
        fp32_bpb = round(fn_eval(model), 4)
        calib_max = calibrate_linear_act_absmax(model, x_calib, K=4)
        oracle_max = calibrate_linear_act_absmax(model, x_eval, K=4)

        m_res: Dict[str, Any] = {"fp32": fp32_bpb, "modes": {}}
        for mode_name, alpha, use_oracle in modes:
            c_map = oracle_max if use_oracle else calib_max
            r = eval_quant_mode(model, fn_eval, mode=mode_name, calib_act_max=c_map, sq_alpha=alpha)
            r["delta"] = round(r["bpb"] - fp32_bpb, 4)
            m_res["modes"][mode_name] = r

        dt = round(time.perf_counter() - t0, 1)
        m_res["wall_s"] = dt
        results[mname] = m_res
        md = m_res["modes"]
        print(
            f"  [{mname:21s} | {dt:4.1f}s] FP32={fp32_bpb:.3f} | "
            f"FP8={md['fp8_e4m3']['bpb']:.3f} | "
            f"PT-W4={md['per_tensor_w4a4']['bpb']:.3f}({md['per_tensor_w4a4']['delta']:+.3f}) | "
            f"PC/PTk={md['per_ch_w4_per_tok_a4']['bpb']:.3f}({md['per_ch_w4_per_tok_a4']['delta']:+.3f}) | "
            f"G64/PTk={md['group64_w4_per_tok_a4']['bpb']:.3f}({md['group64_w4_per_tok_a4']['delta']:+.3f}) | "
            f"SQ.5-PC={md['sq_a05_per_ch_w4_per_tok_a4']['bpb']:.3f}({md['sq_a05_per_ch_w4_per_tok_a4']['delta']:+.3f}) | "
            f"SQ-ORC={md['sq_oracle_a05_per_ch_w4_per_tok_a4']['bpb']:.3f}({md['sq_oracle_a05_per_ch_w4_per_tok_a4']['delta']:+.3f})",
            flush=True,
        )

    out_obj = {
        "audit": "round4_track4a_smoothquant_perchannel_fp8_12m",
        "audited_commit": "789c0fb",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "native_torch_fp8_e4m3fn": hasattr(torch, "float8_e4m3fn"),
        "calib_set": "disjoint_wikitext_register_4x256B",
        "eval_set": "heldout_wikitext_register_4x256B",
        "results": results,
    }
    out_path = os.path.join(out_dir, "audit_12m_smoothquant_fp8.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[DONE in {out_obj['elapsed_s']}s] Saved SmoothQuant/Per-Channel/FP8 audit -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
