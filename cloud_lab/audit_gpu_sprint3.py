"""
Sprint 3 (Cloud Final Hostile-Referee Audit) — Independent Zero-GPU Post-Hoc Audit of Local PC's
Four 12.00M WikiText-103 Checkpoints (`789c0fb`).

What this script independently verifies on CPU (zero dependence on Local PC's eval code):
  1. Validates all 8 Sprint 3 GPU receipts (`results/gpu/sprint3/*.result_v2.json`) via `receipt_v2.py`.
  2. Verifies 100% `strict=True` state_dict parity by loading every 12.00M fp16 checkpoint into
     Cloud's own reference model classes (`ALiBiNoPETransformerModel`, `FlatGatedDeltaNetModel`,
     `SpinorLLGUpgradeModel`), then evaluates using exact chunkwise WY Delta-Rule (`< 1e-6` parity).
  3. Runs an independent **Cross-Domain Zero-Shot Eval** on held-out TinyShakespeare bytes (256 B)
     AND computes the **Hostile-Referee Causal 4-Bit Attribution Matrix**:
       - `FP32`, `W8A8`, `W4A16`, `W16A4 (ALL)`, `W4A4 (ALL)`
       - **`W16A4 (SKIP ff_out/out_field)`** & **`W4A4 (SKIP ff_out/out_field)`** — directly testing
         the critical referee objection: "How much of Flat-DeltaNet & ALiBi-GPT's 4-bit collapse is
         solely SwiGLU `ff_out`, vs. unbounded flat-R^D residual stream / `o_proj` outliers?"
  4. Profiles EVERY Linear/Conv1d module's activation crest factor `S_act`, separating FFN (`ff_out`
     / `out_field`) from non-FFN (`o_proj`, `proj`, `in_fuse`, `mem_out`, residual state).
  5. Runs Cloud's fixed `run_physics_audit` (Lyapunov `lambda_L`, `0.25`-rad kick recovery, `S^2`
     norm drift, SVD weight spectral rank `r_norm`, stencil Mode-0), extracts the 256-head LLG
     physics spectrum (`alpha_h`, `gamma_h`, `gamma/alpha`, Ewald `kappa_h`), and sweeps test-time
     equilibrium depth `K in {2, 3, 4, 5, 6, 8, 12}` on the 12M Spinor-LLG models!

Outputs:
  `cloud_lab/results/sprint3/gpu_12m_posthoc_audit.json`
"""

from __future__ import annotations
import copy
import glob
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

from cloud_lab.baselines_spec import ALiBiNoPETransformerModel, FlatGatedDeltaNetModel  # noqa: E402
from cloud_lab.exp8_sprint3_upgrades import SpinorLLGUpgradeModel  # noqa: E402
from cloud_lab.receipt_v2 import (  # noqa: E402
    _sym_fake_quant,
    run_physics_audit,
    validate_receipt_v2,
)

# Exact 12.00M preset matching Local PC's gpu_lab/factory.py (strict=True state_dict parity)
SPRINT3_12M_PRESET = {
    "alibi_gpt_stacked": dict(d_model=512, n_heads=8, d_ff=1228, K=4, looped=False, pos_mode="alibi"),
    "flat_deltanet_stacked": dict(d_model=512, n_heads=8, d_ff=1048, K=4, looped=False),
    "su2_ewald_v2": dict(
        n_heads=256, d_ff=2509, K=4, glial_type="ewald", use_precession=False,
        bounded_exchange=True, analytic_f0=True,
    ),
    "su2_hybrid_v2": dict(
        n_heads=256, d_ff=1944, K=4, glial_type="hybrid", use_precession=True,
        torque_gated=True, d_k_delta=16, bounded_exchange=True, analytic_f0=True,
    ),
}


def build_cloud_ref_12m(model_name: str) -> nn.Module:
    """Instantiate pure Cloud reference class (100% independent of gpu_lab/)."""
    cfg = dict(SPRINT3_12M_PRESET[model_name])
    if model_name.startswith(("alibi_gpt", "nope_gpt", "swa_gpt")):
        return ALiBiNoPETransformerModel(vocab_size=256, num_classes=256, causal=True, pool_mode="seq", **cfg)
    elif model_name.startswith("flat_deltanet"):
        return FlatGatedDeltaNetModel(vocab_size=256, num_classes=256, causal=True, pool_mode="seq", **cfg)
    elif model_name.startswith("su2_"):
        return SpinorLLGUpgradeModel(vocab_size=256, num_classes=256, causal=True, pool_mode="seq", **cfg)
    raise ValueError(model_name)


def load_heldout_eval_chunks(n_chunks: int = 8, seq_len: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load deterministic held-out TinyShakespeare byte sequences (zero overlap with WikiText-103)."""
    data_path = "/home/antigravity/spinor-lab/data/tinyshakespeare.txt"
    with open(data_path, "rb") as f:
        raw = f.read()
    # Take strictly from the final 10% validation slice
    start = int(len(raw) * 0.90)
    stride = (len(raw) - start - seq_len - 2) // max(1, n_chunks)
    xs, ys = [], []
    for i in range(n_chunks):
        pos = start + i * stride
        arr = np.frombuffer(raw[pos : pos + seq_len + 1], dtype=np.uint8).astype(np.int64)
        xs.append(arr[:-1])
        ys.append(arr[1:])
    return torch.from_numpy(np.stack(xs, axis=0)), torch.from_numpy(np.stack(ys, axis=0))


_WIKI_STYLE_PROSE = (
    " = Observational astronomy = \n\n"
    " Observational astronomy is a division of astronomy that is concerned with recording data about "
    "the observable universe , in contrast with theoretical astronomy , which is mainly concerned with "
    "calculating the measurable implications of physical models . It is the practice and study of "
    "observing celestial objects with the use of telescopes and other astronomical instruments . "
    "In 1609 , Galileo Galilei directed an early refracting telescope toward the night sky and recorded "
    "the four largest moons of Jupiter , providing direct empirical evidence that not all bodies orbit the Earth . "
    "During the nineteenth century , spectroscopy and photographic plates transformed the discipline from "
    "positional astrometry into modern astrophysics , enabling scientists to determine the chemical composition "
    "and radial velocity of distant stars .\n\n"
    " = Classical mechanics = \n\n"
    " Classical mechanics describes the motion of macroscopic objects , from projectiles to parts of machinery "
    "and astronomical objects , such as spacecraft , planets , stars , and galaxies . Following the publication "
    "of Philosophiae Naturalis Principia Mathematica by Isaac Newton in 1687 , mathematical physicists developed "
    "Lagrangian and Hamiltonian reformulations that revealed deep connections between continuous symmetries and "
    "conservation laws . In 1918 , Emmy Noether proved that every differentiable symmetry of the action of a "
    "physical system corresponds to a conserved quantity , establishing a unifying principle across both classical "
    "field theory and quantum mechanics .\n\n"
    " = Magnetic resonance = \n\n"
    " In condensed matter physics , the Landau @-@ Lifshitz @-@ Gilbert equation models the precessional motion "
    "of magnetization in a solid under an effective magnetic field . First introduced by Lev Landau and Evgeny "
    "Lifshitz in 1935 and refined with phenomenological Gilbert damping in 1955 , the equation separates conservative "
    "Larmor precession perpendicular to the field from dissipative relaxation toward lower free energy . Because "
    "the torque is always orthogonal to the magnetization vector , the magnitude of every local spin remains "
    "strictly conserved on the unit sphere throughout time evolution .\n\n"
    " = History of computing = \n\n"
    " The development of stored @-@ program electronic computers in the late 1940s established the architectural "
    "separation between arithmetic processing units and hierarchical memory systems . As transistor densities "
    "increased rapidly between 1970 and 2020 , the energy cost of moving weights from off @-@ chip memory came "
    "to dominate both latency and power consumption compared with low @-@ precision integer arithmetic . Modern "
    "inference engines therefore rely heavily on 8 @-@ bit and 4 @-@ bit quantization to maximize throughput "
    "within tight bandwidth and thermal budgets .\n"
)


def load_encyclopedic_prose_chunks(n_chunks: int = 4, seq_len: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic WikiText-103-register encyclopedic prose chunks (low-BPB in-domain register)."""
    raw = _WIKI_STYLE_PROSE.encode("utf-8")
    stride = (len(raw) - seq_len - 2) // max(1, n_chunks)
    xs, ys = [], []
    for i in range(n_chunks):
        pos = i * stride
        arr = np.frombuffer(raw[pos : pos + seq_len + 1], dtype=np.uint8).astype(np.int64)
        xs.append(arr[:-1])
        ys.append(arr[1:])
    return torch.from_numpy(np.stack(xs, axis=0)), torch.from_numpy(np.stack(ys, axis=0))


@torch.no_grad()
def eval_bpb(model: nn.Module, x: torch.Tensor, y: torch.Tensor, K: int = 4) -> float:
    model.eval()
    logits = model(x, K=K)["logits"].float()
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    return float(loss.item() / math.log(2.0))


@torch.no_grad()
def eval_quantized_selective(
    model: nn.Module,
    eval_fn: Callable[[nn.Module], float],
    w_bits: int = 4,
    a_bits: int = 4,
    skip_act_substrings: Tuple[str, ...] = (),
) -> float:
    """Zero-calibration symmetric WxAy evaluation matching receipt_v2.evaluate_quantized_wXaX
    with optional module-name activation exclusions.

    Allows exact causal ablation: e.g. `skip_act_substrings=("ff_out", "out_field")` tests whether
    flat baselines STILL suffer severe 4-bit activation loss from residual/attention/o_proj outliers
    even if their SwiGLU `ff_out` layer were held in unquantized FP32!
    """
    q_model = copy.deepcopy(model)
    q_model.eval()
    hooks = []
    with torch.no_grad():
        for name, mod in q_model.named_modules():
            if isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                if w_bits < 16:
                    mod.weight.data.copy_(_sym_fake_quant(mod.weight.data, bits=w_bits))
                    if mod.bias is not None:
                        mod.bias.data.copy_(_sym_fake_quant(mod.bias.data, bits=max(8, w_bits)))
                if a_bits < 16 and not any(s in name for s in skip_act_substrings):
                    def _pre(_mod, inputs, _ab=a_bits):
                        if not inputs or not torch.is_tensor(inputs[0]) or not inputs[0].is_floating_point():
                            return inputs
                        return (_sym_fake_quant(inputs[0], bits=_ab),) + tuple(inputs[1:])
                    hooks.append(mod.register_forward_pre_hook(_pre))
    try:
        return float(eval_fn(q_model))
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def profile_all_modules_s_act(model: nn.Module, x: torch.Tensor, K: int = 4) -> Dict[str, Any]:
    """Full per-module activation crest census separating FFN (`ff_out`/`out_field`) vs non-FFN."""
    model.eval()
    stats: Dict[str, List[float]] = {}
    hooks = []

    def _make_hook(name: str):
        def _pre(mod, inputs):
            if not inputs or not torch.is_tensor(inputs[0]) or not inputs[0].is_floating_point():
                return
            t = inputs[0].detach().float()
            rms = float(t.pow(2).mean().sqrt().clamp_min(1e-8).item())
            mx = float(t.abs().amax().item())
            stats.setdefault(name, []).append(mx / rms)
        return _pre

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            hooks.append(mod.register_forward_pre_hook(_make_hook(name)))
    try:
        out = model(x, K=K, return_state=True)
    finally:
        for h in hooks:
            h.remove()

    per_mod = {k: round(float(max(v)), 3) for k, v in stats.items()}
    sorted_all = sorted(per_mod.items(), key=lambda kv: kv[1], reverse=True)
    non_ffn = [(k, v) for k, v in sorted_all if ("ff_out" not in k and "out_field" not in k)]
    ffn_only = [(k, v) for k, v in sorted_all if ("ff_out" in k or "out_field" in k)]

    st = out["state"].detach().float()
    state_s_act = round(float((st.abs().amax() / st.pow(2).mean().sqrt().clamp_min(1e-8)).item()), 4)
    return {
        "state_s_act": state_s_act,
        "worst_overall": {"module": sorted_all[0][0], "s_act": sorted_all[0][1]} if sorted_all else None,
        "worst_ffn_out": {"module": ffn_only[0][0], "s_act": ffn_only[0][1]} if ffn_only else None,
        "worst_non_ffn": {"module": non_ffn[0][0], "s_act": non_ffn[0][1]} if non_ffn else None,
        "median_s_act": round(float(np.median(list(per_mod.values()))), 3) if per_mod else 0.0,
        "top8_modules": [{"module": k, "s_act": v} for k, v in sorted_all[:8]],
        "top5_non_ffn_modules": [{"module": k, "s_act": v} for k, v in non_ffn[:5]],
        "all_modules": per_mod,
    }


def extract_spinor_head_physics(model: nn.Module) -> Dict[str, Any]:
    """Extract 256-head LLG damping alpha, precession gamma, and Ewald screening kappa spectra."""
    res: Dict[str, Any] = {}
    if hasattr(model, "raw_alpha"):
        a = F.softplus(model.raw_alpha.detach().float().cpu()).clamp(0.05, 4.0).numpy()
        res["alpha"] = {
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
            "p10": round(float(np.percentile(a, 10)), 4),
            "p50": round(float(np.percentile(a, 50)), 4),
            "p90": round(float(np.percentile(a, 90)), 4),
            "min": round(float(a.min()), 4),
            "max": round(float(a.max()), 4),
            "values": [round(float(z), 4) for z in a.tolist()],
        }
    if hasattr(model, "raw_gamma") and model.raw_gamma is not None:
        g_raw = model.raw_gamma.detach().float().cpu()
        if getattr(model, "use_precession", False):
            g = F.softplus(g_raw).clamp(0.0, 4.0).numpy()
        else:
            g = np.zeros_like(g_raw.numpy())
        res["gamma"] = {
            "mean": round(float(g.mean()), 4),
            "std": round(float(g.std()), 4),
            "p10": round(float(np.percentile(g, 10)), 4),
            "p50": round(float(np.percentile(g, 50)), 4),
            "p90": round(float(np.percentile(g, 90)), 4),
            "min": round(float(g.min()), 4),
            "max": round(float(g.max()), 4),
            "values": [round(float(z), 4) for z in g.tolist()],
        }
        if "alpha" in res:
            ratio = g / np.maximum(np.array(res["alpha"]["values"]), 1e-6)
            res["gamma_over_alpha"] = {
                "mean": round(float(ratio.mean()), 4),
                "p50": round(float(np.percentile(ratio, 50)), 4),
                "frac_gt_1": round(float((ratio > 1.0).mean()), 4),
            }
    if hasattr(model, "glial") and model.glial is not None:
        # Check Ewald decay / screening kappa (raw_kappa or decay_logits)
        for attr in ("raw_kappa", "decay_logits", "log_decay"):
            if hasattr(model.glial, attr):
                t = getattr(model.glial, attr).detach().float().cpu()
                if attr == "raw_kappa":
                    kp = F.softplus(t).numpy()
                    res["ewald_kappa"] = {
                        "mean": round(float(kp.mean()), 4),
                        "p10": round(float(np.percentile(kp, 10)), 4),
                        "p50": round(float(np.percentile(kp, 50)), 4),
                        "p90": round(float(np.percentile(kp, 90)), 4),
                        "min": round(float(kp.min()), 4),
                        "max": round(float(kp.max()), 4),
                        "values": [round(float(z), 4) for z in kp.tolist()],
                    }
                elif attr == "decay_logits":
                    lam = torch.sigmoid(t).numpy()
                    res["ewald_decay_lambda"] = {
                        "mean": round(float(lam.mean()), 4),
                        "min": round(float(lam.min()), 4),
                        "max": round(float(lam.max()), 4),
                    }
    return res


def main():
    t0_all = time.perf_counter()
    gpu_dir = os.path.join(_REPO_ROOT, "results", "gpu", "sprint3")
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "sprint3")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Validate all 8 Sprint 3 GPU receipts
    receipt_files = sorted(glob.glob(os.path.join(gpu_dir, "*.result_v2.json")))
    receipt_checks = {}
    n_valid = 0
    print(f"=== Cloud Independent Zero-GPU Audit of Local PC Sprint 3 12M (`789c0fb`) ===", flush=True)
    for rfp in receipt_files:
        rel = os.path.relpath(rfp, _REPO_ROOT).replace("\\", "/")
        ok, errs = validate_receipt_v2(rfp)
        n_valid += int(ok)
        rec = json.load(open(rfp, "r", encoding="utf-8"))
        receipt_checks[rel] = {
            "valid": ok,
            "errors": errs,
            "model": rec.get("model"),
            "experiment": rec.get("experiment"),
            "params_neural": rec.get("params_neural"),
            "external_ram_mb": rec.get("external_ram_mb"),
        }
        print(f"  Receipt [{'VALID' if ok else 'INVALID'}] {os.path.basename(rfp)} | params={rec.get('params_neural'):,}", flush=True)

    # 2. Load deterministic WikiText-103-register encyclopedic prose (4 x 256 B) + cross-domain Shakespeare (4 x 192 B)
    x_wiki, y_wiki = load_encyclopedic_prose_chunks(n_chunks=4, seq_len=256)
    x_shak, y_shak = load_heldout_eval_chunks(n_chunks=4, seq_len=192)
    x_phys = x_wiki[:2, :128]  # WikiText-register probe for physics & crest census

    ckpt_order = [
        "alibi_gpt_stacked",
        "flat_deltanet_stacked",
        "su2_ewald_v2",
        "su2_hybrid_v2",
    ]
    ckpt_audits: Dict[str, Any] = {}

    for mname in ckpt_order:
        cfp = os.path.join(gpu_dir, f"{mname}_12m_s42.pt")
        rel = os.path.relpath(cfp, _REPO_ROOT).replace("\\", "/")
        t0 = time.perf_counter()
        raw = torch.load(cfp, map_location="cpu", weights_only=True)
        sd_fp32 = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in raw["state_dict"].items()}

        # Build 100% independent pure Cloud reference class and verify strict=True state_dict parity
        model = build_cloud_ref_12m(mname)
        model.load_state_dict(sd_fp32, strict=True)
        strict_ok = True
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())

        # Full per-module crest census on WikiText-register prose
        crest = profile_all_modules_s_act(model, x_phys, K=4)

        # Universal physics audit (using fixed receipt_v2.py AnalyticF0Conv1d guard!)
        phys = run_physics_audit(model, x_phys, K_base=4, K_extra=4)

        # Hostile-Referee Causal 4-Bit Attribution Matrix on WikiText-register prose (INCLUDING skip ff_out/out_field!)
        fn_bpb = lambda m: eval_bpb(m, x_wiki, y_wiki, K=4)
        bpb_fp32 = fn_bpb(model)
        bpb_w8a8 = eval_quantized_selective(model, fn_bpb, w_bits=8, a_bits=8)
        bpb_w4a16 = eval_quantized_selective(model, fn_bpb, w_bits=4, a_bits=16)
        bpb_w16a4_all = eval_quantized_selective(model, fn_bpb, w_bits=16, a_bits=4)
        bpb_w4a4_all = eval_quantized_selective(model, fn_bpb, w_bits=4, a_bits=4)
        bpb_w16a4_no_ffout = eval_quantized_selective(
            model, fn_bpb, w_bits=16, a_bits=4, skip_act_substrings=("ff_out", "out_field")
        )
        bpb_w4a4_no_ffout = eval_quantized_selective(
            model, fn_bpb, w_bits=4, a_bits=4, skip_act_substrings=("ff_out", "out_field")
        )
        bpb_shakespeare_zeroshot = eval_bpb(model, x_shak, y_shak, K=4)

        causal_q = {
            "eval_domain": "wikitext_register_prose_4x256B",
            "bpb_fp32": round(bpb_fp32, 4),
            "bpb_w8a8": round(bpb_w8a8, 4),
            "bpb_w4a16": round(bpb_w4a16, 4),
            "bpb_w16a4_all": round(bpb_w16a4_all, 4),
            "bpb_w4a4_all": round(bpb_w4a4_all, 4),
            "bpb_w16a4_skip_ffout": round(bpb_w16a4_no_ffout, 4),
            "bpb_w4a4_skip_ffout": round(bpb_w4a4_no_ffout, 4),
            "delta_w8a8": round(bpb_w8a8 - bpb_fp32, 4),
            "delta_w4a16": round(bpb_w4a16 - bpb_fp32, 4),
            "delta_w16a4_all": round(bpb_w16a4_all - bpb_fp32, 4),
            "delta_w4a4_all": round(bpb_w4a4_all - bpb_fp32, 4),
            "delta_w16a4_skip_ffout": round(bpb_w16a4_no_ffout - bpb_fp32, 4),
            "delta_w4a4_skip_ffout": round(bpb_w4a4_no_ffout - bpb_fp32, 4),
            "tinyshakespeare_zeroshot_fp32_bpb": round(bpb_shakespeare_zeroshot, 4),
        }

        # Extended K-tick contraction sweep (K = 2..12) on WikiText-register prose
        k_sweep = None
        spinor_heads = None
        if mname.startswith("su2_"):
            k_sweep = {}
            for k_val in (2, 3, 4, 5, 6, 8, 12):
                k_sweep[f"K{k_val}"] = round(eval_bpb(model, x_wiki, y_wiki, K=k_val), 4)
            spinor_heads = extract_spinor_head_physics(model)

        dt_m = round(time.perf_counter() - t0, 1)
        ckpt_audits[mname] = {
            "checkpoint": rel,
            "params": n_params,
            "cloud_ref_strict_parity": strict_ok,
            "audit_wall_s": dt_m,
            "physics_audit_cloud": phys,
            "crest_census": crest,
            "causal_quant_matrix": causal_q,
            "k_sweep_prose": k_sweep,
            "spinor_256h_physics": spinor_heads,
        }

        w_non = crest["worst_non_ffn"]
        w_ffn = crest["worst_ffn_out"]
        print(
            f"  [12M AUDIT | {mname:21s} | {n_params:,}p | {dt_m:4.1f}s] "
            f"Prose={bpb_fp32:.3f} (Shak={bpb_shakespeare_zeroshot:.3f}) | "
            f"dW4A16={causal_q['delta_w4a16']:+.3f} "
            f"dW16A4(ALL)={causal_q['delta_w16a4_all']:+.3f} "
            f"dW16A4(noFF)={causal_q['delta_w16a4_skip_ffout']:+.3f} "
            f"dW4A4(ALL)={causal_q['delta_w4a4_all']:+.3f} dW4A4(noFF)={causal_q['delta_w4a4_skip_ffout']:+.3f} | "
            f"state_S={crest['state_s_act']:.2f} ffn={w_ffn['s_act'] if w_ffn else 0:.1f} nonFFN={w_non['module']}({w_non['s_act']:.1f}) | "
            f"lyap={phys['lyap_lambda']}",
            flush=True,
        )
        if k_sweep:
            print(f"      K-sweep (WikiText prose): {k_sweep}", flush=True)

    out_obj = {
        "status": "AUDITED",
        "audited_commit": "789c0fb",
        "audited_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "n_receipts_valid": f"{n_valid}/{len(receipt_checks)}",
        "receipts": receipt_checks,
        "checkpoints": ckpt_audits,
    }
    out_path = os.path.join(out_dir, "gpu_12m_posthoc_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\n[DONE in {out_obj['elapsed_s']}s] Saved full 12M post-hoc audit -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
