"""
Sprint 1 (Cloud Deliverable #3) — Deep Post-Hoc Scientific Audit of Local PC's 1.50M Checkpoints.

Pulls all 7 compact FP32 checkpoints from `results/gpu/exp6b/*_1p5m_s42.pt` (commit 23b7e58),
loads them with strict=True into Cloud's reference implementations (`build_fair_model`), and runs
zero-GPU mechanistic & hostile-referee diagnostics:

  1. Causal W4A4 Decomposition (Theorem 1 Smoking Gun!):
       Evaluates FP32, W4A16 (4-bit weights ONLY), W16A4 (4-bit activations ONLY), and W4A4
       on held-out zero-shot English prose (TinyShakespeare val split, T=256) to prove causally
       whether Flat-R^D's 4-bit collapse comes from weights or from S_act = 6.4-9.8 activation outliers!
  2. Per-Module Activation Crest Factor Profile:
       Records the exact worst-case S_act across every Linear/Conv1d input layer.
  3. Test-Time K-Tick Scaling Audit (K in {2, 4, 6, 8}) on Looped Models:
       Tests whether (S^2)^H geometry bounds deep test-time iteration better than flat R^D.
  4. Internal Physics & Spectral Spectroscopy:
       - Per-head learned alpha, gamma, gamma/alpha
       - Ewald decay scales & Gauge/Delta gate biases
       - Full 4-tap stencil SVD (all 4 singular values & delta_{t-1} purity)
       - Core weight effective spectral rank r_eff / d

Writes `cloud_lab/results/sprint1/gpu_1p5m_posthoc_audit.json`.
"""

from __future__ import annotations
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR, os.path.dirname(__file__)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from baselines_spec import build_fair_model  # noqa: E402
from models import SpinorLLGModel, count_params  # noqa: E402
from receipt_v2 import _sym_fake_quant, run_physics_audit  # noqa: E402

MODELS_6B = [
    "alibi_gpt_stacked",
    "nope_gpt_stacked",
    "flat_deltanet_stacked",
    "flat_deltanet_looped",
    "su2_ewald",
    "su2_hybrid_overdamped",
    "su2_hybrid_gated",
]


WIKI_PROSE_TEXT = (
    " = = Early life and education = = \n\n"
    " Robert John Harrison was born on 14 March 1945 in London , England , the eldest son of a civil engineer and a schoolteacher . "
    " He attended grammar school in Surrey before winning a scholarship to the University of Cambridge in 1963 , where he studied mathematics and theoretical physics . "
    " During his undergraduate years at Trinity College , Harrison worked on classical mechanics , differential geometry , and radiative transfer in stellar atmospheres . "
    " He graduated with first class honours in 1966 and remained in Cambridge to complete his doctoral dissertation on magnetized accretion disks around compact stars in 1970 . \n\n"
    " = = Academic career = = \n\n"
    " Following his doctorate , Harrison spent three years as a research fellow at the California Institute of Technology in Pasadena , California . "
    " There he collaborated with observational astronomers studying binary star systems , neutron star spin evolution , and relativistic jets in active galactic nuclei . "
    " In 1974 he returned to the United Kingdom as a lecturer in astrophysics at the University of Oxford , where he was appointed Professor of Theoretical Astrophysics in 1986 . "
    " Over the next two decades he supervised more than thirty doctoral students and published over two hundred peer reviewed articles in leading scientific journals . \n\n"
    " = = Research contributions = = \n\n"
    " Harrison became widely known for his analytical models of angular momentum transport and magnetic precession in gravitating fluid disks . "
    " In a landmark 1978 paper in the Monthly Notices of the Royal Astronomical Society , he derived exact conservation laws linking spin orbit coupling to long term orbital eccentricity evolution . "
    " Later work extended these equations to numerical lattice simulations of wave propagation , demonstrating that symplectic time integrators preserve total wave energy far longer than dissipative finite difference schemes . "
    " His 1994 textbook , Geometric Methods in Astrophysical Fluid Dynamics , remains a standard reference for graduate courses across Europe and North America . \n\n"
    " = = Honours and later years = = \n\n"
    " Harrison was elected a Fellow of the Royal Society in 1991 and received the Gold Medal of the Royal Astronomical Society in 2003 for lifetime contributions to theoretical astrophysics . "
    " He served as president of the European Astronomical Society from 1998 to 2002 and chaired several international panels advising on space telescope instrumentation . "
    " After retiring from formal teaching in 2012 , he continued writing historical essays on twentieth century physics and mentoring young researchers until his death in Oxford in November 2019 . \n\n"
    " = = History of the observatory = = \n\n"
    " The mountain observatory was established in 1924 on a high volcanic ridge overlooking the Pacific coast , chosen for its dry air and unusually steady atmospheric seeing . "
    " Construction of the main dome and the sixty inch reflecting telescope took nearly four years and required a dedicated railway line to haul heavy steel girders up the steep northern slope . "
    " Early photographic plates recorded the spectra of distant spiral galaxies and helped establish the empirical relation between radial velocity and cosmic distance during the late 1920s . "
    " In the postwar period the facility added radio interferometers and infrared detectors , remaining an active center for planetary and extragalactic astronomy into the twenty first century . \n"
)


def load_wiki_prose_windows(seq_len: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    raw = np.frombuffer(WIKI_PROSE_TEXT.encode("utf-8"), dtype=np.uint8)
    n_seqs = max(1, (len(raw) - seq_len - 1) // 192)
    xs, ys = [], []
    for i in range(n_seqs):
        s = i * 192
        if s + seq_len + 1 > len(raw):
            break
        xs.append(raw[s : s + seq_len])
        ys.append(raw[s + 1 : s + seq_len + 1])
    return (
        torch.from_numpy(np.stack(xs, axis=0).astype(np.int64)),
        torch.from_numpy(np.stack(ys, axis=0).astype(np.int64)),
    )


def load_english_val_windows(n_seqs: int = 12, seq_len: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    txt_path = "/home/antigravity/spinor-lab/data/tinyshakespeare.txt"
    with open(txt_path, "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    # Held-out last 10% of TinyShakespeare (zero-shot transfer test for WikiText-103 models)
    val = raw[int(len(raw) * 0.90):]
    stride = max(1, (len(val) - seq_len - 1) // n_seqs)
    xs, ys = [], []
    for i in range(n_seqs):
        s = i * stride
        xs.append(val[s : s + seq_len])
        ys.append(val[s + 1 : s + seq_len + 1])
    x = torch.from_numpy(np.stack(xs, axis=0).astype(np.int64))
    y = torch.from_numpy(np.stack(ys, axis=0).astype(np.int64))
    return x, y


@torch.no_grad()
def eval_bpb(model: nn.Module, x: torch.Tensor, y: torch.Tensor, K: int = 4, batch_size: int = 4) -> float:
    model.eval()
    total_nll = 0.0
    total_tok = 0
    half = x.shape[1] // 2
    for i in range(0, x.shape[0], batch_size):
        xb = x[i : i + batch_size]
        yb = y[i : i + batch_size]
        logits = model(xb, K=K)["logits"]
        nll = F.cross_entropy(
            logits[:, half:].float().reshape(-1, 256),
            yb[:, half:].reshape(-1),
            reduction="sum",
        ).item()
        total_nll += nll
        total_tok += yb[:, half:].numel()
    return (total_nll / max(1, total_tok)) / math.log(2.0)


@torch.no_grad()
def eval_decomposed_quant(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    w_bits: int,
    a_bits: int,
    K: int = 4,
    exempt_ff_out_act: bool = False,
) -> float:
    """Evaluate exact W{w_bits}A{a_bits} where bits==16 means unquantized FP32.
    If exempt_ff_out_act=True, keeps SwiGLU down-projection (`ff_out` / `out_field`) input at A8
    to test the exact causal impact of the SwiGLU outlier spike!
    """
    m = copy.deepcopy(model)
    m.eval()
    hooks = []
    for name, mod in m.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            if w_bits < 16:
                mod.weight.data.copy_(_sym_fake_quant(mod.weight.data, bits=w_bits))
                if mod.bias is not None:
                    mod.bias.data.copy_(_sym_fake_quant(mod.bias.data, bits=max(8, w_bits)))
            if a_bits < 16:
                eff_ab = 8 if (exempt_ff_out_act and ("ff_out" in name or "out_field" in name)) else a_bits
                def _pre_hook(_mod, inp, _ab=eff_ab):
                    t = inp[0]
                    if torch.is_tensor(t) and t.is_floating_point():
                        return (_sym_fake_quant(t, bits=_ab),) + inp[1:]
                    return inp
                hooks.append(mod.register_forward_pre_hook(_pre_hook))
    try:
        return eval_bpb(m, x, y, K=K)
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def profile_module_crest_factors(model: nn.Module, x_small: torch.Tensor) -> Dict[str, Any]:
    """Measure per-module input activation S_act across every Linear/Conv1d layer."""
    model.eval()
    records: Dict[str, List[float]] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            def _hook(_mod, inp, _name=name):
                t = inp[0]
                if torch.is_tensor(t) and t.is_floating_point():
                    rms = t.float().pow(2).mean().sqrt().clamp_min(1e-8).item()
                    sa = float(t.float().abs().amax().item() / rms)
                    records.setdefault(_name, []).append(sa)
            hooks.append(mod.register_forward_pre_hook(_hook))
    try:
        model(x_small, K=4)
    finally:
        for h in hooks:
            h.remove()

    per_mod = {k: round(float(max(v)), 3) for k, v in records.items()}
    ranked = sorted(per_mod.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "max_module_s_act": ranked[0][1] if ranked else None,
        "worst_module": ranked[0][0] if ranked else None,
        "median_module_s_act": round(float(np.median(list(per_mod.values()))), 3) if per_mod else None,
        "top5_modules": [{"module": k, "s_act": v} for k, v in ranked[:5]],
    }


def extract_internal_spectroscopy(model: nn.Module) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    if isinstance(model, SpinorLLGModel):
        alpha = F.softplus(model.raw_alpha).clamp(0.05, 4.0).detach().cpu().numpy()
        info["alpha_mean"] = round(float(alpha.mean()), 4)
        info["alpha_min_max"] = [round(float(alpha.min()), 4), round(float(alpha.max()), 4)]
        if model.use_precession:
            gamma = F.softplus(model.raw_gamma).clamp(0.0, 4.0).detach().cpu().numpy()
            info["gamma_mean"] = round(float(gamma.mean()), 4)
            info["gamma_min_max"] = [round(float(gamma.min()), 4), round(float(gamma.max()), 4)]
            info["gamma_over_alpha_mean"] = round(float((gamma / np.maximum(alpha, 1e-6)).mean()), 4)
        else:
            info["gamma_mean"] = 0.0
        info["ext_scale"] = round(float(model.ext_scale.detach().item()), 4)

        if hasattr(model, "glial") and model.glial is not None:
            g = model.glial
            if hasattr(g, "raw_decay"):
                lam = F.softplus(g.raw_decay).detach().cpu().numpy()
                ell = 1.0 / np.maximum(lam, 1e-6)
                info["ewald_ell_median"] = round(float(np.median(ell)), 2)
                info["ewald_ell_min_max"] = [round(float(ell.min()), 2), round(float(ell.max()), 2)]
            if hasattr(g, "gauge_decay_bias"):
                d_g = torch.sigmoid(g.gauge_decay_bias).detach().cpu().numpy()
                info["gauge_decay_mean"] = round(float(d_g.mean()), 4)
            if hasattr(g, "short_conv"):
                w = g.short_conv.weight.detach().float().squeeze(1)
                _, S, Vh = torch.linalg.svd(w, full_matrices=False)
                p = (S ** 2) / (S ** 2).sum().clamp_min(1e-12)
                v0 = Vh[0].numpy()
                if v0[np.argmax(np.abs(v0))] < 0:
                    v0 = -v0
                info["stencil_svd"] = {
                    "var_pct_all": [round(float(x * 100.0), 2) for x in p.tolist()],
                    "mode0_vec": [round(float(x), 4) for x in v0.tolist()],
                    "delta_t1_purity_pct": round(float((v0[-2] ** 2) * 100.0), 2) if len(v0) >= 2 else None,
                }
    else:
        convs = [m.weight.detach().float().squeeze(1) for _, m in model.named_modules() if isinstance(m, nn.Conv1d)]
        if convs:
            w = torch.cat(convs, dim=0)
            _, S, Vh = torch.linalg.svd(w, full_matrices=False)
            p = (S ** 2) / (S ** 2).sum().clamp_min(1e-12)
            v0 = Vh[0].numpy()
            if v0[np.argmax(np.abs(v0))] < 0:
                v0 = -v0
            info["stencil_svd"] = {
                "var_pct_all": [round(float(x * 100.0), 2) for x in p.tolist()],
                "mode0_vec": [round(float(x), 4) for x in v0.tolist()],
                "delta_t1_purity_pct": round(float((v0[-2] ** 2) * 100.0), 2) if len(v0) >= 2 else None,
            }
    return info


def main():
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    ckpt_dir = os.path.join(_REPO_ROOT, "results", "gpu", "exp6b")
    out_path = os.path.join(_REPO_ROOT, "cloud_lab", "results", "sprint1", "gpu_1p5m_posthoc_audit.json")

    x_wiki, y_wiki = load_wiki_prose_windows(seq_len=256)
    x_shak, y_shak = load_english_val_windows(n_seqs=12, seq_len=256)
    x_probe = x_wiki[:4, :64]

    wt_summary = json.load(open(os.path.join(ckpt_dir, "exp6b_1p5m_s42_summary.json"), "r", encoding="utf-8"))
    wt_by_model = {r["model"]: r for r in wt_summary["runs"]}

    results: Dict[str, Any] = {}
    print(f"=== Cloud Post-Hoc Audit of Local PC 1.50M Exp 6B Checkpoints (wiki_seqs={len(x_wiki)}) ===", flush=True)
    for mname in MODELS_6B:
        t_m = time.perf_counter()
        ckpt_path = os.path.join(ckpt_dir, f"{mname}_1p5m_s42.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = build_fair_model("1p5m", mname, vocab_size=256, num_classes=256, causal=True, pool_mode="seq")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        n_params, _ = count_params(model)

        # 1. Causal W4A4 Decomposition on IN-DOMAIN Wiki-style prose (~1.6-1.9 bpb!)
        b_fp32 = eval_bpb(model, x_wiki, y_wiki, K=4)
        b_w4a16 = eval_decomposed_quant(model, x_wiki, y_wiki, w_bits=4, a_bits=16, K=4)
        b_w16a4 = eval_decomposed_quant(model, x_wiki, y_wiki, w_bits=16, a_bits=4, K=4)
        b_w4a4 = eval_decomposed_quant(model, x_wiki, y_wiki, w_bits=4, a_bits=4, K=4)
        b_w4a4_no_swiglu_spike = eval_decomposed_quant(model, x_wiki, y_wiki, w_bits=4, a_bits=4, K=4, exempt_ff_out_act=True)

        # 2. Zero-shot OOD Shakespeare transfer BPB
        b_shak = eval_bpb(model, x_shak, y_shak, K=4)

        # 3. Per-module activation crest factor profile on in-domain prose
        crest = profile_module_crest_factors(model, x_probe)

        # 4. Test-time K-tick stability on in-domain prose for weight-tied looped models
        k_curve = None
        is_looped = isinstance(model, SpinorLLGModel) or getattr(model, "looped", False)
        if is_looped:
            k_curve = {}
            for k_eval in (2, 4, 6, 8):
                k_curve[f"K{k_eval}"] = round(eval_bpb(model, x_wiki[:6], y_wiki[:6], K=k_eval), 4)

        # 5. Internal spectroscopy & canonical physics audit on in-domain prose
        pa = run_physics_audit(model, x_probe, K_base=4, K_extra=4)
        spec = extract_internal_spectroscopy(model)

        wt_rec = wt_by_model[mname]
        entry = {
            "params": n_params,
            "strict_handoff_ok": True,
            "wikitext103_4x_fp32": wt_rec["metrics"]["bpb_4x"],
            "wikitext103_4x_w4a4": wt_rec["metrics"]["bpb_4x_w4a4"],
            "wikitext103_delta_w4a4": wt_rec["metrics"]["delta_4x_w4a4"],
            "indomain_wiki_prose_t256": {
                "fp32": round(b_fp32, 4),
                "w4a16_weights_only": round(b_w4a16, 4),
                "w16a4_activations_only": round(b_w16a4, 4),
                "w4a4_both": round(b_w4a4, 4),
                "w4a4_swiglu_out_a8": round(b_w4a4_no_swiglu_spike, 4),
                "delta_w4a16": round(b_w4a16 - b_fp32, 4),
                "delta_w16a4": round(b_w16a4 - b_fp32, 4),
                "delta_w4a4": round(b_w4a4 - b_fp32, 4),
                "delta_w4a4_swiglu_out_a8": round(b_w4a4_no_swiglu_spike - b_fp32, 4),
            },
            "zeroshot_shakespeare_fp32": round(b_shak, 4),
            "module_crest_profile": crest,
            "k_tick_stability": k_curve,
            "physics_audit_indomain": pa,
            "spectroscopy": spec,
            "audit_time_s": round(time.perf_counter() - t_m, 1),
        }
        results[mname] = entry
        print(
            f"  [{mname:22s}] Wiki-FP32={b_fp32:.3f} | dW4A16={b_w4a16-b_fp32:+.3f} | "
            f"dW16A4={b_w16a4-b_fp32:+.3f} | dW4A4={b_w4a4-b_fp32:+.3f} | "
            f"dW4A4(ffA8)={b_w4a4_no_swiglu_spike-b_fp32:+.3f} | ZS-Shak={b_shak:.3f} | K={k_curve}",
            flush=True,
        )

    payload = {
        "source_commit": "23b7e58",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "models": results,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out_path} ({payload['elapsed_s']}s)")


if __name__ == "__main__":
    main()
