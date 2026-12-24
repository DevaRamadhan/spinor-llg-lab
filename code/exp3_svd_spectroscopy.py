"""
Experiment 3A (#1): SVD Spectroscopy & Zero-Parameter Analytical Stripping Audit.

Loads all 10 trained Exp 1 checkpoints (~101K params) and performs:
  1. Spatial Propagator SVD X-ray on short_conv (3H x 5):
     - Top singular modes v_0, v_1, v_2 (empirical 1D propagators)
     - Effective rank r_eff and variance explained
     - Even/odd (D_1 parity) symmetry purity & alignment with analytical physics stencils
       (Identity, 1D Gradient d/dx, 1D Laplacian d^2/dx^2, 2-hop stencil)
  2. UV -> IR Correlation Length Audit (Unburied vs Buried MLP):
     - Measures Ewald Green's function correlation lengths ell_h = 1 / lambda_h
       and branch energy weights (short UV vs long-range IR) across models!
  3. Weight Matrix Spectral Compression Curve (SVD Strip-Out Surgery):
     - Evaluates zero-shot accuracy retention under rank-k SVD compression of
       glial/exchange matrices for SU(2)-Overdamped vs SU(2)-Buried vs Looped-TF+FixPt.
"""

from __future__ import annotations
import json
import math
import os
import copy
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from benchmarks import HierarchicalEvalDataset
from run_exp1_eval import build_model
from diagnostics import evaluate_eval_task


def effective_rank(s: torch.Tensor) -> float:
    p = (s ** 2)
    p = p / p.sum().clamp_min(1e-12)
    h = -(p * (p.clamp_min(1e-12)).log()).sum().item()
    return math.exp(h)


def analyze_1d_stencil(w_conv: torch.Tensor):
    """w_conv: [3H, 1, 5] -> [3H, 5] SVD spectroscopy."""
    W = w_conv.squeeze(1).detach().cpu().float()  # [3H, 5]
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    var = (S ** 2) / (S ** 2).sum().clamp_min(1e-12)
    r_eff = effective_rank(S)

    # Check even (symmetric) vs odd (antisymmetric) purity of each right singular vector
    modes = []
    for i in range(min(3, Vh.size(0))):
        v = Vh[i]
        # Canonical sign: make max abs entry positive
        if v[v.abs().argmax()] < 0:
            v = -v
        v_flip = torch.flip(v, dims=[0])
        even_energy = (0.5 * (v + v_flip)).pow(2).sum().item()
        odd_energy = (0.5 * (v - v_flip)).pow(2).sum().item()
        modes.append({
            "mode": i,
            "var_pct": round(100.0 * var[i].item(), 2),
            "vec": [round(float(x), 4) for x in v.tolist()],
            "even_pct": round(100.0 * even_energy, 1),
            "odd_pct": round(100.0 * odd_energy, 1),
        })

    # Alignment with 3-element analytical physics basis:
    #   e0 = identity [0,0,1,0,0]
    #   e1 = 1-hop symmetric diffusion [0,1,0,1,0]/sqrt(2)  (with e0 spans Laplacian [0,1,-2,1,0])
    #   e2 = 1-hop antisymmetric gradient [0,-1,0,1,0]/sqrt(2)
    basis_3 = torch.tensor([
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 1.0, 0.0],
    ])
    basis_3 = F.normalize(basis_3, dim=-1)
    # Project W onto 3-mode local physics basis
    W_proj3 = (W @ basis_3.T) @ basis_3
    r2_local3 = 1.0 - ((W - W_proj3).pow(2).sum() / W.pow(2).sum().clamp_min(1e-12)).item()

    return {
        "r_eff": round(r_eff, 3),
        "top1_var_pct": round(100.0 * var[0].item(), 2),
        "top2_var_pct": round(100.0 * var[:2].sum().item(), 2),
        "top3_var_pct": round(100.0 * var[:3].sum().item(), 2),
        "physics_3mode_r2": round(r2_local3, 4),
        "modes": modes,
    }


def analyze_ewald_spectrum(model):
    if not hasattr(model, "glial") or model.glial is None:
        return None
    g = model.glial
    if not hasattr(g, "raw_lambda_fwd"):
        return None
    lam_f = F.softplus(g.raw_lambda_fwd).detach().cpu()
    lam_b = F.softplus(g.raw_lambda_bwd).detach().cpu() if hasattr(g, "raw_lambda_bwd") else lam_f
    ell_f = 1.0 / lam_f.clamp_min(1e-4)
    ell_b = 1.0 / lam_b.clamp_min(1e-4)
    mix = g.branch_mix.detach().cpu()  # [H, 3]: short, fwd, bwd
    short_w = mix[:, 0].abs().mean().item()
    ir_w = 0.5 * (mix[:, 1].abs().mean().item() + mix[:, 2].abs().mean().item())
    # Correlation length ratio (IR vs UV)
    return {
        "ell_fwd_median": round(float(ell_f.median().item()), 2),
        "ell_fwd_max": round(float(ell_f.max().item()), 2),
        "ell_bwd_median": round(float(ell_b.median().item()), 2),
        "ell_bwd_max": round(float(ell_b.max().item()), 2),
        "ell_mean_all": round(float(0.5 * (ell_f.mean().item() + ell_b.mean().item())), 2),
        "short_branch_abs": round(short_w, 4),
        "ir_branch_abs": round(ir_w, 4),
        "ir_to_uv_ratio": round(ir_w / max(1e-6, short_w), 3),
    }


def analyze_core_ranks(model):
    ranks = {}
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and min(mod.weight.shape) >= 16:
            W = mod.weight.detach().cpu().float()
            S = torch.linalg.svdvals(W)
            r = effective_rank(S)
            ranks[name] = {
                "shape": list(W.shape),
                "r_eff": round(r, 2),
                "r_norm": round(r / min(W.shape), 3),
                "top10_var_pct": round(100.0 * (S[:10] ** 2).sum().item() / (S ** 2).sum().item(), 1),
            }
    return ranks


def svd_truncate_copy(model, keep_frac: float, skip_embed_readout: bool = True):
    """Low-rank SVD strip-out of all 2D core matrices + spatial stencil."""
    m = copy.deepcopy(model)
    kept_params = 0
    orig_params = 0
    with torch.no_grad():
        for name, mod in m.named_modules():
            if isinstance(mod, torch.nn.Linear):
                if skip_embed_readout and ("readout" in name or "embed" in name):
                    continue
                W = mod.weight.data
                rows, cols = W.shape
                orig_params += rows * cols
                U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
                # Number of singular values r such that factored params r*(rows+cols) ~ keep_frac * rows * cols
                max_r = min(rows, cols)
                r = max(1, min(max_r, int(round(keep_frac * rows * cols / (rows + cols)))))
                if r >= max_r:
                    kept_params += rows * cols
                else:
                    W.copy_((U[:, :r] * S[:r]) @ Vh[:r, :])
                    kept_params += r * (rows + cols)
            elif isinstance(mod, torch.nn.Conv1d) and mod.weight.shape[-1] >= 3:
                W = mod.weight.data.squeeze(1)  # [C, k]
                U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
                r = max(1, min(W.shape[1], int(round(keep_frac * W.shape[1]))))
                mod.weight.data.copy_(((U[:, :r] * S[:r]) @ Vh[:r, :]).unsqueeze(1))
    return m, kept_params, orig_params


def main():
    torch.set_num_threads(4)
    ckpt_dir = "/home/antigravity/spinor-lab/results/exp1/ckpts"
    out_dir = "/home/antigravity/spinor-lab/results/exp3_svd"
    os.makedirs(out_dir, exist_ok=True)

    models_list = [
        "looped_tf",
        "looped_tf_fixpt",
        "su2_local_llg",
        "su2_sympllg_buried",
        "su2_sympllg_nofixpt",
        "su2_sympllg_gauge",
        "su2_sympllg_ewald_muon",
        "su2_sympllg_ewald",
        "su2_overdamped_ewald",
        "su2_gated_llg",
    ]

    val_id_ds = HierarchicalEvalDataset(1000, mode="id", max_len=24, seed=2000)
    ood_ds = HierarchicalEvalDataset(1000, mode="ood_7_10", max_len=48, seed=3000)
    val_id_loader = DataLoader(val_id_ds, batch_size=256, shuffle=False)
    ood_loader = DataLoader(ood_ds, batch_size=256, shuffle=False)

    report = {"models": {}, "svd_surgery": {}, "stencil_surgery": {}}

    print("=== PART A: SVD SPECTROSCOPY ACROSS ALL 10 EXP-1 CHECKPOINTS ===", flush=True)
    for mname in models_list:
        ck_path = os.path.join(ckpt_dir, f"{mname}_s42.pt")
        if not os.path.exists(ck_path):
            print("Missing checkpoint:", ck_path)
            continue
        model = build_model(mname, K=6)
        ck = torch.load(ck_path, weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        model.eval()

        stencil = None
        if hasattr(model, "glial") and model.glial is not None and hasattr(model.glial, "short_conv"):
            stencil = analyze_1d_stencil(model.glial.short_conv.weight)
        elif hasattr(model, "local_conv"):
            stencil = analyze_1d_stencil(model.local_conv.weight)

        ewald = analyze_ewald_spectrum(model)
        core_ranks = analyze_core_ranks(model)
        mean_rnorm = float(np.mean([v["r_norm"] for v in core_ranks.values()]))

        report["models"][mname] = {
            "stencil": stencil,
            "ewald": ewald,
            "mean_core_rnorm": round(mean_rnorm, 3),
            "core_ranks": core_ranks,
        }

        st_str = (
            f"stencil r_eff={stencil['r_eff']:.2f} top2={stencil['top2_var_pct']:4.1f}% phys3_R2={stencil['physics_3mode_r2']:.3f} "
            f"v0(even={stencil['modes'][0]['even_pct']:4.0f}%)={stencil['modes'][0]['vec']}"
            if stencil else "no stencil"
        )
        ew_str = (
            f"ell_mean={ewald['ell_mean_all']:5.1f} ell_max={ewald['ell_fwd_max']:5.1f} IR/UV={ewald['ir_to_uv_ratio']:.2f}"
            if ewald else ""
        )
        print(f"{mname:22s} | core_r/d={mean_rnorm:.3f} | {st_str} | {ew_str}", flush=True)

    # Print top-3 singular modes for champion model
    print("\n=== CHAMPION (SU2-OVERDAMPED) TOP-3 SPATIAL PROPAGATOR MODES ===", flush=True)
    for md in report["models"]["su2_overdamped_ewald"]["stencil"]["modes"]:
        print(f"  Mode {md['mode']} ({md['var_pct']:4.1f}% var | even={md['even_pct']:5.1f}% odd={md['odd_pct']:5.1f}%): {md['vec']}", flush=True)

    # Part B: Stencil zero-shot analytical surgery on SU(2)-Overdamped
    print("\n=== PART B: STENCIL ANALYTICAL STRIP-OUT (SU2-OVERDAMPED) ===", flush=True)
    champ = build_model("su2_overdamped_ewald", K=6)
    champ.load_state_dict(torch.load(os.path.join(ckpt_dir, "su2_overdamped_ewald_s42.pt"), weights_only=False)["model"])
    champ.eval()

    base_id = evaluate_eval_task(champ, val_id_loader, K=6)["acc"]
    base_ood = evaluate_eval_task(champ, ood_loader, K=6)
    report["stencil_surgery"]["full_5tap"] = {"id": round(base_id, 2), "ood_node": round(base_ood["node_acc"], 2), "ood_root": round(base_ood["acc"], 2)}
    print(f"Full 5-tap stencil     : ID={base_id:5.1f}% | OOD-node={base_ood['node_acc']:5.1f}% | OOD-root={base_ood['acc']:5.1f}%", flush=True)

    W_orig = champ.glial.short_conv.weight.data.squeeze(1).clone()
    U, S, Vh = torch.linalg.svd(W_orig.float(), full_matrices=False)
    for r in [1, 2, 3]:
        m_r = copy.deepcopy(champ)
        m_r.glial.short_conv.weight.data.copy_(((U[:, :r] * S[:r]) @ Vh[:r, :]).unsqueeze(1))
        id_a = evaluate_eval_task(m_r, val_id_loader, K=6)["acc"]
        ood_a = evaluate_eval_task(m_r, ood_loader, K=6)
        report["stencil_surgery"][f"svd_rank_{r}"] = {"id": round(id_a, 2), "ood_node": round(ood_a["node_acc"], 2), "ood_root": round(ood_a["acc"], 2)}
        print(f"SVD Rank-{r} stencil     : ID={id_a:5.1f}% | OOD-node={ood_a['node_acc']:5.1f}% | OOD-root={ood_a['acc']:5.1f}%", flush=True)

    # Pure 3-mode analytical 1D physics basis: J1-J2 Mexican hat + 1-hop antisymmetric gradient + Identity
    basis_3 = F.normalize(torch.tensor([
        [-0.25, 0.65, 0.0, 0.65, -0.25],  # J1-J2 frustrated star
        [0.0, -1.0, 0.0, 1.0, 0.0],        # 1-hop antisymmetric d/dx
        [0.0, 0.0, 1.0, 0.0, 0.0],         # identity
    ]), dim=-1)
    # Gram-Schmidt orthonormalize
    Q_b, _ = torch.linalg.qr(basis_3.T)
    Q_b = Q_b.T  # [3, 5]
    m_p3 = copy.deepcopy(champ)
    m_p3.glial.short_conv.weight.data.copy_(((W_orig @ Q_b.T) @ Q_b).unsqueeze(1))
    id_a = evaluate_eval_task(m_p3, val_id_loader, K=6)["acc"]
    ood_a = evaluate_eval_task(m_p3, ood_loader, K=6)
    report["stencil_surgery"]["analytic_j1j2_3mode"] = {"id": round(id_a, 2), "ood_node": round(ood_a["node_acc"], 2), "ood_root": round(ood_a["acc"], 2)}
    print(f"Analytic J1-J2 3-mode  : ID={id_a:5.1f}% | OOD-node={ood_a['node_acc']:5.1f}% | OOD-root={ood_a['acc']:5.1f}%", flush=True)

    # Part C: Full-core SVD compression curve (SU2-Overdamped vs SU2-SympLLG vs SU2-Buried vs Looped-TF+FixPt)
    print("\n=== PART C: ZERO-SHOT FULL-CORE SVD COMPRESSION CURVE ===", flush=True)
    for mname in ["su2_overdamped_ewald", "su2_sympllg_ewald", "su2_sympllg_buried", "looped_tf_fixpt"]:
        mod = build_model(mname, K=6)
        mod.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{mname}_s42.pt"), weights_only=False)["model"])
        mod.eval()
        curve = []
        for frac in [1.0, 0.75, 0.50, 0.35, 0.25]:
            if frac == 1.0:
                mc = mod
                kept = orig = 1
            else:
                mc, kept, orig = svd_truncate_copy(mod, keep_frac=frac)
            id_a = evaluate_eval_task(mc, val_id_loader, K=6)["acc"]
            ood_a = evaluate_eval_task(mc, ood_loader, K=6)
            curve.append({"keep_frac": frac, "actual_frac": round(kept / max(1, orig), 3), "id": round(id_a, 2), "ood_node": round(ood_a["node_acc"], 2), "ood_root": round(ood_a["acc"], 2)})
        report["svd_surgery"][mname] = curve
        print(f"{mname:22s}: " + " | ".join(f"{int(c['keep_frac']*100)}%: ID={c['id']:4.1f} OOD={c['ood_node']:4.1f}" for c in curve), flush=True)

    out_json = os.path.join(out_dir, "spectroscopy.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print("Saved", out_json, flush=True)


if __name__ == "__main__":
    main()
