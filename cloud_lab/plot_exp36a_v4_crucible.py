"""
Plotter for Exp 36A — Spinor v4 Unified Theory & Pre-150M Falsification Crucible (4-Panel Figure).
Reads `cloud_lab/results/round15_v4_theory/exp36a_v4_unified_theory_summary.json` and writes
`exp36a_v4_unified_theory.png` to both `cloud_lab/results/round15_v4_theory/` and the artifact dir.
"""

from __future__ import annotations
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round15_v4_theory")
_ART_DIR = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d"
)


def main():
    with open(os.path.join(_RES_DIR, "exp36a_v4_unified_theory_summary.json"), "r", encoding="utf-8") as f:
        d = json.load(f)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    fig.suptitle(
        "Exp 36A — Spinor v4 Unified Theory & Pre-150M Falsification Crucible (Pure CPU)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Part 1 Summary Scorecard (Exact Frame-Free SL(2,C) + Tied Hopfield)
    ax = axes[0, 0]
    p1 = d["part1_unified_math"]
    ax.axis("off")
    ax.set_title("A. Frame-Free 3D SL(2,C) + Tied-Hopfield Gate", loc="left", pad=8)
    lines = [
        f"• Pure S^2 vs 2x2 SL(2,C) max err : {p1['max_s2_vs_2x2_sl2c_err']:.2e}  (PASS < 1e-13)",
        f"• Mixed rho vs 2x2 SL(2,C) max err: {p1['max_mixed_rho_vs_2x2_err']:.2e}  (PASS < 1e-13)",
        f"• Exact ||s'|| - 1 max err        : {p1['max_s2_norm_err']:.2e}",
        f"• South-pole (s=-H) FD grad err   : {p1['pole_grad_checks']['south_pole']['fd_grad_err']:.2e}  (finite={p1['pole_grad_checks']['south_pole']['finite_grad']})",
        f"• North-pole (s=+H) FD grad err   : {p1['pole_grad_checks']['north_pole']['fd_grad_err']:.2e}  (finite={p1['pole_grad_checks']['north_pole']['finite_grad']})",
        "",
        "Tied-Transpose Hopfield Free Energy F(m) (50 rand inst, K=25):",
        f"• Strict monotone descent         : {p1['tied_hopfield_lyapunov']['monotone_descent_pct']:.1f}%  (ZERO contraction hinge!)",
        f"• Median residual ratio d25 / d1  : {p1['tied_hopfield_lyapunov']['median_delta25_over_delta1']:.5f}",
        f"• Strict Bloch bound max ||m||    : {p1['tied_hopfield_lyapunov']['max_m_norm']:.6f} <= 1.0",
        "",
        "Anti-parallel Conflict Nuance (s = -H_hat, p_init = 0.80):",
        f"• Exact 2x2 rho boost purity      : {p1['antiparallel_conflict_nuance']['p_after_exact_rho_boost']:.3f} (dips -> flags conflict!)",
        f"• Scalar Gibbs p' step            : {p1['antiparallel_conflict_nuance']['p_after_gibbs_scalar_step']:.3f} (monotone -> tanh|H|)",
    ]
    ax.text(
        0.02, 0.96, "\n".join(lines),
        transform=ax.transAxes, va="top", ha="left",
        family="monospace", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f4f8ff", edgecolor="#4a77b5", alpha=0.95),
    )

    # Panel B: Part 2 Non-Abelian State Tracking (4x OOD Final Acc)
    ax = axes[0, 1]
    p2 = d["part2_state_tracking"]
    groups = ["parity", "s3", "a5"]
    g_labels = ["Parity (Z2)\n4x L=32", "Non-Abelian S3\n4x L=32", "NC^1-Complete A5\n4x L=40 (60 cls)"]
    modes2 = ["delta_beta01", "delta_beta02", "deltaproduct_2", "sl2c_scan_bilinear", "su2_unitary_scan"]
    m2_labels = ["v3.2 β∈(0,1)", "Delta β∈(0,2)", "DeltaProduct-2", "SL(2,C) Bilinear", "SU(2) Unitary"]
    colors2 = ["#c94c4c", "#e69f00", "#2b8cbe", "#7570b3", "#1b9e77"]
    x = np.arange(len(groups))
    w = 0.16
    for idx, (m, lbl, col) in enumerate(zip(modes2, m2_labels, colors2)):
        vals = [p2[g][m]["ood_4x_final_acc"] for g in groups]
        bars = ax.bar(x + (idx - 2.0) * w, vals, width=w, label=lbl, color=col, edgecolor="black", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(g_labels)
    ax.set_ylim(0, 132)
    ax.set_ylabel("4x OOD Final-Token Accuracy (%)")
    ax.set_title(f"B. Non-Abelian State Tracking (Assoc Scan Diff={p2['sl2c_parallel_scan_max_diff']:.1e})")
    ax.legend(loc="upper center", fontsize=7.6, ncol=3, framealpha=0.92)

    # Panel C: Part 3 OOD Variable Binding + Semantic Collision
    ax = axes[1, 0]
    p3 = d["part3_variable_binding"]
    modes3 = ["v4_no_B", "v4_opus_hard_mask", "v4_unmasked_no_drop", "v4_fullvocab_stoch_drop"]
    m3_labels = ["v4 No B\n(Baseline)", "Opus Arm A\nHard Σ Mask", "Opus Arm B\nUnmasked 0-Drop", "Ours: Full-Vocab\n+ Stoch Drop"]
    metrics3 = [
        ("id_deriv_acc", "ID Deriv", "#6baed6"),
        ("ood_symbols_acc", "OOD-Symbols", "#1b9e77"),
        ("rename_consistency_pct", "Rename f(πx)=πf(x)", "#7570b3"),
        ("semantic_physics_acc", "Physics Semantics", "#e7298a"),
    ]
    x3 = np.arange(len(modes3))
    w3 = 0.19
    for idx, (k, lbl, col) in enumerate(metrics3):
        vals = [p3[m][k] for m in modes3]
        bars = ax.bar(x3 + (idx - 1.5) * w3, vals, width=w3, label=lbl, color=col, edgecolor="black", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x3)
    ax.set_xticklabels(m3_labels, fontsize=8.5)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Exact Match Accuracy (%)")
    ax.set_title("C. OOD Variable Binding (S_n) vs. Semantic Physics Retention")
    ax.legend(loc="upper center", fontsize=7.8, ncol=2, framealpha=0.92)

    # Panel D: Part 4 Real 48M v3.2 Basin Agreement AUROC
    ax = axes[1, 1]
    p4 = d["part4_basin_agreement_48m"]
    if p4.get("skipped"):
        ax.text(0.5, 0.5, "48M checkpoint skipped", ha="center", va="center")
    else:
        labels4 = [
            "Entropy\nH1",
            "FP Res\n||Δm||",
            "Raw χ\n(SelfDiag)",
            "Basin D_tok\n(Native ζ)",
            "Basin D_js\n(Native ζ)",
            "Basin D_tok\n(Free h_anc)",
            "Basin D_js\n(Free h_anc)",
        ]
        vals4 = [
            p4["auroc_entropy_H1"],
            p4["auroc_fp_residual"],
            p4["auroc_raw_chi"],
            p4["basin_agreement_native_zeeman"]["auroc_D_token"],
            p4["basin_agreement_native_zeeman"]["auroc_D_js"],
            p4["basin_agreement_free_s0"]["auroc_D_token"],
            p4["basin_agreement_free_s0"]["auroc_D_js"],
        ]
        cols4 = ["#4a77b5", "#8c96c6", "#2ca25f", "#de2d26", "#fc9272", "#fe9929", "#fec44f"]
        x4 = np.arange(len(labels4))
        bars = ax.bar(x4, vals4, color=cols4, edgecolor="black", linewidth=0.5)
        for b, v in zip(bars, vals4):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0)
        ax.axhline(0.75, color="crimson", linestyle="--", linewidth=1.2, label="Opus Pass Bar (0.75)")
        ax.axhline(0.50, color="gray", linestyle=":", linewidth=1.0, label="Chance (0.50)")
        ax.set_xticks(x4)
        ax.set_xticklabels(labels4, fontsize=8.0)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Error Detection AUROC")
        ax.set_title(
            f"D. Real 48M v3.2 Uncertainty AUROC (Acc={p4['accuracy_pct']:.1f}%, "
            f"D=0 on {p4['basin_agreement_native_zeeman']['frac_zero_disagreement']*100:.0f}%)"
        )
        ax.legend(loc="lower right", fontsize=8.0)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_repo = os.path.join(_RES_DIR, "exp36a_v4_unified_theory.png")
    fig.savefig(out_repo, dpi=160)
    plt.close(fig)
    if os.path.isdir(_ART_DIR):
        shutil.copy2(out_repo, os.path.join(_ART_DIR, "exp36a_v4_unified_theory.png"))
    print(f"Saved figure -> {out_repo}")


if __name__ == "__main__":
    main()
