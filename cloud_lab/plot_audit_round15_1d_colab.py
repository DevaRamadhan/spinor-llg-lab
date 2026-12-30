"""
4-Panel Synthesis Figure for Round 15.1d Colab L4 Audit (`Exp 37C-fix` + `Exp 37D`)
& Clean-Room `Spinor v4` Mathematical Checks (`audit_round15_1d_colab.png`)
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
_AUDIT_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round15_1d_colab_audit")
_ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"


def main() -> None:
    with open(os.path.join(_AUDIT_DIR, "audit_round15_1d_colab.json"), "r", encoding="utf-8") as f:
        aud = json.load(f)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFAFC",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=180)
    fig.suptitle(
        "Round 15.1d Colab L4 Audit (Exp 37C-fix + Exp 37D, 3/3 Receipts VALID) & Clean-Room Spinor v4 Math Checks",
        fontsize=12.5, fontweight="bold", y=0.975, color="#14213D",
    )

    # ------------------------------------------------------------------
    # Panel A: Exp 37C-fix (n=600 OOD-Combos) per-family Direct-Commit
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    cmp_c = aud["exp37c_fix_comparison"]
    old_a2 = cmp_c["exp37c_arm2_old_1a4fb50"]
    new_a1 = cmp_c["exp37c_fix_arm1_pure"]
    new_a2 = cmp_c["exp37c_fix_arm2_fail_closed"]

    fams = ["work_energy", "euler_lagrange", "energy_conserv", "cross_llg", "Overall"]
    labels = ["Work-\nEnergy", "Euler-\nLagrange", "Energy-\nConserv", "Cross-\nLLG", "Overall\n(n=600)"]
    v_old = [old_a2["by_family_dc_pct"][k] for k in fams[:4]] + [old_a2["ood_combos_dc"]]
    v_a1 = [new_a1["by_family_dc_pct"][k] for k in fams[:4]] + [new_a1["ood_combos_dc"]]
    v_a2 = [new_a2["by_family_dc_pct"][k] for k in fams[:4]] + [new_a2["ood_combos_dc"]]

    x = np.arange(len(fams))
    w = 0.25
    b1 = ax.bar(x - w, v_old, w, label="37C Arm 2 (old 1a4fb50)", color="#94A3B8", edgecolor="#475569", linewidth=0.6)
    b2 = ax.bar(x, v_a1, w, label="37C-fix Arm 1 (Pure Alpha)", color="#3B82F6", edgecolor="#1D4ED8", linewidth=0.6)
    b3 = ax.bar(x + w, v_a2, w, label="37C-fix Arm 2-fix (0.3D+Gate)", color="#059669", edgecolor="#047857", linewidth=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 124)
    ax.set_ylabel("Direct-Commit Accuracy (%)")
    ax.set_title("A. Exp 37C-fix OOD-Combos (n=600) — Cross-LLG +19.3 pts")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.text(
        0.985, 0.965,
        f"max dcos > 0.62: 0/1400\nerases: 0 | combos mean: {new_a2['max_dcos_mean_combos']:.3f}\nOOD-Sym DC: {new_a2['ood_sym_dc']:.1f}% | rand-U ren: 100%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#059669", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel B: Exp 37D-Part1 Energy-F Kill Gate
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    e1 = aud["exp37d_part1_energy_f_audit"]
    eb = e1["before_training"]
    ea = e1["after_training"]
    cats = ["AUROC\n(-F)", "AUROC\n(-H1)", "Top-1\n(F, N=16)", "Top-1\n(H1, N=16)", "Oracle\n(T=0.80)", "Greedy\n(DC)"]
    vals_before = [eb["auroc_neg_F"] * 100.0, eb["auroc_neg_H1"] * 100.0, eb["best_of_N_top1_F_pct"], eb["best_of_N_top1_H1_pct"], eb["oracle_pass_N_pct"], e1["greedy_ood_combos_dc_pct"]]
    vals_after = [ea["auroc_neg_F"] * 100.0, ea["auroc_neg_H1"] * 100.0, ea["best_of_N_top1_F_pct"], ea["best_of_N_top1_H1_pct"], ea["oracle_pass_N_pct"], e1["greedy_ood_combos_dc_pct"]]

    xb = np.arange(len(cats))
    wb = 0.34
    bb1 = ax.bar(xb - wb / 2, vals_before, wb, label="Before contrastive FT", color="#CBD5E1", edgecolor="#64748B", linewidth=0.6)
    bb2 = ax.bar(xb + wb / 2, vals_after, wb, label="After 400 steps Energy-F FT", color="#DC2626", edgecolor="#991B1B", linewidth=0.6)
    bb2[-1].set_color("#059669")
    bb2[-1].set_edgecolor("#047857")
    bb2[-2].set_color("#F59E0B")
    bb2[-2].set_edgecolor("#B45309")

    for bars in (bb1, bb2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1E293B")

    ax.axvline(1.5, color="#334155", linestyle=":", linewidth=1.2)
    ax.text(0.5, 121.5, "Pooled\n(Between-Prompt)", ha="center", va="top", fontsize=7.4, color="#475569", style="italic")
    ax.text(3.5, 121.5, "Within-Prompt Reranking (200x16)", ha="center", va="top", fontsize=7.4, color="#475569", style="italic")
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Score / Accuracy (%)")
    ax.set_title("B. Exp 37D-Part1 Energy-F Gate -> KILL (Lock M3c)")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel C: Exp 37D-Part2 3-Round Wake-Sleep STaR vs Repair+Plan
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    sp2 = aud["exp37d_part2_star_audit"]
    s1 = sp2["arms"]["arm_s1_plain_star"]
    s2 = sp2["arms"]["arm_s2_star_repair_plan"]
    rds = [r["round"] for r in s1]

    ax.plot(rds, [r["ood_combos_dc"] for r in s1], "o--", color="#64748B", linewidth=2.0, markersize=6, label="S1 Plain STaR: 1-step Combos DC")
    ax.plot(rds, [r["ood_combos_dc"] for r in s2], "s-", color="#059669", linewidth=2.2, markersize=6.5, label="S2 Repair+Plan: 1-step Combos DC")
    ax.plot(rds, [r["eval_2step_dc"] for r in s1], "^--", color="#93C5FD", linewidth=1.8, markersize=5.5, label="S1 Plain STaR: 2-step OOD DC")
    ax.plot(rds, [r["eval_2step_dc"] for r in s2], "D-", color="#1D4ED8", linewidth=2.2, markersize=6.0, label="S2 Repair+Plan: 2-step OOD DC")

    for r_i, row in zip(rds, s2):
        ax.annotate(f"{row['ood_combos_dc']:.1f}", (r_i, row["ood_combos_dc"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.3, color="#065F46", fontweight="bold")
        ax.annotate(f"{row['eval_2step_dc']:.1f}", (r_i, row["eval_2step_dc"]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.3, color="#1E3A8A", fontweight="bold")
    ax.annotate(f"{s1[-1]['ood_combos_dc']:.1f}", (rds[-1], s1[-1]["ood_combos_dc"]), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.3, color="#475569", fontweight="bold")

    ax.set_xticks(rds)
    ax.set_xticklabels([f"R{r}" for r in rds])
    ax.set_ylim(-4, 104)
    ax.set_ylabel("Direct-Commit Accuracy (%)")
    ax.set_xlabel("Wake-Sleep Round (SC-049 max drift <= 1.17e-6)")
    ax.set_title("C. Exp 37D-Part2 Wake-Sleep: Cold-Start 2-Step vs 1-Step Retention")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="center right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.text(
        0.02, 0.42,
        f"S2 vs S1 R3:\n  1-step: +8.2 pts (83.7 vs 75.5)\n  2-step: +0.5 pts (5.7 vs 5.2)\n  rescue on S1=0: {sp2['s2_rescued_on_s1_zero']}/{sp2['s1_zero_hit_count']} ({sp2['rescue_rate_on_arm_s1_zero_hit_pct']:.1f}%)\n  S2 R2: 47 ver / 3 rep / 3 plan",
        transform=ax.transAxes, ha="left", va="center", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#2563EB", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel D: Clean-Room Spinor v4 Math Audit (Dual Inset: FFN Parity + SL(2,C) cond)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    mc = aud["cleanroom_v4_math_checks"]
    sl_rows = mc["sl2c_boost_jacobian"]
    a_vals = [r["a"] for r in sl_rows]
    kappas = [r["cond_kappa"] for r in sl_rows]
    ax.semilogy(a_vals, kappas, "o-", color="#7C3AED", linewidth=2.4, markersize=6.5, label=r"$\kappa = e^{2a}$ (single-tick $S^2$ boost)")
    ax.axhspan(1, 10, color="#10B981", alpha=0.14, label=r"Safe band ($a_{\max} \in [0.85, 1.1]$, $\kappa \leq 9\times$)")
    offsets = {0.85: (0, 8), 1.5: (-2, 8), 3.0: (-12, 10), 6.0: (-12, 8)}
    for r in sl_rows:
        if r["a"] in offsets:
            ax.annotate(f"{r['cond_kappa']:,.0f}x", (r["a"], r["cond_kappa"]), textcoords="offset points", xytext=offsets[r["a"]], ha="center", fontsize=7.5, fontweight="bold", color="#4C1D95")

    ax.set_xlabel(r"SL(2,C) Boost Rapidity $a$ (current hardcoded $a_{\max} = 6.0$)")
    ax.set_ylabel("Tangent-Plane Condition Number $\\kappa$ (log scale)")
    ax.set_title("D. Clean-Room Spinor v4 Math: Boost Conditioning & FFN Parity")
    ax.set_ylim(0.8, 5e5)
    ax.set_xlim(0.25, 6.45)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Compact inset bar chart for FFN Z2 parity (shifted up & right to clear 403x and x-axis)
    ins = ax.inset_axes([0.50, 0.16, 0.48, 0.40])
    ffn_rows = mc["ffn_parity_and_d4_snr"]
    fnms = ["bGLU", "SwiGLU", "Hopf.", "Bilin.\nE+O"]
    evens = [r["even_frac_r05"] for r in ffn_rows]
    odds = [r["odd_frac_r05"] for r in ffn_rows]
    xf = np.arange(len(fnms))
    ins.bar(xf - 0.19, evens, 0.36, label="Even", color="#3B82F6")
    ins.bar(xf + 0.19, odds, 0.36, label="Odd", color="#F97316")
    ins.set_xticks(xf)
    ins.set_xticklabels(fnms, fontsize=6.8)
    ins.set_ylim(0, 1.28)
    ins.set_title("FFN Z2 Parity (r = 0.5)", fontsize=7.5, fontweight="bold")
    ins.legend(loc="upper right", fontsize=6.3, frameon=True, facecolor="white", ncol=2)
    ins.tick_params(axis="y", labelsize=6.5)

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    out_repo = os.path.join(_AUDIT_DIR, "audit_round15_1d_colab.png")
    out_art = os.path.join(_ART_DIR, "audit_round15_1d_colab.png")
    fig.savefig(out_repo, dpi=180)
    plt.close(fig)
    shutil.copy2(out_repo, out_art)
    print(f"Saved figure -> {out_repo} and {out_art}")


if __name__ == "__main__":
    main()
