"""Plot 4-panel publication-grade synthesis figure for Round 14.5 Stage 14.5A (Exp 29 & Exp 30)."""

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
_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round14_5_theory")
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
os.makedirs(_FIG_DIR, exist_ok=True)


def main():
    with open(os.path.join(_RES_DIR, "exp29_pillar1_unified_hamiltonian.json"), "r", encoding="utf-8") as f:
        e29 = json.load(f)
    with open(os.path.join(_RES_DIR, "exp30_pillar23_free_energy_fiber_bundle.json"), "r", encoding="utf-8") as f:
        e30 = json.load(f)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=160)
    fig.suptitle(
        "Round 14.5 Stage 14.5A — 3-Pillar Unified Neuro-Thermodynamic Theory Verification (Cloud CPU, Exp 29 & Exp 30)",
        fontsize=13.5, fontweight="bold", y=0.98, color="#0f172a",
    )

    # ------------------------------------------------------------------
    # Panel A: Exp 29 — Pillar 1 Dual-D4 4-Bit & BF16 K=1/K=2 BPB
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    arm_order = [
        ("c0_v32_control", "C0: C3a v3.2\n(Locked Control)"),
        ("p1a_thalamus_apical", "P1a: Thalamus\n(Bidirectional)"),
        ("p1b_gaba_antiferro", "P1b: GABA\n(Signed J_ij)"),
        ("p1ab_thalamus_gaba", "P1ab: Thalamus\n+ GABA (#1 ★)"),
        ("p1c_thermo_neuromod", "P1c: Online\nACh/NE/5-HT"),
        ("p1d_unified_pillar1", "P1d: All 3\nCombined"),
    ]
    x = np.arange(len(arm_order))
    w = 0.34
    k1_vals = [e29["lm_suite"][k]["bpb_K1"] for k, _ in arm_order]
    d4_vals = [e29["lm_suite"][k]["dual_d4_K1_bpb"] for k, _ in arm_order]
    c0_d4 = e29["lm_suite"]["c0_v32_control"]["dual_d4_K1_bpb"]

    colors_d4 = ["#64748b", "#0284c7", "#0d9488", "#16a34a", "#f97316", "#ea580c"]
    b1 = ax.bar(x - w / 2, k1_vals, w, label="BF16 K=1 BPB (↓ better)", color="#94a3b8", edgecolor="#334155", linewidth=0.7)
    b2 = ax.bar(x + w / 2, d4_vals, w, label="4-Bit Dual-D₄ BPB (↓ better)", color=colors_d4, edgecolor="#0f172a", linewidth=0.8)
    ax.axhline(c0_d4, color="#dc2626", linestyle=":", linewidth=1.2, label=f"C0 Dual-D₄ Baseline ({c0_d4:.4f})")

    for i, (k, _) in enumerate(arm_order):
        dv = d4_vals[i]
        delta = dv - c0_d4
        tag = f"{dv:.4f}\n({delta:+.4f})" if i > 0 else f"{dv:.4f}\n(base)"
        y_off = 0.0046 if i == 1 else 0.0018
        ax.text(x[i] + w / 2, dv + y_off, tag, ha="center", va="bottom", fontsize=7.6, fontweight="bold" if i == 3 else "normal",
                color="#15803d" if delta < -0.003 else ("#c2410c" if delta > 0.003 else "#1e293b"))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arm_order], fontsize=8.0)
    ax.set_ylim(2.855, 2.926)
    ax.set_ylabel("Validation BPB (Lower is Better)")
    ax.set_title("A. Pillar 1 In-Brain Gate (Exp 29): WT103 BF16 & 4-Bit Dual-D₄ BPB")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)
    ax.text(0.98, 0.04, "All 6 arms: Dual-Lyap < 0 & ||s||=1 (err ≤ 2e-7)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#10b981"))

    # ------------------------------------------------------------------
    # Panel B: Exp 29 — 4x OOD Non-Abelian S3 & 4x OOD KV Overwrite
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    s3_4x = [e29["ood_algo_suite"][k]["s3_4x_ood_acc_pct"] for k, _ in arm_order]
    kv_4x = [e29["ood_algo_suite"][k]["kv_4x_ood_acc_pct"] for k, _ in arm_order]

    ax.bar(x - w / 2, s3_4x, w, label="4× OOD Non-Abelian S₃ (T=16→64)", color="#6366f1", edgecolor="#1e1b4b", linewidth=0.7)
    ax.bar(x + w / 2, kv_4x, w, label="4× OOD KV Overwrite (6→24 pairs)", color="#0ea5e9", edgecolor="#0c4a6e", linewidth=0.7)

    for i in range(len(arm_order)):
        ax.text(x[i] - w / 2, s3_4x[i] + 1.0, f"{s3_4x[i]:.1f}%", ha="center", va="bottom", fontsize=7.6,
                fontweight="bold" if s3_4x[i] >= 31 else "normal", color="#3730a3")
        ax.text(x[i] + w / 2, kv_4x[i] + 1.0, f"{kv_4x[i]:.1f}%", ha="center", va="bottom", fontsize=7.6,
                fontweight="bold" if kv_4x[i] >= 50 else "normal", color="#0369a1")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arm_order], fontsize=8.0)
    ax.set_ylim(0, 72)
    ax.set_ylabel("4× OOD Accuracy (%) — Higher is Better")
    ax.set_title("B. Pillar 1 In-Brain Gate (Exp 29): 4× OOD Algorithmic Generalization")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    ax.text(0.98, 0.96, "P1ab: +17.2 pts KV Overwrite\nP1a/P1d: +13.7 / +15.0 pts S₃", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#3b82f6"))

    # ------------------------------------------------------------------
    # Panel C: Exp 30B — Unified FreeEnergyController Serotonin Pareto Curve
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    pols = e30["part30b_free_energy_controller_pareto"]["policies"]
    stat_pts = [
        ("Always Gear 1 (Dual-D₄ K=1)", pols["always_gear1_d4_k1"], "#64748b", "s", (10, -4)),
        ("Always Gear 2 (D₄+DDR5)", pols["always_gear2_d4_ddr5"], "#0284c7", "s", (10, -14)),
        ("Always Gear 3\n(BF16+SymPy)", pols["always_gear3_bf16_sympy"], "#dc2626", "s", (-64, -44)),
    ]
    fe_pts = [
        ("FE Frugal (λ=0.24)", pols["pillar2_fe_frugal_lam024"], (-82, -2)),
        ("FE Researcher ★ (λ=0.14)", pols["pillar2_free_energy_ctrl"], (-76, 14)),
        ("FE Deep (λ=0.08)", pols["pillar2_fe_deep_lam008"], (8, -22)),
    ]

    sx = [p["pct_of_gear3_cost"] for _, p, _, _, _ in stat_pts]
    sy = [p["hard_and_highstakes_acc_pct"] for _, p, _, _, _ in stat_pts]
    ax.plot(sx, sy, "--", color="#94a3b8", linewidth=1.4, label="Static Single-Gear Policies")
    for lbl, p, col, mk, offs in stat_pts:
        ax.scatter(p["pct_of_gear3_cost"], p["hard_and_highstakes_acc_pct"], s=85, color=col, marker=mk, zorder=5, edgecolor="#0f172a")
        ax.annotate(f"{lbl}\n({p['pct_of_gear3_cost']:.0f}% cost, {p['hard_and_highstakes_acc_pct']:.1f}%)",
                    (p["pct_of_gear3_cost"], p["hard_and_highstakes_acc_pct"]), xytext=offs, textcoords="offset points",
                    fontsize=7.5, color="#1e293b", arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7))

    fx = [p["pct_of_gear3_cost"] for _, p, _ in fe_pts]
    fy = [p["hard_and_highstakes_acc_pct"] for _, p, _ in fe_pts]
    ax.plot(fx, fy, "-o", color="#16a34a", linewidth=2.4, markersize=8, markeredgecolor="#052e16", zorder=6,
            label="Pillar 2 FreeEnergyController (sweep 5-HT λ_met)")
    for lbl, p, offs in fe_pts:
        ax.annotate(f"{lbl}\n({p['pct_of_gear3_cost']:.1f}% cost, {p['hard_and_highstakes_acc_pct']:.1f}%)",
                    (p["pct_of_gear3_cost"], p["hard_and_highstakes_acc_pct"]), xytext=offs, textcoords="offset points",
                    fontsize=7.6, fontweight="bold" if "★" in lbl else "normal", color="#14532d",
                    arrowprops=dict(arrowstyle="->", color="#16a34a", lw=0.9))

    ax.set_xlim(12, 108)
    ax.set_ylim(5, 118)
    ax.set_xlabel("Compute Cost (% of Always-Gear-3 BF16+SymPy) — Lower is Better")
    ax.set_ylabel("Hard & High-Stakes Accuracy (%) — Higher is Better")
    ax.set_title("C. Pillar 2 FreeEnergyController (Exp 30B): One Equation Dominates Pareto")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Exp 30A (Neural LOQO Key B) + Exp 30C (10-Cycle Null-Space SHY)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    p30a = e30["part30a_neural_loqo_keyB_and_rem"]
    p30c = e30["part30c_10cycle_da_rpe_and_nullspace_shy"]["arms"]

    # Split cleanly using twin y-axis or two distinct grouped regions on same panel
    labels_d = [
        "Key A (32B)\nTopical",
        "Naive 32B\n(LOQO)",
        "Pillar 3 32B\nQuotient ★",
        "Vanilla\nSC-049",
        "SC-049 +\nDA-RPE",
        "SC-049+DA\n+SHY ★",
    ]
    xd = np.arange(6)
    ax_r = ax.twinx()

    # Left 3 bars: Zero-Oracle LOQO Cross-Domain Top-1 & Top-3 (%)
    t1 = [
        p30a["key_A_topical_32B_unseen_para"]["cross_domain_top1_pct"],
        p30a["naive_contrastive_32B_loqo"]["cross_domain_top1_pct"],
        p30a["pillar3_gauge_quotient_32B_loqo"]["cross_domain_top1_pct"],
    ]
    t3 = [
        p30a["key_A_topical_32B_unseen_para"]["cross_domain_top3_pct"],
        p30a["naive_contrastive_32B_loqo"]["cross_domain_top3_pct"],
        p30a["pillar3_gauge_quotient_32B_loqo"]["cross_domain_top3_pct"],
    ]
    ax.bar(xd[:3] - 0.17, t1, 0.32, color="#0284c7", edgecolor="#0c4a6e", label="LOQO Cross-Domain Top-1 (%)")
    ax.bar(xd[:3] + 0.17, t3, 0.32, color="#38bdf8", edgecolor="#0c4a6e", label="LOQO Cross-Domain Top-3 (%)")
    for i in range(3):
        ax.text(xd[i] - 0.17, t1[i] + 1.5, f"{t1[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0369a1")
        ax.text(xd[i] + 0.17, t3[i] + 1.5, f"{t3[i]:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#0284c7")

    # Vertical divider
    ax.axvline(2.5, color="#475569", linestyle="-.", linewidth=1.2)

    # Right 3 bars: 10-Cycle Dual-D4 Weight Quantization MSE (x 1e-4, lower is better!)
    mses = [
        p30c["vanilla_sc049"]["final_dual_d4_weight_mse"] * 1e4,
        p30c["sc049_plus_da_rpe"]["final_dual_d4_weight_mse"] * 1e4,
        p30c["sc049_da_rpe_plus_nullspace_shy"]["final_dual_d4_weight_mse"] * 1e4,
    ]
    c_shy = ["#94a3b8", "#f97316", "#16a34a"]
    ax_r.bar(xd[3:], mses, 0.52, color=c_shy, edgecolor="#0f172a", label="10-Cycle Dual-D₄ Weight MSE (×1e-4, ↓)")
    for i, mv in enumerate(mses):
        ax_r.text(xd[3 + i], mv + 0.05, f"{mv:.2f}e-4", ha="center", va="bottom", fontsize=7.8,
                  fontweight="bold" if i == 2 else "normal", color="#15803d" if i == 2 else "#1e293b")

    ax.set_xticks(xd)
    ax.set_xticklabels(labels_d, fontsize=8.0)
    ax.set_ylim(0, 112)
    ax_r.set_ylim(0, 2.35)
    ax.set_ylabel("Zero-Oracle LOQO Retrieval (%) ↑", color="#0369a1")
    ax_r.set_ylabel("10-Cycle Dual-D₄ Weight MSE (×1e-4) ↓", color="#15803d")
    ax.set_title("D. Pillar 3 Neural Key B (30A)  |  Pillar 2 10-Cycle NREM-SHY (30C)")
    ax.grid(axis="y")
    ax.text(0.24, 0.96, "0.0% Domain Trap\n100% REM & Oracle", transform=ax.transAxes, ha="center", va="top",
            fontsize=7.4, bbox=dict(boxstyle="round,pad=0.25", fc="#f0f9ff", ec="#0284c7"))
    ax.text(0.76, 0.96, "-51.5% Dual-D₄ MSE\n4.8e-8 Forgetting!", transform=ax.transAxes, ha="center", va="top",
            fontsize=7.4, bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#16a34a"))

    plt.tight_layout(rect=[0, 0.0, 1, 0.955])
    out_repo = os.path.join(_FIG_DIR, "round14_5_stage14_5a_three_pillar_theory.png")
    fig.savefig(out_repo, dpi=160)
    plt.close(fig)
    print(f"Saved figure -> {out_repo}")

    art_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"
    if os.path.isdir(art_dir):
        out_art = os.path.join(art_dir, "round14_5_stage14_5a_three_pillar_theory.png")
        shutil.copy2(out_repo, out_art)
        print(f"Copied figure -> {out_art}")


if __name__ == "__main__":
    main()
