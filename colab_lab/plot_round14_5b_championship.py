"""
Round 14.5 Stage 14.5B — 6-Panel Publication Synthesis Figure Generator (`Gemini Carbon`)
=========================================================================================
Reads all four validated Stage 14.5B JSON deliverables in `results/colab/round14_5_carbon/`:
  - `phase_a_audit.json`
  - `phase_b1_paper_repro.json`
  - `phase_b2_wildcard_verify.json`
  - `phase_c_championship.json`

Generates:
  - `results/colab/round14_5_carbon/round14_5b_carbon_championship.png`
"""

from __future__ import annotations
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_RES_DIR = os.path.join(_REPO_ROOT, "results", "colab", "round14_5_carbon")

SHORT_LABELS = {
    "C0_c3a_v32_locked": "C0: C3a\nv3.2",
    "C1_cloud_p1ab_thalamus_gaba": "C1: Cloud\nP1ab",
    "C2_isolated_claustrum_only": "C2: Claus.\nOnly",
    "C3_zero_sqrt_rank2_cayley": "C3: Rank2\nCayley",
    "C4_cirno_spin_mobius_loxo": "C4: Cirno\nMöbius",
    "C5_babcock_dicke_superrad": "C5: Dicke\nPaper",
    "C6_carbon_unified_quantum": "C6: Carbon\nQuantum",
}

ROW_LABELS = {
    "C0_c3a_v32_locked": "C0: C3a v3.2",
    "C1_cloud_p1ab_thalamus_gaba": "C1: Cloud P1ab",
    "C2_isolated_claustrum_only": "C2: Claustrum",
    "C3_zero_sqrt_rank2_cayley": "C3: Rank2 Cayley",
    "C4_cirno_spin_mobius_loxo": "C4: Cirno Möbius",
    "C5_babcock_dicke_superrad": "C5: Dicke Paper",
    "C6_carbon_unified_quantum": "C6: Carbon Synth",
}

COLORS = [
    "#1f4e79",  # C0 navy
    "#7f8c8d",  # C1 slate
    "#2e8b57",  # C2 sea green
    "#d35400",  # C3 burnt orange
    "#8e44ad",  # C4 purple
    "#c0392b",  # C5 crimson
    "#008080",  # C6 deep teal
]


def main():
    with open(os.path.join(_RES_DIR, "phase_b1_paper_repro.json"), "r", encoding="utf-8") as f:
        b1 = json.load(f)
    with open(os.path.join(_RES_DIR, "phase_c_championship.json"), "r", encoding="utf-8") as f:
        pc = json.load(f)

    contenders = pc["contenders"]
    scoring = pc["supreme_court_7axis_scoring"]
    rubric = scoring["per_contender_7axis_matrix"]
    names = list(SHORT_LABELS.keys())
    x = np.arange(len(names))
    short_x = [SHORT_LABELS[k] for k in names]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(20.5, 11.5), dpi=200)
    fig.subplots_adjust(hspace=0.36, wspace=0.34, top=0.89, bottom=0.08, left=0.05, right=0.98)

    # -------------------------------------------------------------------------
    # Panel A: Phase B1 Standalone Peer-Reviewed Open-Quantum Signatures
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    p1 = b1["paper1_plenio_huelga_2008_enaqt"]
    p2 = b1["paper2_babcock_2024_celardo_2019_dicke_superradiance"]
    p3 = b1["paper3_ritz_2000_lidar_1998_fisher_2015_radical_pair_dfs"]
    p4 = b1["paper4_frohlich_1968_condensation_rejected"]

    gammas = np.array(p1["curve_gamma"])
    etas = np.array(p1["curve_efficiency"])
    l1 = ax.semilogx(gammas, etas, "o-", color="#008080", lw=2.2, ms=4.2, label=f"ENAQT Sink Efficiency η(γ) [peak γ*={p1['optimal_dephasing_gamma_star']}, {p1['enaqt_enhancement_over_coherent_x']}x]")
    ax.axvline(p1["optimal_dephasing_gamma_star"], color="#008080", ls="--", lw=1.1, alpha=0.7)
    ax.set_xlabel("Dephasing Rate γ (Plenio & Huelga 2008) / Disorder W+1")
    ax.set_ylabel("ENAQT Transport Efficiency η(γ)", color="#006666")
    ax.tick_params(axis="y", labelcolor="#006666")
    ax.set_ylim(-0.115, 0.50)
    ax.grid(True, alpha=0.25)

    ax2 = ax.twinx()
    w_x = np.array(p2["disorder_W_over_gamma0"]) + 0.1
    b_w = np.array(p2["bright_max_width_over_gamma0"])
    d_w = np.array(p2["dark_median_width_over_gamma0"])
    l2 = ax2.loglog(w_x, b_w, "s-", color="#c0392b", lw=1.9, ms=4.5, label="Dicke Bright Γ_bright/γ₀ (Babcock 2024)")
    l3 = ax2.loglog(w_x, d_w, "^--", color="#1f4e79", lw=1.7, ms=4.5, label="Subradiant Dark Γ_dark/γ₀ (67,889x gap!)")
    ax2.set_ylim(1.2e-5, 3.0e2)
    ax2.set_ylabel("Dicke Decay Width Γ / γ₀ (log)", color="#902018")
    ax2.tick_params(axis="y", labelcolor="#902018")

    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.3, framealpha=0.95)
    ax.text(
        0.02, 0.96,
        f"DFS Singlet Drift: {p3['dfs_singlet_drift_at_gamma50']:.1e} (Compass ΔΦ_S={p3['compass_anisotropy_delta_phi_S']:.3f})\n"
        f"Fröhlich Rejected: S_act={p4['activation_outlier_ratio_S_act'][-1]:.2f}, W4 non-fund erasure={100*p4['non_fundamental_modes_4bit_w4_erasure_rel_err']:.0f}%",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fdf6e3", edgecolor="#d0c090", alpha=0.93),
    )
    ax.set_title("A. Phase B1: Peer-Reviewed Open-Quantum Signatures (310 K)")

    # -------------------------------------------------------------------------
    # Panel B: Axis #1 — 8.02M Multi-Domain 4-Bit Dual-D4 BPB Leaderboard
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    bf_k1 = [contenders[k]["bf16_3domain"]["k1_bpb"] for k in names]
    d4_k1 = [contenders[k]["dual_d4_3domain"]["k1_bpb"] for k in names]
    d4_k2 = [contenders[k]["dual_d4_3domain"]["k2_bpb"] for k in names]
    d4_ah = [contenders[k]["dual_d4_3domain"]["autohalt_bpb"] for k in names]
    d4_mean = [contenders[k]["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"] for k in names]

    w = 0.20
    ax.bar(x - 1.5 * w, bf_k1, width=w, color="#95a5a6", label="BF16 K=1")
    ax.bar(x - 0.5 * w, d4_k1, width=w, color="#2980b9", label="Dual-D₄ K=1")
    ax.bar(x + 0.5 * w, d4_k2, width=w, color="#1f4e79", label="Dual-D₄ K=2")
    ax.bar(x + 1.5 * w, d4_ah, width=w, color="#16a085", label="Dual-D₄ AutoHalt")

    c0_mean = contenders["C0_c3a_v32_locked"]["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"]
    ax.axhline(c0_mean, color="#1f4e79", ls="--", lw=1.2, label=f"C0 Dual-D₄ Mean ({c0_mean:.4f})")
    ax.axhline(c0_mean - 0.005, color="#c0392b", ls=":", lw=1.5, label=f"Promo Gate (-0.005 -> {c0_mean-0.005:.4f})")

    ymin = min(bf_k1 + d4_k2 + d4_ah) - 0.018
    ymax = max(d4_k1 + d4_ah) + 0.018
    ax.set_ylim(ymin, ymax)
    for idx_i, mv in enumerate(d4_mean):
        delta = mv - c0_mean
        lbl = "CTRL" if idx_i == 0 else f"{delta:+.4f}"
        ax.text(idx_i, max(d4_k1[idx_i], d4_ah[idx_i]) + 0.002, lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(short_x, fontsize=7.8)
    ax.set_ylabel("3-Domain Mean BPB (Wiki + Code + Math, lower=better)")
    ax.legend(loc="upper right", fontsize=7.5, ncol=2)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title("B. Axis #1: 8.02M Multi-Domain 4-Bit Dual-D₄ BPB (14.34M tok/arm)")

    # -------------------------------------------------------------------------
    # Panel C: Axis #2 — 4x OOD Algorithmic Reasoning (S_3 & KV Overwrite)
    # -------------------------------------------------------------------------
    ax = axes[0, 2]
    s3_4x = [contenders[k]["ood_reasoning_4x"]["s3_4x_ood_acc_pct"] for k in names]
    kv_4x = [contenders[k]["ood_reasoning_4x"]["kv_4x_ood_acc_pct"] for k in names]
    w2 = 0.34
    b_s3 = ax.bar(x - 0.5 * w2, s3_4x, width=w2, color="#8e44ad", alpha=0.88, label="4× OOD Non-Abelian S₃ (T=16→64)")
    b_kv = ax.bar(x + 0.5 * w2, kv_4x, width=w2, color="#e67e22", alpha=0.90, label="4× OOD KV Overwrite (8→32 pairs)")
    ax.axhline(s3_4x[0] - 1.0, color="#8e44ad", ls=":", lw=1.2, label=f"S₃ Floor ({s3_4x[0]-1.0:.1f}%)")
    ax.axhline(kv_4x[0] - 1.0, color="#d35400", ls="--", lw=1.2, label=f"KV Floor ({kv_4x[0]-1.0:.1f}%)")

    for rect in b_s3:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)
    for rect in b_kv:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax.set_ylim(0, 118.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_x, fontsize=7.8)
    ax.set_ylabel("4× Out-of-Distribution Accuracy (%)")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title("C. Axis #2: 4× OOD Non-Abelian S₃ & Associative KV Overwrite")

    # -------------------------------------------------------------------------
    # Panel D: Axes #3 & #4 — 4-Domain Dual-Lyapunov & Multi-Tick K=1..8 Rescue
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    ly_fix = [contenders[k]["manifold_and_lyapunov"]["worst_fixed_s0_4domain"] for k in names]
    ly_prt = [contenders[k]["manifold_and_lyapunov"]["worst_perturbed_s0_4domain"] for k in names]
    ax.bar(x - 0.17, ly_fix, width=0.32, color="#2c3e50", label="Worst 4-Domain Fixed-s₀ Lyap (<0)")
    ax.bar(x + 0.17, ly_prt, width=0.32, color="#27ae60", label="Worst 4-Domain Perturbed-s₀ Lyap (<0)")
    ax.axhline(0.0, color="#c0392b", lw=1.6, ls="-", label="Chaos Boundary (λ = 0.0)")

    ax.set_ylim(-0.148, 0.016)
    ax_k = ax.twinx()
    k8_drift = [contenders[k]["dual_d4_3domain"]["k8_bpb"] - contenders[k]["dual_d4_3domain"]["k1_bpb"] for k in names]
    ah_drift = [contenders[k]["dual_d4_3domain"]["autohalt_bpb"] - contenders[k]["dual_d4_3domain"]["k1_bpb"] for k in names]
    ax_k.plot(x, k8_drift, "o--", color="#c0392b", lw=1.5, ms=5, label="Dual-D₄ (K=8 - K=1) ΔBPB")
    ax_k.plot(x, ah_drift, "D-", color="#2980b9", lw=1.8, ms=5, label="Dual-D₄ (AutoHalt - K=1) ΔBPB")
    ax_k.set_ylim(-0.016, 0.052)
    ax_k.set_ylabel("Multi-Tick ΔBPB vs K=1", color="#1f4e79")

    ax.set_xticks(x)
    ax.set_xticklabels(short_x, fontsize=7.8)
    ax.set_ylabel("Worst-Case 4-Domain Geodesic Lyapunov λ")
    l_a, lb_a = ax.get_legend_handles_labels()
    l_b, lb_b = ax_k.get_legend_handles_labels()
    ax.legend(l_a + l_b, lb_a + lb_b, loc="lower left", fontsize=7.3, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title("D. Axes #3 & #4: 4-Domain Dual-Lyapunov (<0) & K=8 AutoHalt")

    # -------------------------------------------------------------------------
    # Panel E: Axis #5 — Real GPU Speed (% of C0) & 48M RTX 4060 L2 Working Set
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    spd_pct = [rubric[k]["speed_pct_of_c0"] for k in names]
    l2_mb = [contenders[k]["hardware_48m_projection"]["dual_d4_l2_working_set_mb_48m"] for k in names]

    bars = ax.bar(x, spd_pct, width=0.52, color=COLORS, alpha=0.88, label="8.02M Train Speed (% of C0)")
    ax.axhline(90.0, color="#c0392b", ls="--", lw=1.6, label="Hard Speed Gate (90.0% of C0)")
    for rect, sp, k in zip(bars, spd_pct, names):
        tps_k = contenders[k]["train_tok_s"] / 1000.0
        ax.text(rect.get_x() + rect.get_width() / 2.0, sp + 1.0, f"{sp:.1f}%\n({tps_k:.1f}k)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_ylim(0, 138.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_x, fontsize=7.8)
    ax.set_ylabel("Training Throughput (% of C0 on L4 SM 8.9)")

    ax_l2 = ax.twinx()
    ax_l2.plot(x, l2_mb, "s-", color="#111111", lw=1.8, ms=5.5, label="48M Dual-D₄ L2 Working Set (MB)")
    ax_l2.axhline(24.0, color="#e74c3c", ls="-", lw=2.0, label="RTX 4060 L2 Ceiling (24.00 MB)")
    ax_l2.set_ylim(23.0, 24.32)
    ax_l2.set_ylabel("Projected 48M Dual-D₄ L2 Working Set (MB)")

    la, lba = ax.get_legend_handles_labels()
    lb, lbb = ax_l2.get_legend_handles_labels()
    ax.legend(la + lb, lba + lbb, loc="upper center", ncol=2, fontsize=7.1, framealpha=0.95)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_title("E. Axis #5: Real GPU Throughput & Sacred <24 MB 48M L2 Cap")

    # -------------------------------------------------------------------------
    # Panel F: Axis #7 Post-SGD Ablation & 7-Axis Supreme Court Scorecard Matrix
    # -------------------------------------------------------------------------
    ax = axes[1, 2]
    axis_keys = [
        "axis1_dual_d4_bpb_gate",
        "axis2_4x_ood_reasoning_gate",
        "axis3_dual_lyap_selfdiag_gate",
        "axis4_multitick_autohalt_gate",
        "axis5_speed_o1_24mb_l2_gate",
        "axis6_zero_scaffolding_elegance_gate",
        "axis7_post_sgd_physics_survival_gate",
    ]
    axis_short = ["Ax1: D₄ BPB", "Ax2: 4× OOD", "Ax3: Dual-Lyap", "Ax4: K=8 Halt", "Ax5: Speed/L2", "Ax6: Elegance", "Ax7: Post-SGD"]
    mat = np.zeros((len(names), len(axis_keys)))
    for i, k in enumerate(names):
        for j, ak in enumerate(axis_keys):
            mat[i, j] = 1.0 if rubric[k][ak] else 0.0

    cmap = matplotlib.colors.ListedColormap(["#fadbd8", "#d4efdf"])
    ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)
    for i, k in enumerate(names):
        ab_d = contenders[k]["axis7_post_training_physics_survival"]["zero_out_ablation_bpb_degradation"]
        for j, ak in enumerate(axis_keys):
            ok_cell = bool(rubric[k][ak])
            if j == 6 and i > 0:
                txt = f"{'PASS' if ok_cell else 'FAIL'}\n({ab_d:+.3f})"
            elif i == 0 and j in (0, 1):
                txt = "CTRL"
            else:
                txt = "PASS" if ok_cell else "FAIL"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.4, fontweight="bold", color="#145a32" if ok_cell else "#922b21")

    ax.set_xticks(np.arange(len(axis_short)))
    ax.set_xticklabels(axis_short, rotation=22, ha="right", fontsize=7.8)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels([ROW_LABELS[k] for k in names], fontsize=8.0)
    ax.set_title(f"F. 7-Axis Supreme Court Matrix & Axis #7 Ablation\nVerdict: {scoring['official_verdict']}")

    fig.suptitle(
        f"Spinor-LLG-Lab Round 14.5 Stage 14.5B — Gemini Carbon Supreme Court & 8.02M 7-Contender Championship\n"
        f"Champion: {scoring['supreme_court_champion']} | Official Decision: {scoring['official_verdict']} ({pc['hardware']})",
        fontsize=12.5, fontweight="bold", y=0.97,
    )

    out_png = os.path.join(_RES_DIR, "round14_5b_carbon_championship.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[Plot] Saved 6-panel Championship synthesis figure -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
