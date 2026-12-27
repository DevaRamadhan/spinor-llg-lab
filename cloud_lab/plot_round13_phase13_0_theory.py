"""
Render Round 13 Phase 13.0 Master 4-Panel Theory Figure (`Exp 26C` + `Exp 26A` + `Exp 26B`):
  - Panel A: `Exp 26C` Part 1 — Tied Spinor-μP Zero-Shot LR Transfer (`H=18/36/72`: `SP-AdamW` drift vs `Hybrid Muon` 0.00-oct lock!)
  - Panel B: `Exp 26C` Part 2 — Optimizer Showdown (`FP32` & `Dual-Shell D_4 W4A4` BPB + Compute Speedup)
  - Panel C: `Exp 26A` — Cirno `Loxo-Rel` Filter (`Loxo-Ewald` Free Lunch vs `Right-SO(3)` DeltaNet KV Recall Falsification!)
  - Panel D: `Exp 26B` — Real `48.04M v3.1c` Astrocytic Glial EMA (`lyap` control) + 4-Domain Cybernetic Dual-Key `CarbonBrain`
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
_ART_DIR = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d"
)


def main():
    rdir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round13_theory_filters")
    c26 = json.load(open(os.path.join(rdir, "exp26c_spinor_mup_muon_lr.json")))
    a26 = json.load(open(os.path.join(rdir, "exp26a_loxo_rel_so3_filter.json")))
    b26 = json.load(open(os.path.join(rdir, "exp26b_glial_ema_and_4domain_cb.json")))

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFBFC",
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.8), dpi=180)
    fig.suptitle(
        "Round 13 Phase 13.0 — Cloud CPU Theory Filters: Spinor-μP + Hybrid Muon (26C), Loxo-Rel (26A), & Bio-Cybernetics (26B)",
        fontsize=13.0, fontweight="bold", y=0.985, color="#0F172A",
    )

    # -------------------------------------------------------------------------
    # Panel A: Exp 26C Part 1 — 3-Width Zero-Shot LR Transfer (H=18 / 36 / 72)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    lrs = [6e-4, 1.5e-3, 3.5e-3, 8.0e-3, 1.8e-2, 4.0e-2]
    lr_keys = [f"{lr:.1e}" for lr in lrs]
    sp_cols = {18: "#FCA5A5", 36: "#EF4444", 72: "#991B1B"}
    mu_cols = {18: "#6EE7B7", 36: "#10B981", 72: "#065F46"}

    for H in (18, 36, 72):
        ys_sp = [c26["part1_3width_lr_transfer"]["sp_adamw"][f"H{H}"]["sweep"][k]["val_bpb"] for k in lr_keys]
        ys_mu = [c26["part1_3width_lr_transfer"]["mup_muon"][f"H{H}"]["sweep"][k]["val_bpb"] for k in lr_keys]
        ax.plot(lrs, ys_sp, linestyle="--", marker="s", markersize=5, lw=1.7, color=sp_cols[H], label=f"SP-AdamW H={H}")
        ax.plot(lrs, ys_mu, linestyle="-", marker="o", markersize=5.5, lw=2.1, color=mu_cols[H], label=f"μP-Muon H={H}")

    ax.axvline(1.8e-2, color="#065F46", linestyle=":", lw=1.4, alpha=0.85)
    ax.annotate(
        "μP-Muon LOCKED @ 1.8e-2\n(0.00-oct drift! 3.27→3.17→3.13)",
        xy=(1.8e-2, 3.127), xytext=(1.4e-3, 3.13),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.3),
        fontsize=7.7, fontweight="bold", color="#064E3B",
        bbox=dict(boxstyle="round,pad=0.3", fc="#DCFCE7", ec="#10B981", lw=0.85),
    )
    ax.annotate(
        "SP-AdamW shifts left\n(+0.203 bpb blowup @ 1.8e-2!)",
        xy=(1.8e-2, 3.401), xytext=(2.2e-3, 4.02),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.2),
        fontsize=7.6, color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FEE2E2", ec="#DC2626", lw=0.8),
    )
    ax.set_xscale("log")
    ax.set_ylim(3.04, 4.35)
    ax.set_xlabel("Base Learning Rate (Log Scale)")
    ax.set_ylabel("Validation BPB (Lower is Better)")
    ax.set_title("A. Exp 26C-1: Tied Spinor-μP 3-Width Zero-Shot LR Transfer (11× Params)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.3, framealpha=0.94)

    # -------------------------------------------------------------------------
    # Panel B: Exp 26C Part 2 — Optimizer Showdown & 4-Bit Dual-Shell D4 Synergy
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    p2 = c26["part2_fixed_budget_showdown_H36"]
    sm = c26["part2_muon_steelman_calibrated_lr"]
    b_labels = [
        "SP-AdamW\n(Old R11/12)",
        "Spinor-μP\nAdamW",
        "μP Phys-LR\nAdamW",
        "μP-Muon\n0.027 wd.01",
        "μP-Muon\n0.045 wd.05",
    ]
    fp32_b = [
        p2["arm0_sp_adamw"]["val_bpb_fp32"],
        p2["arm1_mup_adamw"]["val_bpb_fp32"],
        p2["arm2_mup_phys_lr_adamw"]["val_bpb_fp32"],
        sm["muon_lr0.027_wd0.01"]["val_bpb_fp32"],
        sm["muon_lr0.045_wd0.05"]["val_bpb_fp32"],
    ]
    d4_b = [
        p2["arm0_sp_adamw"]["val_bpb_dual_d4_w4a4_dh32"],
        p2["arm1_mup_adamw"]["val_bpb_dual_d4_w4a4_dh32"],
        p2["arm2_mup_phys_lr_adamw"]["val_bpb_dual_d4_w4a4_dh32"],
        sm["muon_lr0.027_wd0.01"]["val_bpb_dual_d4_w4a4_dh32"],
        sm["muon_lr0.045_wd0.05"]["val_bpb_dual_d4_w4a4_dh32"],
    ]
    sp_tags = ["1.00×", "1.17×", "1.24×", "1.28×\n(+0.0009!)", "1.25–1.33×\n(#1 FP32!)"]

    xb = np.arange(len(b_labels))
    wb = 0.34
    bars_fp = ax.bar(xb - wb / 2.0, fp32_b, wb, color="#2563EB", edgecolor="#1E293B", lw=0.5, label="FP32 Val BPB (240 steps, H=36)")
    bars_d4 = ax.bar(xb + wb / 2.0, d4_b, wb, color="#16A34A", edgecolor="#1E293B", lw=0.5, label="4-Bit Dual-Shell D₄ W4A4 BPB")

    for i in range(len(b_labels)):
        ax.text(xb[i] - wb / 2.0, fp32_b[i] + 0.003, f"{fp32_b[i]:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1E3A8A")
        ax.text(xb[i] + wb / 2.0, d4_b[i] + 0.003, f"{d4_b[i]:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#14532D")
        ax.text(
            xb[i], max(fp32_b[i], d4_b[i]) + 0.022, sp_tags[i], ha="center", va="bottom",
            fontsize=7.3, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.2", fc="#FEF3C7" if i >= 3 else "#F1F5F9", ec="#D97706" if i >= 3 else "#94A3B8", lw=0.7),
        )

    ax.set_xticks(xb)
    ax.set_xticklabels(b_labels, fontsize=8.1)
    ax.set_ylim(2.62, 2.865)
    ax.set_ylabel("Validation BPB (Lower is Better)")
    ax.set_title("B. Exp 26C-2: Calibrated Hybrid Muon Beats SP-AdamW (-0.087 bpb, 1.3× Faster)")
    ax.legend(loc="upper right", fontsize=7.7, framealpha=0.94)

    # -------------------------------------------------------------------------
    # Panel C: Exp 26A — Cirno Loxo-Rel Filter (Prose Gain vs KV Recall Catch!)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    arms_a = a26["arms"]
    a_keys = ["arm0_v22_baseline", "arm1_loxo_ewald_only", "arm2_right_so3_delta_only", "arm4_50_50_split_loxo_rel", "arm3_full_loxo_rel"]
    a_lbls = ["v2.2 Base\n(+0p)", "Loxo-Ewald\n(+96p) ★", "Right-SO(3)\nDelta (+1.8Kp)", "50/50 Split\nLoxo (+972p)", "Full Loxo-Rel\n(+1.8Kp)"]
    base_d4 = arms_a["arm0_v22_baseline"]["prose_dual_d4_bpb"]
    prose_gain = [round((base_d4 - arms_a[k]["prose_dual_d4_bpb"]) * 100.0, 2) for k in a_keys]  # centi-bpb gain (positive = better!)
    kv_id = [arms_a[k]["kv_recall_id_12p_acc_pct"] for k in a_keys]
    kv_ood = [arms_a[k]["kv_recall_ood_32p_acc_pct"] for k in a_keys]

    xc = np.arange(len(a_keys))
    wc = 0.25
    ax.bar(xc - wc, prose_gain, wc, color="#0284C7", edgecolor="#1E293B", lw=0.5, label="4-Bit Dual-D₄ Prose Gain (×100 bpb, ↑ better)")
    ax.bar(xc, kv_id, wc, color="#16A34A", edgecolor="#1E293B", lw=0.5, label="Associative KV Recall ID (%)")
    ax.bar(xc + wc, kv_ood, wc, color="#D97706", edgecolor="#1E293B", lw=0.5, label="Associative KV Recall OOD (%)")

    for i in range(len(a_keys)):
        ax.text(xc[i] - wc, prose_gain[i] + 0.4, f"+{prose_gain[i]:.1f}" if prose_gain[i] > 0 else "0.0", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#0369A1")
        ax.text(xc[i], kv_id[i] + 0.4, f"{kv_id[i]:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#15803D")
        ax.text(xc[i] + wc, kv_ood[i] + 0.4, f"{kv_ood[i]:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#B45309")

    ax.axhline(4.2, color="#DC2626", linestyle=":", lw=1.1, label="Random Chance KV (4.2%)")
    ax.annotate(
        "VERDICT: ADOPT Loxo-Ewald ONLY!\n• -0.059 bpb Dual-D₄, lyap=-0.163\n• Zero WY kernel rewrite (+96p)\n• Right-SO(3) Delta scrambles KV!",
        xy=(1, 13.3), xytext=(2.12, 13.2),
        arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.3),
        fontsize=7.5, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.32", fc="#DCFCE7", ec="#16A34A", lw=0.85),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels(a_lbls, fontsize=8.0)
    ax.set_ylim(0, 21.5)
    ax.set_ylabel("Accuracy (%)  /  Prose Gain (×100 bpb)")
    ax.set_title("C. Exp 26A: Loxo-Ewald Is Free Lunch; Right-SO(3) DeltaNet Fails KV Recall")
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.94)

    # -------------------------------------------------------------------------
    # Panel D: Exp 26B — Real 48M Glial Homeostasis & 4-Domain Dual-Key CarbonBrain
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    p2b = b26["part2_4domain_dual_key_carbonbrain"]
    cb_lbls = [
        "Random\nChance",
        "Key A (132B)\nTopical Only",
        "Key B (32B)\nLOQO Unseen",
        "Dual-Key (164B)\nLOQO Unseen",
        "Dual-Key (164B)\n8D Motif Tag",
    ]
    t1 = [
        p2b["random_baseline_cross_domain_top1_pct"],
        p2b["key_A_132B_1bit_topical_only"]["cross_domain_top1_pct"],
        p2b["key_B_32B_loqo_frozen48m_unseen_quartet"]["cross_domain_top1_pct"],
        p2b["dual_key_164B_loqo_unseen_quartet"]["cross_domain_top1_pct"],
        p2b["dual_key_164B_motif_tag_upper_bound"]["cross_domain_top1_pct"],
    ]
    t3 = [
        37.5,  # 1 - C(21,3)/C(24,3) ~ 34.3%, show Top-3 only for real methods
        p2b["key_A_132B_1bit_topical_only"]["cross_domain_top3_pct"],
        p2b["key_B_32B_loqo_frozen48m_unseen_quartet"]["cross_domain_top3_pct"],
        p2b["dual_key_164B_loqo_unseen_quartet"]["cross_domain_top3_pct"],
        p2b["dual_key_164B_motif_tag_upper_bound"]["cross_domain_top3_pct"],
    ]
    xd = np.arange(len(cb_lbls))
    wd = 0.34
    ax.bar(xd - wd / 2.0, t1, wd, color="#7C3AED", edgecolor="#1E293B", lw=0.5, label="Cross-Domain Analogy Top-1 (%)")
    ax.bar(xd[1:] + wd / 2.0, t3[1:], wd, color="#0D9488", edgecolor="#1E293B", lw=0.5, label="Cross-Domain Analogy Top-3 (%)")
    for i in range(len(cb_lbls)):
        ax.text(xd[i] - wd / 2.0, t1[i] + 1.5, f"{t1[i]:.1f}%" if t1[i] < 99.9 else "100%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#4C1D95")
        if i >= 1:
            ax.text(xd[i] + wd / 2.0, t3[i] + 1.5, f"{t3[i]:.1f}%" if t3[i] < 99.9 else "100%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#115E59")

    # Clean inset box summarizing Real 48.04M v3.1c Part 1 Astrocytic Glial EMA proof!
    p1b = b26["part1_astrocytic_glial_homeostasis_48m"]
    glial_box = (
        "Exp 26B-1: Real 48.04M v3.1c Astrocytic Glial EMA (1.4 KB state)\n"
        f"• Baseline v3.1c   : Wiki={p1b['baseline_v31c']['domains']['wiki_all4']['lyap_eps005']:+.3f} | STEM={p1b['baseline_v31c']['domains']['english_stem']['lyap_eps005']:+.3f} | Code={p1b['baseline_v31c']['domains']['python_code']['lyap_eps005']:+.3f}\n"
        f"• Naive α-Boost    : Wiki={p1b['neg_ctrl_naive_alpha_boost_k05']['domains']['wiki_all4']['lyap_eps005']:+.3f} | STEM={p1b['neg_ctrl_naive_alpha_boost_k05']['domains']['english_stem']['lyap_eps005']:+.3f} | Code={p1b['neg_ctrl_naive_alpha_boost_k05']['domains']['python_code']['lyap_eps005']:+.3f} (Worse!)\n"
        f"• Astrocyte Gain   : Wiki={p1b['astrocyte_gain_zero_k015']['domains']['wiki_all4']['lyap_eps005']:+.3f} | STEM={p1b['astrocyte_gain_zero_k015']['domains']['english_stem']['lyap_eps005']:+.3f} | Code={p1b['astrocyte_gain_zero_k015']['domains']['python_code']['lyap_eps005']:+.3f} (All Damped!)"
    )
    ax.text(
        0.02, 0.975, glial_box, transform=ax.transAxes, ha="left", va="top",
        fontsize=7.2, family="monospace", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F0FDF4", ec="#16A34A", lw=0.85),
    )

    ax.set_xticks(xd)
    ax.set_xticklabels(cb_lbls, fontsize=8.0)
    ax.set_ylim(0, 146)
    ax.set_ylabel("Zero-Lexical Cross-Domain Recall (%)")
    ax.set_title("D. Exp 26B: 4-Domain Cybernetic Dual-Key CB (156.4 MiB/1M) & 48M Glial EMA")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.675), fontsize=7.5, framealpha=0.94)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    out_fig = os.path.join(_REPO_ROOT, "cloud_lab", "figures", "round13_phase13_0_theory_filters.png")
    os.makedirs(os.path.dirname(out_fig), exist_ok=True)
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)

    art_fig = os.path.join(_ART_DIR, "round13_phase13_0_theory_filters.png")
    shutil.copy2(out_fig, art_fig)
    print(f"Saved figure -> {out_fig} & mirrored -> {art_fig}")


if __name__ == "__main__":
    main()
