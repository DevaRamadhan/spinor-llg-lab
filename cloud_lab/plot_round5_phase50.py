"""
Plot Round 5 Phase 5.0 Results (Track 5E PDE Interior-Bulk 4-Bit + Track 5A Exp 14 Stacked-Loop & Trotter-Strang).

Produces:
  cloud_lab/figures/round5_phase50_track5e_and_5a.png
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
_RES_DIR = os.path.join(_THIS_DIR, "results", "round5")
_FIG_DIR = os.path.join(_THIS_DIR, "figures")
os.makedirs(_FIG_DIR, exist_ok=True)


def main():
    with open(os.path.join(_RES_DIR, "audit_track4c_5e.json"), "r", encoding="utf-8") as f:
        aud = json.load(f)
    with open(os.path.join(_RES_DIR, "exp14_summary.json"), "r", encoding="utf-8") as f:
        e14 = json.load(f)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # =========================================================================
    # PANEL A — Track 5E: Interior-Bulk 4-Bit PDE Rule (Wave2D t=32 + Poisson 64^2)
    # =========================================================================
    ax = axes[0, 0]
    wave_keys = ["su2_overdamped_bg", "su2_sympllg_bg", "d4cnn_unburied_bg"]
    wave_lbls = ["SU2-Overdamped\n(Spinor-LLG)", "SU2-SympLLG\n(Spinor-LLG)", "D4-CNN\n(Flat Control)"]
    x = np.arange(len(wave_keys))
    w = 0.21

    fp32_w = [aud["wave2d"][k]["fp32"]["rel_l2_t32"] for k in wave_keys]
    full_w = [aud["wave2d"][k]["full_pc_ptk_w4a4"]["rel_l2_t32"] for k in wave_keys]
    bulk_w = [aud["wave2d"][k]["bulk_pc_ptk_w4a4"]["rel_l2_t32"] for k in wave_keys]
    symp_w = [aud["wave2d"][k]["bulk_pc_symp_proj"]["rel_l2_t32"] for k in wave_keys]
    ed_full = [aud["wave2d"][k]["full_pc_ptk_w4a4"]["edrift_t32_pct"] for k in wave_keys]
    ed_symp = [aud["wave2d"][k]["bulk_pc_symp_proj"]["edrift_t32_pct"] for k in wave_keys]

    b0 = ax.bar(x - 1.5 * w, fp32_w, w, label="FP32 Reference", color="#4c78a8", edgecolor="#1e3a5f", linewidth=0.6)
    b1 = ax.bar(x - 0.5 * w, full_w, w, label="Full PC/PTk-W4A4 (incl. 1% I/O)", color="#d62728", alpha=0.85, edgecolor="#7f1515", linewidth=0.6)
    b2 = ax.bar(x + 0.5 * w, bulk_w, w, label="Bulk PC/PTk-W4A4 (99% 4-bit)", color="#2ca02c", edgecolor="#145214", linewidth=0.6)
    b3 = ax.bar(x + 1.5 * w, symp_w, w, label="Bulk W4A4 + Symp. Energy Proj.", color="#17becf", edgecolor="#0d6e78", linewidth=0.6)

    for bars, vals in [(b0, fp32_w), (b1, full_w), (b2, bulk_w), (b3, symp_w)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Energy drift callout badges
    ax.annotate(
        "5.6× lower error!\nE-drift: 19,576% → 0.25%\n(Beats D4-CNN ~1.9×!)",
        xy=(0 + 0.5 * w, bulk_w[0] + 0.05),
        xytext=(0.50, 2.38),
        fontsize=7.9,
        fontweight="bold",
        color="#145214",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eafaf1", edgecolor="#2ca02c", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2, connectionstyle="arc3,rad=-0.18"),
    )
    ax.text(
        0.985, 0.96,
        f"Poisson 64² OOD Bulk-PC W4A4:\n"
        f"  SU2-Unburied: {aud['poisson']['su2_unburied_bg']['bulk_pc_ptk_w4a4']['rel_l2_64']:.3f}\n"
        f"  SU2-Overdamp: {aud['poisson']['su2_overdamped_bg']['bulk_pc_ptk_w4a4']['rel_l2_64']:.3f}\n"
        f"  D4-CNN (Flat): {aud['poisson']['d4cnn_unburied_bg']['bulk_pc_ptk_w4a4']['rel_l2_64']:.3f} (1.9× worse)",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#adb5bd", lw=0.8),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(wave_lbls)
    ax.set_ylabel("32-Step Wave2D Rel-L2 Error (↓ lower is better)")
    ax.set_ylim(0, 4.75)
    ax.set_title("A. Track 5E: Boundary-Interface 4-Bit Rule Reverses 32-Step Wave2D")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, ncol=2, fontsize=7.3)

    # =========================================================================
    # PANEL B — Exp 14A/14B: 46K Algorithmic Shootout (4x OOD S3 & 4x MQAR + W4A4)
    # =========================================================================
    ax = axes[0, 1]
    algo_order = [
        ("su2_4x1_trotter", "Trotter 4×1\n(0.96×F)"),
        ("su2_2x2_trotter", "Trotter 2×2\n(1.91×F)"),
        ("su2_2x2_stack", "Stack 2×2\n(1.94×F)"),
        ("su2_4x1_stack", "Stack 4×1\n(0.97×F)"),
        ("su2_1x4_loop", "Loop 1×4\n(3.85×F)"),
        ("su2_2x2_hopf", "Hopf 2×2\n(Falsified)"),
        ("flat_deltanet_4x1", "Flat-Delta\n(0.98×F)"),
        ("alibi_gpt_4x1", "ALiBi-GPT\n(0.99×F)"),
    ]
    xa = np.arange(len(algo_order))
    wa = 0.26

    s3_1x = [e14["s3_group"][k]["acc_1x"] * 100 for k, _ in algo_order]
    mq_4x = [e14["mqar_4q"][k]["acc_4x"] * 100 for k, _ in algo_order]
    mq_w4 = [e14["mqar_4q"][k]["w4a4_4x"] * 100 for k, _ in algo_order]

    ax.bar(xa - wa, s3_1x, wa, label="S₃ Non-Abelian (1× FP32)", color="#5b6abf", edgecolor="#2b3467", linewidth=0.6)
    ax.bar(xa, mq_4x, wa, label="4-Query MQAR (4× OOD FP32)", color="#1f9d55", edgecolor="#0f5132", linewidth=0.6)
    ax.bar(xa + wa, mq_w4, wa, label="4-Query MQAR (4× PT-W4A4)", color="#f59f00", edgecolor="#8c5800", linewidth=0.6)

    for idx_i, (k, _) in enumerate(algo_order):
        if k in ("su2_4x1_trotter", "su2_2x2_trotter"):
            ax.text(xa[idx_i], mq_4x[idx_i] + 1.8, f"{mq_4x[idx_i]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0f5132")
            ax.text(xa[idx_i] + wa, mq_w4[idx_i] - 8.5, f"{mq_w4[idx_i]:.0f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#ffffff")
        elif k in ("flat_deltanet_4x1", "alibi_gpt_4x1"):
            ax.text(xa[idx_i], mq_4x[idx_i] + 1.5, f"{mq_4x[idx_i]:.0f}%", ha="center", va="bottom", fontsize=7.2, color="#7f1515")

    ax.axhline(95, color="#5b6abf", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.axhline(85, color="#1f9d55", linestyle=":", linewidth=0.9, alpha=0.7)
    ax.annotate(
        "NEW LAB RECORD!\nTrotter 4×1 (0.95×F): 99.5% 4× MQAR (97.3% W4A4)\nTrotter 2×2 (1.88×F): 100.0% 4× MQAR (98.7% W4A4)",
        xy=(1.22, 100.5), xytext=(2.15, 111.5),
        fontsize=7.6, fontweight="bold", color="#0f5132",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eafaf1", edgecolor="#1f9d55", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#1f9d55", lw=1.1),
    )

    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in algo_order], fontsize=7.6)
    ax.set_ylabel("Accuracy % (↑ higher is better)")
    ax.set_ylim(0, 129)
    ax.set_title("B. Exp 14A/14B (46K): Trotter-Strang Hits 99.5–100% 4× MQAR at 1× FLOPs")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=1)

    # =========================================================================
    # PANEL C — Exp 14C/14D: 160K Byte-LM Pareto Frontier (BPB vs FLOPs/tok Reuse)
    # =========================================================================
    ax = axes[1, 0]
    lm = e14["bytelm_160k"]
    # Format: (key, label, color, marker, size, text_xy_data_coords)
    spinor_pts = [
        ("su2_4x1_trotter", "Trotter 4×1 ★ (0.89×F)\nFP32=3.061 | PC=3.088", "#0b7285", "D", 105, (0.47, 2.985)),
        ("su2_4x1_trotter_v2", "Trotter v2 (ablation)", "#74c0fc", "v", 55, (0.47, 3.255)),
        ("su2_4x1_cluster_het", "Cluster 4×1 (3.143)", "#15aabf", "o", 55, (0.47, 3.130)),
        ("su2_4x1_stack", "Stack 4×1 (3.165)", "#22b8cf", "s", 55, (0.47, 3.195)),
        ("su2_2x2_trotter", "Trotter 2×2 (3.131)", "#2b8a3e", "D", 65, (1.82, 3.165)),
        ("su2_2x2_cluster", "Cluster 2×2 (3.112)", "#40c057", "o", 55, (1.82, 3.095)),
        ("su2_2x2_stack", "Stack 2×2 (3.118)", "#69db7c", "s", 55, (1.82, 3.130)),
        ("su2_1x4_loop", "Loop 1×4 (2.91×F)\nFP32=3.047 | PC=3.061", "#1971c2", "P", 105, (2.36, 2.975)),
    ]
    flat_pts = [
        ("flat_deltanet_4x1", "Flat-DeltaNet 4×1", "#e03131", "^", 95),
        ("alibi_gpt_4x1", "ALiBi-GPT 4×1", "#f08c00", "X", 95),
    ]

    for k, lbl, col, mk, sz, txy in spinor_pts:
        r = lm[k]
        fx = r["effective_reuse"]
        y_fp = r["bpb_1x"]
        y_pc = r["pc_ptk_w4a4_1x"]
        ax.plot([fx, fx], [y_fp, y_pc], color=col, linewidth=1.6, alpha=0.8)
        ax.scatter([fx], [y_fp], s=sz * 0.65, facecolors="white", edgecolors=col, marker=mk, linewidths=1.5, zorder=4)
        ax.scatter([fx], [y_pc], s=sz, color=col, marker=mk, edgecolors="#111111", linewidths=0.7, zorder=5)
        ax.annotate(
            lbl, xy=(fx, y_pc), xytext=txy,
            fontsize=7.1, fontweight="bold" if ("★" in lbl or "Loop 1×4" in lbl) else "normal",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.7),
        )

    for k, lbl, col, mk, sz in flat_pts:
        r = lm[k]
        fx = r["effective_reuse"]
        y_fp = r["bpb_1x"]
        y_pc = r["pc_ptk_w4a4_1x"]
        y_pt = r["pt_w4a4_1x"]
        ax.plot([fx, fx], [y_fp, y_pc], color=col, linewidth=2.0, linestyle="-", alpha=0.85)
        ax.plot([fx, fx], [y_pc, y_pt], color=col, linewidth=1.3, linestyle=":", alpha=0.65)
        ax.scatter([fx], [y_fp], s=sz * 0.72, facecolors="white", edgecolors=col, marker=mk, linewidths=1.6, zorder=4)
        ax.scatter([fx], [y_pc], s=sz, color=col, marker=mk, edgecolors="#111111", linewidths=0.8, zorder=5)
        ax.scatter([fx], [y_pt], s=sz * 0.7, color=col, marker="*", zorder=5)
        if k == "flat_deltanet_4x1":
            ax.annotate("Flat-DeltaNet FP32 (2.957)", xy=(fx, y_fp), xytext=(1.15, 2.935), fontsize=7.4, color=col, fontweight="bold", arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
            ax.annotate("Flat-DeltaNet PC/PTk (3.067)", xy=(fx, y_pc), xytext=(1.15, 3.025), fontsize=7.3, color=col, arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
            ax.annotate("Flat-DeltaNet PT-W4 (3.586!)", xy=(fx, y_pt), xytext=(1.15, 3.570), fontsize=7.4, color=col, fontweight="bold", arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
        else:
            ax.annotate("ALiBi-GPT PC/PTk (3.216)", xy=(fx, y_pc), xytext=(1.15, 3.255), fontsize=7.4, color=col, fontweight="bold", arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
            ax.annotate("ALiBi-GPT PT-W4 (3.440!)", xy=(fx, y_pt), xytext=(1.15, 3.435), fontsize=7.3, color=col, arrowprops=dict(arrowstyle="->", color=col, lw=0.8))

    ax.plot(
        [lm["su2_4x1_trotter"]["effective_reuse"], lm["su2_1x4_loop"]["effective_reuse"]],
        [lm["su2_4x1_trotter"]["pc_ptk_w4a4_1x"], lm["su2_1x4_loop"]["pc_ptk_w4a4_1x"]],
        linestyle="--", color="#0b7285", alpha=0.55, linewidth=1.2,
    )
    ax.text(
        1.85, 3.37,
        "Hollow = 1× FP32  |  Filled = 1× PC/PTk-W4A4\n"
        "Star (∗) = 1× Zero-Cal PT-W4A4\n"
        "Trotter 4×1 cuts FLOPs 3.27× vs Loop 1×4\n"
        "and beats ALiBi-GPT by -0.128 bpb at 10% less FLOPs!",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#adb5bd", lw=0.8),
    )

    ax.set_xlabel("Effective FLOP Reuse Factor = FLOPs / (2 × Params)  (↓ faster / cheaper)")
    ax.set_ylabel("160K Byte-LM 1× Val BPB (↓ lower is better)")
    ax.set_xlim(0.43, 3.12)
    ax.set_ylim(2.90, 3.63)
    ax.set_title("C. Exp 14C/14D (160K Byte-LM): Compute-Quality-4Bit Pareto Frontier")
    ax.grid(True, linestyle="--", alpha=0.35)

    # =========================================================================
    # PANEL D — Activation Geometry & Zero-Cal 4-Bit Robustness (S_act, S_resid, κ4)
    # =========================================================================
    ax = axes[1, 1]
    g_order = [
        ("su2_1x4_loop", "Loop 1×4"),
        ("su2_2x2_stack", "Stack 2×2"),
        ("su2_4x1_stack", "Stack 4×1"),
        ("su2_4x1_trotter", "Trotter 4×1 ★"),
        ("su2_2x2_trotter", "Trotter 2×2"),
        ("alibi_gpt_4x1", "ALiBi-GPT"),
        ("flat_deltanet_4x1", "Flat-DeltaNet"),
    ]
    xg = np.arange(len(g_order))
    wg = 0.34
    s_acts = [lm[k]["peak_s_act"] for k, _ in g_order]
    s_ress = [lm[k]["peak_s_resid"] for k, _ in g_order]
    k4s = [lm[k]["peak_kappa4"] for k, _ in g_order]
    pt_drops = [lm[k]["pt_w4a4_1x"] - lm[k]["bpb_1x"] for k, _ in g_order]

    bg1 = ax.bar(xg - wg / 2, s_acts, wg, label="Peak Activation Spikiness $S_{\\mathrm{act}}$", color="#339af0", edgecolor="#1864ab", linewidth=0.6)
    bg2 = ax.bar(xg + wg / 2, s_ress, wg, label="SmoothQuant Impossibility Floor $S_{\\mathrm{resid}}$", color="#20c997", edgecolor="#087f5b", linewidth=0.6)

    for i, (sa, sr, k4, dpt) in enumerate(zip(s_acts, s_ress, k4s, pt_drops)):
        is_flat = i >= 5
        if is_flat:
            bg1[i].set_facecolor("#ff6b6b")
            bg1[i].set_edgecolor("#a61e4d")
            bg2[i].set_facecolor("#ffa94d")
            bg2[i].set_edgecolor("#d9480f")
        ax.text(xg[i] - wg / 2, sa + 0.3, f"{sa:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax.text(xg[i] + wg / 2, sr + 0.3, f"{sr:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
        ax.text(
            xg[i], max(sa, sr) + 1.45,
            f"κ₄={k4:+.1f}\nΔPT={dpt:+.3f}",
            ha="center", va="bottom", fontsize=6.9,
            color="#a61e4d" if is_flat else "#087f5b",
            fontweight="bold" if is_flat or i == 3 else "normal",
        )

    ax.axhline(3.5, color="#087f5b", linestyle="--", linewidth=1.1, label="Gate 5A Ceiling ($S_{\\mathrm{resid}} \\leq 3.5$)")
    ax.set_xticks(xg)
    ax.set_xticklabels([lbl for _, lbl in g_order], fontsize=7.8)
    ax.set_ylabel("Spikiness Ratio (↓ better for native 4-bit)")
    ax.set_ylim(0, 21.8)
    ax.set_title("D. Zero-LayerNorm Bloch-Sphere Immunity Survives Stacked & Trotter Flow")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Round 5 Phase 5.0 — Track 5E PDE Interior-Bulk 4-Bit Audit & Track 5A Trotter-Strang Split-Operator Spinor-LLG",
        fontsize=13, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.962])

    out_png = os.path.join(_FIG_DIR, "round5_phase50_track5e_and_5a.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[SAVED] {out_png}")

    # Mirror into conversation artifacts directory for embedding in user-facing artifact
    art_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"
    if os.path.isdir(art_dir):
        dst = os.path.join(art_dir, "round5_phase50_track5e_and_5a.png")
        shutil.copy2(out_png, dst)
        print(f"[MIRRORED] {dst}")


if __name__ == "__main__":
    main()
