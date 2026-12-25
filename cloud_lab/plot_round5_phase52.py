"""
Plot Round 5 Phase 5.2 (Exp 17A + Exp 17B) 2x2 publication figure.

Outputs:
  cloud_lab/figures/round5_phase52_exp17a_exp17b.png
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
_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round5")
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
os.makedirs(_FIG_DIR, exist_ok=True)


def main():
    with open(os.path.join(_RES_DIR, "exp17a_summary.json"), "r", encoding="utf-8") as f:
        d17a = json.load(f)
    with open(os.path.join(_RES_DIR, "exp17b_summary.json"), "r", encoding="utf-8") as f:
        d17b = json.load(f)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # Colors
    c_spinor = "#0f766e"    # deep teal
    c_sphere = "#0284c7"    # bright ocean blue
    c_delta = "#d97706"     # amber
    c_gpt = "#dc2626"       # crimson
    c_muted = "#64748b"     # slate
    c_purple = "#7c3aed"    # violet

    # =========================================================================
    # Panel A: Exp 17A Subword BPE Distillation — Byte-Equiv BPB (Lower Better)
    # =========================================================================
    ax = axes[0, 0]
    m_keys = [
        "teacher_alibi_600k",
        "student_scratch",
        "student_kl_only",
        "student_naive_mse",
        "student_sphere_transplant",
    ]
    m_labels = [
        "ALiBi-GPT\nTeacher (600K)",
        "TrotterSpinor\nScratch (250K)",
        "Spinor +\nLogit KL",
        "Spinor +\nNaive MSE",
        "Spinor + Sphere\nTransplant",
    ]
    x = np.arange(len(m_keys))
    w = 0.20

    fp32_1x = [d17a["models"][k]["fp32_bpb_1x"] for k in m_keys]
    fp32_2x = [d17a["models"][k]["fp32_bpb_2x"] for k in m_keys]
    pc_w4 = [d17a["models"][k]["pc_ptk_w4a4_bpb_1x"] for k in m_keys]
    pt_w4 = [d17a["models"][k]["pt_w4a4_bpb_1x"] for k in m_keys]

    b1 = ax.bar(x - 1.5 * w, fp32_1x, w, label="FP32 (1× Len)", color="#1e293b", edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x - 0.5 * w, fp32_2x, w, label="FP32 (2× OOD)", color="#0ea5e9", edgecolor="white", linewidth=0.5)
    b3 = ax.bar(x + 0.5 * w, pc_w4, w, label="PC/PTk-W4A4 (Zero-Cal)", color="#10b981", edgecolor="white", linewidth=0.5)
    b4 = ax.bar(x + 1.5 * w, pt_w4, w, label="PT-W4A4 (Zero-Cal)", color="#f59e0b", edgecolor="white", linewidth=0.5)

    for bars in (b1, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f172a")

    ax.axhline(3.061, color="#64748b", linestyle=":", linewidth=1.3, label="Raw-Byte Spinor (Exp 14D: 3.061)")
    ax.set_ylim(2.48, 3.24)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.5)
    ax.set_ylabel("Byte-Equivalent BPB (↓ lower is better)")
    ax.set_title("A. Exp 17A: Subword BPE (V=1024) + Sphere-Transplant Distillation")
    ax.grid(axis="y")
    ax.legend(loc="upper center", fontsize=7.5, ncol=3, framealpha=0.95, columnspacing=1.0)

    ax.annotate(
        "Best student PT-W4 (2.819, +0.052)\n& best 2× OOD (2.794); 22% FP32 gap\n(Naive MSE: 28% gap, worse PT-W4)",
        xy=(4 + 1.5 * w, pt_w4[4] + 0.032),
        xytext=(2.35, 2.955),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.30", fc="#eff6ff", ec="#0284c7", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.1, connectionstyle="arc3,rad=-0.16"),
    )

    # =========================================================================
    # Panel B: Exp 17A Activation Geometry — Manifold Outlier Firewall (Log Scale)
    # =========================================================================
    ax = axes[0, 1]
    s_act = [d17a["models"][k]["peak_s_act"] for k in m_keys]
    s_res = [d17a["models"][k]["peak_s_resid"] for k in m_keys]
    k4 = [max(0.1, d17a["models"][k]["peak_kappa4"]) for k in m_keys]

    w2 = 0.25
    g1 = ax.bar(x - w2, s_act, w2, label="Peak S_act (max/RMS)", color=c_gpt, edgecolor="white", linewidth=0.5)
    g2 = ax.bar(x, s_res, w2, label="Peak S_resid (lower bound)", color=c_sphere, edgecolor="white", linewidth=0.5)
    g3 = ax.bar(x + w2, k4, w2, label="Peak Excess Kurtosis κ₄", color=c_purple, edgecolor="white", linewidth=0.5)

    for bars in (g1, g2, g3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.11, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0f172a")

    ax.set_yscale("log")
    ax.set_ylim(0.7, 950)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.5)
    ax.set_ylabel("Activation Geometry Metric (log scale, ↓ cleaner)")
    ax.set_title("B. Exp 17A: (S²)ᴴ Structural Outlier Firewall Under Distillation")
    ax.grid(axis="y", which="both", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.94)

    ax.annotate(
        "Teacher outliers (κ₄=+377.3)\nstructurally blocked by (S²)ᴴ!\nSphere Transplant halves κ₄\nvs Naive MSE (+1.7 vs +3.2)",
        xy=(4 + w2, k4[4] * 1.65),
        xytext=(1.45, 72),
        fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.34", fc="#f5f3ff", ec="#7c3aed", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.1, connectionstyle="arc3,rad=-0.28"),
    )

    # =========================================================================
    # Panel C: Exp 17B Live Closed-Loop FP32 Multi-Step Tool Agent (120K)
    # =========================================================================
    ax = axes[1, 0]
    cats_c = [
        "1× Noise\n(All 96 eps)",
        "2× OOD Noise\n(All 96 eps)",
        "4× OOD Noise\n(All 96 eps)",
        "4× OOD Noise\n(3-Tool Working Mem)",
    ]
    xc = np.arange(len(cats_c))
    wc = 0.25

    su2_c = [
        d17b["models"]["su2_4x1_trotter"]["live_fp32_1x"]["all_acc"] * 100,
        d17b["models"]["su2_4x1_trotter"]["live_fp32_2x_ood"]["all_acc"] * 100,
        d17b["models"]["su2_4x1_trotter"]["live_fp32_4x_ood"]["all_acc"] * 100,
        d17b["models"]["su2_4x1_trotter"]["live_fp32_4x_ood"]["math_3tool_acc"] * 100,
    ]
    dn_c = [
        d17b["models"]["flat_deltanet_4x1"]["live_fp32_1x"]["all_acc"] * 100,
        d17b["models"]["flat_deltanet_4x1"]["live_fp32_2x_ood"]["all_acc"] * 100,
        d17b["models"]["flat_deltanet_4x1"]["live_fp32_4x_ood"]["all_acc"] * 100,
        d17b["models"]["flat_deltanet_4x1"]["live_fp32_4x_ood"]["math_3tool_acc"] * 100,
    ]
    gpt_c = [
        d17b["models"]["alibi_gpt_4x1"]["live_fp32_1x"]["all_acc"] * 100,
        d17b["models"]["alibi_gpt_4x1"]["live_fp32_2x_ood"]["all_acc"] * 100,
        d17b["models"]["alibi_gpt_4x1"]["live_fp32_4x_ood"]["all_acc"] * 100,
        d17b["models"]["alibi_gpt_4x1"]["live_fp32_4x_ood"]["math_3tool_acc"] * 100,
    ]
    # Hostile-referee 2.86x overtrained (1200-step) ALiBi-GPT control
    gpt_1200_c = [100.0, 100.0, 74.0, 92.5]

    bc1 = ax.bar(xc - wc, su2_c, wc, label="TrotterSpinor 4×1 (O(1) mem, 0 KV, 0 LN)", color=c_spinor, edgecolor="white", linewidth=0.6)
    bc2 = ax.bar(xc, dn_c, wc, label="Flat-DeltaNet 4×1 (O(1) flat mem + RMSNorm)", color=c_delta, edgecolor="white", linewidth=0.6)
    bc3 = ax.bar(xc + wc, gpt_c, wc, label="ALiBi-GPT 4×1 (Full O(T) KV cache, 420 steps)", color=c_gpt, edgecolor="white", linewidth=0.6)
    ax.scatter(xc + wc, gpt_1200_c, marker="D", s=44, color="#7f1d1d", zorder=5,
               label="ALiBi-GPT Hostile Control (2.86× steps = 1200)")

    for bars in (bc1, bc2, bc3):
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if h >= 99.95 else f"{h:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, lbl,
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a")

    ax.annotate("74.0% even\n@1200 steps", xy=(2 + wc, 74.0), xytext=(2.20, 81.5),
                fontsize=7.2, color="#7f1d1d", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#fff1f2", ec="#be123c", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#7f1d1d", lw=0.9))

    ax.set_ylim(0, 118)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats_c, fontsize=8.7)
    ax.set_ylabel("Live Closed-Loop End-to-End Success (%)")
    ax.set_title("C. Exp 17B: Live Multi-Step Tool Agent (120K, 0% Memorization, FP32)")
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=7.7, framealpha=0.95)

    # =========================================================================
    # Panel D: Exp 17B Live Closed-Loop ZERO-CAL 4-BIT Tool Execution
    # =========================================================================
    ax = axes[1, 1]
    cats_d = [
        "PT-W4A4\n(1× Noise)",
        "PT-W4A4\n(2× OOD)",
        "PC/PTk-W4A4\n(1× Noise)",
        "PC/PTk-W4A4\n(2× OOD)",
    ]
    xd = np.arange(len(cats_d))

    su2_d = [
        d17b["models"]["su2_4x1_trotter"]["live_pt_w4a4_1x"]["all_acc"] * 100,
        d17b["models"]["su2_4x1_trotter"]["live_pt_w4a4_2x"]["all_acc"] * 100,
        d17b["models"]["su2_4x1_trotter"]["live_pc_ptk_w4a4_1x"]["all_acc"] * 100,
        d17b["models"]["su2_4x1_trotter"]["live_pc_ptk_w4a4_2x"]["all_acc"] * 100,
    ]
    dn_d = [
        d17b["models"]["flat_deltanet_4x1"]["live_pt_w4a4_1x"]["all_acc"] * 100,
        d17b["models"]["flat_deltanet_4x1"]["live_pt_w4a4_2x"]["all_acc"] * 100,
        d17b["models"]["flat_deltanet_4x1"]["live_pc_ptk_w4a4_1x"]["all_acc"] * 100,
        d17b["models"]["flat_deltanet_4x1"]["live_pc_ptk_w4a4_2x"]["all_acc"] * 100,
    ]
    gpt_d = [
        d17b["models"]["alibi_gpt_4x1"]["live_pt_w4a4_1x"]["all_acc"] * 100,
        d17b["models"]["alibi_gpt_4x1"]["live_pt_w4a4_2x"]["all_acc"] * 100,
        d17b["models"]["alibi_gpt_4x1"]["live_pc_ptk_w4a4_1x"]["all_acc"] * 100,
        d17b["models"]["alibi_gpt_4x1"]["live_pc_ptk_w4a4_2x"]["all_acc"] * 100,
    ]
    gpt_1200_d = [93.8, 89.6, 100.0, 100.0]

    bd1 = ax.bar(xd - wc, su2_d, wc, label="TrotterSpinor 4×1 (S=6.3, S_res=2.9, κ₄=+2.4)", color=c_spinor, edgecolor="white", linewidth=0.6)
    bd2 = ax.bar(xd, dn_d, wc, label="Flat-DeltaNet 4×1 (S=37.1, S_res=7.5, κ₄=+239.8)", color=c_delta, edgecolor="white", linewidth=0.6)
    bd3 = ax.bar(xd + wc, gpt_d, wc, label="ALiBi-GPT 4×1 (S=23.0, S_res=5.6, κ₄=+55.6)", color=c_gpt, edgecolor="white", linewidth=0.6)
    ax.scatter(xd + wc, gpt_1200_d, marker="D", s=44, color="#7f1d1d", zorder=5,
               label="ALiBi-GPT @ 1200 steps (κ₄=+86.0)")

    for bars in (bd1, bd2, bd3):
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if h >= 99.95 else f"{h:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, lbl,
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a")

    ax.set_ylim(0, 118)
    ax.set_xticks(xd)
    ax.set_xticklabels(cats_d, fontsize=8.7)
    ax.set_ylabel("Live Zero-Cal 4-Bit Tool Execution Success (%)")
    ax.set_title("D. Exp 17B: Zero-Calibration 4-Bit Live Agent Survival & Geometry")
    ax.grid(axis="y")
    ax.legend(loc="lower right", fontsize=7.7, framealpha=0.95)

    fig.suptitle(
        "Round 5 Phase 5.2: Subword Sphere-Transplant Distillation (Exp 17A) & Live Multi-Step Tool-Agent Shootout (Exp 17B)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.96])

    out_path = os.path.join(_FIG_DIR, "round5_phase52_exp17a_exp17b.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
