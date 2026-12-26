"""Plot 4-panel figure for Exp 25E (Hostile Verification of Softspace Gems #1 and #2)."""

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
_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round12_v31_proprioception")
_FIG_OUT = os.path.join(_REPO_ROOT, "cloud_lab", "figures", "exp25e_softspace_gems.png")
_ART_OUT = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/exp25e_softspace_gems.png"


def main():
    p1 = json.load(open(os.path.join(_RES_DIR, "exp25e_part1_lattice_48m.json")))
    p2 = json.load(open(os.path.join(_RES_DIR, "exp25e_part2_sc049_star.json")))
    rt = p1["multidomain_48m_results"]
    fp1 = rt["FP32_K1"]["metrics"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=170)
    fig.suptitle(
        "Exp 25E — Hostile Verification of Extracted Softspace Gems on Real 48.0M TrotterSpinor v3 & Spinor-STaR",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    # -------------------------------------------------------------------------
    # Panel A: Dual-Shell D_4 (4.00 b/w) Quantization Error vs Uniform INT4
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    doms = ["wiki_r6_a2a", "english_stem", "python_code", "symbolic_math"]
    dom_labels = ["WikiR6", "STEM", "Python Code", "Sym. Math"]
    series_a = [
        ("R11 Full-PT-U4 + DH32 (4.0b)", "Full_PT_U4_A4_DH32", "#d95f02"),
        ("Gem #1a Dual-D4 W+A + DH32 (4.0b)", "Full_PT_DualD4W_DualD4A_DH32", "#1b9e77"),
        ("W-only PC-Uniform W4 (4.0b)", "Wonly_PC_Uniform_W4", "#7570b3"),
        ("Gem #1a W-only PC-DualD4 W4 (4.0b)", "Wonly_PC_DualD4_W4", "#006837"),
    ]
    x = np.arange(len(doms))
    w = 0.19
    for idx, (lbl, key, col) in enumerate(series_a):
        vals = [rt[key]["metrics"][d] - fp1[d] for d in doms]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.0025, f"+{v:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels)
    ax.set_ylabel("Quantization Drift ΔBPB vs FP32 K=1 (lower = better)")
    ax.set_ylim(0.0, 0.178)
    ax.set_title("A. Gem #1a: Zero-LUT Dual-Shell D4 Cuts 4-Bit Drift by 56–94% (Real 48M v3)")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # -------------------------------------------------------------------------
    # Panel B: Model Size (MB) vs 4-Domain Mean BPB (91.6 MB -> 18.8 MB)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    # (label, key, color, marker, xytext_data_coords)
    pts = [
        ("FP32 K=1 (91.6 MB)", "FP32_K1", "#333333", "s", (72, 1.174)),
        ("FP32 K=2 (91.6 MB)", "FP32_K2", "#000000", "*", (69, 1.137)),
        ("PT-U4+DH32 (23.0 MB)", "Full_PT_U4_A4_DH32", "#d95f02", "^", (33, 1.272)),
        ("PT-DualD4+DH32 (23.0 MB)", "Full_PT_DualD4W_DualD4A_DH32", "#1b9e77", "^", (36, 1.224)),
        ("PC-Unif W4 (23.1 MB)", "Wonly_PC_Uniform_W4", "#7570b3", "o", (36, 1.202)),
        ("H32+Q3 K=1 (18.8 MB)", "Wonly_G32_H32_LloydMax_Q3_K1", "#e7298a", "P", (36, 1.185)),
        ("G32-Unif Q3 (18.8 MB)", "Wonly_G32_Uniform_Q3", "#386cb0", "v", (36, 1.170)),
        ("PC-DualD4 W4 (23.1 MB)", "Wonly_PC_DualD4_W4", "#006837", "D", (36, 1.155)),
        ("H32+Q3 K=2 (18.8 MB!)", "Wonly_G32_H32_LloydMax_Q3_K2", "#e41a1c", "*", (32, 1.139)),
    ]
    for lbl, key, col, mk, (tx, ty) in pts:
        mb = rt[key]["footprint"]["total_tied_model_mb"]
        mean_bpb = float(np.mean([rt[key]["metrics"][d] for d in doms]))
        ms = 120 if mk == "*" else 60
        ax.scatter([mb], [mean_bpb], c=col, marker=mk, s=ms, zorder=5, edgecolors="white", linewidth=0.7)
        ax.annotate(
            lbl, (mb, mean_bpb), xytext=(tx, ty), textcoords="data",
            fontsize=7.7, color=col,
            fontweight="bold" if key in ("Wonly_PC_DualD4_W4", "Wonly_G32_H32_LloydMax_Q3_K2", "Full_PT_DualD4W_DualD4A_DH32") else "normal",
            arrowprops=dict(arrowstyle="-", color=col, alpha=0.55, lw=0.85, shrinkA=0, shrinkB=4),
            va="center",
        )
    fp1_mean = float(np.mean([fp1[d] for d in doms]))
    ax.axhline(fp1_mean, color="#555555", linestyle=":", linewidth=1.1, label=f"FP32 K=1 Mean ({fp1_mean:.4f} bpb)")
    ax.set_xlabel("Total Tied 48.0M Model Footprint (MB, lower = smaller)")
    ax.set_ylabel("4-Domain Mean BPB (lower = better)")
    ax.set_xlim(12, 100)
    ax.set_ylim(1.130, 1.290)
    ax.set_title("B. Gem #1b: 48.0M Size vs Quality Frontier (4.87× Shrink -> 18.8 MB)")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax.grid(alpha=0.25, linestyle="--")

    # -------------------------------------------------------------------------
    # Panel C: 2x2 Causal Factorial — SC-049 Null-Space in Spinor-STaR
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    r0 = p2["round0_bootstrap"]
    arms_order = [
        ("Round 0\nBaseline", r0, "#7f7f7f"),
        ("Narrow +\nAdamW", p2["arms"]["arm0_narrow_adamw"]["history"][-1]["eval"], "#d95f02"),
        ("Narrow +\nSC-049", p2["arms"]["arm1_narrow_sc049"]["history"][-1]["eval"], "#1b9e77"),
        ("Diverse +\nAdamW", p2["arms"]["arm2_diverse_adamw"]["history"][-1]["eval"], "#7570b3"),
        ("Diverse +\nSC-049", p2["arms"]["arm3_diverse_sc049"]["history"][-1]["eval"], "#006837"),
    ]
    metric_keys = ["regB_1x_k1", "regA_oov_1x_k1", "regB_4x_k1", "regA_oov_4x_k1", "_mean4"]
    metric_lbls = ["RegB 1×", "OOV 1×", "RegB 4×", "OOV 4×", "4-Reg Mean"]
    xc = np.arange(len(metric_keys))
    wc = 0.155
    for idx, (lbl, ev, col) in enumerate(arms_order):
        vals = []
        for mk in metric_keys:
            if mk == "_mean4":
                vals.append(float(np.mean([ev["regB_1x_k1"], ev["regA_oov_1x_k1"], ev["regB_4x_k1"], ev["regA_oov_4x_k1"]])))
            else:
                vals.append(ev[mk])
        bars = ax.bar(xc + (idx - 2.0) * wc, vals, width=wc, color=col, label=lbl.replace("\n", " "), edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(xc)
    ax.set_xticklabels(metric_lbls)
    ax.set_ylabel("Held-Out Live Agent Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_title("C. Gem #2: Label-Free SC-049 Stops Catastrophic Forgetting in Spinor-STaR")
    ax.legend(loc="upper right", ncol=2, fontsize=7.5, frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # -------------------------------------------------------------------------
    # Panel D: Wake-Sleep Trajectory Across Rounds (0 -> 1 -> 2)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    arm_lines = [
        ("arm0_narrow_adamw", "Narrow + AdamW (Exp 25D Repro: collapses 4×)", "#d95f02", "--", "o"),
        ("arm1_narrow_sc049", "Narrow + SC-049 (0% 4× drop, Math 2×!)", "#1b9e77", "-", "s"),
        ("arm2_diverse_adamw", "Diverse + AdamW (gains 4×, forgets OOV 1×)", "#7570b3", "--", "^"),
        ("arm3_diverse_sc049", "Diverse + SC-049 (#1 Overall: 70.3% mean!)", "#006837", "-", "D"),
    ]
    for akey, lbl, col, ls, mk in arm_lines:
        hist = p2["arms"][akey]["history"]
        rds = [h["round"] for h in hist]
        means = [
            float(np.mean([h["eval"]["regB_1x_k1"], h["eval"]["regA_oov_1x_k1"], h["eval"]["regB_4x_k1"], h["eval"]["regA_oov_4x_k1"]]))
            for h in hist
        ]
        ax.plot(rds, means, color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=7, label=lbl)
        ax.annotate(f"{means[-1]:.1f}%", (rds[-1], means[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, fontweight="bold", color=col)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Round 0\n(Supervised 1×)", "Round 1\n(Label-Free Wake-Sleep)", "Round 2\n(Label-Free Wake-Sleep)"])
    ax.set_xlim(-0.15, 2.38)
    ax.set_ylim(21, 88)
    ax.set_ylabel("4-Regime Mean Accuracy (%)")
    ax.set_title("D. Wake–Sleep Continual Learning Trajectory & SC-049 Certificate")
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.95)
    ax.grid(alpha=0.25, linestyle="--")

    sc_aud = p2["sc049_subspace_audit"]
    cert_txt = (
        f"SC-049 Audit Certificate (Label-Free):\n"
        f"• 33 linears protected ({sc_aud['mean_free_nullspace_pct']}% free null-space)\n"
        f"• MGS2 orth err = {sc_aud['mgs2_max_orth_err_f64']:.1e}\n"
        f"• Cum. 2D drift = 1.4e-07 (after 120 AdamW+SWA steps!)\n"
        f"• Verifier precision = 100.0% across all rounds"
    )
    ax.text(
        0.02, 0.96, cert_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f9f4", edgecolor="#1b9e77", alpha=0.95),
    )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    os.makedirs(os.path.dirname(_FIG_OUT), exist_ok=True)
    fig.savefig(_FIG_OUT, dpi=170)
    shutil.copy2(_FIG_OUT, _ART_OUT)
    plt.close(fig)
    print(f"Saved figure -> {_FIG_OUT} & {_ART_OUT}")


if __name__ == "__main__":
    main()
