"""Plot 3-panel figure for Round 12 Phase 12.1a (`b297a28`) Hostile Audit & Scale-Invariant Halting Law."""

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
_LOC_DIR = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local")
_FIG_OUT = os.path.join(_REPO_ROOT, "cloud_lab", "figures", "round12_phase12_1a_audit_and_relhalt.png")
_ART_OUT = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/round12_phase12_1a_audit_and_relhalt.png"


def main():
    aud = json.load(open(os.path.join(_RES_DIR, "audit_phase12_1a_b297a28.json")))
    loc = json.load(open(os.path.join(_LOC_DIR, "bench_round12_48m_proprioception.json")))

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=170)
    fig.suptitle(
        "Round 12 Phase 12.1a (`b297a28`) Pure-CPU Hostile Audit, INT4 Lyapunov Catch & Universal Relative Halting",
        fontsize=12.0, fontweight="bold", y=0.985,
    )

    # -------------------------------------------------------------------------
    # Panel A: GPU vs Pure-CPU Parity on 48M Gate 12A WikiR6 Auto-Halt Rescue
    # -------------------------------------------------------------------------
    ax = axes[0]
    cats = ["Fixed K=1", "Fixed K=8\n(Collapse)", "Auto-Halt\n(eps=0.36)", "Rel-Halt\n(τk/τ1≤0.62)"]
    gpu_bf16 = [
        loc["part1_base_48m_wiki_autohalt"]["bf16"]["fixed_K1"]["bpb"],
        loc["part1_base_48m_wiki_autohalt"]["bf16"]["fixed_K8"]["bpb"],
        loc["part1_base_48m_wiki_autohalt"]["bf16"]["autohalt_eps036_mk1"]["bpb"],
        np.nan,
    ]
    cpu_fp32 = [
        aud["cpu_48m_fp32_autohalt_and_relative"]["fixed_K1"]["bpb"],
        aud["cpu_48m_fp32_autohalt_and_relative"]["fixed_K8"]["bpb"],
        aud["cpu_48m_fp32_autohalt_and_relative"]["autohalt_eps036"]["bpb"],
        aud["cpu_48m_fp32_autohalt_and_relative"]["rel_tau_62"]["bpb"],
    ]
    gpu_pt4 = [
        loc["part1_base_48m_wiki_autohalt"]["sm89_full_pt4_dh32"]["fixed_K1"]["bpb"],
        loc["part1_base_48m_wiki_autohalt"]["sm89_full_pt4_dh32"]["fixed_K8"]["bpb"],
        loc["part1_base_48m_wiki_autohalt"]["sm89_full_pt4_dh32"]["autohalt_eps036_mk1"]["bpb"],
        np.nan,
    ]
    x = np.arange(len(cats))
    w = 0.25
    b1 = ax.bar(x - w, np.nan_to_num(gpu_bf16), width=w, color="#1b9e77", label="RTX 4060 BF16")
    b2 = ax.bar(x, cpu_fp32, width=w, color="#386cb0", label="Cloud CPU FP32 (strict=True)")
    b3 = ax.bar(x + w, np.nan_to_num(gpu_pt4), width=w, color="#d95f02", label="RTX 4060 SM89 Full-PT4+DH32")
    for bars, vals in [(b1, gpu_bf16), (b2, cpu_fp32), (b3, gpu_pt4)]:
        for bar, v in zip(bars, vals):
            if np.isnan(v):
                bar.set_visible(False)
                continue
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel("48.0M Base WikiR6 BPB (lower = better)")
    ax.set_ylim(1.0, 2.48)
    ax.set_title("A. GPU↔CPU Parity (Δ≤0.0007) & K=8 Rescue")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # -------------------------------------------------------------------------
    # Panel B: Hostile Catch #1 — Why Live /diag Measured +0.4888 vs +0.0262
    # -------------------------------------------------------------------------
    ax = axes[1]
    c1 = aud["hostile_catch1_lyap_int4_vs_fp32_agent48m"]
    lbls = ["FP32\nε=0.05\n(True)", "FP32\nε=0.25\n(Satur.)", "CPU PT4\nε=0.05\n(Step Jump)", "GPU PT4\nε=0.05\n(/diag)", "CPU PT4\nε=0.25\n(>1 LSB)"]
    vals = [
        c1["cloud_cpu_fp32_eps005"],
        c1["cloud_cpu_fp32_eps025"],
        c1["cloud_cpu_full_pt4_dh32_eps005"],
        c1["local_pc_live_diag_pt4_eps005"],
        c1["cloud_cpu_full_pt4_dh32_eps025"],
    ]
    cols = ["#386cb0", "#1b9e77", "#e7298a", "#d95f02", "#7570b3"]
    xb = np.arange(len(lbls))
    bars = ax.bar(xb, vals, width=0.58, color=cols, edgecolor="white")
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    for bar, v in zip(bars, vals):
        y_off = 0.015 if v >= 0 else -0.04
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + y_off, f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls, fontsize=7.8)
    ax.set_ylabel("Measured Lyapunov Exponent λ / L (agent_s42)")
    ax.set_ylim(-0.08, 0.58)
    ax.set_title("B. Hostile Catch #1: INT4 Quantization Step Artifact")
    ax.text(
        0.03, 0.94, "ε=0.05 < 1 INT4 LSB (~0.15)\ninflates λ 14–19× via discrete jumps!\nFix: run /diag kick in BF16.",
        transform=ax.transAxes, va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f0", edgecolor="#d95f02", alpha=0.95),
    )
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # -------------------------------------------------------------------------
    # Panel C: Universal Scale-Invariant Relative Halting (496K -> 48.0M = 100x!)
    # -------------------------------------------------------------------------
    ax = axes[2]
    # Show excess BPB vs Fixed K=2 (0.0 = matches optimal K=2 thinking!) across BOTH 496K and 48M!
    rules = ["Fixed\nK=8", "Abs\nε=0.14", "Abs\nε=0.36", "Rel\nτk/τ1≤0.56", "Rel\nτk/τ1≤0.62"]
    k2_48 = aud["cpu_48m_fp32_autohalt_and_relative"]["fixed_K2"]["bpb"]
    k2_496 = aud["cpu_496k_toy_autohalt_and_relative"]["fixed_K2"]["bpb"]
    d48 = [
        aud["cpu_48m_fp32_autohalt_and_relative"]["fixed_K8"]["bpb"] - k2_48,
        loc["part1_base_48m_wiki_autohalt"]["bf16"]["autohalt_eps014_mk1"]["bpb"] - loc["part1_base_48m_wiki_autohalt"]["bf16"]["fixed_K2"]["bpb"],
        aud["cpu_48m_fp32_autohalt_and_relative"]["autohalt_eps036"]["bpb"] - k2_48,
        aud["cpu_48m_fp32_autohalt_and_relative"]["rel_tau_56"]["bpb"] - k2_48,
        aud["cpu_48m_fp32_autohalt_and_relative"]["rel_tau_62"]["bpb"] - k2_48,
    ]
    d496 = [
        aud["cpu_496k_toy_autohalt_and_relative"]["fixed_K8"]["bpb"] - k2_496,
        aud["cpu_496k_toy_autohalt_and_relative"]["abs_eps014"]["bpb"] - k2_496,
        aud["cpu_496k_toy_autohalt_and_relative"]["abs_eps036"]["bpb"] - k2_496,
        aud["cpu_496k_toy_autohalt_and_relative"]["rel_tau_56"]["bpb"] - k2_496,
        aud["cpu_496k_toy_autohalt_and_relative"]["rel_tau_62"]["bpb"] - k2_496,
    ]
    # Also annotate avg_K for Abs eps=0.36 on 496K (1.08!) vs Rel 0.62 (2.14!)
    xc = np.arange(len(rules))
    wc = 0.34
    bc1 = ax.bar(xc - wc / 2, d48, width=wc, color="#1b9e77", label="48.0M (H=352) ΔBPB vs K=2")
    bc2 = ax.bar(xc + wc / 2, d496, width=wc, color="#7570b3", label="496K (H=36, 100× smaller!) ΔBPB vs K=2")
    for b, v in zip(bc1, d48):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"+{v:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    for b, v in zip(bc2, d496):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"+{v:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(xc)
    ax.set_xticklabels(rules, fontsize=8.0)
    ax.set_ylabel("Overthink / Underthink Penalty ΔBPB vs Optimal K=2")
    ax.set_ylim(0.0, 0.64)
    ax.set_title("C. Scale-Invariant Relative Halting (100× Scale Jump!)")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)
    ax.text(
        0.37, 0.72, "Absolute ε breaks across scale:\n• ε=0.14 fails 48M (+0.432 bpb!)\n• ε=0.36 kills K=2 on 496K (avgK=1.08)\nRel τk/τ1≤0.62 nails BOTH (+0.000/+0.001)!",
        transform=ax.transAxes, va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0f9f4", edgecolor="#1b9e77", alpha=0.95),
    )
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    os.makedirs(os.path.dirname(_FIG_OUT), exist_ok=True)
    fig.savefig(_FIG_OUT, dpi=170)
    shutil.copy2(_FIG_OUT, _ART_OUT)
    plt.close(fig)
    print(f"Saved figure -> {_FIG_OUT} & {_ART_OUT}")


if __name__ == "__main__":
    main()
