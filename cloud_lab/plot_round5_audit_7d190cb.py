"""
Plot Independent Hostile-Referee Audit of Local PC `7d190cb` (`TrotterSpinor 4x1 & 6x1 28M` + `CarbonBrain v4`).

Outputs:
  cloud_lab/figures/round5_audit_7d190cb_28m.png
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
_GPU_DIR = os.path.join(_REPO_ROOT, "results", "gpu", "round5")
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
os.makedirs(_FIG_DIR, exist_ok=True)


def main():
    with open(os.path.join(_RES_DIR, "audit_round5_trotter28m.json"), "r", encoding="utf-8") as f:
        aud = json.load(f)
    with open(os.path.join(_GPU_DIR, "carbonbrain_v4", "carbonbrain_v4_numba_ddr5_bench.json"), "r", encoding="utf-8") as f:
        v4 = json.load(f)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 11.0), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    tbl = aud["five_model_independent_cpu_table"]

    # =========================================================================
    # Panel A: 5-Model Independent Cloud CPU 28.00M Audit (FP32 / PC-W4 / PT-W4)
    # =========================================================================
    ax = axes[0, 0]
    m_keys = ["trotter_4x1_28m", "trotter_6x1_28m", "carbonbrain_v3_fast", "alibi_gpt_28m", "flat_deltanet_28m"]
    m_lbls = [
        "Trotter 4×1\n(0.99× F)",
        "Trotter 6×1\n(0.99× F)",
        "CB v3-Fast\n(3.88× F)",
        "ALiBi-GPT\n(1.00× F)",
        "Flat-DeltaNet\n(1.00× F)",
    ]
    x = np.arange(len(m_keys))
    w = 0.25

    fp32 = [tbl[k]["fp32_bpb"] for k in m_keys]
    pc_w4 = [tbl[k].get("linear_pc_ptk_w4a4_bpb", tbl[k]["pc_ptk_w4a4_bpb"]) for k in m_keys]
    pt_w4 = [tbl[k].get("linear_pt_w4a4_bpb", tbl[k]["pt_w4a4_bpb"]) for k in m_keys]

    b1 = ax.bar(x - w, fp32, w, label="FP32 (Clean Ref)", color="#1e293b", edgecolor="white")
    b2 = ax.bar(x, pc_w4, w, label="Linear PC/PTk-W4A4 (Zero-Cal)", color="#0f766e", edgecolor="white")
    b3 = ax.bar(x + w, pt_w4, w, label="Linear PT-W4A4 (1-Scalar)", color="#f59e0b", edgecolor="white")

    for bars in (b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a")

    ax.set_ylim(1.50, 3.08)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.6)
    ax.set_ylabel("Independent Held-Out WikiText BPB (↓ better)")
    ax.set_title("A. 5-Model Independent Cloud CPU Audit (28.00M, strict=True)")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.95)
    ax.annotate(
        "Both Trotter 4×1 (1.72) & 6×1 (1.73)\nbeat ALiBi-GPT (1.735) & DeltaNet (1.83)\nin PC/PTk-W4, and crush PT-W4 by -0.55 to -1.11!",
        xy=(0, pc_w4[0] + 0.08),
        xytext=(0.15, 2.38),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.32", fc="#f0fdfa", ec="#0f766e", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.1, connectionstyle="arc3,rad=0.14"),
    )

    # =========================================================================
    # Panel B: 5-Model Activation Geometry (Log Scale — Independent CPU Measure)
    # =========================================================================
    ax = axes[0, 1]
    s_act = [tbl[k]["peak_s_act"] for k in m_keys]
    s_res = [tbl[k]["peak_s_resid"] for k in m_keys]
    k4 = [max(0.25, tbl[k]["peak_kappa4"]) for k in m_keys]

    g1 = ax.bar(x - w, s_act, w, label="Peak S_act (max/RMS)", color="#dc2626", edgecolor="white")
    g2 = ax.bar(x, s_res, w, label="Peak S_resid (lower bound)", color="#0284c7", edgecolor="white")
    g3 = ax.bar(x + w, k4, w, label="Peak Kurtosis κ₄ (clamped ≥0.25)", color="#7c3aed", edgecolor="white")

    for i, bar in enumerate(g1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for i, bar in enumerate(g3):
        h = bar.get_height()
        raw_k4 = tbl[m_keys[i]]["peak_kappa4"]
        lbl = f"{raw_k4:+.1f}" if abs(raw_k4) < 50 else f"+{raw_k4:.0f}"
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_yscale("log")
    ax.set_ylim(0.18, 3200)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.6)
    ax.set_ylabel("Activation Geometry Metric (log scale, ↓ cleaner)")
    ax.set_title("B. 28.00M Activation Outliers: 12×–16× Lower S_act, 425×–890× Lower κ₄")
    ax.grid(axis="y", which="both", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    # =========================================================================
    # Panel C: Monotonic SO(3) Kick Perturbation Decay Across Stacked K=1 Depth
    # =========================================================================
    ax = axes[1, 0]
    k4x1 = [1.0] + aud["trotter_28m_audit"]["trotter_4x1_28m"]["kick_stability"]["kick_ratio_by_layer"]
    k6x1 = [1.0] + aud["trotter_28m_audit"]["trotter_6x1_28m"]["kick_stability"]["kick_ratio_by_layer"]

    ax.plot(np.arange(len(k4x1)), k4x1, "-o", color="#0f766e", lw=2.4, markersize=7,
            label="trotter_4x1_28m (λ = -0.097/layer, ||s||-1 = 5.96e-7)")
    ax.plot(np.arange(len(k6x1)), k6x1, "-s", color="#0284c7", lw=2.4, markersize=7,
            label="trotter_6x1_28m (λ = -0.092/layer, ||s||-1 = 7.15e-7)")
    ax.axhline(1.0, color="#dc2626", linestyle="--", lw=1.3, label="Neutral Stability Boundary (Ratio = 1.0)")

    for i, val in enumerate(k4x1):
        if i > 0:
            if i in (1, 2):
                ax.text(i, val - 0.028, f"{val:.2f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#0f766e")
            else:
                ax.text(i, val + 0.022, f"{val:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f766e")
    for i, val in enumerate(k6x1):
        if i > 0:
            if i in (1, 2):
                ax.text(i, val + 0.022, f"{val:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0284c7")
            else:
                ax.text(i, val - 0.028, f"{val:.2f}", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#0284c7")

    ax.set_xlim(-0.2, 6.4)
    ax.set_ylim(0.45, 1.12)
    ax.set_xticks(range(7))
    ax.set_xticklabels([f"L{i}" for i in range(7)])
    ax.set_xlabel("Stacked Trotter-Strang Layer Depth (K_per_layer = 1)")
    ax.set_ylabel("Relative Perturbation Norm ||Δs_ℓ|| / ||Δs_0|| (↓ contractive)")
    ax.set_title("C. Independent SO(3) Kick Stability Audit (ε = 0.05 on 28M Weights)")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.95)

    # =========================================================================
    # Panel D: CarbonBrain v4 1M-Entry DDR5 Scaling & Prose-Drift Forensic Check
    # =========================================================================
    ax = axes[1, 1]
    ms = v4["million_scale_ddr5"]
    ns = [10000, 100000, 500000, 1000000]
    n_lbls = ["10K", "100K", "500K", "1M"]
    exh = [ms[f"N_{n}"]["exhaustive_median_ms"] for n in ns]
    band = [ms[f"N_{n}"]["multiprobe_band_median_ms"] for n in ns]

    xn = np.arange(len(ns))
    ax.plot(xn, exh, "-o", color="#d97706", lw=2.3, markersize=7, label="Exhaustive SWAR POPCNT Scan (ms/query)")
    ax.plot(xn, band, "-s", color="#0f766e", lw=2.5, markersize=7.5, label="4×12-Bit Multi-Probe Band Index (100% hit)")

    for i in range(len(ns)):
        ax.text(xn[i], exh[i] * 1.20, f"{exh[i]:.3f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b45309")
        if i == 0:
            ax.text(xn[i], band[i] * 0.72, f"{band[i]:.3f} ms", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#0f766e")
        else:
            ax.text(xn[i], band[i] * 1.28, f"{band[i]:.3f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f766e")

    ax.set_yscale("log")
    ax.set_ylim(0.004, 5.2)
    ax.set_xticks(xn)
    ax.set_xticklabels(n_lbls)
    ax.set_xlabel("Indexed Semantic DDR5 Entries (30.5 MiB SimHash @ 1M)")
    ax.set_ylabel("Median Query Latency (ms, log scale, ↓ faster)")
    ax.set_title("D. CarbonBrain v4 Numba DDR5 Scaling & Gate 5C Forensic Check")
    ax.grid(True, which="both", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    ax.text(
        0.34, 0.05,
        "Forensic Catch on v4 Prose Drift:\n"
        "• trotter_6x1 (4-bit): 41.7% 1st-byte (+30%), 0.169 ms/q\n"
        "• 1M-entry band index: 0.049 ms/q (20,400 q/s)\n"
        "• Prose drift vs v3: +0.0058–+0.0070 (slightly > 0.005)\n"
        "  → Fix: raise cos_thresh p99 → p99.5!",
        transform=ax.transAxes,
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", fc="#fffbeb", ec="#d97706", lw=0.9),
    )

    fig.suptitle(
        "Independent Hostile-Referee Audit of Local PC Silicon Commit 7d190cb (TrotterSpinor 28M + CarbonBrain v4)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.96])

    out_path = os.path.join(_FIG_DIR, "round5_audit_7d190cb_28m.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
