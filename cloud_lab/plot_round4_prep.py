"""
Round 4 Co-Planning Publication Figure Generator (`cloud_lab/figures/round4_coplanning_filters.png`).

Reads strictly from:
  - `cloud_lab/results/round4/audit_12m_smoothquant_fp8.json`
  - `cloud_lab/results/round4/exp10_summary.json`

Produces a clean 3-panel publication figure (17 x 5.8 in, 180 dpi):
  - Panel A: 12.00M Hostile-Referee Quantization Matrix (FP32, SM8.9 FP8, PT-W4A4, PC/PTk-W4A4,
             Group-64/PTk-W4A4, Best Calibrated SmoothQuant+PC/PTk) across all 4 Sprint 3 models.
  - Panel B: Exp 10C 160K Byte-LM Pareto Frontier (4x OOD BPB & PC/PTk-W4A4 vs. Projected RTX 4060 tok/s).
  - Panel C: Exp 10A/10B Algorithmic Capability Phase Transitions (S_3 Non-Abelian & 4-Query MQAR).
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
_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round4")
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
_ARTIFACT_DIR = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/"
    "jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"
)


def main():
    os.makedirs(_FIG_DIR, exist_ok=True)
    with open(os.path.join(_RES_DIR, "audit_12m_smoothquant_fp8.json"), "r", encoding="utf-8") as f:
        sq_data = json.load(f)["results"]
    with open(os.path.join(_RES_DIR, "exp10_summary.json"), "r", encoding="utf-8") as f:
        exp10 = json.load(f)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.9), dpi=180)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PANEL A: 12.00M Hostile-Referee Quantization Matrix
    # =========================================================================
    ax = axes[0]
    m_keys = ["alibi_gpt_stacked", "flat_deltanet_stacked", "su2_ewald_v2", "su2_hybrid_v2"]
    m_labels = ["ALiBi-GPT\n(Flat)", "Flat-DeltaNet\n(Flat)", "SU(2) Ewald\n(Sphere)", "SU(2) Hybrid\n(Sphere)"]
    m_colors = ["#6C7A89", "#D9534F", "#2E86AB", "#1B998B"]

    mode_specs = [
        ("FP32", lambda r: r["fp32"]),
        ("SM8.9\nFP8", lambda r: r["modes"]["fp8_e4m3"]["bpb"]),
        ("Zero-Cal\nPT-W4", lambda r: r["modes"]["per_tensor_w4a4"]["bpb"]),
        ("Zero-Cal\nPC/PTk", lambda r: r["modes"]["per_ch_w4_per_tok_a4"]["bpb"]),
        ("Zero-Cal\nG64/PTk", lambda r: r["modes"]["group64_w4_per_tok_a4"]["bpb"]),
        ("Best SQ\n+PC/PTk", lambda r: min(
            r["modes"]["sq_a05_per_ch_w4_per_tok_a4"]["bpb"],
            r["modes"]["sq_a075_per_ch_w4_per_tok_a4"]["bpb"],
        )),
    ]

    x = np.arange(len(mode_specs))
    w = 0.19
    y_cap = 2.48

    for i, (mk, ml, col) in enumerate(zip(m_keys, m_labels, m_colors)):
        vals = [fn(sq_data[mk]) for _, fn in mode_specs]
        clipped = [min(v, y_cap) for v in vals]
        bars = ax.bar(x + (i - 1.5) * w, clipped, width=w * 0.92, color=col, label=ml, edgecolor="#222222", linewidth=0.5)
        for j, (b, v) in enumerate(zip(bars, vals)):
            if v > y_cap:
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    y_cap - 0.03,
                    f"{v:.2f}↑",
                    ha="center", va="top", fontsize=7.0, fontweight="bold", color="white", rotation=90,
                )
            elif j in (0, 2, 3, 4, 5) and mk in ("flat_deltanet_stacked", "su2_hybrid_v2"):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.015,
                    f"{v:.3f}",
                    ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=col, rotation=90,
                )

    pt_hyb = sq_data["su2_hybrid_v2"]["modes"]["per_tensor_w4a4"]["bpb"]
    ax.axhline(pt_hyb, color="#1B998B", linestyle="--", linewidth=1.3, alpha=0.85)
    ax.annotate(
        f"Zero-Cal PT-W4 SU(2) Hybrid ({pt_hyb:.3f})\nbeats best calibrated SmoothQuant Flat!",
        xy=(4.35, pt_hyb), xytext=(3.85, 2.13),
        ha="center", va="center", fontsize=7.5, fontweight="bold", color="#116B60",
        arrowprops=dict(arrowstyle="->", color="#1B998B", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F8F5", edgecolor="#1B998B", alpha=0.95),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in mode_specs], fontsize=8.3)
    ax.set_ylim(1.60, y_cap + 0.08)
    ax.set_ylabel("Held-Out BPB (Lower is Better)")
    ax.set_title("A. Track 4A Hostile Audit: 12.00M Checkpoints\n(Zero-Cal PT-W4 SU(2) Beats Best SmoothQuant Flat)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.5, ncol=2, framealpha=0.92)

    # =========================================================================
    # PANEL B: Exp 10C 160K Byte-LM Pareto Frontier vs RTX 4060 Speed
    # =========================================================================
    ax = axes[1]
    bm = exp10["bytelm_160k"]
    sched_order = ["ewald_100", "fast_75_25_0", "fast_75_19_6", "fast_50_25_25", "full_hybrid_v2"]
    sched_short = {
        "ewald_100": "100/0/0\nEwald",
        "fast_75_25_0": "75/25/0\nFast-Delta",
        "fast_75_19_6": "75/18.75/6.25\nFast-Hybrid",
        "fast_50_25_25": "50/25/25\nBalanced",
        "full_hybrid_v2": "0/25/100\nFull Hybrid v2",
    }
    sched_cols = {
        "ewald_100": "#2E86AB",
        "fast_75_25_0": "#E67E22",
        "fast_75_19_6": "#1B998B",
        "fast_50_25_25": "#8E44AD",
        "full_hybrid_v2": "#34495E",
    }

    xs_eager = [bm[s]["sm89_projection"]["rtx4060_12m_eager_ktoks"] for s in sched_order if s in bm]
    ys_4x = [bm[s]["bpb_4x"] for s in sched_order if s in bm]
    ys_1x_pc = [bm[s]["pc_ptk_w4a4_1x"] for s in sched_order if s in bm]
    present = [s for s in sched_order if s in bm]

    order_idx = np.argsort(xs_eager)
    ax.plot(
        [xs_eager[i] for i in order_idx],
        [ys_4x[i] for i in order_idx],
        color="#2C3E50", linestyle="-", linewidth=1.4, alpha=0.55, zorder=2, label="4× OOD FP32 BPB (T=512)",
    )
    ax.plot(
        [xs_eager[i] for i in order_idx],
        [ys_1x_pc[i] for i in order_idx],
        color="#1B998B", linestyle=":", linewidth=1.3, alpha=0.65, zorder=2, label="1× PC/PTk W4A4 BPB",
    )

    offsets = {
        "ewald_100": (-16, -42),
        "fast_75_25_0": (22, -38),
        "fast_75_19_6": (-64, 18),
        "fast_50_25_25": (30, -34),
        "full_hybrid_v2": (58, -4),
    }

    for s in present:
        xe = bm[s]["sm89_projection"]["rtx4060_12m_eager_ktoks"]
        xt = bm[s]["sm89_projection"]["rtx4060_12m_triton_est_ktoks"]
        y4 = bm[s]["bpb_4x"]
        ypc = bm[s]["pc_ptk_w4a4_1x"]
        col = sched_cols[s]
        ax.scatter([xe], [y4], s=95, color=col, edgecolor="#111111", linewidth=0.9, zorder=4)
        ax.scatter([xe], [ypc], s=55, marker="D", color=col, alpha=0.75, edgecolor="#111111", linewidth=0.6, zorder=3)
        dx, dy = offsets.get(s, (0, 10))
        ax.annotate(
            f"{sched_short[s]}\n({y4:.3f} | ~{xt:.0f}k Tri)",
            xy=(xe, y4), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.2, fontweight="bold", color=col, ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9, alpha=0.75),
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=col, alpha=0.92),
        )

    ax.set_xlabel("Projected RTX 4060 12M Eager Speed (k tok/s)\n[Annotated with Est. Triton-Fused k tok/s]")
    ax.set_ylabel("160K Byte-LM Val BPB (Lower is Better)")
    ax.set_title("B. Track 4B Fast-Hybrid Pareto Frontier\n(160K Byte-LM, 0.19% Param Spread, Upgrades A+B)")
    ax.set_xlim(21, 61)
    ymin = min(ys_4x + ys_1x_pc) - 0.045
    ymax = max(ys_4x + ys_1x_pc) + 0.055
    ax.set_ylim(ymin, ymax)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

    # =========================================================================
    # PANEL C: Algorithmic Phase Transitions (S_3 Non-Abelian & 4-Query MQAR)
    # =========================================================================
    ax = axes[2]
    s3 = exp10["s3_group"]
    mq = exp10["mqar_4q"]
    x3 = np.arange(len(sched_order))
    bw = 0.19

    s3_1x = [s3[s]["acc_1x"] * 100.0 for s in sched_order]
    s3_4x = [s3[s]["acc_4x"] * 100.0 for s in sched_order]
    mq_1x = [mq[s]["acc_1x"] * 100.0 for s in sched_order]
    mq_4x = [mq[s]["acc_4x"] * 100.0 for s in sched_order]

    b1 = ax.bar(x3 - 1.5 * bw, s3_1x, width=bw * 0.92, color="#1B998B", edgecolor="#222", lw=0.5, label="S₃ 1× (L=16)")
    b2 = ax.bar(x3 - 0.5 * bw, s3_4x, width=bw * 0.92, color="#76D7C4", edgecolor="#222", lw=0.5, label="S₃ 4× OOD (L=64)")
    b3 = ax.bar(x3 + 0.5 * bw, mq_1x, width=bw * 0.92, color="#E67E22", edgecolor="#222", lw=0.5, label="MQAR 1× (L=24)")
    b4 = ax.bar(x3 + 1.5 * bw, mq_4x, width=bw * 0.92, color="#F5B041", edgecolor="#222", lw=0.5, label="MQAR 4× OOD (L=96)")

    for bars, col in [(b1, "#0E6251"), (b2, "#148F77"), (b3, "#A04000"), (b4, "#B9770E")]:
        for b in bars:
            h = b.get_height()
            if h >= 18:
                ax.text(
                    b.get_x() + b.get_width() / 2.0, h + 1.2, f"{h:.0f}",
                    ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col,
                )

    ax.annotate(
        "Phase transition\nat 6.25% Gauge\n(1 head: 53→99%!)",
        xy=(2 - 1.5 * bw, 99.1), xytext=(0.45, 79),
        fontsize=7.3, fontweight="bold", color="#0E6251",
        arrowprops=dict(arrowstyle="->", color="#0E6251", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F8F5", edgecolor="#1B998B", alpha=0.94),
    )
    ax.annotate(
        "Ewald shortcut kills\n4× MQAR (n_ewald>0);\n0% Ewald holds 78%!",
        xy=(4 + 1.5 * bw, 77.5), xytext=(2.25, 36),
        fontsize=7.1, fontweight="bold", color="#A04000",
        arrowprops=dict(arrowstyle="->", color="#A04000", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF5E7", edgecolor="#E67E22", alpha=0.94),
    )

    ax.set_xticks(x3)
    ax.set_xticklabels([sched_short[s] for s in sched_order], fontsize=7.6)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Held-Out Accuracy (%)")
    ax.set_title("C. Exp 10A/B Algorithmic Trade-Offs (46K)\n(Non-Abelian S₃ vs. 4-Query MQAR OOD)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.2, ncol=2, framealpha=0.92)

    fig.suptitle(
        "Round 4 Co-Planning Cloud Filters: Track 4A Hostile Quantization Audit (12.00M) & Track 4B Fast-Hybrid Head Schedule (Exp 10)",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_png = os.path.join(_FIG_DIR, "round4_coplanning_filters.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    if os.path.isdir(_ARTIFACT_DIR):
        shutil.copy2(out_png, os.path.join(_ARTIFACT_DIR, "round4_coplanning_filters.png"))
    print(f"[SAVED] {out_png}")


if __name__ == "__main__":
    main()
