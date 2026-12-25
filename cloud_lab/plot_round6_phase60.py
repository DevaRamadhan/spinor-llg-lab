"""
Plot Round 6 Phase 6.0 (Exp 18A Hard 4-6 Hop Tool Agent + Exp 18B CarbonBrain v4.1 <ERR_EMPTY> Router) 2x2 figure.

Outputs:
  cloud_lab/figures/round6_phase60_hard_tool_agent.png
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
_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round6")
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
os.makedirs(_FIG_DIR, exist_ok=True)


def main():
    with open(os.path.join(_RES_DIR, "exp18a_summary.json"), "r", encoding="utf-8") as f:
        d18a = json.load(f)
    with open(os.path.join(_RES_DIR, "exp18b_summary.json"), "r", encoding="utf-8") as f:
        d18b = json.load(f)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    c_4x1 = "#0f766e"     # deep teal
    c_6x1 = "#0284c7"     # ocean blue
    c_dn = "#d97706"      # amber
    c_gpt = "#dc2626"     # crimson
    c_ctrl = "#7f1d1d"    # dark maroon

    # =========================================================================
    # Panel A: Exp 18A Hard 4-6 Hop + <ERR_EMPTY> Live FP32 Agent Shootout
    # =========================================================================
    ax = axes[0, 0]
    cats_a = [
        "1× Noise\n(All 100)",
        "2× OOD\n(All 100)",
        "4× OOD\n(All 100)",
        "4× OOD\n(5-Hop Calc)",
        "4× OOD\n(6-Hop+Retry)",
    ]
    xa = np.arange(len(cats_a))
    w = 0.195

    def _get_a(mk):
        m = d18a["models"][mk]
        return [
            m["live_fp32_1x"]["all_acc"] * 100,
            m["live_fp32_2x_ood"]["all_acc"] * 100,
            m["live_fp32_4x_ood"]["all_acc"] * 100,
            m["live_fp32_4x_ood"]["chain_calc_5hop_acc"] * 100,
            m["live_fp32_4x_ood"]["expr3_retry_6hop_acc"] * 100,
        ]

    v4x1 = _get_a("su2_4x1_trotter")
    v6x1 = _get_a("su2_6x1_trotter")
    vdn = _get_a("flat_deltanet_4x1")
    vgpt = _get_a("alibi_gpt_4x1")
    vgpt_1400 = [100.0, 95.0, 47.0, 0.0, 10.0]

    b1 = ax.bar(xa - 1.5 * w, v4x1, w, label="TrotterSpinor 4×1 (O(1), 0 KV, 0 LN)", color=c_4x1, edgecolor="white", linewidth=0.5)
    b2 = ax.bar(xa - 0.5 * w, v6x1, w, label="TrotterSpinor 6×1 (O(1), 0 KV, 0 LN)", color=c_6x1, edgecolor="white", linewidth=0.5)
    b3 = ax.bar(xa + 0.5 * w, vdn, w, label="Flat-DeltaNet 4×1 (O(1) + RMSNorm)", color=c_dn, edgecolor="white", linewidth=0.5)
    b4 = ax.bar(xa + 1.5 * w, vgpt, w, label="ALiBi-GPT 4×1 (Full O(T) KV, 560 st)", color=c_gpt, edgecolor="white", linewidth=0.5)
    ax.scatter(xa + 1.5 * w, vgpt_1400, marker="D", s=40, color=c_ctrl, zorder=5,
               label="ALiBi-GPT Hostile Control (2.5× = 1400 st)")

    for bi, bars in enumerate((b1, b2, b3, b4)):
        for ji, bar in enumerate(bars):
            h = bar.get_height()
            lbl = "100" if h >= 99.9 else f"{h:.0f}"
            if bi == 3 and ji == 2:
                # Place 43 neatly inside red bar so diamond at 47 has crisp separation
                ax.text(bar.get_x() + bar.get_width() / 2, h - 5.5, lbl,
                        ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, lbl,
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0f172a")

    ax.annotate("0% 5-hop & 10% 6-hop\neven @ 1400 steps!",
                xy=(3 + 1.5 * w + 0.03, 1.5), xytext=(2.82, 27.5),
                fontsize=7.2, color=c_ctrl, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#fff1f2", ec="#be123c", lw=0.8),
                arrowprops=dict(arrowstyle="->", color=c_ctrl, lw=0.9, connectionstyle="arc3,rad=-0.22"))

    ax.set_ylim(0, 125)
    ax.set_xticks(xa)
    ax.set_xticklabels(cats_a, fontsize=8.4)
    ax.set_ylabel("Live Closed-Loop End-to-End Success (%)")
    ax.set_title("A. Exp 18A: Hard 4–6 Hop + <ERR_EMPTY> Live Agent (160K, FP32)")
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=7.2, ncol=2, framealpha=0.95, columnspacing=0.8)

    # =========================================================================
    # Panel B: Exp 18A Zero-Cal Linear 4-Bit Survival & Activation Geometry
    # =========================================================================
    ax = axes[0, 1]
    cats_b = ["PT-W4A4\n(1× Noise)", "PT-W4A4\n(2× OOD)", "PC/PTk-W4A4\n(1× Noise)", "PC/PTk-W4A4\n(2× OOD)"]
    xb = np.arange(len(cats_b))

    def _get_b(mk):
        m = d18a["models"][mk]
        return [
            m["live_pt_w4a4_1x"]["all_acc"] * 100,
            m["live_pt_w4a4_2x"]["all_acc"] * 100,
            m["live_pc_ptk_w4a4_1x"]["all_acc"] * 100,
            m["live_pc_ptk_w4a4_2x"]["all_acc"] * 100,
        ]

    qb1 = ax.bar(xb - 1.5 * w, _get_b("su2_4x1_trotter"), w, label="Trotter 4×1 (S=6.0, κ₄=+2.9)", color=c_4x1, edgecolor="white", linewidth=0.5)
    qb2 = ax.bar(xb - 0.5 * w, _get_b("su2_6x1_trotter"), w, label="Trotter 6×1 (S=6.8, κ₄=+3.0)", color=c_6x1, edgecolor="white", linewidth=0.5)
    qb3 = ax.bar(xb + 0.5 * w, _get_b("flat_deltanet_4x1"), w, label="Flat-DeltaNet (S=29.8, κ₄=+198)", color=c_dn, edgecolor="white", linewidth=0.5)
    qb4 = ax.bar(xb + 1.5 * w, _get_b("alibi_gpt_4x1"), w, label="ALiBi-GPT (S=30.7, κ₄=+109)", color=c_gpt, edgecolor="white", linewidth=0.5)
    ax.scatter(xb + 1.5 * w, [90.0, 78.0, 100.0, 95.0], marker="D", s=40, color=c_ctrl, zorder=5,
               label="ALiBi-GPT @ 1400 st (κ₄=+69.6)")

    for bars in (qb1, qb2, qb3, qb4):
        for bar in bars:
            h = bar.get_height()
            lbl = "100" if h >= 99.9 else f"{h:.0f}"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, lbl,
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0f172a")

    ax.set_ylim(0, 122)
    ax.set_xticks(xb)
    ax.set_xticklabels(cats_b, fontsize=8.5)
    ax.set_ylabel("Live Zero-Cal 4-Bit Agent Success (%)")
    ax.set_title("B. Exp 18A: Zero-Cal 4-Bit Live Closed-Loop Tool Execution")
    ax.grid(axis="y")
    ax.legend(loc="lower right", fontsize=7.4, framealpha=0.95)

    # =========================================================================
    # Panel C: Exp 18B CarbonBrain v4.0 vs v4.1 Entity-Guard on Real 28M (4-Bit!)
    # =========================================================================
    ax = axes[1, 0]
    w4_res = d18b["precisions"]["linear_pc_ptk_w4a4"]
    cfgs = [
        ("v4.0 Raw\n(p99)", w4_res["v40_raw_cosine"]["p99"]),
        ("v4.0 Raw\n(p99.5)", w4_res["v40_raw_cosine"]["p99.5"]),
        ("v4.1 Guard\n(p99)", w4_res["v41_entity_verified"]["p99"]),
        ("v4.1 Guard\n(p99.5)", w4_res["v41_entity_verified"]["p99.5"]),
        ("v4.1 Guard\n(p99.7)", w4_res["v41_entity_verified"]["p99.7"]),
    ]
    xc = np.arange(len(cfgs))
    wc = 0.20

    m_p1 = [c[1]["para_1st_top1_pct"] for c in cfgs]
    m_in = [c[1]["inkb_search_trigger_pct"] for c in cfgs]
    m_tnr = [c[1]["ookb_err_empty_tnr_pct"] for c in cfgs]
    m_f1 = [c[1]["router_balanced_f1"] * 100.0 for c in cfgs]

    cb1 = ax.bar(xc - 1.5 * wc, m_p1, wc, label="Paraphrase 1st-Byte Recall (%)", color="#0284c7", edgecolor="white", linewidth=0.5)
    cb2 = ax.bar(xc - 0.5 * wc, m_in, wc, label="In-KB <CALL_SEARCH> Hit (%)", color="#10b981", edgecolor="white", linewidth=0.5)
    cb3 = ax.bar(xc + 0.5 * wc, m_tnr, wc, label="Out-of-KB <ERR_EMPTY> TNR (%)", color="#7c3aed", edgecolor="white", linewidth=0.5)
    cb4 = ax.bar(xc + 1.5 * wc, m_f1, wc, label="Balanced Router F1 (×100)", color="#0f172a", edgecolor="white", linewidth=0.5)

    for bars in (cb1, cb3, cb4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0f172a")

    ax.annotate(
        "6.0× jump in <ERR_EMPTY> rejection\n(13.3% → 80.0%) & 3.3× Router F1\nwith 0.0% paraphrase recall loss!",
        xy=(2 + 0.5 * wc - 0.11, 79.0),
        xytext=(0.08, 87.5),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.30", fc="#f5f3ff", ec="#7c3aed", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.1, connectionstyle="arc3,rad=-0.10"),
    )

    ax.set_ylim(0, 118)
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in cfgs], fontsize=8.4)
    ax.set_ylabel("Percentage / Balanced F1×100 (↑ higher better)")
    ax.set_title("C. Exp 18B: CarbonBrain v4.0 vs v4.1 Guard (Real 28M trotter_6x1, 4-Bit)")
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.95)

    # =========================================================================
    # Panel D: Exp 18B Prose Drift vs Paraphrase BPB Gain Pareto (FP32 & 4-Bit)
    # =========================================================================
    ax = axes[1, 1]
    q_order = ["p98", "p99", "p99.5", "p99.7", "p99.9"]

    def _xy(prec_key, sys_key):
        sw = d18b["precisions"][prec_key][sys_key]
        xs = [sw[q]["prose_drift_vs_v3"] for q in q_order]
        ys = [-sw[q]["para_all_bpb_gain_vs_v3"] for q in q_order]
        return xs, ys

    x_40_w4, y_40_w4 = _xy("linear_pc_ptk_w4a4", "v40_raw_cosine")
    x_41_w4, y_41_w4 = _xy("linear_pc_ptk_w4a4", "v41_entity_verified")
    x_41_fp, y_41_fp = _xy("fp32", "v41_entity_verified")

    ax.plot(x_40_w4, y_40_w4, "--o", color=c_gpt, lw=2.0, markersize=6.5, label="v4.0 Raw Cosine (4-Bit, 13.3% <ERR_EMPTY>)")
    ax.plot(x_41_w4, y_41_w4, "-s", color=c_4x1, lw=2.4, markersize=7.0, label="v4.1 Entity-Guard (4-Bit, 80.0% <ERR_EMPTY>)")
    ax.plot(x_41_fp, y_41_fp, "-^", color=c_6x1, lw=2.1, markersize=6.8, label="v4.1 Entity-Guard (FP32, 80.0% <ERR_EMPTY>)")

    ax.axvline(0.005, color="#15803d", linestyle=":", lw=1.8, label="Gate 5C Strict Prose Drift Ceiling (≤ +0.005)")
    ax.axvspan(0.0, 0.005, color="#dcfce7", alpha=0.45)

    # Label key points on v4.1 4-bit curve with crisp non-overlapping coordinates
    lbl_pos = {
        1: (0.0205, 1.052, "p99\n(+0.0196)"),
        2: (0.0095, 0.905, "p99.5\n(+0.0045)"),
        3: (0.0095, 0.818, "p99.7\n(+0.0036)"),
    }
    for idx, (tx, ty, txt) in lbl_pos.items():
        ax.annotate(
            txt,
            xy=(x_41_w4[idx], y_41_w4[idx]),
            xytext=(tx, ty),
            fontsize=7.3, fontweight="bold", color="#0f766e",
            arrowprops=dict(arrowstyle="->", color="#0f766e", lw=0.85),
        )

    ax.set_xlim(-0.001, 0.042)
    ax.set_ylim(0.72, 1.22)
    ax.set_xlabel("Held-Out WikiText Prose Drift vs v3_exact (bpb, ↓ lower better)")
    ax.set_ylabel("Paraphrased Full-Answer BPB Reduction (-Δ bpb, ↑ better)")
    ax.set_title("D. Exp 18B: Prose-Drift vs Paraphrase Gain Pareto (v4.1 Clears ≤+0.005!)")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.95)

    fig.suptitle(
        "Round 6 Phase 6.0: Hard 4–6 Hop Tool-Agent Stress Suite (Exp 18A) & CarbonBrain v4.1 Entity-Verified <ERR_EMPTY> Router (Exp 18B)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.96])

    out_path = os.path.join(_FIG_DIR, "round6_phase60_hard_tool_agent.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
