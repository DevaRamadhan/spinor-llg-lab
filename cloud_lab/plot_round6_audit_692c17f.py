"""
Plot Independent Hostile-Referee Audit of Local PC `692c17f` (`32.00M` `V=8,192` Tied BPE
Track 6A + Track 6B Live Tool-Agent + Forensic OOV & Dynamic-Range Microscopes).

Outputs:
  cloud_lab/figures/round6_audit_692c17f_32m.png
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
_AUD_PATH = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round6", "audit_round6_bpe32m.json")
_T6A_PATH = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "track6a", "track6a_bpe32m_summary.json")
_T6B_B_PATH = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "track6b", "track6b_regime_b_2m_entity_summary.json")
_T6B_A_PATH = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "track6b", "track6b_live_agent_32m_summary.json")
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
os.makedirs(_FIG_DIR, exist_ok=True)


def main():
    with open(_AUD_PATH, "r", encoding="utf-8") as f:
        aud = json.load(f)
    with open(_T6A_PATH, "r", encoding="utf-8") as f:
        t6a = json.load(f)["models"]
    with open(_T6B_B_PATH, "r", encoding="utf-8") as f:
        t6b_b = json.load(f)["models"]
    with open(_T6B_A_PATH, "r", encoding="utf-8") as f:
        t6b_a = json.load(f)["models"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.1,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.4), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # =========================================================================
    # Panel A: Track 6A 32.00M V=8,192 BPE Real SM 8.9 BPB (BF16 / PC-W4 / PT-W4 / Full-PT)
    # =========================================================================
    ax = axes[0, 0]
    m_keys = ["trotter_4x1_bpe_32m", "trotter_6x1_bpe_32m", "alibi_gpt_bpe_32m", "flat_deltanet_bpe_32m"]
    m_lbls = [
        "Trotter 4×1\n(165 KB | 97.2k/s)",
        "Trotter 6×1\n(207 KB | 85.1k/s)",
        "ALiBi-GPT\n(36 MB KV | 41.5k/s)",
        "Flat-DeltaNet\n(1.18 MB | 43.6k/s)",
    ]
    x = np.arange(len(m_keys))
    w = 0.20

    bf16 = [t6a[k]["bf16_2x_1024"]["bpb"] for k in m_keys]
    t5e_pc = [t6a[k]["sm89_and_sq_2x_1024"]["sm89_t5e_bf16_pc_ptk_w4a4"]["bpb"] for k in m_keys]
    t5e_pt = [t6a[k]["sm89_and_sq_2x_1024"]["sm89_t5e_bf16_pt_w4a4"]["bpb"] for k in m_keys]
    full_pt = [t6a[k]["sm89_and_sq_2x_1024"]["sm89_full_pt_w4a4"]["bpb"] for k in m_keys]

    b1 = ax.bar(x - 1.5 * w, bf16, w, label="BF16 Clean (2×=1024)", color="#1e293b", edgecolor="white")
    b2 = ax.bar(x - 0.5 * w, t5e_pc, w, label="T5E SM89 PC/PTk-W4A4", color="#0f766e", edgecolor="white")
    b3 = ax.bar(x + 0.5 * w, t5e_pt, w, label="T5E SM89 1-Scalar PT-W4", color="#f59e0b", edgecolor="white")
    b4 = ax.bar(x + 1.5 * w, full_pt, w, label="Full SM89 1-Scalar PT-W4", color="#dc2626", edgecolor="white")

    for bars in (b1, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.2f}",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0f172a",
            )

    ax.set_ylim(1.18, 2.34)
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.1)
    ax.set_ylabel("WT-103 Byte-Equiv. BPB at 2×=1024 (↓ better)")
    ax.set_title("A. Track 6A: 32.00M V=8,192 BPE SM 8.9 Quantization & Speed")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.8, ncol=2, framealpha=0.95)
    ax.annotate(
        "Trotter 4×1 beats BOTH flat models in\nT5E-PT-W4 (1.49 vs 1.51/1.99) & Full-PT-W4\n(1.51 vs 1.58/2.08) at 2.34× ALiBi speed!\n(BF16 gap 1.48 vs 1.31 -> Round 7 τ_out)",
        xy=(0 + 0.5 * w, t5e_pt[0] + 0.04),
        xytext=(0.18, 1.84),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.30", fc="#f0fdfa", ec="#0f766e", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.1, connectionstyle="arc3,rad=0.14"),
    )

    # =========================================================================
    # Panel B: Cloud CPU Independent Activation Geometry + Readout Dynamic Range
    # =========================================================================
    ax = axes[0, 1]
    g_lbls = [
        "Trotter 4×1\n(Track 6A CPU)",
        "Trotter 6×1\n(Track 6A CPU)",
        "Trotter 4×1\n(Agent CPU)",
        "ALiBi-GPT\n(Agent CPU)",
        "Flat-DeltaNet\n(Agent GPU)",
    ]
    aud_m = aud["models"]
    s_act = [
        aud_m["trotter_4x1_bpe_32m"]["activation_geometry"]["peak_s_act"],
        aud_m["trotter_6x1_bpe_32m"]["activation_geometry"]["peak_s_act"],
        aud_m["trotter_4x1_bpe_32m_agent"]["activation_geometry"]["peak_s_act"],
        aud_m["alibi_gpt_bpe_32m_agent"]["activation_geometry"]["peak_s_act"],
        t6b_a["flat_deltanet_bpe_32m"]["physics_audit"]["peak_linear_s_act"],
    ]
    s_res = [
        aud_m["trotter_4x1_bpe_32m"]["activation_geometry"]["peak_s_resid"],
        aud_m["trotter_6x1_bpe_32m"]["activation_geometry"]["peak_s_resid"],
        aud_m["trotter_4x1_bpe_32m_agent"]["activation_geometry"]["peak_s_resid"],
        aud_m["alibi_gpt_bpe_32m_agent"]["activation_geometry"]["peak_s_resid"],
        t6b_a["flat_deltanet_bpe_32m"]["physics_audit"]["peak_s_resid"],
    ]
    k4 = [
        aud_m["trotter_4x1_bpe_32m"]["activation_geometry"]["peak_kappa4"],
        aud_m["trotter_6x1_bpe_32m"]["activation_geometry"]["peak_kappa4"],
        aud_m["trotter_4x1_bpe_32m_agent"]["activation_geometry"]["peak_kappa4"],
        aud_m["alibi_gpt_bpe_32m_agent"]["activation_geometry"]["peak_kappa4"],
        t6b_a["flat_deltanet_bpe_32m"]["physics_audit"]["peak_kappa4"],
    ]
    xg = np.arange(len(g_lbls))
    wg = 0.25

    gb1 = ax.bar(xg - wg, s_act, wg, label="Peak S_act (max/RMS)", color="#dc2626", edgecolor="white")
    gb2 = ax.bar(xg, s_res, wg, label="Peak S_resid (SQ lower bound)", color="#0284c7", edgecolor="white")
    gb3 = ax.bar(xg + wg, k4, wg, label="Peak Excess Kurtosis κ₄", color="#7c3aed", edgecolor="white")

    for bar in gb1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    for bar in gb3:
        h = bar.get_height()
        lbl = f"+{h:.1f}" if h < 50 else f"+{h:.0f}"
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, lbl, ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax.set_yscale("log")
    ax.set_ylim(1.0, 2600)
    ax.set_xticks(xg)
    ax.set_xticklabels(g_lbls, fontsize=8.0)
    ax.set_ylabel("Activation Outlier Metric (log scale, ↓ cleaner)")
    ax.set_title("B. Independent CPU Outlier Audit & Readout Dynamic Range")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.95)
    ax.text(
        0.02, 0.56,
        "Forensic Diagnosis #1 (V=8,192 Readout):\n"
        "• Trotter ||s||₂ = 16.97 (rms=0.58 fixed)\n"
        "• ALiBi   ||h||₂ = 36.19 (rms=1.31 γ=1.37)\n"
        "• Max dot envelope: 22.5 vs 36.8 (-39%)\n"
        "• Forced 2.5× wider ||E|| std (0.41 vs 0.16)\n"
        "→ Round 7 Fix: 1-param τ_out (init √3)!",
        transform=ax.transAxes,
        fontsize=7.6,
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec="#d97706", lw=0.9),
    )

    # =========================================================================
    # Panel C: Track 6B Regime B (2.06M-Entity Live Tool-Agent + 1M DDR5)
    # =========================================================================
    ax = axes[1, 0]
    rb_keys = ["trotter_4x1_bpe_32m", "trotter_6x1_bpe_32m", "alibi_gpt_bpe_32m", "flat_deltanet_bpe_32m"]
    rb_lbls = ["Trotter 4×1\n(16×12)", "Trotter 6×1\n(16×12)", "ALiBi-GPT\n(36 MB KV)", "Flat-DeltaNet\n(64×64)"]
    xr = np.arange(len(rb_keys))
    wr = 0.20

    r_bf2 = [100.0 * t6b_b[k]["live_bf16_2x_ood"]["all_acc"] for k in rb_keys]
    r_pt2 = [100.0 * t6b_b[k]["live_sm89_t5e_pt_w4a4_2x"]["all_acc"] for k in rb_keys]
    r_pc2 = [100.0 * t6b_b[k]["live_sm89_t5e_pc_ptk_w4a4_2x"]["all_acc"] for k in rb_keys]
    r_pt4 = [100.0 * t6b_b[k]["live_sm89_t5e_pt_w4a4_4x"]["all_acc"] for k in rb_keys]

    c1 = ax.bar(xr - 1.5 * wr, r_bf2, wr, label="BF16 (2× OOD)", color="#1e293b", edgecolor="white")
    c2 = ax.bar(xr - 0.5 * wr, r_pc2, wr, label="T5E PC/PTk-W4 (2× OOD)", color="#0f766e", edgecolor="white")
    c3 = ax.bar(xr + 0.5 * wr, r_pt2, wr, label="T5E 1-Scalar PT-W4 (2× OOD)", color="#f59e0b", edgecolor="white")
    c4 = ax.bar(xr + 1.5 * wr, r_pt4, wr, label="T5E 1-Scalar PT-W4 (4× OOD)", color="#ea580c", edgecolor="white")

    for bars in (c1, c3, c4):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%",
                ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0f172a",
            )

    ax.set_ylim(0, 138)
    ax.set_xticks(xr)
    ax.set_xticklabels(rb_lbls, fontsize=8.3)
    ax.set_ylabel("Closed-Loop Live Tool-Agent Accuracy (%)")
    ax.set_title("C. Track 6B Regime B (2.06M Entities + 1M DDR5): 4-Bit Victory")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.5, ncol=2, framealpha=0.95)
    ax.annotate(
        "1-Scalar PT-W4 Collapse on Flat Models:\nTrotter 4×1: 93.8% (2×) / 46.9% (4×)\nALiBi-GPT:   35.2% (2×) / 21.1% (4×)\nDeltaNet:     0.8% (2×) /  0.8% (4×)",
        xy=(3 + 0.5 * wr, r_pt2[3] + 5.5),
        xytext=(2.05, 109),
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.28", fc="#fef2f2", ec="#dc2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.1, relpos=(0.82, 0.0), connectionstyle="arc3,rad=-0.05"),
    )

    # =========================================================================
    # Panel D: Cloud CPU Forensic Microscope #2 — Regime A Zero-Shot OOV Copy
    # =========================================================================
    ax = axes[1, 1]
    t_oov = aud_m["trotter_4x1_bpe_32m_agent"]["oov_copy_microscope"]
    a_oov = aud_m["alibi_gpt_bpe_32m_agent"]["oov_copy_microscope"]

    cats = [
        "Regime B\nIn-Vocab\nWord Top-1",
        "Regime A\nOOV Raw\nWord Top-1",
        "Regime A\nOOV Zero-Bias\n(Counterfactual)",
        "Regime A\nOOV Unit-Cos\n(Counterfactual)",
        "Regime A\nRandom 3-Digit\nID Exact",
    ]
    t_vals = [
        100.0 * t_oov["regime_b_in_vocab"]["word_raw_top1"],
        100.0 * t_oov["regime_a_oov_zero_shot"]["word_raw_top1"],
        100.0 * t_oov["regime_a_oov_zero_shot"]["word_nobias_top1"],
        100.0 * t_oov["regime_a_oov_zero_shot"]["word_cosine_top1"],
        100.0 * t_oov["regime_a_oov_zero_shot"]["digits_exact_acc"],
    ]
    a_vals = [
        100.0 * a_oov["regime_b_in_vocab"]["word_raw_top1"],
        100.0 * a_oov["regime_a_oov_zero_shot"]["word_raw_top1"],
        100.0 * a_oov["regime_a_oov_zero_shot"]["word_nobias_top1"],
        100.0 * a_oov["regime_a_oov_zero_shot"]["word_cosine_top1"],
        100.0 * a_oov["regime_a_oov_zero_shot"]["digits_exact_acc"],
    ]

    xo = np.arange(len(cats))
    wo = 0.34
    d1 = ax.bar(xo - wo / 2, t_vals, wo, label="Trotter 4×1 Agent (d_k=16, d_v=12)", color="#0f766e", edgecolor="white")
    d2 = ax.bar(xo + wo / 2, a_vals, wo, label="ALiBi-GPT Agent (d_k=64, full KV)", color="#475569", edgecolor="white")

    for bars in (d1, d2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f172a",
            )

    ax.set_ylim(0, 126)
    ax.set_xticks(xo)
    ax.set_xticklabels(cats, fontsize=7.9)
    ax.set_ylabel("First-Call <CALL_SEARCH> Copy Accuracy (%)")
    ax.set_title("D. Cloud CPU Forensic OOV Microscope: Body Bottleneck Proven")
    ax.grid(axis="y")
    ax.legend(loc="upper center", fontsize=7.8, ncol=2, framealpha=0.95)
    ax.text(
        0.24, 0.85,
        "Smoking Gun (NOT Readout Skew!):\n"
        "• Zero-bias & unit-cos change OOV by 0.0%!\n"
        "• Semantic projection to train_prefixes (78%):\n"
        "   'Tropical' → 'Hurricane' (r=18)\n"
        "   'George'   → 'John'      (r=16)\n"
        "   'Star'     → 'Game'      (r=23)\n"
        "• Block 3: ext_sp=-0.46, effRank(E) 131→88\n"
        "→ Round 7: g=16 (64×48, 0 extra qkv params!)",
        transform=ax.transAxes,
        fontsize=7.3,
        va="top",
        bbox=dict(boxstyle="round,pad=0.32", fc="#eff6ff", ec="#2563eb", lw=0.9),
    )

    fig.suptitle(
        "Independent Hostile-Referee CPU Audit of Local PC Silicon Commit 692c17f (32.00M V=8,192 Tied BPE + 12/12 Receipts VALID)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.962])

    out_png = os.path.join(_FIG_DIR, "round6_audit_692c17f_32m.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved audit figure -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
