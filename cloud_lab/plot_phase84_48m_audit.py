"""
Generate Phase 8.4 4-Panel Publication Audit Dashboard for Colab A100 `48.0M TrotterSpinor v2.2`:
  `cloud_lab/figures/phase84_48m_v22_audit.png`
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
_AUDIT_JSON = os.path.join(_REPO_ROOT, "cloud_lab", "results", "track8c_48m_v22_audit", "phase84_48m_v22_cpu_audit.json")
_OUT_PNG = os.path.join(_REPO_ROOT, "cloud_lab", "figures", "phase84_48m_v22_audit.png")
_ART_PNG = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/phase84_48m_v22_audit.png"


def main():
    with open(_AUDIT_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)

    os.makedirs(os.path.dirname(_OUT_PNG), exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16, 10.2), dpi=160)
    fig.suptitle(
        "Phase 8.4 Independent Pure-CPU Hostile Audit (strict=True): Colab A100 48.0M TrotterSpinor v2.2\n"
        "47,996,126 Params (91.6 MB FP16) | 429.9 KB O(1) Core State (0 KV) | 11.35 min @ 72.1k tok/s | max|‖s‖-1|=5.36e-7 | λ=-0.0638/L",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Multi-Domain Pure-CPU BPB + 4-Bit & Double-Hadamard Showdown
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    qt = d["multidomain_bpb_quant"]
    a2a = d["phase84_addendum"]["wiki_r6_exp23a_apples_to_apples"]

    dom_labels = ["WikiR6 (Exp23A\nZero-Shot!)", "English STEM\n(Held-Out)", "Python Code\n(Held-Out)", "Symbolic Math\n(Held-Out)"]
    fp32_v = [a2a["fp32"]["bpb"], qt["FP32"]["english_stem"], qt["FP32"]["python_code"], qt["FP32"]["symbolic_math"]]
    pc_had_v = [a2a["full_pc_ptk_w4_dh32"]["bpb"], qt["Full_PC_PTk_W4_DoubleHad32"]["english_stem"], qt["Full_PC_PTk_W4_DoubleHad32"]["python_code"], qt["Full_PC_PTk_W4_DoubleHad32"]["symbolic_math"]]
    pt_id_v = [a2a["full_pt_w4_id"]["bpb"], qt["Full_PT_W4_Identity"]["english_stem"], qt["Full_PT_W4_Identity"]["python_code"], qt["Full_PT_W4_Identity"]["symbolic_math"]]
    pt_had_v = [a2a["full_pt_w4_dh32"]["bpb"], qt["Full_PT_W4_DoubleHad32"]["english_stem"], qt["Full_PT_W4_DoubleHad32"]["python_code"], qt["Full_PT_W4_DoubleHad32"]["symbolic_math"]]

    x = np.arange(len(dom_labels))
    w = 0.19
    b1 = ax.bar(x - 1.5 * w, fp32_v, w, label="FP32 Exact", color="#1f4e79")
    b2 = ax.bar(x - 0.5 * w, pc_had_v, w, label="Full-PC/PTk-W4 + Had32", color="#2e8b57")
    b3 = ax.bar(x + 0.5 * w, pt_id_v, w, label="Full-PT-W4 (Identity)", color="#d97706")
    b4 = ax.bar(x + 1.5 * w, pt_had_v, w, label="Full-PT-W4 + Had32 (1-Scalar!)", color="#0ea5e9")

    # 32M WT103 baseline reference on WikiR6
    ax.hlines(1.8066, -0.45, 0.45, colors="#dc2626", linestyles="--", linewidth=2.0, label="32M v2.1 (WT103-Trained!) = 1.8066")
    ax.annotate("-0.1933 bpb\n(-65.9 PPL!)\nZero-Shot!", xy=(0 - 1.5 * w, 1.6133), xytext=(0.12, 1.88),
                fontsize=8.2, fontweight="bold", color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2))

    for bars in (b1, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels)
    ax.set_ylabel("Bits per Byte (BPB, lower is better)")
    ax.set_ylim(0, 2.15)
    ax.set_title("A. Multi-Domain Pure-CPU BPB & 4-Bit Double-Hadamard Showdown")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Physics & Chiral Spectroscopy across Blocks 0..3
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    blks = np.arange(4)
    kick_r = d["physics"]["so3_kick"]["kick_ratios_by_layer"]
    dm_abs = [d["physics"]["dm_chiral_by_block"][f"block_{i}"]["abs_mean"] for i in range(4)]
    max_hl = [h["max_halflife_tok"] for h in d["physics"]["gamma_horizon_by_block"]]
    v_skip = [d["physics"]["block_scalars"][f"block_{i}"]["v_id_skip"] for i in range(4)]

    ax2 = ax.twinx()
    bars_hl = ax.bar(blks - 0.16, max_hl, 0.30, color="#6366f1", alpha=0.78, label="RG-γ Max Half-Life (tok)")
    for i, h in enumerate(max_hl):
        gh = d["physics"]["gamma_horizon_by_block"][i]
        surv, nc = gh["n_surv_ge10pct_at_500"], gh["Nc"]
        y_txt = h - 55 if i == 3 else h + 14
        col_txt = "#ffffff" if i == 3 else "#312e81"
        ax.text(i - 0.16, y_txt, f"{h:.0f}t\n({surv}/{nc}≥10%)", ha="center", va="bottom", fontsize=7.8, color=col_txt, fontweight="bold")

    l1, = ax2.plot(blks + 0.12, kick_r, "o-", color="#059669", lw=2.3, ms=7, label="SO(3) Kick Ratio (λ=-0.0638/L)")
    l2, = ax2.plot(blks + 0.12, v_skip, "s--", color="#dc2626", lw=2.0, ms=6, label="v_id_skip (Catch: 1.75 in B3!)")
    l3 = ax2.bar(blks + 0.22, [m * 5.0 for m in dm_abs], 0.16, color="#f59e0b", alpha=0.85, label="5× |DM Chiral| mean ([-0.14,+0.19])")
    ax2.axhline(1.0, color="#6b7280", ls=":", lw=1.2)
    ax2.axhline(1.25, color="#dc2626", ls=":", lw=1.1, alpha=0.7)
    ax2.text(0.50, 1.15, "Round 11 Contraction Guard Ceiling (1.25–1.35)", color="#b91c1c", fontsize=7.6,
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#fff5f5", edgecolor="none", alpha=0.85))

    ax.set_xticks(blks)
    ax.set_xticklabels([f"Block {i}\n(g=16)" for i in range(4)])
    ax.set_ylabel("RG-γ Cluster Half-Life (tokens)", color="#312e81")
    ax.set_ylim(0, 690)
    ax2.set_ylabel("Kick Ratio / v_id_skip / 5×|DM|", color="#065f46")
    ax2.set_ylim(0, 2.10)
    ax.set_title("B. Deep Physics: SO(3) Contraction, Cirno DM Chiral & RG-γ Horizon")

    handles = [bars_hl, l1, l2, l3]
    labels = [h.get_label() for h in handles]
    ax.legend(handles, labels, loc="upper left", fontsize=7.7, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Zero-Shot Double-Hadamard-32 (d=1056=33x32) Outlier & Error Cut
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    geom = d["geometry"]
    # Compare Full-PT-W4 drift (bpb penalty over FP32) Identity vs DoubleHad32
    drift_labels = ["WikiR6\n(Exp23A)", "WikiR6\n(Full Slice)", "Symbolic\nMath", "Python\nCode", "English\nSTEM"]
    id_drifts = [
        (a2a["full_pt_w4_id"]["bpb"] - a2a["fp32"]["bpb"]) * 1000,
        (qt["Full_PT_W4_Identity"]["wiki_r6"] - qt["FP32"]["wiki_r6"]) * 1000,
        (qt["Full_PT_W4_Identity"]["symbolic_math"] - qt["FP32"]["symbolic_math"]) * 1000,
        (qt["Full_PT_W4_Identity"]["python_code"] - qt["FP32"]["python_code"]) * 1000,
        (qt["Full_PT_W4_Identity"]["english_stem"] - qt["FP32"]["english_stem"]) * 1000,
    ]
    dh_drifts = [
        (a2a["full_pt_w4_dh32"]["bpb"] - a2a["fp32"]["bpb"]) * 1000,
        (qt["Full_PT_W4_DoubleHad32"]["wiki_r6"] - qt["FP32"]["wiki_r6"]) * 1000,
        (qt["Full_PT_W4_DoubleHad32"]["symbolic_math"] - qt["FP32"]["symbolic_math"]) * 1000,
        (qt["Full_PT_W4_DoubleHad32"]["python_code"] - qt["FP32"]["python_code"]) * 1000,
        (qt["Full_PT_W4_DoubleHad32"]["english_stem"] - qt["FP32"]["english_stem"]) * 1000,
    ]
    xc = np.arange(len(drift_labels))
    wc = 0.34
    bi = ax.bar(xc - wc / 2, id_drifts, wc, label="Full-PT-W4 Identity (mbpb drift)", color="#ef4444", alpha=0.85)
    bd = ax.bar(xc + wc / 2, dh_drifts, wc, label="Full-PT-W4 + DoubleHad32 (mbpb drift)", color="#0ea5e9", alpha=0.90)

    for idx_c in range(len(drift_labels)):
        pct = 100.0 * (dh_drifts[idx_c] - id_drifts[idx_c]) / max(1e-6, id_drifts[idx_c])
        col = "#0369a1" if pct < 0 else "#b45309"
        ax.text(xc[idx_c], max(id_drifts[idx_c], dh_drifts[idx_c]) + 2.2, f"{pct:+.1f}%", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color=col)

    ax.text(
        0.02, 0.96,
        f"Exact FP32 Invariance: max|Δlogit| = {geom['hadamard_fp32_max_logit_diff']:.2e}\n"
        f"Embed S_E: {geom['embed_id']['s_act']} → {geom['embed_dh32']['s_act']} (-28.5%) | κ₄: {geom['embed_id']['kappa4']} → {geom['embed_dh32']['kappa4']}\n"
        f"Pre-Readout S_act: {geom['pre_readout_id']['s_act']} (exact √3!) → {geom['pre_readout_dh32']['s_act']}",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels(drift_labels)
    ax.set_ylabel("Full-PT-W4 Quantization Drift (milli-BPB, lower better)")
    ax.set_ylim(0, 112)
    ax.set_title("C. Zero-Shot Double-Hadamard-32 (d=1,056=33×32) 1-Scalar W4 Rescue")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Exp 24E CarbonBrain v5 Semantic Leap (32M WT103 vs 48M Mixed)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    cb = d["exp24e_carbonbrain_v5_48m"]
    cb2 = d["phase84_addendum"]["cbv5_48m_no_jl_loss"]

    eng_labels = [
        "Lexical Stem\n(CB v4.3)",
        "32M WT103\nL3 FP32\n(3456B)",
        "32M WT103\n8K 1-Bit\n(32B)",
        "48M Mixed\nL3 FP32\n(4224B)",
        "48M Mixed\n0-Train 1-Bit\n(132B)",
        "48M CB-v5\n0-Train Hyb\n(132B!)",
    ]
    top1 = [37.5, 29.2, 33.3, cb["raw_48m_l3_fp32_4224B"]["top1_pct"], cb2["raw_132B_1bit_zero_train"]["top1_pct"], cb2["raw_132B_1bit_hybrid_zero_train"]["top1_pct"]]
    top3 = [50.0, 37.5, 45.8, cb["raw_48m_l3_fp32_4224B"]["top3_pct"], cb2["raw_132B_1bit_zero_train"]["top3_pct"], cb2["raw_132B_1bit_hybrid_zero_train"]["top3_pct"]]
    mrr = [45.25, 42.41, 44.73, cb["raw_48m_l3_fp32_4224B"]["mrr"] * 100.0, cb2["raw_132B_1bit_zero_train"]["mrr"] * 100.0, cb2["raw_132B_1bit_hybrid_zero_train"]["mrr"] * 100.0]

    xd = np.arange(len(eng_labels))
    wd = 0.25
    r1 = ax.bar(xd - wd, top1, wd, label="Top-1 Accuracy (%)", color="#1d4ed8")
    r2 = ax.bar(xd, top3, wd, label="Top-3 Accuracy (%)", color="#10b981")
    r3 = ax.bar(xd + wd, mrr, wd, label="MRR × 100", color="#f59e0b")

    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.1)

    ax.text(
        0.02, 0.96,
        f"ZERO-TRAINING 48M L3 1-Bit (132 B/doc = 125.9 MiB / 1M docs):\n"
        f"• OOKB Abstention AUROC = {cb2['raw_132B_1bit_ookb_auroc']:.4f} (no adapter overfitting!)\n"
        f"• Hybrid beats Lexical by +8.3 pts Top-1 & +0.121 MRR (0 extra params!)",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )
    ax.set_xticks(xd)
    ax.set_xticklabels(eng_labels, fontsize=8.0)
    ax.set_ylabel("Retrieval Score (% / MRR×100, 24 Disjoint Topics)")
    ax.set_ylim(0, 88)
    ax.set_title("D. Exp 24E: CarbonBrain v5 Semantic Leap on Frozen 48.0M Layer-3")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.935])
    plt.savefig(_OUT_PNG, dpi=160)
    shutil.copy2(_OUT_PNG, _ART_PNG)
    print(f"Saved Phase 8.4 Audit Figure -> {_OUT_PNG} and {_ART_PNG}", flush=True)


if __name__ == "__main__":
    main()
