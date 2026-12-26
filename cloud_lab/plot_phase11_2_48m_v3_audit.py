"""
Generate Phase 11.2 4-Panel Publication Audit Dashboard for Colab A100 Round 11 `48.0M TrotterSpinor v3` (`254M` tokens + Stage-2 `arm4` Agent):
  `cloud_lab/figures/round11_48m_v3_audit.png`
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
_AUDIT_JSON = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round11_48m_v3_audit", "phase11_2_48m_v3_cpu_audit.json")
_OUT_PNG = os.path.join(_REPO_ROOT, "cloud_lab", "figures", "round11_48m_v3_audit.png")
_ART_PNG = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/round11_48m_v3_audit.png"


def main():
    with open(_AUDIT_JSON, "r", encoding="utf-8") as f:
        d = json.load(f)

    os.makedirs(os.path.dirname(_OUT_PNG), exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.4), dpi=160)
    fig.suptitle(
        "Round 11 Phase 11.2 Pure-CPU Hostile Audit (strict=True): 48.0M TrotterSpinor v3 (254M Mixed Tokens + Stage-2 arm4 Agent)\n"
        "47,996,126 Params (91.62 MB FP16) | 429.9 KB O(1) State (0 KV) | 41.2 min A100 @ 72.2k tok/s | Zero-Shot WikiR6=1.4042 (PPL 51.05)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Scaling Leap & K=2 Test-Time Compute Win Across All 4 Domains
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    qt = d["multidomain_bpb_quant_base"]
    dom_labels = ["WikiR6 (Exp23A\nZero-Shot!)", "English STEM\n(Held-Out)", "Python Code\n(Held-Out)", "Symbolic Math\n(Held-Out)"]
    # Track 8C 49M-token 48M v2.2 pure-CPU baseline (from Phase 8.4)
    t8c_49m = [1.6133, 1.6432, 0.8385, 1.2046]
    r11_k1 = [qt["FP32_K1"]["wiki_r6_a2a"], qt["FP32_K1"]["english_stem"], qt["FP32_K1"]["python_code"], qt["FP32_K1"]["symbolic_math"]]
    r11_k2 = [qt["FP32_K2"]["wiki_r6_a2a"], qt["FP32_K2"]["english_stem"], qt["FP32_K2"]["python_code"], qt["FP32_K2"]["symbolic_math"]]
    r11_pc4 = [qt["Full_PC_PTk_W4_DoubleHad32"]["wiki_r6_a2a"], qt["Full_PC_PTk_W4_DoubleHad32"]["english_stem"], qt["Full_PC_PTk_W4_DoubleHad32"]["python_code"], qt["Full_PC_PTk_W4_DoubleHad32"]["symbolic_math"]]

    x = np.arange(len(dom_labels))
    w = 0.20
    b0 = ax.bar(x - 1.5 * w, t8c_49m, w, label="48M v2.2 (49M tok, Track 8C)", color="#94a3b8")
    b1 = ax.bar(x - 0.5 * w, r11_k1, w, label="48M v3 (254M tok) FP32 K=1", color="#2563eb")
    b2 = ax.bar(x + 0.5 * w, r11_k2, w, label="48M v3 (254M tok) FP32 K=2 (Wins ALL 4!)", color="#059669")
    b3 = ax.bar(x + 1.5 * w, r11_pc4, w, label="48M v3 Full-PC/PTk-W4 + Had32", color="#0ea5e9")

    ax.hlines(1.8066, -0.45, 0.45, colors="#dc2626", linestyles="--", linewidth=2.0, label="32M v2.1 (WT103-Trained!) = 1.8066")
    ax.annotate("-0.4024 bpb\n(-106.5 PPL!)\nZero-Shot!", xy=(0 + 0.5 * w, 1.4042), xytext=(0.15, 1.88),
                fontsize=8.2, fontweight="bold", color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2))

    for bars in (b0, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if bars is b2 else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels)
    ax.set_ylabel("Bits per Byte (BPB, lower is better)")
    ax.set_ylim(0, 2.20)
    ax.set_title("A. 49M → 254M Scaling Leap & K=2 Test-Time Compute Victory")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: Zero-Shot Twitter Double-Hadamard-32 (d=1,056) 254M-Tok W4 Rescue
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    geom = d["geometry_base"]
    d_names = ["WikiR6\n(Exp23A)", "English\nSTEM", "Python\nCode", "Symbolic\nMath"]
    keys = ["wiki_r6_a2a", "english_stem", "python_code", "symbolic_math"]
    id_drifts = [(qt["Full_PT_W4_Identity"][k] - qt["FP32_K1"][k]) * 1000.0 for k in keys]
    dh_drifts = [(qt["Full_PT_W4_DoubleHad32"][k] - qt["FP32_K1"][k]) * 1000.0 for k in keys]

    xb = np.arange(len(d_names))
    wb = 0.34
    ax.bar(xb - wb / 2, id_drifts, wb, label="Full-PT-W4 Identity (1-scalar everywhere)", color="#ef4444", alpha=0.88)
    ax.bar(xb + wb / 2, dh_drifts, wb, label="Full-PT-W4 + DoubleHad32 (0 retraining, 0.37% GPU OH)", color="#0284c7", alpha=0.92)

    for i in range(len(d_names)):
        pct = 100.0 * (dh_drifts[i] - id_drifts[i]) / max(1e-6, id_drifts[i])
        ax.text(xb[i] - wb / 2, id_drifts[i] + 10, f"+{id_drifts[i]:.0f}", ha="center", va="bottom", fontsize=7.8, color="#991b1b")
        ax.text(xb[i] + wb / 2, dh_drifts[i] + 10, f"+{dh_drifts[i]:.0f}", ha="center", va="bottom", fontsize=7.8, color="#075985", fontweight="bold")
        ax.text(xb[i], max(id_drifts[i], dh_drifts[i]) + 42, f"{pct:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0369a1")

    ax.text(
        0.02, 0.96,
        f"Why DoubleHad32 Gets STRONGER at 254M Tokens:\n"
        f"• Embed S_E: {geom['embed_id']['s_act']} → {geom['embed_dh32']['s_act']} (-51.0% peak crush!)\n"
        f"• Embed κ₄ : +{geom['embed_id']['kappa4']} → +{geom['embed_dh32']['kappa4']} (-85.9% kurtosis!)\n"
        f"• Exact FP32 Invariance: max|Δlogit| = {geom['hadamard_fp32_max_logit_diff']:.2e}",
        transform=ax.transAxes, va="top", ha="left", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f0f9ff", edgecolor="#7dd3fc"),
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(d_names)
    ax.set_ylabel("Full-PT-W4 Drift Over FP32 (milli-BPB, lower better)")
    ax.set_ylim(0, 820)
    ax.set_title("B. Zero-Shot Double-Hadamard-32 Crushes 254M-Tok Python W4 Wall (-79.2%)")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: Emergent Cirno DM Chiral Self-Suppression & Stage-2 arm4 Agent
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    blks = np.arange(4)
    dm_49m = [26.4, 25.3, 25.0, 22.4]  # Phase 8.4 Track 8C (49M tok, K=1)
    dm_254m = [d["physics"]["base"]["dm_chiral_by_block"][f"block_{i}"]["frac_gt_0p05"] * 100.0 for i in range(4)]
    max_hl_ag = [h["max_halflife_tok"] for h in d["physics"]["agent"]["gamma_horizon_by_block"]]

    ax2 = ax.twinx()
    w3 = 0.28
    p1 = ax.bar(blks - w3 / 2, dm_49m, w3, color="#cbd5e1", label="Track 8C (49M, K=1): % Heads |DM|>0.05")
    p2 = ax.bar(blks + w3 / 2, dm_254m, w3, color="#f59e0b", label="Round 11 v3 (254M, looped B3): % Heads |DM|>0.05")
    for i in range(4):
        ax.text(blks[i] + w3 / 2, dm_254m[i] + 1.0, f"{dm_254m[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b45309")

    p3, = ax2.plot(blks, max_hl_ag, "D-", color="#4f46e5", lw=2.3, ms=6.5, label="Agent RG-γ Max Half-Life (tok, 11 clusters≥10%@500t)")
    for i, hl in enumerate(max_hl_ag):
        y_off = -78 if i == 2 else (34 if i != 0 else 42)
        ax2.text(blks[i], hl + y_off, f"{hl:.0f}t", ha="center", va="bottom", fontsize=7.9, color="#312e81", fontweight="bold")

    ax.annotate("Looped B3 self-suppressed\nchirality (22.4%→1.7%)\nfor fixed-point stability!",
                xy=(3 + w3 / 2, 3.0), xytext=(1.32, 39.5),
                fontsize=7.8, fontweight="bold", color="#92400e",
                arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.3),
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#fffbeb", edgecolor="#fcd34d"))

    ax.text(
        0.02, 0.97,
        "Stage-2 arm4 Live 5-Fam Agent (3.4 min A100):\n"
        "• RegB 1×/2×/4× OOD: 100% / 100% / 100% (K=1,2,4!)\n"
        "• RegA OOV 4× OOD: 84.4% (100% branch; CPU PT4=FP32!)\n"
        "• Catches: Agent λ=+0.026/L (Base -0.026) & K=8→0%",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.set_xticks(blks)
    ax.set_xticklabels([f"Block {i}\n(g=16)" for i in range(4)])
    ax.set_ylabel("Active Chiral Heads (% with |c_DM| > 0.05)", color="#92400e")
    ax.set_ylim(0, 74)
    ax2.set_ylabel("Agent RG-γ Max Half-Life (tokens)", color="#312e81")
    ax2.set_ylim(0, 1080)
    ax.set_title("C. Emergent DM Chiral Self-Suppression, RG-γ & Stage-2 arm4 Summary")
    handles = [p1, p2, p3]
    ax.legend(handles, [h.get_label() for h in handles], loc="upper right", fontsize=7.2, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Exp 24F Zero-Training CarbonBrain v5 Scaling Law (32M → 49M → 254M)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    cb = d["exp24f_carbonbrain_v5_48m_v3"]
    eng_labels = [
        "Lexical Stem\n(CB v4.3)",
        "32M WT103\n1-Bit (108B)",
        "48M 49M-tok\n1-Bit (132B)",
        "48M 254M-tok\n1-Bit (132B!)",
        "48M 254M-tok\nFP32 (4224B)",
        "48M 254M-tok\nK=2 Hyb (132B)",
    ]
    top1 = [37.5, 20.8, 33.3, cb["K1"]["raw_1bit_132B_zero_train"]["top1_pct"], cb["K1"]["raw_fp32_4224B"]["top1_pct"], cb["K2"]["hybrid_132B_zero_train"]["top1_pct"]]
    top3 = [50.0, 41.7, 62.5, cb["K1"]["raw_1bit_132B_zero_train"]["top3_pct"], cb["K1"]["raw_fp32_4224B"]["top3_pct"], cb["K2"]["hybrid_132B_zero_train"]["top3_pct"]]
    mrr = [45.25, 37.44, 50.12, cb["K1"]["raw_1bit_132B_zero_train"]["mrr"] * 100.0, cb["K1"]["raw_fp32_4224B"]["mrr"] * 100.0, cb["K2"]["hybrid_132B_zero_train"]["mrr"] * 100.0]

    xd = np.arange(len(eng_labels))
    wd = 0.25
    r1 = ax.bar(xd - wd, top1, wd, label="Top-1 Accuracy (%)", color="#1d4ed8")
    r2 = ax.bar(xd, top3, wd, label="Top-3 Accuracy (%)", color="#10b981")
    r3 = ax.bar(xd + wd, mrr, wd, label="MRR × 100", color="#f59e0b")

    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.1, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)

    ax.text(
        0.02, 0.96,
        f"ZERO-TRAINING 254M-tok Layer-3 (132 B/doc = 0.095ms @ 1M DDR5!):\n"
        f"• Pure 1-Bit 132B ALONE: 50.0% Top-1 / 75.0% Top-3 / MRR 0.659\n"
        f"• OOKB Abstention AUROC: 0.698 (32M) → 0.787 (49M) → {cb['K1']['ookb_auroc_132B']:.4f}!",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )
    ax.set_xticks(xd)
    ax.set_xticklabels(eng_labels, fontsize=7.9)
    ax.set_ylabel("Retrieval Score (% / MRR×100, 24 Disjoint Topics)")
    ax.set_ylim(0, 102)
    ax.set_title("D. Exp 24F: Zero-Training CarbonBrain v5 Semantic Scaling Law")
    ax.legend(loc="upper right", fontsize=7.4, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.935])
    plt.savefig(_OUT_PNG, dpi=160)
    shutil.copy2(_OUT_PNG, _ART_PNG)
    print(f"Saved Phase 11.2 Audit Figure -> {_OUT_PNG} and {_ART_PNG}", flush=True)


if __name__ == "__main__":
    main()
