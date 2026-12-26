"""
Plot 4-Panel Round 9 Pre-Flight Theory Sprint Figure:
  - Panel A: Exp 23B 6-Way Surgical Clean-Room Cirno Showdown (Prose + 2x Math + 4x RegB + RegA OOV 1x/4x/Full-PT4)
  - Panel B: Exp 23B Mechanistic Proof (Block-2 Write Selectivity min_beta & Contraction lyap Explaining Polar 4x Collapse!)
  - Panel C: Exp 23A Zero-Shot Block-Hadamard Readout Rotation on Existing 32.00M v2.1 (Full-4-bit Drift & 4x Evicted OOV!)
  - Panel D: Exp 23C Track 8C Refusal-Slop Filter (100% Purge / 0% False Reject) & CarbonBrain v5 SimHash / Dyadic Pinsker

Outputs:
  cloud_lab/figures/round9_preflight_cirno_v22_and_hadamard.png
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


def main():
    d23a = json.load(open(os.path.join(_REPO_ROOT, "cloud_lab", "results", "round9_preflight", "exp23a_hadamard_readout_32m.json")))
    d23b = json.load(open(os.path.join(_REPO_ROOT, "cloud_lab", "results", "round9_preflight", "exp23b_summary.json")))
    d23c = json.load(open(os.path.join(_REPO_ROOT, "cloud_lab", "results", "round9_preflight", "exp23c_slop_and_cbv5.json")))

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.8), dpi=180)
    fig.patch.set_facecolor("#FAFBFD")
    for ax in axes.flat:
        ax.set_facecolor("#FFFFFF")
        ax.grid(axis="y", linestyle="--", alpha=0.28, color="#8C96A5")
        ax.set_axisbelow(True)

    # -------------------------------------------------------------------------
    # Panel A: Exp 23B 6-Way Surgical Cirno v2.2 Showdown
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    keys = [
        "m0_v21_champion_adamw",
        "m1_v21_wsd_swa_guard",
        "m2_v22_mobius_signed_nos0",
        "m3_v22_dm_chiral_v21",
        "m4_v22_sel_kron_wsd_swa",
        "m5_v22_full_surgical_combo",
    ]
    lbls = [
        "m0: v2.1\nAdamW+Cos\nBPB 3.122",
        "m1: v2.1+\nWSD+SWA\nBPB 2.990",
        "m2: Signed\nMobius\nBPB 2.989",
        "m3: v2.2\nDM+WSD+SWA\nBPB 2.991",
        "m4: Sel.\nKron-Polar\nBPB 3.110",
        "m5: Full\nCombo\nBPB 3.114",
    ]
    m_2x = [100.0 * d23b["models"][k]["regime_b_2x_fp32"]["nonmarkov_math"] for k in keys]
    r_4x = [100.0 * d23b["models"][k]["regime_b_4x_fp32"]["all_acc"] for k in keys]
    o_4x = [100.0 * d23b["models"][k]["regime_a_oov_4x_fp32"]["all_acc"] for k in keys]
    o_f4 = [100.0 * d23b["models"][k]["regime_a_oov_1x_full_pt_w4"]["all_acc"] for k in keys]

    xa = np.arange(len(keys))
    wa = 0.20
    b1 = ax.bar(xa - 1.5 * wa, m_2x, wa, color="#0284C7", edgecolor="#075985", lw=0.7, label="RegB 2x Non-Markov Math")
    b2 = ax.bar(xa - 0.5 * wa, r_4x, wa, color="#0D9488", edgecolor="#115E59", lw=0.7, label="RegB 4x OOD (FP32)")
    b3 = ax.bar(xa + 0.5 * wa, o_4x, wa, color="#F59E0B", edgecolor="#B45309", lw=0.7, label="RegA Zero-Shot OOV 4x")
    b4 = ax.bar(xa + 1.5 * wa, o_f4, wa, color="#7C3AED", edgecolor="#4C1D95", lw=0.7, label="RegA OOV 1x Full-PT-W4")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")

    # Highlight m3 winner zone cleanly without colliding with top-left legend
    ax.axvspan(2.55, 3.45, color="#CCFBF1", alpha=0.35, zorder=0)
    ax.annotate(
        "CHAMPION: m3 (v2.2)\n-0.131 bpb prose, 100% 2x math\n#1 4x OOV (66%) & Full-PT4 (97%)",
        xy=(3.0, 106.5), xytext=(4.32, 129.0),
        ha="center", va="top", fontsize=7.3, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F0FDFA", edgecolor="#0D9488", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(lbls, fontsize=7.5)
    ax.set_ylim(0, 136)
    ax.set_ylabel("Toy Agent Exact Accuracy (%)")
    ax.set_title("A. Exp 23B: 6-Way Clean-Room Cirno Surgical Showdown (~496K)")
    ax.legend(loc="upper left", ncol=2, framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel B: Mechanistic Proof — Why m1/m3 Win 4x and Kron-Polar (m4/m5) Collapses
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    blk2_beta = [d23b["models"][k]["gamma_horizon_by_block"][2]["min_beta"] for k in keys]
    blk2_hl = [d23b["models"][k]["gamma_horizon_by_block"][2]["max_halflife_tok"] for k in keys]
    lyaps = [d23b["models"][k]["so3_kick"]["lyap_per_layer"] for k in keys]
    cols_b = ["#64748B", "#0D9488", "#0EA5E9", "#059669", "#EF4444", "#B91C1C"]

    xb = np.arange(len(keys))
    ax.axhline(0.15, color="#059669", linestyle=":", lw=1.2, zorder=1, label="Sharp distractor rejection (beta <= 0.15)")
    bars_beta = ax.bar(xb, blk2_beta, width=0.52, color=cols_b, edgecolor="#1E293B", lw=0.85, zorder=2)
    for i, (bar, bv, hl, ly) in enumerate(zip(bars_beta, blk2_beta, blk2_hl, lyaps)):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bv + 0.012,
            f"beta={bv:.3f}\nhl={hl:.0f}t\nlyap={ly:+.3f}",
            ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#0F172A", zorder=4,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(["m0\nv2.1", "m1\nWSD+SWA", "m2\nSigned Mob", "m3\nDM+WSD+SWA", "m4\nKron-Polar", "m5\nCombo"], fontsize=8.0)
    ax.set_ylim(0, 0.58)
    ax.set_ylabel("Block-2 Minimum Write Rate min_beta (Lower = Sharper Gate)")
    ax.set_title("B. Root Cause of Polar 4x Collapse vs WSD+SWA+DM Selectivity")
    ax.legend(loc="upper left", framealpha=0.94)
    ax.text(
        0.02, 0.82,
        "Isotropic Polar qkv_proj forces Stage-2 AdamW\n"
        "to raise beta (0.35-0.43) & slash hl (8-31t),\n"
        "overwriting M during 4x distractor flooding!\n"
        "m1/m3 learn razor-sharp beta=0.056-0.072.",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#DC2626", lw=0.9),
    )

    # -------------------------------------------------------------------------
    # Panel C: Exp 23A Zero-Shot Block-Hadamard Readout Rotation on 32.00M v2.1
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    r_keys = ["identity", "block_hadamard_16", "block_hadamard_32", "double_hadamard_32", "full_ortho_qr"]
    r_lbls = ["Identity\n(Axis-Aligned)", "Block-Had\nr=16", "Block-Had\nr=32*", "Double-Had\nr=32", "Full Ortho\nQR (Upper)"]
    fpt_d = [1000.0 * d23a["rotations"][k]["base_full_pt_w4_delta"] for k in r_keys]
    fpc_d = [1000.0 * d23a["rotations"][k]["base_full_pc_ptk_w4_delta"] for k in r_keys]

    xc = np.arange(len(r_keys))
    wc = 0.34
    p1 = ax.bar(xc - wc / 2, fpt_d, wc, color="#F59E0B", edgecolor="#B45309", lw=0.8, label="Full-PT-W4 Drift (mbpb, 1-scalar incl. readout)")
    p2 = ax.bar(xc + wc / 2, fpc_d, wc, color="#0D9488", edgecolor="#115E59", lw=0.8, label="Full-PC/PTk-W4 Drift (mbpb, incl. readout)")

    for bars in (p1, p2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"+{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.set_xticks(xc)
    ax.set_xticklabels(r_lbls, fontsize=8.0)
    ax.set_ylim(0, 76)
    ax.set_ylabel("4-Bit Quantization Drift vs FP32 (milli-bpb, Lower = Better)")
    ax.set_title("C. Exp 23A: Zero-Shot Hadamard Readout on 32.00M v2.1 (0 Retrain!)")
    ax.legend(loc="upper right", framealpha=0.94)
    ax.text(
        0.02, 0.96,
        "Double-Had-32: Full-PC4 drift -63% (+13.0 -> +4.8 mbpb)!\n"
        "*Block-Had-32: 32M Agent 4x Evict Full-PT4: 83% -> 100%!\n"
        "S^2 geometry finding: pre_readout already sub-Gaussian\n"
        "(S_act=1.73=sqrt(3), k4=-1.19); U flattens E (9.89 -> 7.93).",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#ECFEFF", edgecolor="#0891B2", lw=0.9),
    )

    # -------------------------------------------------------------------------
    # Panel D: Exp 23C Track 8C Slop Filter + Dyadic Pinsker + CarbonBrain v5
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    slop = d23c["slop_filter"]
    cbv5 = d23c["carbonbrain_v5_simhash"]
    dy = d23c["dyadic_binary_merge_pinsker"]

    cats_d = [
        "Clean Keep\n(50 docs,\n5 domains)",
        "Slop Purge\n(50 docs,\n5 domains)",
        "CBv5 Lex\nStem Top-1\n(Paraphrase)",
        "CBv5 32M\nFP32 Cos\nTop-3",
        "CBv5 1-Bit\nHadamard\nTop-3 (32x)",
    ]
    vals_d = [
        100.0 - slop["overall_clean_false_reject_pct"],
        slop["overall_slop_purge_pct"],
        100.0 * cbv5["lexical_4char_stem_top1"],
        100.0 * cbv5["spinor_fp32_cosine_top3"],
        100.0 * cbv5["simhash_1bit_hadamard_top3"],
    ]
    cols_d = ["#059669", "#0D9488", "#94A3B8", "#0284C7", "#7C3AED"]
    xd = np.arange(len(cats_d))
    bars_d = ax.bar(xd, vals_d, width=0.54, color=cols_d, edgecolor="#1E293B", lw=0.85)
    for bar, v in zip(bars_d, vals_d):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.set_xticks(xd)
    ax.set_xticklabels(cats_d, fontsize=7.9)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Accuracy / Retention / Purge Rate (%)")
    ax.set_title("D. Exp 23C: Track 8C Slop Filter, Dyadic Pinsker & CBv5 SimHash")
    ax.text(
        0.99, 0.97,
        f"Slop Filter: 0.0% False Reject (incl. Python raise ValueError) | 100.0% Purge\n"
        f"Dyadic Binary-Merge Proof: KL err = {dy['kl_identity_err_fp64']:.2e} | L2={dy['actual_l2_err']:.3f} <= {dy['pinsker_upper_bound']:.3f}\n"
        f"CBv5 1-Bit Hadamard: 108 B/doc (32x), 10.3 MB/100K -> needs contrastive head in R10",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#F5F3FF", edgecolor="#7C3AED", lw=0.9),
    )

    fig.suptitle(
        "Round 9 Pre-Flight Theory Sprint (Exp 23A/B/C): Exhaustive Clean-Room Cirno & Hadamard Filter Before 48.0M Track 8C",
        fontsize=12.4, fontweight="bold", y=0.985, color="#0F172A",
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.962], h_pad=2.1, w_pad=1.8)

    out_png = os.path.join(_REPO_ROOT, "cloud_lab", "figures", "round9_preflight_cirno_v22_and_hadamard.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    art_png = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/round9_preflight_cirno_v22_and_hadamard.png"
    shutil.copy2(out_png, art_png)
    print(f"Saved Pre-Flight figure -> {out_png} & {art_png}")


if __name__ == "__main__":
    main()
