"""
Plot Round 7 Phase 7.2 Independent Pure-PyTorch CPU Hostile Audit & Grand Synthesis
of Local PC `3982d7c` (`32.00M` `TrotterSpinor v2` BPE + OOV Tool-Agent + `1M` `CarbonBrain v4.2`).

Outputs:
  cloud_lab/figures/round7_phase72_32m_v2_audit.png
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
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
os.makedirs(_FIG_DIR, exist_ok=True)


def main():
    t6a = json.load(open(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "track6a", "track6a_bpe32m_summary.json")))["models"]
    t6ba = json.load(open(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "track6b", "track6b_live_agent_32m_summary.json")))["models"]
    t7bpe = json.load(open(os.path.join(_REPO_ROOT, "results", "gpu", "round7", "track7c", "track7c_bpe32m_v2_summary.json")))
    t7ag = json.load(open(os.path.join(_REPO_ROOT, "results", "gpu", "round7", "track7c", "track7c_agent32m_v2_summary.json")))
    t7cb = json.load(open(os.path.join(_REPO_ROOT, "results", "gpu", "round7", "track7c", "carbonbrain_v42_1m_ddr5_summary.json")))
    a7 = json.load(open(os.path.join(_REPO_ROOT, "cloud_lab", "results", "round7", "audit_round7_track7c_32m.json")))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    })

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 12.0), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # =========================================================================
    # Panel A: 32.00M V=8,192 WikiText-103 Prose & Real SM 8.9 4-Bit Shootout
    # =========================================================================
    ax = axes[0, 0]
    m_lbls = [
        "Trotter 4x1 v1\n(R6, g=4, τ=1)",
        "Trotter 4x1 v2\n(R7, g=16, τ=2.19)",
        "Flat-DeltaNet\n(R6, 64×64)",
        "ALiBi-GPT\n(R6, 36MB KV)",
    ]
    bf16 = [
        t6a["trotter_4x1_bpe_32m"]["bf16_2x_1024"]["bpb"],
        t7bpe["bf16_2x"]["bpb"],
        t6a["flat_deltanet_bpe_32m"]["bf16_2x_1024"]["bpb"],
        t6a["alibi_gpt_bpe_32m"]["bf16_2x_1024"]["bpb"],
    ]
    pc4 = [
        t6a["trotter_4x1_bpe_32m"]["sm89_and_sq_2x_1024"]["sm89_t5e_bf16_pc_ptk_w4a4"]["bpb"],
        t7bpe["sm89_quant"]["sm89_t5e_bf16_pc_ptk_w4a4"]["bpb"],
        t6a["flat_deltanet_bpe_32m"]["sm89_and_sq_2x_1024"]["sm89_t5e_bf16_pc_ptk_w4a4"]["bpb"],
        t6a["alibi_gpt_bpe_32m"]["sm89_and_sq_2x_1024"]["sm89_t5e_bf16_pc_ptk_w4a4"]["bpb"],
    ]
    pt4 = [
        t6a["trotter_4x1_bpe_32m"]["sm89_and_sq_2x_1024"]["sm89_t5e_bf16_pt_w4a4"]["bpb"],
        t7bpe["sm89_quant"]["sm89_t5e_bf16_pt_w4a4"]["bpb"],
        t6a["flat_deltanet_bpe_32m"]["sm89_and_sq_2x_1024"]["sm89_t5e_bf16_pt_w4a4"]["bpb"],
        t6a["alibi_gpt_bpe_32m"]["sm89_and_sq_2x_1024"]["sm89_t5e_bf16_pt_w4a4"]["bpb"],
    ]
    fpt4 = [
        t6a["trotter_4x1_bpe_32m"]["sm89_and_sq_2x_1024"]["sm89_full_pt_w4a4"]["bpb"],
        t7bpe["sm89_quant"]["sm89_full_pt_w4a4"]["bpb"],
        t6a["flat_deltanet_bpe_32m"]["sm89_and_sq_2x_1024"]["sm89_full_pt_w4a4"]["bpb"],
        t6a["alibi_gpt_bpe_32m"]["sm89_and_sq_2x_1024"]["sm89_full_pt_w4a4"]["bpb"],
    ]
    xa = np.arange(4)
    wa = 0.20
    a1 = ax.bar(xa - 1.5 * wa, bf16, wa, label="BF16 Clean (2× T=1024)", color="#1e293b", edgecolor="white")
    a2 = ax.bar(xa - 0.5 * wa, pc4, wa, label="SM89 T5E PC/PTk-W4A4", color="#0f766e", edgecolor="white")
    a3 = ax.bar(xa + 0.5 * wa, pt4, wa, label="SM89 T5E 1-Scalar PT-W4A4", color="#f59e0b", edgecolor="white")
    a4 = ax.bar(xa + 1.5 * wa, fpt4, wa, label="SM89 Full 1-Scalar PT-W4A4", color="#dc2626", edgecolor="white")

    for bars in (a1, a2, a3, a4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")

    ax.set_ylim(1.20, 2.28)
    ax.set_xticks(xa)
    ax.set_xticklabels(m_lbls, fontsize=8.0)
    ax.set_ylabel("WikiText-103 2× Val BPB (↓ better)")
    ax.set_title("A. 32.00M V=8,192 BPE Prose & Real SM 8.9 4-Bit Shootout")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.4, ncol=2, framealpha=0.95)
    dr = a7["audit_2_prose_quant_and_physics"]["base_readout_range"]
    ax.text(
        0.02, 0.80,
        f"Cloud CPU Audit (strict=True, 63.92M F = 1.00×):\n"
        f"• v2 cuts −0.059 bpb (1.480 → 1.421), beats DeltaNet in PC-W4!\n"
        f"• Envelope: 22.45 → {dr['max_dot_envelope']:.2f} | std(‖E‖): 0.41 → {dr['embed_row_l2_std']:.2f} (−37%)\n"
        f"• 651 KB O(1) state (55× < KV), 1.51× > ALiBi @ B1×2048",
        transform=ax.transAxes,
        fontsize=7.3,
        va="top",
        bbox=dict(boxstyle="round,pad=0.30", fc="#f0fdfa", ec="#0f766e", lw=0.9),
    )

    # =========================================================================
    # Panel B: 32.00M Regime A Zero-Shot OOV Tool-Agent Breakthrough (BF16 & 4-Bit)
    # =========================================================================
    ax = axes[0, 1]
    ra_v2 = t7ag["regime_a_zero_shot_oov"]
    o_lbls = [
        "Trotter 4x1 v1\n(R6, g=4)",
        "Flat-DeltaNet\n(R6, 64×64)",
        "ALiBi-GPT\n(R6, Full KV)",
        "Trotter 4x1 v2\n(R7, g=16 Copy)",
    ]
    o_bf1x = [
        100 * t6ba["trotter_4x1_bpe_32m"]["live_bf16_1x"]["all_acc"],
        100 * t6ba["flat_deltanet_bpe_32m"]["live_bf16_1x"]["all_acc"],
        100 * t6ba["alibi_gpt_bpe_32m"]["live_bf16_1x"]["all_acc"],
        100 * ra_v2["live_bf16_1x"]["all_acc"],
    ]
    o_bf2x = [
        100 * t6ba["trotter_4x1_bpe_32m"]["live_bf16_2x_ood"]["all_acc"],
        100 * t6ba["flat_deltanet_bpe_32m"]["live_bf16_2x_ood"]["all_acc"],
        100 * t6ba["alibi_gpt_bpe_32m"]["live_bf16_2x_ood"]["all_acc"],
        100 * ra_v2["live_bf16_2x_ood"]["all_acc"],
    ]
    o_pt4 = [
        100 * t6ba["trotter_4x1_bpe_32m"]["live_sm89_t5e_pt_w4a4_1x"]["all_acc"],
        100 * t6ba["flat_deltanet_bpe_32m"]["live_sm89_t5e_pt_w4a4_1x"]["all_acc"],
        100 * t6ba["alibi_gpt_bpe_32m"]["live_sm89_t5e_pt_w4a4_1x"]["all_acc"],
        100 * ra_v2["live_sm89_t5e_pt_w4a4_1x"]["all_acc"],
    ]
    o_pc4 = [
        100 * t6ba["trotter_4x1_bpe_32m"]["live_sm89_t5e_pc_ptk_w4a4_1x"]["all_acc"],
        100 * t6ba["flat_deltanet_bpe_32m"]["live_sm89_t5e_pc_ptk_w4a4_1x"]["all_acc"],
        100 * t6ba["alibi_gpt_bpe_32m"]["live_sm89_t5e_pc_ptk_w4a4_1x"]["all_acc"],
        100 * ra_v2["live_sm89_t5e_pc_ptk_w4a4_1x"]["all_acc"],
    ]
    xb = np.arange(4)
    wb = 0.20
    b1 = ax.bar(xb - 1.5 * wb, o_bf1x, wb, label="BF16 Live 1× (Unseen OOV)", color="#1e293b", edgecolor="white")
    b2 = ax.bar(xb - 0.5 * wb, o_bf2x, wb, label="BF16 Live 2× OOD", color="#64748b", edgecolor="white")
    b3 = ax.bar(xb + 0.5 * wb, o_pc4, wb, label="SM89 T5E PC/PTk-W4A4 (1×)", color="#0f766e", edgecolor="white")
    b4 = ax.bar(xb + 1.5 * wb, o_pt4, wb, label="SM89 T5E 1-Scalar PT-W4 (1×)", color="#f59e0b", edgecolor="white")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    ax.axhline(60.0, color="#dc2626", linestyle="--", linewidth=1.0, label="Gate 7C Target (60% BF16)")
    ax.set_ylim(0, 134)
    ax.set_xticks(xb)
    ax.set_xticklabels(o_lbls, fontsize=8.1)
    ax.set_ylabel("Regime A Zero-Shot OOV Live Accuracy (%)")
    ax.set_title("B. 32.00M Regime A Zero-Shot OOV Tool-Agent (575 Unseen Words)")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.2, ncol=2, framealpha=0.95)
    ax.text(
        0.02, 0.72,
        "Cloud Independent CPU OOV Microscope:\n"
        "• R6 v1: 15.6% (Star→Game, Tropical→Hurricane)\n"
        "• R7 v2: 100.0% (32/32!) in FP32, T5E-PT4 & Full-PT4!\n"
        "• RegB 1×/2× = 100%/100% across ALL 4 precisions!\n"
        "• Agent spatial_out absmax=1.85 ≤ 2.0 (strict SO(3)!)",
        transform=ax.transAxes,
        fontsize=7.3,
        va="top",
        bbox=dict(boxstyle="round,pad=0.30", fc="#fffbeb", ec="#d97706", lw=0.9),
    )

    # =========================================================================
    # Panel C: Cloud's Forensic 4× OOD (>900-Tok) Slot & γ-Horizon Microscope
    # =========================================================================
    ax = axes[1, 0]
    m4x = a7["audit_4_4x_ood_horizon_microscope"]
    m1 = m4x["math3_1x"]
    m4 = m4x["math3_4x_ood"]
    slots = ["e1\n(~10t)", "e2\n(~434t)", "v1\n(~653t!)", "op +/−\n(~896t)", "v2\n(~200t)", "<ANS>\n(~15t)"]
    v1x = [m1["e1_exact_pct"], m1["e2_exact_pct"], m1["v1_exact_pct"], m1["op_exact_pct"], m1["v2_exact_pct"], m1["ans_exact_pct"]]
    v4x = [m4["e1_exact_pct"], m4["e2_exact_pct"], m4["v1_exact_pct"], m4["op_exact_pct"], m4["v2_exact_pct"], m4["ans_exact_pct"]]
    xc = np.arange(len(slots))
    wc = 0.34
    c1 = ax.bar(xc - wc / 2, v1x, wc, label=f"1× In-Dist (mean {m1['mean_seq_tok']:.0f} tok)", color="#0f766e", edgecolor="white")
    c2 = ax.bar(xc + wc / 2, v4x, wc, label=f"4× OOD Long (mean {m4['mean_seq_tok']:.0f} tok)", color="#7c3aed", edgecolor="white")

    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax.set_ylim(0, 140)
    ax.set_xticks(xc)
    ax.set_xticklabels(slots, fontsize=8.1)
    ax.set_ylabel("Exact Token-Span Recall on Pure CPU (%)")
    ax.set_title("C. Cloud Forensic 4× OOD (math_3tool) Slot & γ-Horizon Microscope")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.95)
    hbs = m4x["horizon_by_block"]
    ax.text(
        0.37, 0.97,
        "Root Cause of 4× OOD Drop (Clusters w/ γ^500 ≥ 10%):\n"
        f"• Blk 0: {hbs[0]['n_clusters_surv_ge10pct_at_500tok']}/14 (max hl={hbs[0]['longest_cluster_halflife_tok']:.0f}t!) | Blk 1: {hbs[1]['n_clusters_surv_ge10pct_at_500tok']}/14\n"
        f"• Blk 2: {hbs[2]['n_clusters_surv_ge10pct_at_500tok']}/12 (max hl={hbs[2]['longest_cluster_halflife_tok']:.0f}t)  | Blk 3: {hbs[3]['n_clusters_surv_ge10pct_at_500tok']}/14 (hl=22k!)\n"
        "• 37/40 Blk 0–2 clusters decay <10% → v1 drifts (803→563)\n"
        "• Round 8 Cure: RG Log-Spaced γ Init (16→4096t) + sparse β!",
        transform=ax.transAxes,
        fontsize=7.2,
        va="top",
        bbox=dict(boxstyle="round,pad=0.30", fc="#f5f3ff", ec="#7c3aed", lw=0.9),
    )

    # =========================================================================
    # Panel D: Clean-Room CarbonBrain v4.2 (32M v2 + 28M 4-Bit + 1M DDR5)
    # =========================================================================
    ax = axes[1, 1]
    pa_bf = t7cb["part_a_32m_v2_bpe_write_gate"]["bf16"]["policies"]["carbonbrain_v42_salience_noise_gate"]
    pa_w4 = t7cb["part_a_32m_v2_bpe_write_gate"]["sm89_t5e_pc_ptk_w4a4"]["policies"]["carbonbrain_v42_salience_noise_gate"]
    pb_bf = t7cb["part_b_28m_e2e_v42"]["bf16"]
    pb_w4 = t7cb["part_b_28m_e2e_v42"]["sm89_pc_ptk_w4a4"]
    pc_1m = t7cb["part_c_1m_ddr5_eviction_bloom"]

    d_cats = [
        "32M v2 (5×)\nAns Capture",
        "32M v2 (5×)\nJunk Rej.",
        "28M (5×)\nRecall Ret.",
        "1M Bloom (50%)\nEvicted→ESC",
        "Bloom OOKB\n→<ERR_EMPTY>",
    ]
    d_primary = [
        pa_bf["fact_ans_capture_pct"],
        pa_bf["junk_rejection_pct"],
        pb_bf["recall_retention_vs_dense_pct"],
        pc_1m["evicted_fail_closed_of_misses_pct"],
        pb_w4["eviction_512b_bloom"]["ookb_true_empty_tnr_pct"],
    ]
    d_secondary = [
        pa_w4["fact_ans_capture_pct"],
        pa_w4["junk_rejection_pct"],
        pb_w4["recall_retention_vs_dense_pct"],
        pc_1m["evicted_fail_closed_pct"],
        pc_1m["ookb_true_empty_tnr_pct"],
    ]
    xd = np.arange(len(d_cats))
    wd = 0.34
    e1 = ax.bar(xd - wd / 2, d_primary, wd, label="BF16 / Miss-ESC / 512B Bloom", color="#0f766e", edgecolor="white")
    e2 = ax.bar(xd + wd / 2, d_secondary, wd, label="SM89 4-Bit / Overall / 1M (1 MiB) Bloom", color="#2563eb", edgecolor="white")

    for bars in (e1, e2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    ax.axhline(90.0, color="#0f766e", linestyle=":", linewidth=1.0, label="Gate 7C 90% Bar")
    ax.set_ylim(0, 142)
    ax.set_xticks(xd)
    ax.set_xticklabels(d_cats, fontsize=7.8)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("D. Clean-Room CarbonBrain v4.2 (32M v2 + 1M-Entry DDR5 Audit)")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.95)
    ax.text(
        0.43, 0.97,
        "1M DDR5 & Adversarial Hostile Audit:\n"
        f"• 1 MiB Numba Bloom (16.4% fill, 50% fuse=True)\n"
        f"• Core 90-q latency: {pc_1m['core_numba_median_ms']:.4f} ms (p95={pc_1m['core_numba_p95_ms']:.3f} ms)\n"
        "• 28M 4-Bit prose drift: +0.0000 bpb | 0% scale FP loss!\n"
        "• Adv 6-regime catch: keep W_min≥24t & drop q25 bypass!",
        transform=ax.transAxes,
        fontsize=7.2,
        va="top",
        bbox=dict(boxstyle="round,pad=0.30", fc="#eff6ff", ec="#2563eb", lw=0.9),
    )

    fig.suptitle(
        "Round 7 Phase 7.2 Hostile CPU Audit of 3982d7c: 32.00M TrotterSpinor v2 (99.2% OOV!) & 1M CarbonBrain v4.2",
        fontsize=12.1,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.962])

    out_png = os.path.join(_FIG_DIR, "round7_phase72_32m_v2_audit.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved Round 7 Phase 7.2 audit figure -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
