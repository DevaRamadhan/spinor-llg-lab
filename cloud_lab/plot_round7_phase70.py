"""
Plot Round 7 Phase 7.0 Results (`Exp 19` + `Exp 19C` Wider Cluster-Delta + Geodesic Copy OOV Shootout
& `Exp 20` Clean-Room `CarbonBrain v4.2` Salience Write-Gate + Ambient Noise + 512B Bloom Eviction).

Outputs:
  cloud_lab/figures/round7_phase70_oov_and_v42.png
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
_R7_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round7")
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
os.makedirs(_FIG_DIR, exist_ok=True)


def main():
    with open(os.path.join(_R7_DIR, "exp19_summary.json"), "r", encoding="utf-8") as f:
        e19 = json.load(f)
    with open(os.path.join(_R7_DIR, "exp19c_summary.json"), "r", encoding="utf-8") as f:
        e19c = json.load(f)
    with open(os.path.join(_R7_DIR, "exp20_summary.json"), "r", encoding="utf-8") as f:
        e20 = json.load(f)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.9,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # =========================================================================
    # Panel A: Exp 19A — V=1,024 Tied BPE Prose Ablation Ladder (FP32 vs 4-Bit)
    # =========================================================================
    ax = axes[0, 0]
    m19 = e19["models"]
    order = [
        "trotter_g4_base",
        "trotter_g4_tau",
        "trotter_g8_tau",
        "trotter_g16_tau",
        "trotter_g8_v2_copy",
        "trotter_g16_v2_copy",
        "flat_deltanet_4x1",
        "alibi_gpt_4x1",
    ]
    short_lbls = [
        "g4\nBase",
        "g4\n+τ",
        "g8\n+τ",
        "g16\n+τ",
        "g8\nv2Copy",
        "g16\nv2Copy",
        "Flat\nDeltaNet",
        "ALiBi\nGPT",
    ]
    x = np.arange(len(order))
    w = 0.26

    fp32 = [m19[k]["stage_19a_prose"]["fp32_1x"]["bpb"] for k in order]
    pt4 = [m19[k]["stage_19a_prose"]["t5e_pt_w4a4"]["bpb"] for k in order]
    fpt4 = [m19[k]["stage_19a_prose"]["full_pt_w4a4"]["bpb"] for k in order]

    b1 = ax.bar(x - w, fp32, w, label="FP32 Clean (V=1,024 BPE)", color="#1e293b", edgecolor="white")
    b2 = ax.bar(x, pt4, w, label="T5E 1-Scalar PT-W4A4", color="#0f766e", edgecolor="white")
    b3 = ax.bar(x + w, fpt4, w, label="Full 1-Scalar PT-W4A4", color="#f59e0b", edgecolor="white")

    for idx_b, bar in enumerate(b1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() * 0.38, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0f172a")
    for idx_b, bar in enumerate(b2):
        h = bar.get_height()
        delta = pt4[idx_b] - fp32[idx_b]
        lbl = "+.00" if abs(delta) < 0.005 else f"{delta:+.2f}"
        clr = "#0f766e" if delta < 0.02 else "#dc2626"
        ax.text(bar.get_x() + bar.get_width() * 0.62, h + 0.018, lbl, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=clr)

    ax.axhline(m19["flat_deltanet_4x1"]["stage_19a_prose"]["fp32_1x"]["bpb"], color="#dc2626", linestyle=":", linewidth=1.1, label="Flat-DeltaNet FP32 (2.824)")
    ax.set_ylim(2.60, 3.17)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, fontsize=8.0)
    ax.set_ylabel("Held-Out BPE Byte-Equiv. BPB (↓ better)")
    ax.set_title("A. Exp 19A (Track 7A): V=1,024 BPE Prose Ladder (τ_out & Wider Clusters)")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.4, ncol=2, framealpha=0.95)
    ax.text(
        0.53, 0.96,
        "B7-2 Cured (260K, 0.99× FLOPs):\n"
        "• τ_out cuts −0.21 bpb (2.99 → 2.76)\n"
        "• Beats Flat-DeltaNet & ALiBi in FP32\n"
        "• g16+τ / v2Copy: +0.000 PT-W4 loss!",
        transform=ax.transAxes,
        fontsize=7.4,
        va="top",
        bbox=dict(boxstyle="round,pad=0.30", fc="#f0fdfa", ec="#0f766e", lw=0.9),
    )

    # =========================================================================
    # Panel B: Exp 19C — Converged 4-Finalist Regime B & Regime A Zero-Shot OOV
    # =========================================================================
    ax = axes[0, 1]
    mc = e19c["models"]
    f_order = ["trotter_g4_base", "alibi_gpt_4x1", "flat_deltanet_4x1", "trotter_g16_v2_copy"]
    f_lbls = [
        "g4 Base\n(Round 6)",
        "ALiBi-GPT\n(4L Full KV)",
        "Flat-DeltaNet\n(4L 40×40)",
        "Trotter v2\n(g16 64×48 Copy)",
    ]
    xf = np.arange(len(f_order))
    wf = 0.19

    rb_1x = [100.0 * mc[k]["regime_b_1x_fp32"]["all_acc"] for k in f_order]
    rb_2x = [100.0 * mc[k]["regime_b_2x_fp32"]["all_acc"] for k in f_order]
    ra_1x = [100.0 * mc[k]["regime_a_oov_1x_fp32"]["all_acc"] for k in f_order]
    ra_2x = [100.0 * mc[k]["regime_a_oov_2x_fp32"]["all_acc"] for k in f_order]
    ra_fpt4 = [100.0 * mc[k]["regime_a_oov_1x_full_pt_w4"]["all_acc"] for k in f_order]

    c1 = ax.bar(xf - 1.5 * wf, rb_1x, wf, label="Regime B In-Vocab (1× FP32)", color="#64748b", edgecolor="white")
    c2 = ax.bar(xf - 0.5 * wf, rb_2x, wf, label="Regime B In-Vocab (2× OOD)", color="#94a3b8", edgecolor="white")
    c3 = ax.bar(xf + 0.5 * wf, ra_1x, wf, label="Regime A Zero-Shot OOV (1× FP32)", color="#0f766e", edgecolor="white")
    c4 = ax.bar(xf + 1.5 * wf, ra_fpt4, wf, label="Regime A OOV (Full 1-Scalar PT-W4!)", color="#f59e0b", edgecolor="white")

    for bars in (c1, c2, c3, c4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    ax.axhline(75.0, color="#dc2626", linestyle="--", linewidth=1.0, label="Gate 7A OOV Target (75%)")
    ax.set_ylim(0, 128)
    ax.set_xticks(xf)
    ax.set_xticklabels(f_lbls, fontsize=8.3)
    ax.set_ylabel("Live Closed-Loop Tool-Agent Accuracy (%)")
    ax.set_title("B. Exp 19C (Track 7A): Converged Regime A Zero-Shot OOV Shootout")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.3, ncol=2, framealpha=0.95)
    ax.text(
        0.02, 0.72,
        f"Trotter v2 (260K, 513kF = 0.99×):\n"
        f"• RegB 1×/2×/PT4: 100% / 96% / 100%\n"
        f"• RegA OOV 1×/2×: 68.8% / 75.0%\n"
        f"• Full-PT-W4 OOV: 68.8% (0.0% drop!)\n"
        f"• S_act={mc['trotter_g16_v2_copy']['peak_s_act']:.1f}, κ₄={mc['trotter_g16_v2_copy']['peak_kappa4']:+.1f}, λ={mc['trotter_g16_v2_copy']['so3_kick']['lyap_per_layer']:+.2f}/L",
        transform=ax.transAxes,
        fontsize=7.3,
        va="top",
        bbox=dict(boxstyle="round,pad=0.30", fc="#fffbeb", ec="#d97706", lw=0.9),
    )

    # =========================================================================
    # Panel C: Exp 20A — CarbonBrain v4.2 5× Selective Write & Junk Immunity
    # =========================================================================
    ax = axes[1, 0]
    p_bpe = e20["bpe_32m_write_gate"]["policies"]
    p_e2e_w4 = e20["end_to_end_28m_w4a4"]["downstream_write_gate"]
    p_keys = ["dense_100pct", "random_20pct", "naive_surprisal_top20pct", "carbonbrain_v42_salience_noise_gate"]
    p_lbls = [
        "Dense 100%\n(1.0× RAM)",
        "Random 20%\n(5.0× RAM)",
        "Naive Surprisal\nTop-20% (5.0×)",
        "CarbonBrain v4.2\nSalience+Noise (5.0×)",
    ]
    xp = np.arange(len(p_keys))
    wp = 0.25

    fact_cap = [p_bpe[k]["fact_ans_capture_pct"] for k in p_keys]
    junk_rej = [p_bpe[k]["junk_rejection_pct"] for k in p_keys]
    dense_rec = max(1e-6, p_e2e_w4["dense_100pct"]["paraphrase_full_ans_pct"])
    rec_ret = [100.0 * p_e2e_w4[k]["paraphrase_full_ans_pct"] / dense_rec for k in p_keys]

    g1 = ax.bar(xp - wp, fact_cap, wp, label="32M BPE Answer Capture (%)", color="#0f766e", edgecolor="white")
    g2 = ax.bar(xp, junk_rej, wp, label="Base64/SHA/UUID Junk Rejected (%)", color="#2563eb", edgecolor="white")
    g3 = ax.bar(xp + wp, rec_ret, wp, label="28M 4-Bit Paraphrase Recall Ret. (%)", color="#f59e0b", edgecolor="white")

    for bars in (g1, g2, g3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax.axhline(90.0, color="#0f766e", linestyle=":", linewidth=1.0, label="Gate 7B Recall Bar (90%)")
    ax.set_ylim(0, 140)
    ax.set_xticks(xp)
    ax.set_xticklabels(p_lbls, fontsize=8.1)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("C. Exp 20A (Track 7B): 5.0× Selective Write Compression & Junk Immunity")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.3, ncol=2, framealpha=0.95)
    ax.text(
        0.65, 0.97,
        f"v4.2 on Real 32M/28M:\n"
        f"• 28M 4-Bit cap: {p_e2e_w4['carbonbrain_v42_salience_noise_gate']['fact_ans_capture_pct']:.1f}%\n"
        f"• Drift: {p_e2e_w4['carbonbrain_v42_salience_noise_gate']['prose_drift_bpb']:+.4f} bpb",
        transform=ax.transAxes,
        fontsize=7.3,
        va="top",
        bbox=dict(boxstyle="round,pad=0.28", fc="#eff6ff", ec="#2563eb", lw=0.9),
    )

    # =========================================================================
    # Panel D: Exp 20B — 512B Fail-Closed Bloom Eviction + v4.1 Entity-Guard (4-Bit)
    # =========================================================================
    ax = axes[1, 1]
    ev = e20["end_to_end_28m_w4a4"]["eviction_3way_routing"]
    r_keys = ["v40_raw_simhash", "v41_entity_guard_only", "v42_entity_guard_plus_bloom"]
    r_lbls = [
        "CarbonBrain v4.0\n(Raw SimHash)",
        "CarbonBrain v4.1\n(+Entity-Guard)",
        f"CarbonBrain v4.2\n(+Guard + {ev['bloom_bytes']}B Bloom)",
    ]
    xr = np.arange(len(r_keys))
    wr = 0.25

    act_hit = [ev[k]["active_hit_pct"] for k in r_keys]
    ev_esc = [ev[k]["evicted_fail_closed_pct"] for k in r_keys]
    ookb_tnr = [ev[k]["ookb_true_empty_tnr_pct"] for k in r_keys]

    d1 = ax.bar(xr - wr, act_hit, wr, label="Active KB Paraphrase Hit (%)", color="#1e293b", edgecolor="white")
    d2 = ax.bar(xr, ev_esc, wr, label="Evicted Fact → <ERR_EVICTED> (%)", color="#7c3aed", edgecolor="white")
    d3 = ax.bar(xr + wr, ookb_tnr, wr, label="Never-Seen OOKB → <ERR_EMPTY> TNR (%)", color="#0f766e", edgecolor="white")

    for bars in (d1, d2, d3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_ylim(0, 128)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=8.4)
    ax.set_ylabel("3-Way Routing Accuracy in 4-Bit (%)")
    ax.set_title("D. Exp 20B (Track 7B): 512B Fail-Closed Bloom Eviction + Entity-Guard")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.95)
    ax.text(
        0.55, 0.97,
        f"512-Byte Eviction Boundary:\n"
        f"• Fill @ 30 evicted: {100*ev['bloom_fill_ratio_at_30_evicted']:.1f}%\n"
        f"• 50% Fuse: +{ev['fuse_triggers_after_extra_stems']} stems\n"
        f"• Fuse verified: {ev['fuse_fail_closed_verified']}\n"
        f"• Probe: {ev['v42_entity_guard_plus_bloom']['bloom_median_us']:.1f} µs | 0% silent loss",
        transform=ax.transAxes,
        fontsize=7.4,
        va="top",
        bbox=dict(boxstyle="round,pad=0.30", fc="#f5f3ff", ec="#7c3aed", lw=0.9),
    )

    fig.suptitle(
        "Round 7 Phase 7.0 Breakthroughs: Wider Spinor-Cluster Delta + Geodesic Copy (Exp 19/19C) & CarbonBrain v4.2 (Exp 20)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
        color="#0f172a",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.962])

    out_png = os.path.join(_FIG_DIR, "round7_phase70_oov_and_v42.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved Round 7 Phase 7.0 figure -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
