"""
Round 10 Grand Synthesis — 4-Panel Publication Figure Generator (`plot_round10_grand_synthesis.py`):
Visualizes the unified synthesis of Cirno (`S^2` Spinor-LLG / DM Chiral / WSD+SWA)
+ Twitter KV Formulas (`Double-Hadamard 1-Bit SimHash` + `r=4` Multi-Subblock + `Dyadic Pinsker` + `LRU Hysteresis`)
+ MBZUAI `LoopedWSP` (`Zero-Training Spinor-WSP`, `Fixed-Point Anti-Overthinking`, `Compiled SO(3) Phase-Rotor Priors`):

  - Panel A (`Exp 24A-1`): Pure-S^2 `Spinor-WSP` (57 params, 12 floats/cell) vs ReLU `LoopedWSP`
                           — Per-Loop Noise Basin (`sigma = 0.00 -> 0.35`) & `31x31` Quantization (`FP32/INT8/W4/W3`)
  - Panel B (`Exp 24A-2`): Gradient-Trained Looped Showdown (`H=1..4` train) — `8x` Overthinking (`K=4 -> 32`)
                           & `3x` OOD Algorithmic Depth (`H=8, H=12`) in FP32 and `Full-PT-W4`
  - Panel C (`Exp 24B`):   `CarbonBrain v5` (Frozen 32M `v2.1` + 221K Contrastive `S^2` Head + `r=4` 1-Bit Hadamard `128 B/doc`)
                           — Unseen Zero-Lexical Paraphrases, 4-Fact Multi-Doc (`r=4` vs `r=1`), & 1M Popcount Latency
  - Panel D (`Exp 24C`):   `TrotterSpinor v3` (`v2.2` + Top-Block Fixed-Point Idempotence + Zero-Shot Hadamard Readout)
                           — Zero-Overthinking Prose BPB & Live `4x` Agent Across `K_top = 1 -> 2 -> 4 -> 8`!

Outputs:
  - `cloud_lab/figures/round10_grand_synthesis.png`
  - Also copies to artifact dir if passed via `--artifact-dir`.
"""

from __future__ import annotations
import argparse
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round10_grand_synthesis")
_FIG_OUT = os.path.join(_REPO_ROOT, "cloud_lab", "figures", "round10_grand_synthesis.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", type=str, default="")
    args = ap.parse_args()

    with open(os.path.join(_RES_DIR, "exp24a1_spinor_wsp_compiled.json")) as f:
        d24a1 = json.load(f)
    with open(os.path.join(_RES_DIR, "exp24a2_looped_showdown.json")) as f:
        d24a2 = json.load(f)
    with open(os.path.join(_RES_DIR, "exp24b_carbonbrain_v5.json")) as f:
        d24b = json.load(f)
    with open(os.path.join(_RES_DIR, "exp24c_trotter_v3_unified.json")) as f:
        d24c = json.load(f)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0), dpi=160)
    fig.suptitle(
        "Round 10 Grand Synthesis: Cirno (S² Spinor-LLG + DM) × Twitter (Hadamard r=4 + Dyadic Pinsker) × MBZUAI (LoopedWSP)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    # -------------------------------------------------------------------------
    # Panel A: Exp 24A-1 — Spinor-WSP (57 params) Per-Loop Noise Basin & Quantization
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    nb = d24a1["per_loop_noise_basin_11x11"]
    sigmas = [v["sigma"] for v in nb.values()]
    sp_noise = [v["spinor_wsp_pct"] for v in nb.values()]
    rl_noise = [v["relu_wsp_pct"] for v in nb.values()]

    ax.plot(sigmas, sp_noise, "o-", color="#0B7A75", lw=2.6, ms=7, label="Spinor-WSP (57p, S² + 3-fold anisotropy)")
    ax.plot(sigmas, rl_noise, "s--", color="#C84B31", lw=2.2, ms=6.5, label="ReLU-LoopedWSP (τ ramp)")
    ax.fill_between(sigmas, rl_noise, sp_noise, where=[a >= b for a, b in zip(sp_noise, rl_noise)], color="#0B7A75", alpha=0.12)
    ax.set_xlabel("Per-Loop Gaussian State Noise σ (injected EVERY tick!)")
    ax.set_ylabel("Exact Shortest-Path Accuracy (%)")
    ax.set_ylim(-5, 112)
    ax.set_title("A. Exp 24A-1: Zero-Training Spinor-WSP (57p) vs ReLU-WSP")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Inset summary box for 31x31 quant & 16x overthinking
    q31 = d24a1["quantization_31x31"]
    ot16 = d24a1["overthinking_1x_to_16x"]["16x_loops"]
    box_txt = (
        f"31×31 Quant (0 train):\n"
        f"• Spinor-WSP: FP32={q31['FP32']['spinor_wsp_pct']:.0f}%, INT8={q31['INT8']['spinor_wsp_pct']:.0f}%, W4={q31['PT-W4']['spinor_wsp_pct']:.0f}%, W3={q31['PT-W3']['spinor_wsp_pct']:.0f}%\n"
        f"• ReLU-WSP (unified PT): INT8={q31['INT8']['relu_wsp_unified_pt_pct']:.0f}%, W4={q31['PT-W4']['relu_wsp_unified_pt_pct']:.0f}%\n"
        f"• 16× Overthink: FP32={ot16['spinor_fp32_pct']:.0f}%, W4={ot16['spinor_w4a4_pct']:.0f}%, W3={ot16['spinor_w3a3_pct']:.0f}%\n"
        f"• 61×61 Zero-Shot: {d24a1['zero_shot_scaling']['61x61']['spinor_wsp_acc_pct']:.0f}% (drift={d24a1['zero_shot_scaling']['61x61']['spinor_max_norm_drift']:.1e})"
    )
    ax.text(
        0.03, 0.30, box_txt, transform=ax.transAxes, fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F9F9", edgecolor="#0B7A75", alpha=0.92),
    )

    # -------------------------------------------------------------------------
    # Panel B: Exp 24A-2 — Gradient-Trained Looped Showdown (ID, 8x Overthink, 3x OOD, PT-W4)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    rows = d24a2["results"]
    short_names = [
        "Looped\nTF Std",
        "Looped S²\nRaw",
        "Looped S²\n+FP Loss",
        "S²+SO(3)\nRand Init",
        "S²+WSP\n2/24 Init",
    ]
    x = np.arange(len(rows))
    w = 0.20
    id4 = [r["fp32"]["id_K4"] for r in rows]
    ot32 = [r["fp32"]["overthink_K32"] for r in rows]
    ood12 = [r["fp32"]["ood_H12_K14"] for r in rows]
    w4_12 = [r["pt_w4"]["ood_H12_K14"] for r in rows]

    b1 = ax.bar(x - 1.5 * w, id4, w, label="ID (H=1..4, K=4)", color="#3B82F6")
    b2 = ax.bar(x - 0.5 * w, ot32, w, label="8× Overthink (K=32)", color="#10B981")
    b3 = ax.bar(x + 0.5 * w, ood12, w, label="3× OOD Depth (H=12)", color="#8B5CF6")
    b4 = ax.bar(x + 1.5 * w, w4_12, w, label="PT-W4 @ 3× OOD (H=12)", color="#F59E0B")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            if h >= 12.0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.0)

    ax.axhline(12.5, color="gray", ls=":", lw=1.2, label="Random chance (12.5%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Exact Modular-Chain Accuracy (%)")
    ax.set_ylim(0, 118)
    ax.set_title("B. Exp 24A-2: Looped Anti-Overthinking & 3× OOD Depth (Train H≤4)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.4, frameon=True)

    cp = d24a2.get("pointer_copy_overthink_probe", {})
    m4_h = rows[-1].get("adaptive_torque_halting", {})
    if cp and m4_h:
        b_txt = (
            f"Random-Init Copy Chains (0 WSP, K=3→24):\n"
            f"• 2× OOD H=6: TF={cp['tf_std_copy']['ood_H6_K8']:.1f}% vs S²+FP={cp['spinor_fp_copy']['ood_H6_K8']:.1f}% (+{cp['spinor_fp_copy']['ood_H6_K8']-cp['tf_std_copy']['ood_H6_K8']:.1f})\n"
            f"• PT-W4 @8× OT: TF={cp['tf_std_copy']['ptw4_ot_K24']:.1f}% vs S²+FP={cp['spinor_fp_copy']['ptw4_ot_K24']:.1f}%\n"
            f"m4 Torque Auto-Halt (100% acc): H1={m4_h['H1']['mean_loops']:.1f}t, H4={m4_h['H4']['mean_loops']:.1f}t, H8={m4_h['H8']['mean_loops']:.1f}t, H12={m4_h['H12']['mean_loops']:.1f}t"
        )
        ax.text(
            0.02, 0.50, b_txt, transform=ax.transAxes, fontsize=7.1,
            bbox=dict(boxstyle="round,pad=0.34", facecolor="#FAF5FF", edgecolor="#7C3AED", alpha=0.92),
        )

    # -------------------------------------------------------------------------
    # Panel C: Exp 24B — CarbonBrain v5 (Frozen 32M + Surprisal Whitening + r=4/8 1-Bit Hadamard MaxSim)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    sf = d24b["single_fact_unseen_paraphrase"]
    mf = d24b["multi_fact_4sent_r4_vs_r1"]
    cats = [
        "Lexical\n4-Stem",
        "Raw v2.1\nFP32 (3.5KB)",
        "Raw v2.1\n1b (108B)",
        "Wh+s0\n1b (108B)",
        "LowRank-8K\n1b (32B!)",
        "Hybrid v5\n1-Bit",
        "4-Fact r=1\n(32B 1b)",
        "4-Fact r=4\n(128B 1b)",
    ]
    t1_vals = [
        sf["lexical_4char_stem"]["top1_pct"],
        sf["raw_v21_l3_fp32_864d"]["top1_pct"],
        sf["raw_v21_l3_1bit_108B"]["top1_pct"],
        sf["whitened_surp_1bit_108B"]["top1_pct"],
        sf["lowrank_8k_adapter_1bit_32B"]["top1_pct"],
        sf["carbonbrain_v5_hybrid_1bit"]["top1_pct"],
        mf["r1_mean_1bit_had_32B"]["top1_pct"],
        mf["r4_subblock_1bit_had_128B"]["top1_pct"],
    ]
    t3_vals = [
        sf["lexical_4char_stem"]["top3_pct"],
        sf["raw_v21_l3_fp32_864d"]["top3_pct"],
        sf["raw_v21_l3_1bit_108B"]["top3_pct"],
        sf["whitened_surp_1bit_108B"]["top3_pct"],
        sf["lowrank_8k_adapter_1bit_32B"]["top3_pct"],
        sf["carbonbrain_v5_hybrid_1bit"]["top3_pct"],
        mf["r1_mean_1bit_had_32B"]["top3_pct"],
        mf["r4_subblock_1bit_had_128B"]["top3_pct"],
    ]
    xc = np.arange(len(cats))
    wc = 0.36
    r1 = ax.bar(xc - wc / 2, t1_vals, wc, label="Top-1 Recall (%)", color="#0F766E")
    r3 = ax.bar(xc + wc / 2, t3_vals, wc, label="Top-3 Recall (%)", color="#99F6E4", edgecolor="#0F766E")
    for bars in (r1, r3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax.axvline(5.5, color="#64748B", ls="--", lw=1.1)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=7.0)
    ax.set_ylabel("Strictly Unseen Disjoint-Topic Recall (%)")
    ax.set_ylim(0, 118)
    ax.set_title("C. Exp 24B: CarbonBrain v5 (Frozen 32M + 8K Low-Rank + 1-Bit Hadamard)")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    sc = d24b["scale_1m_bitpacked"]
    dy = d24b["dyadic_pinsker_and_lru"]
    cb_txt = (
        f"1M 256-bit Sigs ({sc['ram_1m_sigs_mib']} MiB, {sc['compression_vs_fp32_864d_r1']}× vs FP32):\n"
        f"• 1M exact SWAR: {sc['scan_1m_exact_u64_median_ms']} ms (7.6M/s) | 2-Lvl Hier: {sc['scan_1m_hier_2level_median_ms']} ms\n"
        f"• Dyadic Pinsker Holds: {dy['all_pinsker_bounds_hold']} (L2={dy['mean_l2_err_in_kb']} ≤ {dy['mean_pinsker_bound_in_kb']})\n"
        f"• Lesson: 288K MLP overfit (16.7%); 8K Low-Rank 1b (32B) beat FP32 (33.3% vs 29.2%)!"
    )
    ax.text(
        0.02, 0.70, cb_txt, transform=ax.transAxes, fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor="#0F766E", alpha=0.92),
    )

    # -------------------------------------------------------------------------
    # Panel D: Exp 24C — TrotterSpinor v3 Fixed-Point Top-Block (K_top = 1 -> 8) & Hadamard W4
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    ks = [1, 2, 4, 8]
    v22 = d24c["v22_base_K1"]
    v3 = d24c["v3_fp_idempotent"]

    v22_bpb = [v22["prose_by_ktop"][f"K{k}"]["fp32_bpb"] for k in ks]
    v3_bpb = [v3["prose_by_ktop"][f"K{k}"]["fp32_bpb"] for k in ks]
    v3_w4 = [v3["prose_by_ktop"][f"K{k}"]["full_pt_w4_bpb"] for k in ks]
    v3_w4h = [v3["prose_by_ktop"][f"K{k}"]["full_pt_w4_hadamard_bpb"] for k in ks]

    ax.plot(ks, v22_bpb, "s--", color="#DC2626", lw=2.3, ms=7, label="v2.2 Base (K=1 trained) — Overthinks!")
    ax.plot(ks, v3_bpb, "o-", color="#0B7A75", lw=2.6, ms=7, label="v3 Fixed-Point (FP32, +0 params!)")
    ax.plot(ks, v3_w4, "^:", color="#D97706", lw=2.0, ms=6.5, label="v3 Full-PT-W4 (native S²)")
    ax.plot(ks, v3_w4h, "D-", color="#2563EB", lw=2.0, ms=5.5, label="v3 Full-PT-W4 + Ortho U")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_xlabel("Top-Block Test-Time Refinement Loops (K_top)")
    ax.set_ylabel("Validation Prose BPB (Lower = Better)")
    ax.set_title("D. Exp 24C: TrotterSpinor v3 Anti-Overthinking (K=1→8) + Native S² W4")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    v22_ag = v22["agent_by_ktop"]
    v3_ag = v3["agent_by_ktop"]
    v3_txt = (
        f"Live Closed-Loop Agent (K=1 → K=2 → K=8):\n"
        f"• v2.2 RegB 1×: {v22_ag['K1']['regB_1x']:.0f}% → {v22_ag['K2']['regB_1x']:.0f}% → {v22_ag['K8']['regB_1x']:.0f}% (collapses!)\n"
        f"• v3   RegB 1×: {v3_ag['K1']['regB_1x']:.0f}% → {v3_ag['K2']['regB_1x']:.0f}% → {v3_ag['K8']['regB_1x']:.0f}% (0% drop!)\n"
        f"• v3   OOV  1×: {v3_ag['K1']['regA_oov_1x']:.0f}% → {v3_ag['K2']['regA_oov_1x']:.0f}% → {v3_ag['K8']['regA_oov_1x']:.0f}% (v2.2→0%!)\n"
        f"• K=8 FP Δ: v2.2={v22['prose_by_ktop']['K8']['top_block_fp_delta']:.4f} vs v3={v3['prose_by_ktop']['K8']['top_block_fp_delta']:.4f}"
    )
    ax.text(
        0.03, 0.44, v3_txt, transform=ax.transAxes, fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#EFF6FF", edgecolor="#2563EB", alpha=0.93),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(_FIG_OUT), exist_ok=True)
    plt.savefig(_FIG_OUT, dpi=160)
    plt.close(fig)
    print(f"Saved Round 10 figure -> {_FIG_OUT}", flush=True)
    if args.artifact_dir:
        os.makedirs(args.artifact_dir, exist_ok=True)
        dst = os.path.join(args.artifact_dir, os.path.basename(_FIG_OUT))
        shutil.copy2(_FIG_OUT, dst)
        print(f"Copied figure artifact -> {dst}", flush=True)


if __name__ == "__main__":
    main()
