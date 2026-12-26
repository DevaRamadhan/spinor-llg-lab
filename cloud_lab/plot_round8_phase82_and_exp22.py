"""
Plot 4-Panel Round 8 Phase 8.2 Figure:
  - Panel A: Round 7 v2 vs Round 8 v2.1 32.00M Silicon & Pure-CPU Audit (up to 6x Extreme = 1,783 tok!)
  - Panel B: Phase 8.1b Masked Block-Doubling WY C=32 Triton Prefill Throughput (up to 2.66x > ALiBi at 0.0000 BPB drift!)
  - Panel C: Exp 22 Clean-Room Cirno 2x2 Factorial (Prose + Zero-Shot Dyadic K=2, 1x OOV, 4x OOD & S_act/kappa4!)
  - Panel D: Per-Block Live gamma^500 >= 10% Cluster Survival & Max Half-Life (Round 7 v2 vs Round 8 v2.1!)

Outputs:
  cloud_lab/figures/round8_phase82_audit_and_exp22_cirno.png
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
    audit_p = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round8", "audit_round8_track8ab_32m.json")
    exp22_p = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round8", "exp22_summary.json")
    wy_p = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8a", "wy_prefill_32m_v21_speed_bench.json")
    t8b_p = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8b", "track8b_agent32m_v21_summary.json")

    audit = json.load(open(audit_p))
    exp22 = json.load(open(exp22_p))
    wy = json.load(open(wy_p))
    t8b = json.load(open(t8b_p))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6), dpi=180)
    fig.patch.set_facecolor("#FAFBFD")
    for ax in axes.flat:
        ax.set_facecolor("#FFFFFF")
        ax.grid(axis="y", linestyle="--", alpha=0.28, color="#8C96A5")
        ax.set_axisbelow(True)

    # -------------------------------------------------------------------------
    # Panel A: Round 7 v2 vs Round 8 v2.1 (32.00M Silicon + Pure-CPU Hostile Audit!)
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    cats = [
        "RegB 4x\nBF16\n(Silicon)",
        "RegB 4x\nPT-W4\n(Silicon)",
        "RegA OOV 4x\nBF16\n(Silicon)",
        "RegA OOV 4x\nPT-W4\n(Silicon)",
        "CPU OOV 4x\nv1@827t\n(Full-W4)",
        "CPU OOV 4x\nAll Slots\n(Full-W4)",
        "CPU OOV 6x\n1,783t v1\n(FP32)",
        "CPU Evict\n4x OOV\n(T5E-PT4)",
    ]
    r7_vals = [77.3, 64.8, 67.2, 64.1, 41.7, 41.7, 0.0, 0.0]
    r8_vals = [
        100.0 * t8b["regime_b_2m_entity"]["live_bf16_4x_ood"]["all_acc"],
        100.0 * t8b["regime_b_2m_entity"]["live_sm89_t5e_pt_w4a4_4x"]["all_acc"],
        100.0 * t8b["regime_a_zero_shot_oov"]["live_bf16_4x_ood"]["all_acc"],
        100.0 * t8b["regime_a_zero_shot_oov"]["live_sm89_t5e_pt_w4a4_4x"]["all_acc"],
        audit["math_3tool_slot_microscope_oov_cpu"]["4x_full_pt_w4a4"]["v1_pct"],
        audit["math_3tool_slot_microscope_oov_cpu"]["4x_full_pt_w4a4"]["all_slots_pct"],
        audit["math_3tool_slot_microscope_oov_cpu"]["6x_extreme_fp32"]["v1_pct"],
        100.0 * audit["closed_loop_evicted_vs_empty_oov_cpu"]["4x_t5e_pt_w4a4"]["evicted_e2e_acc"],
    ]
    x = np.arange(len(cats))
    w = 0.37
    b1 = ax.bar(x[:6] - w / 2, r7_vals[:6], w, color="#94A3B8", edgecolor="#475569", linewidth=0.8, label="Round 7 v2 (32M, uniform gamma)")
    b2 = ax.bar(x + w / 2, r8_vals, w, color="#0D9488", edgecolor="#115E59", linewidth=0.9, label="Round 8 v2.1 (32M, RG gamma + sparse beta)")
    # Center the last two R8-only bars cleanly
    b2[6].set_x(x[6] - w / 2)
    b2[7].set_x(x[7] - w / 2)
    b2[6].set_facecolor("#0284C7")
    b2[6].set_edgecolor("#075985")
    b2[7].set_facecolor("#7C3AED")
    b2[7].set_edgecolor("#4C1D95")

    for i in range(6):
        ax.text(x[i] - w / 2, r7_vals[i] + 1.5, f"{r7_vals[i]:.1f}", ha="center", va="bottom", fontsize=7.3, color="#475569", fontweight="bold")
    for i, bar in enumerate(b2):
        cx = bar.get_x() + bar.get_width() / 2
        val = r8_vals[i]
        ax.text(cx, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#0F172A", fontweight="bold")

    ax.axhline(90.0, color="#DC2626", linestyle=":", linewidth=1.1, alpha=0.85, label="Gate 8B 4x OOD bar (90%)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.7)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Exact Task / Slot Accuracy (%)")
    ax.set_title("A. Gate 8B Silicon & Pure-CPU Hostile Audit (32.00M, 0 Extra Params)")
    ax.legend(loc="lower left", framealpha=0.93, ncol=1)
    ax.text(
        0.99, 0.97,
        "O(1) CPU Stream Parity: 5.72e-6 (0 KV!)\n6x Extreme 1,783t All-Slots: 91.7%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFEFF", edgecolor="#0891B2", lw=0.9),
    )

    # -------------------------------------------------------------------------
    # Panel B: Phase 8.1b Masked Block-Doubling WY C=32 Triton Prefill Speedup
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    e2e = wy["e2e_32m_v21"]
    labels_b = [
        "ALiBi-GPT\n32M T5E-W4\n(B1x2048)",
        "Flat-DeltaNet\n32M T5E-W4\n(B1x2048)",
        "v2.1 Seq Scan\ng=16 T5E-W4\n(B1x2048)",
        "v2.1 WY C=32\nIEEE T5E-INT8\n(B1x2048)",
        "v2.1 WY C=32\nTF32 T5E-BF16\n(B1x2048)",
        "v2.1 WY C=32\nTF32 T5E-INT8\n(B2x1024)",
    ]
    toks_k = [
        41.5,
        43.5,
        e2e["seq_vtiled_ref"]["t5e_bf16_w4_B1x2048_tok_s"] / 1000.0,
        e2e["wy_C32_ieee"]["t5e_int8_w4_B1x2048_tok_s"] / 1000.0,
        e2e["wy_C32_tf32"]["t5e_bf16_w4_B1x2048_tok_s"] / 1000.0,
        e2e["wy_C32_tf32"]["t5e_int8_w4_B2x1024_tok_s"] / 1000.0,
    ]
    ratios_b = [1.00, 1.05, 1.50, 2.42, 2.66, 3.05]
    colors_b = ["#94A3B8", "#64748B", "#0EA5E9", "#0D9488", "#059669", "#15803D"]
    xb = np.arange(len(labels_b))
    bars_b = ax.bar(xb, toks_k, width=0.58, color=colors_b, edgecolor="#1E293B", linewidth=0.85)
    for bar, tk, rat in zip(bars_b, toks_k, ratios_b):
        ax.text(
            bar.get_x() + bar.get_width() / 2, tk + 2.2,
            f"{tk:.1f}k\n({rat:.2f}x)",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A",
        )
    ax.axhline(83.0, color="#DC2626", linestyle=":", linewidth=1.2, alpha=0.85, label="Gate 8B 2.0x > ALiBi target (83.0k tok/s)")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=7.8)
    ax.set_ylim(0, 148)
    ax.set_ylabel("End-to-End Throughput (k tok/s, RTX 4060 SM 8.9)")
    ax.set_title("B. Phase 8.1b WY C=32 Triton Prefill (Full g=16, 0.0000 BPB Drift!)")
    ax.legend(loc="upper left", framealpha=0.93)
    ax.text(
        0.02, 0.80,
        "Kernel speedup: 9.99x (3.73ms -> 0.37ms)\n"
        "Pure-CPU Schur parity: 3.73e-8 (collinear!)\n"
        "WT103 2x BPB: 1.4117 BF16 / 1.4170 W4",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor="#16A34A", lw=0.9),
    )

    # -------------------------------------------------------------------------
    # Panel C: Exp 22 Clean-Room Cirno 2x2 Factorial (Honest Trade-Off!)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    m_keys = [
        "v21_champion_adamw",
        "v22_mobius_s0_adamw",
        "v22_kron_polar_wsd",
        "v22_combo_mobius_kron_wsd",
    ]
    m_lbls = [
        "v2.1 Champion\n(AdamW+Cos)\nProse 3.146",
        "v2.2 Mobius+S0\n(AdamW+Cos)\nProse 3.135*",
        "v2.2 Kron-Polar\n(WSD 1-sqrt)\nProse 3.185",
        "v2.2 Full Combo\n(Mob+Kron+WSD)\nProse 3.119",
    ]
    regA_1x = [100.0 * exp22["models"][k]["regime_a_oov_1x_fp32"]["all_acc"] for k in m_keys]
    regB_1x = [100.0 * exp22["models"][k]["regime_b_1x_fp32"]["all_acc"] for k in m_keys]
    regB_4x = [100.0 * exp22["models"][k]["regime_b_4x_fp32"]["all_acc"] for k in m_keys]
    evict_1x = [100.0 * exp22["models"][k]["regime_b_1x_fp32"]["evicted_cold_branch_acc"] for k in m_keys]
    s_acts = [exp22["models"][k]["peak_s_act"] for k in m_keys]
    k4s = [exp22["models"][k]["peak_kappa4"] for k in m_keys]

    xc = np.arange(len(m_keys))
    wc = 0.20
    c1 = ax.bar(xc - 1.5 * wc, regB_1x, wc, color="#0284C7", edgecolor="#075985", lw=0.7, label="RegB 1x (FP32)")
    c2 = ax.bar(xc - 0.5 * wc, regA_1x, wc, color="#0D9488", edgecolor="#115E59", lw=0.7, label="RegA Zero-Shot OOV 1x")
    c3 = ax.bar(xc + 0.5 * wc, regB_4x, wc, color="#F59E0B", edgecolor="#B45309", lw=0.7, label="RegB 4x OOD (FP32)")
    c4 = ax.bar(xc + 1.5 * wc, evict_1x, wc, color="#7C3AED", edgecolor="#4C1D95", lw=0.7, label="Evicted -> Cold Branch")

    for bars in (c1, c2, c3, c4):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    # Annotate S_act / kappa4 above each model cluster
    for i in range(len(m_keys)):
        extra = "\n*Dyadic K=2: 3.105!" if i == 1 else ""
        fc = "#ECFDF5" if s_acts[i] < 5.0 else "#F8FAFC"
        ec = "#059669" if s_acts[i] < 5.0 else "#94A3B8"
        ax.text(
            xc[i], 128.5,
            f"S_act={s_acts[i]:.1f}, k4=+{k4s[i]:.1f}{extra}",
            ha="center", va="top", fontsize=7.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=fc, edgecolor=ec, lw=0.8),
        )

    ax.set_xticks(xc)
    ax.set_xticklabels(m_lbls, fontsize=7.8)
    ax.set_ylim(0, 136)
    ax.set_ylabel("Toy Agent Accuracy (%)")
    ax.set_title("C. Exp 22 Clean-Room Cirno 2x2 Filter (M1=8.9e-16, M2=1.9e-13)")
    ax.legend(loc="lower left", ncol=2, framealpha=0.94)

    # -------------------------------------------------------------------------
    # Panel D: Per-Block Live gamma^500 >= 10% Survival (Round 7 v2 vs Round 8 v2.1)
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    blks = np.arange(4)
    blk_lbls = ["Block 0\n(14 clus.)", "Block 1\n(14 clus.)", "Block 2\n(12 clus.)", "Block 3\n(14 clus.)"]
    # Exact Round 7 v2 pure-CPU audit numbers (from round7_silicon_3982d7c_audit.md)
    r7_surv = [0, 1, 2, 4]
    r8_base_surv = [r["n_surv_ge10pct_at_500"] for r in audit["horizon_spectrum_base_cpu"]]
    r8_ag_surv = [r["n_surv_ge10pct_at_500"] for r in audit["horizon_spectrum_agent_cpu"]]
    r8_ag_hl = [r["max_hl_tok"] for r in audit["horizon_spectrum_agent_cpu"]]
    r8_ag_ew = [r["ewald_max_hl_tok"] for r in audit["horizon_spectrum_agent_cpu"]]

    wd = 0.25
    d1 = ax.bar(blks - wd, r7_surv, wd, color="#EF4444", edgecolor="#991B1B", lw=0.8, label="Round 7 v2 Agent (3/40 Blk 0-2, Ewald 13.9t)")
    d2 = ax.bar(blks, r8_base_surv, wd, color="#38BDF8", edgecolor="#0369A1", lw=0.8, label="Round 8 v2.1 Base (11/40 Blk 0-2, 16/54 total)")
    d3 = ax.bar(blks + wd, r8_ag_surv, wd, color="#0D9488", edgecolor="#115E59", lw=0.9, label="Round 8 v2.1 Agent (12/40 Blk 0-2, 17/54 total)")

    for bars in (d1, d2, d3):
        for bar in bars:
            v = int(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.14, f"{v}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    for i in range(4):
        ax.text(
            blks[i] + wd, r8_ag_surv[i] + 0.62,
            f"hl={r8_ag_hl[i]:.0f}t\nEw={r8_ag_ew[i]:.0f}t",
            ha="center", va="bottom", fontsize=7.3, color="#115E59", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#F0FDFA", edgecolor="#14B8A6", lw=0.7),
        )

    ax.set_xticks(blks)
    ax.set_xticklabels(blk_lbls, fontsize=8.5)
    ax.set_ylim(0, 9.4)
    ax.set_ylabel("Clusters Surviving >= 10% at 500 Tokens (Live Wiki Probe)")
    ax.set_title("D. RG Multi-Scale Horizon Recovery (Pure-CPU 900-Token Live Probe)")
    ax.legend(loc="upper left", framealpha=0.94)
    ax.text(
        0.99, 0.97,
        "15/54 Agent clusters survive\n>= 10% even at 1,000 tokens!\nEwald hl: 13.9t -> 61.5-74.2t",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF3C7", edgecolor="#D97706", lw=0.9),
    )

    fig.suptitle(
        "Round 8 Phase 8.2: Pure-CPU Hostile Audit of 32.00M TrotterSpinor v2.1 (eb2a3ef) & Clean-Room Cirno Filter (Exp 22)",
        fontsize=12.6, fontweight="bold", y=0.985, color="#0F172A",
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.962], h_pad=2.1, w_pad=1.8)

    fig_dir = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    out_png = os.path.join(fig_dir, "round8_phase82_audit_and_exp22_cirno.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    art_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"
    art_png = os.path.join(art_dir, "round8_phase82_audit_and_exp22_cirno.png")
    shutil.copy2(out_png, art_png)
    print(f"Saved figure -> {out_png} & {art_png}")


if __name__ == "__main__":
    main()
