"""Generate 6-panel synthesis figure for Round 14.2 Free Cloud-CPU GitHub Gems Sprint (Exp 33A + Exp 33B)."""

from __future__ import annotations
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = "/home/antigravity/DevaRamadhan/spinor-llg-lab"
_RES_DIR = os.path.join(_REPO, "cloud_lab", "results", "round14_2_cpu_gems")
_ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"


def main():
    with open(os.path.join(_RES_DIR, "exp33a_carbonbrain_v54_selfdiag_v33.json"), "r", encoding="utf-8") as f:
        d33a = json.load(f)
    with open(os.path.join(_RES_DIR, "exp33b_expansion_and_dalembert.json"), "r", encoding="utf-8") as f:
        d33b = json.load(f)

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(17.6, 10.2), dpi=160)
    fig.suptitle(
        "Round 14.2 Free Cloud-CPU GitHub Gems Sprint — CarbonBrain v5.4, SelfDiag v3.3 & Round 15 Preflight (Exp 33A/B)\n"
        "Zero Colab Credits • 132B Zero-Param Key-A: 75%/100% T1/T3 • 32B 4-Dom Key-B: 90.6% T1 • 0.0-Shock Expansion • Native K=8 < K2 D'Alembert!",
        fontsize=12.2, fontweight="bold", y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: CarbonBrain v5.4 Unseen 24-Topic Paraphrase Showdown (Real 48M v3.2!)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    pa = d33a["part_a_carbonbrain_v54"]["paraphrase_24_unseen_and_ookb"]
    keys = [
        ("Old 48M v3\nRaw L3\n(132B)", 50.0, 75.0, 0.872),
        ("v3.2 Raw L3\nB0 (0p)\n132B", pa["B0_raw_L3_mean_0p"]["simhash_1bit"]["top1_pct"], pa["B0_raw_L3_mean_0p"]["simhash_1bit"]["top3_pct"], pa["B0_raw_L3_mean_0p"]["simhash_1bit_ookb_auroc"]),
        ("v3.2 soma\nL3 B2 (0p)\n132B", pa["B2_soma_surp_L3_0p"]["simhash_1bit"]["top1_pct"], pa["B2_soma_surp_L3_0p"]["simhash_1bit"]["top3_pct"], pa["B2_soma_surp_L3_0p"]["simhash_1bit_ookb_auroc"]),
        ("v3.2 Dual\nWhite B3 (0p)\n132B", pa["B3_whitened_soma_dual_0p_132B"]["simhash_1bit"]["top1_pct"], pa["B3_whitened_soma_dual_0p_132B"]["simhash_1bit"]["top3_pct"], pa["B3_whitened_soma_dual_0p_132B"]["simhash_1bit_ookb_auroc"]),
        ("W_mem+soma\nB4b (3.2Kp)\n32B L3", pa["B4b_Wmem_clean_soma_3171p_32B"]["simhash_1bit"]["top1_pct"], pa["B4b_Wmem_clean_soma_3171p_32B"]["simhash_1bit"]["top3_pct"], pa["B4b_Wmem_clean_soma_3171p_32B"]["simhash_1bit_ookb_auroc"]),
        ("MLP Control\nB5 (273Kp)\n32B L3", pa["B5_dense_mlp_273k_32B"]["simhash_1bit"]["top1_pct"], pa["B5_dense_mlp_273k_32B"]["simhash_1bit"]["top3_pct"], pa["B5_dense_mlp_273k_32B"]["simhash_1bit_ookb_auroc"]),
    ]
    x = np.arange(len(keys))
    w = 0.36
    t1s = [k[1] for k in keys]
    t3s = [k[2] for k in keys]
    ax.bar(x - w / 2, t1s, w, color="#2563eb", edgecolor="#1e3a8a", label="1-Bit SWAR Top-1 (%)")
    ax.bar(x + w / 2, t3s, w, color="#10b981", edgecolor="#065f46", alpha=0.88, label="1-Bit SWAR Top-3 (%)")
    for i, (lbl, v1, v3, au) in enumerate(keys):
        ax.text(x[i] - w / 2, v1 + 1.8, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1e40af")
        ax.text(x[i] + w / 2, v3 + 1.8, f"{v3:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels([k[0] for k in keys], fontsize=7.3)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Unseen Disjoint-Topic Recall (%)")
    ax.set_title("A. CarbonBrain v5.4 Key-A (Real 48M v3.2 1-Bit SWAR)")
    ax.legend(loc="lower right", fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel B: 4-Domain Cross-Domain Structural Analogy Leap (Real 48M v3.2!)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    cd = d33a["part_a_carbonbrain_v54"]["cross_domain_4dom_analogy"]
    blbls = [
        "Zero-Param\nP_dom^⊥\n(132B)",
        "W_mem+soma\n3.2K params\n(32B)",
        "Old 48M v3\nMLP 273K\n(32B)",
        "New 48M v3.2\nMLP 273K\n(32B Key-B!)",
    ]
    cd_t1 = [
        cd["unseen_paraphrase_32_zero_param_orth_132B"]["cross_domain_top1_pct"],
        cd["unseen_paraphrase_32_wmem_soma_3171p_32B"]["cross_domain_top1_pct"],
        75.0,
        cd["unseen_paraphrase_32_mlp_273k_32B"]["cross_domain_top1_pct"],
    ]
    cd_t3 = [
        cd["unseen_paraphrase_32_zero_param_orth_132B"]["cross_domain_top3_pct"],
        cd["unseen_paraphrase_32_wmem_soma_3171p_32B"]["cross_domain_top3_pct"],
        96.9,
        cd["unseen_paraphrase_32_mlp_273k_32B"]["cross_domain_top3_pct"],
    ]
    traps = [
        cd["unseen_paraphrase_32_zero_param_orth_132B"]["unmasked_same_domain_trap_pct"],
        cd["unseen_paraphrase_32_wmem_soma_3171p_32B"]["unmasked_same_domain_trap_pct"],
        9.4,
        cd["unseen_paraphrase_32_mlp_273k_32B"]["unmasked_same_domain_trap_pct"],
    ]
    x = np.arange(len(blbls))
    w = 0.27
    ax.bar(x - w, cd_t1, w, color="#7c3aed", edgecolor="#4c1d95", label="Cross-Dom Top-1 (%)")
    ax.bar(x, cd_t3, w, color="#3b82f6", edgecolor="#1e3a8a", label="Cross-Dom Top-3 (%)")
    ax.bar(x + w, traps, w, color="#ef4444", edgecolor="#991b1b", label="Same-Dom Trap (% ↓)")
    for i in range(len(blbls)):
        ax.text(x[i] - w, cd_t1[i] + 1.8, f"{cd_t1[i]:.1f}%", ha="center", fontsize=7.4, fontweight="bold", color="#5b21b6")
        ax.text(x[i] + w, traps[i] + 1.8, f"{traps[i]:.1f}%", ha="center", fontsize=7.2, fontweight="bold", color="#b91c1c")
    ax.set_xticks(x)
    ax.set_xticklabels(blbls, fontsize=7.7)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Unseen 4-Domain Analogy Score (%)")
    ax.set_title("B. 4-Domain Structural Analogy: v3.2 Key-B Soars to 90.6%!")
    ax.legend(loc="upper left", fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel C: SelfDiag v3.3 (SpinorMind chi_FD AUROC + Fixed-Point Contraction)
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    eb = d33a["part_b_selfdiag_v33"]["token_error_prediction_auroc"]
    ob = d33a["part_b_selfdiag_v33"]["contradiction_hallucination_auroc"]
    slbls = ["Entropy\nH1", "Multi-Tick\nJS2", "Torque\ntau1", "SpinorMind\nchi_FD"]
    err_au = [eb["H1_auroc"], eb["JS2_auroc"], eb["tau1_auroc"], eb["chi_FD_auroc"]]
    con_au = [ob["H1_contradiction_auroc"], ob["JS2_contradiction_auroc"], 0.50, ob["chi_FD_contradiction_auroc"]]
    x = np.arange(len(slbls))
    w = 0.35
    ax.bar(x - w / 2, err_au, w, color="#0284c7", edgecolor="#075985", label="Token Error AUROC (872 tok)")
    ax.bar(x + w / 2, con_au, w, color="#f59e0b", edgecolor="#92400e", label="Contradiction / OOD AUROC")
    ax.axhline(0.50, color="#64748b", lw=1.2, ls="--", label="Chance (0.50)")
    for i in range(len(slbls)):
        ax.text(x[i] - w / 2, err_au[i] + 0.015, f"{err_au[i]:.3f}", ha="center", fontsize=7.5, fontweight="bold", color="#0369a1")
        if i != 2:
            ax.text(x[i] + w / 2, con_au[i] + 0.015, f"{con_au[i]:.3f}", ha="center", fontsize=7.5, fontweight="bold", color="#b45309")
    ax.set_xticks(x)
    ax.set_xticklabels(slbls, fontsize=8.0)
    ax.set_ylim(0.35, 1.02)
    ax.set_ylabel("AUROC (higher is better)")
    ax.set_title("C. SelfDiag v3.3: SpinorMind chi_FD Beats JS2 on Contradictions!")
    ax.legend(loc="lower right", fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel D: SelfDiag v3.3 Capacity & Fixed-Point Telemetry on Real 48M v3.2
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    tb = d33a["part_b_selfdiag_v33"]["capacity_telemetry_base"]
    ta = d33a["part_b_selfdiag_v33"]["capacity_telemetry_agent"]
    ks = [1, 2, 4, 8]
    b_trq = [tb["top_block_k_curve"][f"K{k}"]["torque_cross_res"] for k in ks]
    a_trq = [ta["top_block_k_curve"][f"K{k}"]["torque_cross_res"] for k in ks]
    b_nu = [b["nu_b_saturation"] * 100.0 for b in tb["per_block"]]
    ax2 = ax.twinx()
    ax2.grid(False)
    l1 = ax.semilogy(ks, b_trq, "o-", color="#2563eb", lw=2.3, ms=7, label="Base ||s_k × s_{k-1}||² (99×↓)")
    l2 = ax.semilogy(ks, a_trq, "s--", color="#10b981", lw=2.1, ms=6.5, label="Agent ||s_k × s_{k-1}||² (131×↓)")
    l3 = ax2.bar([1.4, 2.4, 4.4, 7.6], b_nu, width=0.55, color="#f59e0b", alpha=0.28, edgecolor="#d97706", label="Block 0..3 Saturation ν_b (%)")
    for xp, nv, bi in zip([1.4, 2.4, 4.4, 7.6], b_nu, range(4)):
        ax2.text(xp, nv + 1.0, f"B{bi}\n{nv:.1f}%", ha="center", fontsize=7.3, color="#b45309", fontweight="bold")
    ax.set_xticks(ks)
    ax.set_xticklabels(["K=1", "K=2", "K=4", "K=8"])
    ax.set_ylabel("Fixed-Point Torque Residual (log scale)", color="#1d4ed8")
    ax2.set_ylabel("Block Channel Saturation ν_b (%)", color="#b45309")
    ax.set_ylim(1e-3, 1.2)
    ax2.set_ylim(0, 35)
    ax.set_title("D. Real 48M v3.2: 99× Torque Contraction + 86% Free Headroom")
    all_l = l1 + l2 + [l3]
    ax.legend(all_l, [l.get_label() for l in all_l], loc="upper right", fontsize=7.4)

    # ------------------------------------------------------------------
    # Panel E: Exp 33B-1 — 4-Arm Bucket-to-Ocean Zero-Shock Expansion Showdown
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ea = d33b["expansion_4arm_showdown"]
    ug = d33b["zero_shock_unit_gate"]
    elbls = [
        "Seed H=24\n(80 st)",
        "Arm0\nScratch H=48\n(140.9s)",
        "Arm1 Naive\nFreeze Trap1\n(133.2s)",
        "Arm2 Shared\nFull Co-Adapt\n(133.9s)",
        "Arm3 Anchored\nDiff-LR\n(135.7s)",
    ]
    ek1 = [
        ea["seed_H24_80st"]["bpb_by_K"]["K1"],
        ea["arm0_scratch_H48"]["bpb_by_K"]["K1"],
        ea["arm1_naive_freeze_trap1"]["bpb_by_K"]["K1"],
        ea["arm2_shared_lr_trap5"]["bpb_by_K"]["K1"],
        ea["arm3_guided_diff_lr_birth"]["bpb_by_K"]["K1"],
    ]
    ek2 = [
        ea["seed_H24_80st"]["bpb_by_K"]["K2"],
        ea["arm0_scratch_H48"]["bpb_by_K"]["K2"],
        ea["arm1_naive_freeze_trap1"]["bpb_by_K"]["K2"],
        ea["arm2_shared_lr_trap5"]["bpb_by_K"]["K2"],
        ea["arm3_guided_diff_lr_birth"]["bpb_by_K"]["K2"],
    ]
    x = np.arange(len(elbls))
    w = 0.35
    ax.bar(x - w / 2, ek1, w, color=["#94a3b8", "#1d4ed8", "#ef4444", "#10b981", "#f59e0b"], edgecolor="#1e293b", label="Val BPB (K=1)")
    ax.bar(x + w / 2, ek2, w, color=["#cbd5e1", "#60a5fa", "#fca5a5", "#6ee7b7", "#fcd34d"], edgecolor="#1e293b", hatch="//", label="Val BPB (K=2)")
    for i, v in enumerate(ek1):
        ax.text(x[i] - w / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.4, fontweight="bold")
    box_u = (
        f"Tied-Readout Polar Shift-Invariance Proof:\n"
        f"• Width H=24→48 shock: {ug['width_H24_to_H48_loss_shock_K2']:.1e} (prob {ug['width_H24_to_H48_max_prob_diff']:.1e})\n"
        f"• Step-1 grad ||∇emb_new|| = {ug['step1_grad_norms_new_weights']['embed_new']:.3f} (saddle broken!)\n"
        f"• Depth L=4→5 shock: {ug['depth_L4_to_L5_loss_shock_K1']:.4f} | 5/5 Unit Gates PASS"
    )
    ax.text(0.03, 0.97, box_u, transform=ax.transAxes, va="top", fontsize=7.1,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#64748b", alpha=0.95))
    ax.set_xticks(x)
    ax.set_xticklabels(elbls, fontsize=7.3)
    ax.set_ylim(2.45, 3.22)
    ax.set_ylabel("WT103 BPE-1024 Val BPB (lower = better)")
    ax.set_title("E. Exp 33B-1: Zero-Shock Expansion + Full Co-Adapt Wins")
    ax.legend(loc="lower right", fontsize=7.5)

    # ------------------------------------------------------------------
    # Panel F: Exp 33B-2 — Physical D'Alembert Torque Equilibrium (Native K=1..8!)
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    da = d33b["dalembert_k1_to_k8_filter"]
    ks = [1, 2, 4, 8]
    c_eq0 = [da["eq0_v32_mse_fp"]["bpb_by_K"][f"K{k}"] for k in ks]
    c_eq1 = [da["eq1_dalembert_torque"]["bpb_by_K"][f"K{k}"] for k in ks]
    c_eq2 = [da["eq2_dalembert_plus_det_ce"]["bpb_by_K"][f"K{k}"] for k in ks]
    ax.plot(ks, c_eq0, "o--", color="#64748b", lw=2.0, ms=6.5, label=f"eq0 MSE FP (ΔK8-K1={da['eq0_v32_mse_fp']['K8_minus_K1_drift']:+.4f})")
    ax.plot(ks, c_eq1, "s-", color="#2563eb", lw=2.2, ms=6.8, label=f"eq1 D'Alembert (ΔK8-K1={da['eq1_dalembert_torque']['K8_minus_K1_drift']:+.4f})")
    ax.plot(ks, c_eq2, "^-", color="#059669", lw=2.6, ms=8.0, label=f"eq2 D'Alembert+DetCE (ΔK8-K1={da['eq2_dalembert_plus_det_ce']['K8_minus_K1_drift']:+.4f}!)")
    for k, v2 in zip(ks, c_eq2):
        if k == 1:
            ax.text(k + 0.12, v2 - 0.0012, f"{v2:.4f}", ha="left", va="top", fontsize=7.6, fontweight="bold", color="#065f46")
        else:
            ax.text(k, v2 - 0.0011, f"{v2:.4f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#065f46")
    ax.annotate("K=8 (2.8049) BEATS K=2 (2.8053)\nwith ZERO hard halting!", xy=(8, 2.8049), xytext=(3.6, 2.8165),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4), fontsize=7.8, fontweight="bold", color="#065f46",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981", alpha=0.95))
    ax.set_xticks(ks)
    ax.set_xticklabels(["K=1", "K=2", "K=4", "K=8"])
    ax.set_ylim(2.792, 2.825)
    ax.set_ylabel("Unhalted Multi-Tick Val BPB (lower = better)")
    ax.set_title("F. Exp 33B-2: D'Alembert + DetCE Solves Unhalted K=8 Drift!")
    ax.legend(loc="lower left", fontsize=7.4)

    plt.tight_layout(rect=[0, 0.0, 1, 0.935])
    out_repo = os.path.join(_RES_DIR, "round14_2_cpu_gems_synthesis.png")
    out_art = os.path.join(_ART_DIR, "round14_2_cpu_gems_synthesis.png")
    fig.savefig(out_repo, dpi=160)
    shutil.copy2(out_repo, out_art)
    print(f"Saved figure -> {out_repo} & {out_art}")


if __name__ == "__main__":
    main()
