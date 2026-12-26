"""
Round 12 Phase 12.0 Dashboard Figure (`cloud_lab/figures/round12_phase12_0_v31_proprioception.png`):
4-panel scientific synthesis of `Exp 25A` + `Exp 25B` + `Exp 25C` + `Exp 25D`:
  - Panel A: Exp 25A Falsification Catch (`loop_start=0.75` vs `0.50`) & Exp 25B Torque Auto-Halt K=8 Rescue
  - Panel B: Exp 25B Physical Proprioception (`AUROC=0.986`) & Variable-Depth Auto-Halting (`H=1..6`, FP32 + PT-W4)
  - Panel C: Exp 25C Unified `TrotterSpinor v3.1 + 2/36 Spinor-WSP` (`100%` OOD H12 / K32 / PT-W4 at `0` Prose loss!)
  - Panel D: Exp 25D Verifier-Gated Wake-Sleep `Spinor-STaR` vs Unfiltered Control + `Spinor-SelfDiag` Sandbox Gate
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
_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round12_v31_proprioception")
_FIG_REPO = os.path.join(_REPO_ROOT, "cloud_lab", "figures", "round12_phase12_0_v31_proprioception.png")
_FIG_ART = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/round12_phase12_0_v31_proprioception.png"


def main():
    with open(os.path.join(_RES_DIR, "exp25a_v31_surgical_fixes.json"), "r") as f:
        e25a = json.load(f)
    with open(os.path.join(_RES_DIR, "exp25b_proprioceptive_autohalt.json"), "r") as f:
        e25b = json.load(f)
    with open(os.path.join(_RES_DIR, "exp25c_fused_v31_spinor_wsp.json"), "r") as f:
        e25c = json.load(f)
    with open(os.path.join(_RES_DIR, "exp25d_verified_self_improvement.json"), "r") as f:
        e25d = json.load(f)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8), dpi=170)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Panel A: Exp 25A Falsification Catch + Exp 25B Auto-Halt K=8 Rescue
    # =========================================================================
    ax = axes[0, 0]
    a0 = e25a["arms"]["arm0_v3_r11_recipe"]["stage2_agent"]["agent_by_ktop"]
    a1 = e25a["arms"]["arm1_v31_kge2_decoupled"]["stage2_agent"]["agent_by_ktop"]
    a2 = e25a["arms"]["arm2_v31_full_lock"]["stage2_agent"]["agent_by_ktop"]
    ah20 = e25b["part1_pareto_autohalt_v31"]["autohalt_eps020"]

    cats = [
        "arm0 (0.75)\nFixed K=1",
        "arm0 (0.75)\nFixed K=8",
        "arm0 (0.75)\nAutoHalt\n(K=1.9t)",
        "arm1 (0.50)\nk>=2 K=1",
        "arm2 (0.50)\nlam.15 K=1",
    ]
    regB_vals = [a0["K1"]["regB_4x"], a0["K8"]["regB_4x"], ah20["regB_4x_acc"], a1["K1"]["regB_4x"], a2["K1"]["regB_4x"]]
    oov_vals = [a0["K1"]["regA_oov_4x"], a0["K8"]["regA_oov_4x"], ah20["regA_oov_4x_acc"], a1["K1"]["regA_oov_4x"], a2["K1"]["regA_oov_4x"]]

    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, regB_vals, width=w, color="#2563EB", label="RegB 4× OOD (%)")
    b2 = ax.bar(x + w / 2, oov_vals, width=w, color="#059669", label="RegA OOV 4× (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Closed-Loop 4× OOD Accuracy (%)")
    ax.set_title("A. Exp 25A Falsification Catch & Exp 25B Auto-Halt Rescue")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax.text(
        0.50, 0.72,
        "Falsification Discovery:\nEarly loop (0.50) boosts B3 ext_sp +18%\n& kills 4× OOD -> LOCK loop_start=0.75!\nAutoHalt rescues K=8 (2.5–3×) at 4× less K",
        transform=ax.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF3C7", edgecolor="#D97706", alpha=0.92),
    )

    # =========================================================================
    # Panel B: Exp 25B Variable-Depth Auto-Halting + Proprioceptive Self-Awareness
    # =========================================================================
    ax = axes[0, 1]
    vd = e25b["part2_variable_depth_pointer_chains"]
    sa = e25b["part1_self_awareness_auroc_v31"]
    depths = ["H1", "H2", "H3", "H4", "H6"]
    xd = np.arange(len(depths))
    acc_k2 = [vd["fixed_K2"][d]["acc_pct"] for d in depths]
    acc_k12 = [vd["fixed_K12"][d]["acc_pct"] for d in depths]
    acc_ah_fp = [vd["torque_autohalt_eps004_fp32"][d]["acc_pct"] for d in depths]
    acc_ah_w4 = [vd["torque_autohalt_eps004_ptw4"][d]["acc_pct"] for d in depths]
    k_ah_fp = [vd["torque_autohalt_eps004_fp32"][d]["avg_k"] for d in depths]

    ax.plot(xd, acc_k2, "o--", color="#DC2626", lw=2.0, ms=6, label="Fixed K=2 (fails OOD)")
    ax.plot(xd, acc_k12, "s:", color="#6B7280", lw=1.8, ms=6, label="Fixed K=12 (12.0 ticks)")
    ax.plot(xd, acc_ah_fp, "^-", color="#059669", lw=2.4, ms=7, label="Torque Auto-Halt FP32 (0 params)")
    ax.plot(xd, acc_ah_w4, "D-", color="#7C3AED", lw=1.8, ms=5.5, label="Torque Auto-Halt Full-PT-W4")
    ax.set_xticks(xd)
    ax.set_xticklabels(["H=1\n(ID)", "H=2\n(ID)", "H=3\n(ID)", "H=4\n(OOD)", "H=6\n(2× OOD)"], fontsize=8.5)
    ax.set_ylim(25, 112)
    ax.set_ylabel("Query Accuracy (%)")
    ax.set_title("B. Exp 25B Physical Proprioception & Zero-Param Auto-Halt")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xd, k_ah_fp, width=0.35, color="#059669", alpha=0.16, label="Auto-Halt Avg Loops (K)")
    for xi, kv in zip(xd, k_ah_fp):
        ax2.text(xi, kv - 0.35, f"K={kv:.1f}", ha="center", va="top", fontsize=7.8, color="#065F46", fontweight="bold")
    ax2.set_ylim(0, 14.5)
    ax2.set_ylabel("Adaptive Loops Used (avg K)", color="#065F46")
    ax2.grid(False)

    ax.legend(loc="lower left", frameon=True, fontsize=7.6)
    ax.text(
        0.02, 0.50,
        f"Self-Awareness Error AUROC:\n• 5-Param Probe: {sa['auroc_overall']['proprioceptive_5param_probe']:.4f} All / {sa['auroc_within_agent_tokens']['proprioceptive_5param_probe']:.4f} Agent\n• Entropy Alone: {sa['auroc_overall']['readout_entropy_H1']:.4f} All / {sa['auroc_within_agent_tokens']['readout_entropy_H1']:.4f} Agent\n• Torque τ₁: Agent {sa['mean_tau1_agent']:.2f} vs Prose {sa['mean_tau1_prose']:.2f} (2.3×!)",
        transform=ax.transAxes, fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ECFDF5", edgecolor="#059669", alpha=0.94),
    )

    # =========================================================================
    # Panel C: Exp 25C Unified `TrotterSpinor v3.1 + 2/36 Spinor-WSP`
    # =========================================================================
    ax = axes[1, 0]
    c0 = e25c["arms"]["arm0_v31_no_wsp"]
    c1 = e25c["arms"]["arm1_v31_so3_rand_2of36"]
    c2 = e25c["arms"]["arm2_v31_fused_wsp"]

    metrics_c = ["ID\n(H1–4)", "Overthink\n(K=32)", "OOD 2×\n(H=8)", "OOD 3×\n(H=12)", "Full-PT4\nOOD H=12"]
    keys_c = ["id_H1_4_K5", "overthink_K32", "ood_2x_H8_K10", "ood_3x_H12_K14", "pt_w4_ood_3x_H12"]
    v0 = [c0["algo"][k] for k in keys_c]
    v1 = [c1["algo"][k] for k in keys_c]
    v2 = [c2["algo"][k] for k in keys_c]

    xc = np.arange(len(metrics_c))
    wc = 0.26
    ax.bar(xc - wc, v0, width=wc, color="#9CA3AF", label=f"v3.1 No-WSP (K8={c0['prose']['k8_bpb']:.3f})")
    ax.bar(xc, v1, width=wc, color="#F59E0B", label=f"v3.1 2/36 Rand-SO(3) (K8={c1['prose']['k8_bpb']:.3f})")
    b_wsp = ax.bar(xc + wc, v2, width=wc, color="#2563EB", label=f"v3.1 + 2/36 Spinor-WSP (K8={c2['prose']['k8_bpb']:.3f})")
    for bar in b_wsp:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1D4ED8")
    ax.axhline(12.5, color="#6B7280", ls=":", lw=1.2, label="Random Chance (12.5%)")
    ax.set_xticks(xc)
    ax.set_xticklabels(metrics_c, fontsize=8.5)
    ax.set_ylim(0, 152)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Modular-Arithmetic Chain Accuracy (%)")
    ax.set_title("C. Exp 25C Unified v3.1 + 2/36 Spinor-WSP (Joint AdamW)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.4, ncol=1)
    ax.text(
        0.53, 0.77,
        f"+521 params (+0.10%) | λ={c2['prose']['lyap_per_layer']:+.3f}/L\nExact Linear H+2 Auto-Halt:\nH4={c2['algo']['autohalt_H4']['avg_k']:.1f}t | H8={c2['algo']['autohalt_H8']['avg_k']:.1f}t | H12={c2['algo']['autohalt_H12']['avg_k']:.1f}t",
        transform=ax.transAxes, fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EFF6FF", edgecolor="#2563EB", alpha=0.92),
    )

    # =========================================================================
    # Panel D: Exp 25D Wake-Sleep `Spinor-STaR` + `Spinor-SelfDiag` Sandbox Gate
    # =========================================================================
    ax = axes[1, 1]
    p1 = e25d["part1_wake_sleep_star"]
    p2 = e25d["part2_self_diagnosis_and_sandbox"]

    rounds = [0, 1, 2]
    st_rB = [h["eval"]["regB_1x_k1"] for h in p1["verified_spinor_star"]]
    st_math = [h["eval"]["math_1x_k1"] for h in p1["verified_spinor_star"]]
    ct_rB = [h["eval"]["regB_1x_k1"] for h in p1["unfiltered_self_train_ctrl"]]
    ct_math = [h["eval"]["math_1x_k1"] for h in p1["unfiltered_self_train_ctrl"]]

    ax.plot(rounds, st_rB, "o-", color="#2563EB", lw=2.4, ms=7, label="Verified STaR — RegB 1× (100% purity)")
    ax.plot(rounds, st_math, "^-", color="#059669", lw=2.4, ms=7, label="Verified STaR — Hard Math 1× (2× lift!)")
    ax.plot(rounds, ct_rB, "o--", color="#DC2626", lw=1.9, ms=6, label="Unfiltered Ctrl — RegB 1× (79.2% purity)")
    ax.plot(rounds, ct_math, "^--", color="#F97316", lw=1.9, ms=6, label="Unfiltered Ctrl — Hard Math 1× (flat)")
    for r_i, vb, vm, cb in zip(rounds, st_rB, st_math, ct_rB):
        ax.text(r_i, vb + 2.5, f"{vb:.1f}%", ha="center", va="bottom", fontsize=8, color="#1D4ED8", fontweight="bold")
        ax.text(r_i, vm + 2.5, f"{vm:.0f}%", ha="center", va="bottom", fontsize=8, color="#065F46", fontweight="bold")
        if r_i > 0:
            ax.text(r_i, cb - 4.0, f"{cb:.1f}%", ha="center", va="top", fontsize=7.6, color="#B91C1C")
    ax.set_xticks(rounds)
    ax.set_xticklabels(["Round 0\n(Bootstrap)", "Round 1\n(Wake–Sleep)", "Round 2\n(Wake–Sleep)"], fontsize=8.6)
    ax.set_ylim(-4, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(-0.2, 2.25)
    ax.set_ylabel("Held-Out Greedy K=1 Accuracy (%)")
    ax.set_title("D. Exp 25D Verified Wake–Sleep Self-Improvement & Sandbox Gate")
    ax.legend(loc="upper right", frameon=True, fontsize=7.4)

    diag_n = p2["real_48m_v3_self_diagnosis"]["n_defects_found"]
    rej_pct = p2["bad_mutation_rejection_rate_pct"]
    acc_txt = "ACCEPT" if p2["safe_patch_accepted"] else "REJECT"
    ax.text(
        0.03, 0.025,
        f"Spinor-SelfDiag (Real 48M v3): Auto-diagnosed {diag_n}/4 defects | v3.1+AutoHalt Gate: {acc_txt} (36.0→46.9)\n"
        f"Bad/Adversarial Mutations Rejected: {rej_pct:.0f}% (3/3, incl. naive early-loop 0.50!) | STaR needs 4× wake noise diversity",
        transform=ax.transAxes, fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F3E8FF", edgecolor="#7C3AED", alpha=0.92),
    )

    fig.suptitle(
        "Round 12 Phase 12.0: TrotterSpinor v3.1 — Physical Proprioception, Fused 2/36 Spinor-WSP & Verified Self-Improvement",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(_FIG_REPO), exist_ok=True)
    plt.savefig(_FIG_REPO, dpi=170)
    shutil.copyfile(_FIG_REPO, _FIG_ART)
    print(f"Saved figure -> {_FIG_REPO} and {_FIG_ART}")


if __name__ == "__main__":
    main()
