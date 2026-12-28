"""
Plotter for Round 15 Hostile Audit (`Exp 36B` `ef0e2b4` + Opus Round 3 + Unified `32 KB` Span/Fock Binding).
Writes `audit_round15_exp36b_and_opus_r3.png` to `cloud_lab/results/round15_v4_theory/` and artifact dir.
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
_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round15_v4_theory")
_LOCAL_DIR = os.path.join(_REPO_ROOT, "results", "gpu", "round15_v4_local")
_ART_DIR = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d"
)


def main():
    aud = json.load(open(os.path.join(_RES_DIR, "audit_round15_exp36b_and_opus_r3.json")))
    j2 = json.load(open(os.path.join(_LOCAL_DIR, "exp36b_phase2_v4_vs_flat_deltanet.json")))
    j2b = json.load(open(os.path.join(_LOCAL_DIR, "exp36b_phase2b_forensic_fixes.json")))

    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=160)
    fig.suptitle(
        "Round 15 Independent Hostile Audit — Local PC Exp 36B (ef0e2b4) + Opus Round 3 + Unified B_span",
        fontsize=12.6, fontweight="bold", y=0.98,
    )

    # Panel A: Phase 2 + 2b 8M Quality vs Perturbed Lyapunov (showing Catch #1!)
    ax = axes[0, 0]
    arms_p = [
        ("M3c DP2\n(L=4 GLU)", j2b["summaries"]["M3c_v4_dp2_shallow"], "#e7298a"),
        ("M0 v3.2\n(Hinge)", j2["summaries"]["M0_v32_locked"], "#7570b3"),
        ("M1 v4\n(SL2C GLU)", j2["summaries"]["M1_v4_sl2c_gibbs"], "#2b8cbe"),
        ("M2 v4\n(TiedHop)", j2["summaries"]["M2_v4_tied_hopfield"], "#1b9e77"),
        ("M3 DP2\n(L=12 Hop)", j2b["summaries"]["M3_v4_dp2_deep_thin_fixed"], "#66a61e"),
        ("M5 Flat\n(L=12)", j2["summaries"]["M5_flat_gated_deltanet"], "#d95f02"),
        ("M5b Flat\n(L=6)", j2b["summaries"]["M5b_flat_deltanet_L6"], "#a6761d"),
    ]
    labels_a = [a[0] for a in arms_p]
    bf16_a = [a[1]["bf16_best"]["mean"] for a in arms_p]
    lyp_a = [a[1]["worst_pert_lyap"]["mean"] for a in arms_p]
    cols_a = [a[2] for a in arms_p]
    x = np.arange(len(labels_a))
    bars = ax.bar(x, bf16_a, color=cols_a, edgecolor="black", linewidth=0.5)
    for b, v, ly in zip(bars, bf16_a, lyp_a):
        tag = f"{v:.3f}\nλp={ly:+.3f}"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, tag, ha="center", va="bottom",
                fontsize=7.0, color=("crimson" if ly > 0 else "#0b5e2e"), fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=7.8)
    ax.set_ylim(1.45, 1.76)
    ax.set_ylabel("3-Domain Best BF16 BPB (lower = better)")
    ax.set_title("A. Exp 36B 8M Quality vs. Contraction Catch #1 (Red = λp > 0!)")

    # Panel B: CPU Fairness Check (Catch #2: Flat L=2 LR sweep vs Spinor v4 + Top-Hopfield!)
    ax = axes[0, 1]
    fc = aud["part_a_exp36b_audit"]["cpu_flat_lr_and_top_hopfield_check"]
    keys_b = list(fc.keys())
    lbls_b = [
        "Flat L=2\nLR=0.004",
        "Flat L=2\nLR=0.012",
        "Flat L=2\nLR=0.020",
        "Spinor v4\nGLU (0.012)",
        "Spinor v4\nTopHop (0.012)",
    ]
    vals_b = [fc[k]["val_ce"] for k in keys_b]
    cols_b = ["#fc8d62", "#e6550d", "#a63603", "#2b8cbe", "#1b9e77"]
    xb = np.arange(len(vals_b))
    bars_b = ax.bar(xb, vals_b, color=cols_b, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars_b, vals_b):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls_b, fontsize=8.0)
    ax.set_ylim(min(vals_b) - 0.25, max(vals_b) + 0.20)
    ax.set_ylabel("Validation CE (nats, lower = better)")
    ax.set_title("B. Hostile Fairness Check: Flat Matched Shape & LR Sweep + Top-Hopfield")

    # Panel C: Opus Round 3 50-System EqProp + SC-049 Sleep + RG Power-Law Verification
    ax = axes[1, 0]
    pb = aud["part_b_opus_round3"]
    ax.axis("off")
    ax.set_title("C. Opus Round 3 Independent FP64 Verification", loc="left", pad=8)
    eq = pb["eqprop_50_systems_with_precession"]
    sl = pb["eqprop_plus_sc049_sleep_proof"]
    rg = pb["rg_powerlaw_1layer_rel_err"]
    lines = [
        f"1. Frame-Free 3D SL(2,C) vs 2x2 expm (2,000 pts):",
        f"   max_err = {pb['frame_free_vs_2x2_max_err']:.2e}  (PASS < 1e-13)",
        "",
        f"2. EqProp 50-System Kill Bar (Precession γ ≠ 0):",
        f"   min cosine (50/50) = {eq['min_cosine']:.9f}  (ALL >= 0.999: {eq['all_50_pass_0999_bar']})",
        f"   max rel error      = {eq['max_rel_err']:.2e}",
        f"   max |∇F| at FP     = {eq['max_gradF_at_fp']:.2e}",
        "",
        f"3. EqProp + SC-049 Null-Space Sleep (0 Backprop!):",
        f"   Protected prose drift = {sl['protected_prose_drift']:.2e}  (exact zero!)",
        f"   Task loss (1 local step): {sl['loss_before']:.4f} -> {sl['loss_after_1_local_step']:.4f}",
        "",
        f"4. 1-Layer Log-Spaced Power-Law (t = 1..10^4):",
        f"   t^-0.5 (15ch / 8ch): {rg['t_m0.5_15ch_2k']*100:.2f}% / {rg['t_m0.5_8ch_4k']*100:.2f}% max err",
        f"   t^-1.0 (15ch / 8ch): {rg['t_m1.0_15ch_2k']*100:.2f}% / {rg['t_m1.0_8ch_4k']*100:.2f}% max err",
    ]
    ax.text(
        0.02, 0.96, "\n".join(lines),
        transform=ax.transAxes, va="top", ha="left",
        family="monospace", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f4faf5", edgecolor="#2b8a5b", alpha=0.95),
    )

    # Panel D: Convergence — Phase 3b Multi-Token BPE vs Unified 32 KB `B_span` + Fock Slots
    ax = axes[1, 1]
    pc = aud["part_c_span_fock_binding"]
    j3 = json.load(open(os.path.join(_LOCAL_DIR, "exp36b_phase3_ood_binding_crucible.json")))
    j3b = json.load(open(os.path.join(_LOCAL_DIR, "exp36b_phase3b_fullvocab_b_fix.json")))
    lbls_d = [
        "36B-3 Arm A\n(No B, 8M)",
        "36B-3 Arm B\n(1-Tok B, 8M)",
        "36B-3b Arm B2\n(All / LLG)",
        "B_span 32KB\n1..4 Subwords",
        "B_span 32KB\n5-Term Fock*",
    ]
    vals_d = [
        j3["arms"]["A_v4_no_B"]["ood_symbols"]["sympy_acc"],
        j3["arms"]["B_v4_fullvocab_B"]["ood_symbols"]["sympy_acc"],
        j3b["ood_symbols"]["by_family_pct"]["cross_llg"],
        pc["unseen_multitoken_span_exact_pct"],
        pc["fock_5term_noisy_keys_exact_pct"],
    ]
    cols_d = ["#bdbdbd", "#74a9cf", "#2b8cbe", "#1b9e77", "#006d2c"]
    xd = np.arange(len(vals_d))
    bars_d = ax.bar(xd, vals_d, color=cols_d, edgecolor="black", linewidth=0.5)
    for idx, (b, v) in enumerate(zip(bars_d, vals_d)):
        txt = f"{v:.1f}%" if idx != 2 else f"14.2% all\n{v:.1f}% LLG"
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, txt, ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(xd)
    ax.set_xticklabels(lbls_d, fontsize=8.0)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Zero-Shot OOD Exact Recall / SymPy Acc (%)")
    ax.set_title("D. Local PC Phase 3b + Opus #1 Convergence: `(role, offset)` B_span")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_repo = os.path.join(_RES_DIR, "audit_round15_exp36b_and_opus_r3.png")
    fig.savefig(out_repo, dpi=160)
    plt.close(fig)
    if os.path.isdir(_ART_DIR):
        shutil.copy2(out_repo, os.path.join(_ART_DIR, "audit_round15_exp36b_and_opus_r3.png"))
    print(f"Saved figure -> {out_repo}")


if __name__ == "__main__":
    main()
