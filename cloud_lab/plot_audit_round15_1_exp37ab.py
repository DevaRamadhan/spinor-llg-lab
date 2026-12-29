#!/usr/bin/env python3
"""
4-Panel Visual Audit of Local PC Round 15.1 Exp 37A (febb8fd) & Exp 37B (2606427):
  Panel A: Exp 37A M3c-E Lock vs Fair Flat M5c + 3/3 Strictly Monotone Block-3 Free Energy
  Panel B: Exp 37B 3-Arm Causal Ablation (Arm 1 NoTool vs Arm 2 B_span+SymPy vs Arm 3 NoBspan+SymPy)
  Panel C: Smoking Gun #1 — Exp 35 Train vs OOD-Symbols Multi-Token Role Cliff (0% -> 100% on 4 roles!)
  Panel D: Smoking Gun #2 — Exact Failure Taxonomy of Exp 37B Arm 2 & Arm 3 (Why Opus Idea #4 Fired Diagnose)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "cloud_lab" / "results" / "round15_v4_theory"
AUDIT_JSON = OUT_DIR / "audit_round15_1_exp37ab.json"
E37A_JSON = ROOT / "results" / "gpu" / "round15_1_local" / "exp37a_m3ce_v4_lock.json"
E37B_JSON = ROOT / "results" / "gpu" / "round15_1_local" / "exp37b_bspan_det_and_sympy_tool.json"
M5C_JSON = ROOT / "results" / "gpu" / "round15_v4_local" / "exp36c_task12_m3d_vs_fair_m5c.json"

ARTIFACT_PNG = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d/audit_round15_1_exp37ab.png"
)


def main() -> None:
    aud = json.loads(AUDIT_JSON.read_text())
    e37a = json.loads(E37A_JSON.read_text())
    e37b = json.loads(E37B_JSON.read_text())
    m5c = json.loads(M5C_JSON.read_text())["m5c_flat_deltanet_L4"]

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.8), dpi=160)
    fig.suptitle(
        "Round 15.1 Pure-CPU Forensic Audit: Exp 37A (febb8fd) & Exp 37B (2606427)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    # --- Panel A: Exp 37A M3c-E (spec & linhinge) vs Fair Flat M5c + Block-3 FE Inset ---
    ax = axes[0, 0]
    spec = e37a["m3ce_v4_spec"]
    linh = e37a["m3ce_v4_linhinge"]
    labels = ["M3c-E\nlinhinge", "M3c-E\nv4_spec", "M5c (Fair Flat\nDeltaNet L=4)"]
    bf = [linh["bf16_best"]["mean"], spec["bf16_best"]["mean"], m5c["bf16_best"]["mean"]]
    bf_e = [linh["bf16_best"]["std"], spec["bf16_best"]["std"], m5c["bf16_best"]["std"]]
    d4 = [linh["d4_pc_best"]["mean"], spec["d4_pc_best"]["mean"], m5c["d4_pc_best"]["mean"]]
    d4_e = [linh["d4_pc_best"]["std"], spec["d4_pc_best"]["std"], m5c["d4_pc_best"]["std"]]

    x = np.arange(len(labels))
    w = 0.30
    b1 = ax.bar(x - w / 2, bf, width=w, yerr=bf_e, capsize=4, color="#2563eb", label="BF16 (3-seed)")
    b2 = ax.bar(x + w / 2, d4, width=w, yerr=d4_e, capsize=4, color="#059669", label="Dual-D4 PC (0-QAT)")
    qat_v = m5c["d4_pc_qat_k1"]["mean"]
    ax.scatter([2 + w / 2], [qat_v], color="#dc2626", marker="D", s=42, zorder=5, label=f"M5c 10%-QAT ({qat_v:.3f})")
    for rect, v, e in list(zip(b1, bf, bf_e)) + list(zip(b2, d4, d4_e)):
        top_y = v + e + 0.005
        if rect is b2[2]:
            top_y = max(top_y, qat_v + 0.007)
        ax.text(rect.get_x() + rect.get_width() / 2, top_y, f"{v:.3f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("3-Domain Mean BPB (lower is better)")
    ax.set_ylim(1.44, 1.72)
    ax.set_title("A. Exp 37A: M3c-E Beats Fair M5c (-0.074 BPB) & Monotone FE")
    ax.legend(loc="upper left", fontsize=7.9, framealpha=0.92)
    ax.text(
        0.5, 0.035,
        "3/3 seeds strictly monotone Block-3 Free Energy: -119.8 -> -121.9 -> -124.9 -> -127.6",
        transform=ax.transAxes, ha="center", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )

    # --- Panel B: Exp 37B 3-Arm Causal Ablation ---
    ax = axes[0, 1]
    a1 = e37b["arms"]["arm1_bspan_no_tool"]
    a2 = e37b["arms"]["arm2_bspan_sympy_tool"]
    a3 = e37b["arms"]["arm3_no_bspan_sympy_tool"]
    metrics = ["ID Val", "OOD-Sym\nE2E", "OOD-Sym\nMulti-Tok", "OOD-Sym\nEL Fam", "OOD-Sym\nArgBind", "OOD-\nCombos"]
    v1 = [a1["id_val"]["sympy_acc"], a1["ood_symbols"]["sympy_acc"], a1["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"], a1["ood_symbols"]["by_family_pct"]["euler_lagrange"], 0.0, a1["ood_combos"]["sympy_acc"]]
    v2 = [a2["id_val"]["sympy_acc"], a2["ood_symbols"]["sympy_acc"], a2["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"], a2["ood_symbols"]["by_family_pct"]["euler_lagrange"], a2["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"], a2["ood_combos"]["sympy_acc"]]
    v3 = [a3["id_val"]["sympy_acc"], a3["ood_symbols"]["sympy_acc"], a3["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"], a3["ood_symbols"]["by_family_pct"]["euler_lagrange"], a3["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"], a3["ood_combos"]["sympy_acc"]]

    xb = np.arange(len(metrics))
    wb = 0.25
    r1 = ax.bar(xb - wb, v1, width=wb, color="#64748b", label="Arm 1: B_span (No Tool)")
    r2 = ax.bar(xb, v2, width=wb, color="#2563eb", label="Arm 2: B_span + <CALL_SYMPY>")
    r3 = ax.bar(xb + wb, v3, width=wb, color="#f59e0b", label="Arm 3: No B_span + <CALL_SYMPY>")
    for bars in (r1, r2, r3):
        for rect in bars:
            h = rect.get_height()
            if h > 0:
                ax.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(metrics, fontsize=8.0)
    ax.set_ylabel("SymPy Exact Accuracy (%)")
    ax.set_ylim(0, 122)
    ax.set_title("B. Exp 37B Causal Ablation: B_span Drives OOD, SymPy Drives Combos")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)
    ax.text(
        0.58, 0.66,
        "Euler-Lagrange (only family w/ multi-tok train)\nhit 36.7% in Arm 2 vs 0.0% in Arm 3!",
        transform=ax.transAxes, ha="center", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#eff6ff", edgecolor="#93c5fd"),
    )

    # --- Panel C: Smoking Gun #1 — Exp 35 Train vs OOD-Symbols Role-Length Cliff ---
    ax = axes[1, 0]
    by_r = aud["exp35_bpe_subword_cliff"]["by_role"]
    roles_show = ["mass", "limit", "r_ec", "vec1_llg", "coord", "coeff", "speed_ec", "vel_el"]
    r_labels = ["mass\n(m->mu)", "limit\n(X->R0)", "r_ec\n(R->R0)", "vec1\n(s->w_vec)", "coord\n(x->xi)", "coeff\n(k->kap)", "speed\n(v->w_s)", "vel_el\n(xdot->ydot)"]
    tr_pct = [by_r[r]["train_multitok_bare_pct"] for r in roles_show]
    ood_pct = [by_r[r]["ood_multitok_bare_pct"] for r in roles_show]
    xc = np.arange(len(roles_show))
    wc = 0.35
    ax.bar(xc - wc / 2, tr_pct, width=wc, color="#16a34a", label="Exp 35 Train (% multi-tok)")
    ax.bar(xc + wc / 2, ood_pct, width=wc, color="#dc2626", label="Exp 35 OOD-Sym (% multi-tok)")
    for i, (t_v, o_v) in enumerate(zip(tr_pct, ood_pct)):
        ax.text(i - wc / 2, t_v + 2.0, f"{t_v:.0f}%", ha="center", fontsize=7.4, color="#15803d", fontweight="bold")
        ax.text(i + wc / 2, o_v + 2.0, f"{o_v:.0f}%", ha="center", fontsize=7.4, color="#b91c1c", fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(r_labels, fontsize=7.6)
    ax.set_ylabel("Bare Multi-Token BPE Rate (%)")
    ax.set_ylim(0, 126)
    ax.set_title("C. Smoking Gun #1: 0% -> 100% Multi-Tok Cliff on 4 Roles!")
    ax.legend(loc="upper right", fontsize=7.9, framealpha=0.92)
    ax.text(
        0.37, 0.87,
        "Extra OOD subwords tick backbone rhythm +1..3 steps\n-> eats '*' / ', K,' (muw_s, -etay, R0m, w_vec3)!",
        transform=ax.transAxes, ha="center", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef2f2", edgecolor="#fca5a5"),
    )

    # --- Panel D: Smoking Gun #2 — Exp 37B Failure Taxonomy & WikiR6 Forgetting ---
    ax = axes[1, 1]
    t_a2s = aud["exp37b_failure_taxonomy"]["arm2_ood_sym_10fails"]
    t_a2c = aud["exp37b_failure_taxonomy"]["arm2_ood_combos_10fails"]
    t_a3c = aud["exp37b_failure_taxonomy"]["arm3_ood_combos_10fails"]

    cats = [
        "Arm2 OOD-Sym:\nDropped Op /\nRhythm Desync",
        "Arm2 OOD-Sym:\n2nd-Mention\nTrunc (R0->R)",
        "Arm2 OOD-Sym:\n<RES>-><FINAL>\nCorrupted",
        "Arm2 Combos:\nEC Template\n-(0)/(A) Overfit",
        "Arm3 Combos:\nEC Template\n-(0)/(U0) Overfit",
    ]
    cnts = [
        t_a2s["dropped_op_or_rhythm_desync"],
        t_a2s["prefix_truncation_2nd_mention"],
        t_a2s["res_to_final_corrupted"],
        t_a2c["ec_template_rhs_overfit"],
        t_a3c["ec_template_rhs_overfit"],
    ]
    cols = ["#dc2626", "#ea580c", "#9333ea", "#2563eb", "#d97706"]
    xd = np.arange(len(cats))
    bd = ax.bar(xd, cnts, color=cols, width=0.56)
    for rect, c in zip(bd, cnts):
        ax.text(rect.get_x() + rect.get_width() / 2, c + 0.14, f"{c}/10", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(cats, fontsize=7.7)
    ax.set_ylabel("Count in 10 Logged Failure Traces")
    ax.set_ylim(0, 6.2)
    ax.set_title("D. Smoking Gun #2: Exact Failure Taxonomy & Unguarded Forgetting")
    ax.text(
        0.5, 0.83,
        "Unguarded 1,600-step FT collapsed WikiR6: 2.09 -> 3.42 / 3.99 / 4.02 (+1.33..+1.93!)\n"
        "Fix: 1..4-tok train rand + hard cursor + freeze B_mat gen + expr-copy + SC-049/30% replay",
        transform=ax.transAxes, ha="center", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffbeb", edgecolor="#fcd34d"),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = OUT_DIR / "audit_round15_1_exp37ab.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PNG)
    print(f"Saved {out_png} and copied to {ARTIFACT_PNG}")


if __name__ == "__main__":
    main()
