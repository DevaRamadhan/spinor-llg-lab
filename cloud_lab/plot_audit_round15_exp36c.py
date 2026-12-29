#!/usr/bin/env python3
"""
Visualizes the Independent Pure-CPU Audit of Local PC Round 15 Exp 36C (e1d42b4..f28af90):
  Panel A: Fair Shallow-Wide Flat DeltaNet Control (M5c L=4) vs Spinor v4 (M3c Champion vs M3d)
  Panel B: Forensic Proof of `is_cont_tok` Operator-Merge Bug (53.0% corrupted -> 0.0% clean) & 32KB B_span_det
  Panel C: Opus Idea #1 Best-of-N Kill Diagnostic (Systematic Error: 1.16x-1.40x < 2.0x, plateau at N=16)
  Panel D: L2-Resident Dual-D4 PC Batched Scaling (B=1..64: 193.5k tok/s beats BF16's 171.3k!)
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
AUDIT_JSON = OUT_DIR / "audit_round15_exp36c_v4_lock.json"
T12_JSON = ROOT / "results" / "gpu" / "round15_v4_local" / "exp36c_task12_m3d_vs_fair_m5c.json"
T3_JSON = ROOT / "results" / "gpu" / "round15_v4_local" / "exp36c_task3_span_fock_binding.json"
T4_JSON = ROOT / "results" / "gpu" / "round15_v4_local" / "exp36c_task4_best_of_n_and_l2.json"
P2_JSON = ROOT / "results" / "gpu" / "round15_v4_local" / "exp36b_phase2b_forensic_fixes.json"

ARTIFACT_PNG = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d/audit_round15_exp36c_v4_lock.png"
)


def main() -> None:
    audit = json.loads(AUDIT_JSON.read_text())
    t12 = json.loads(T12_JSON.read_text())
    t3 = json.loads(T3_JSON.read_text())
    t4 = json.loads(T4_JSON.read_text())
    p2 = json.loads(P2_JSON.read_text())

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=160)
    fig.suptitle(
        "Round 15 Exp 36C Hostile Pure-CPU Audit (e1d42b4..f28af90) & Spinor v4 (M3c-E) Lock",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    # --- Panel A: M3c vs M3d vs Fair Shallow-Wide Flat DeltaNet M5c ---
    ax = axes[0, 0]
    m3c_s = p2["summaries"]["M3c_v4_dp2_shallow"]
    m3d_s = t12["m3d_v4_final"]
    m5c_s = t12["m5c_flat_deltanet_L4"]

    labels = ["M3c (Spinor v4\n48Ew+80DP2)", "M3d (v4+16 SU2\n+B3 Hopfield)", "M5c (Fair Flat\nDeltaNet L=4)"]
    bf16_vals = [m3c_s["bf16_best"]["mean"], m3d_s["bf16_best"]["mean"], m5c_s["bf16_best"]["mean"]]
    bf16_errs = [m3c_s["bf16_best"]["std"], m3d_s["bf16_best"]["std"], m5c_s["bf16_best"]["std"]]
    d4_vals = [m3c_s["d4_pc_best"]["mean"], m3d_s["d4_pc_best"]["mean"], m5c_s["d4_pc_best"]["mean"]]
    d4_errs = [m3c_s["d4_pc_best"]["std"], m3d_s["d4_pc_best"]["std"], m5c_s["d4_pc_best"]["std"]]

    x = np.arange(len(labels))
    w = 0.30
    b1 = ax.bar(x - w / 2, bf16_vals, width=w, yerr=bf16_errs, capsize=4, color="#2563eb", label="BF16 (3-seed)")
    b2 = ax.bar(x + w / 2, d4_vals, width=w, yerr=d4_errs, capsize=4, color="#059669", label="Dual-D4 PC (0-QAT)")
    # Mark M5c Muon+SWA QAT bar
    qat_v = m5c_s["d4_pc_qat_k1"]["mean"]
    ax.scatter([2 + w / 2], [qat_v], color="#dc2626", marker="D", s=45, zorder=5, label=f"M5c 10%-QAT ({qat_v:.4f})")

    for rect, v, e in list(zip(b1, bf16_vals, bf16_errs)) + list(zip(b2, d4_vals, d4_errs)):
        top_y = v + e + 0.005
        if rect is b2[2]:
            top_y = max(top_y, qat_v + 0.007)
        ax.text(rect.get_x() + rect.get_width() / 2, top_y, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("3-Domain Mean BPB (lower is better)")
    ax.set_ylim(1.43, 1.72)
    ax.set_title("A. Catch #2 CLOSED: M3c Beats Fair Flat M5c (-0.089 BPB)")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.92)
    ax.text(
        0.5, 0.035,
        "M3c vs M5c: -0.0889 BF16 | -0.0875 D4 | +38.6 pts S3 | +58.5 pts KV",
        transform=ax.transAxes, ha="center", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#eff6ff", edgecolor="#93c5fd"),
    )

    # --- Panel B: Forensic Proof of is_cont_tok Operator-Merge Bug & B_span_det ---
    ax = axes[0, 1]
    bpe = audit["bpe_cont_bug_and_det_bspan"]
    cats = [
        "Old 1-tok\nis_cont_tok\nClean Rate",
        "New 2-tok\nprev_id&~sp&id\nClean Rate",
        "Task 3 Soft-Gate\nMulti-tok OOD\n(n=97)",
        "B_span_det 32KB\nMulti-tok OOD\n(n=400)",
        "B_span_det 32KB\nAll OOD Syms\n(n=534)",
    ]
    vals = [
        100.0 - bpe["old_1tok_corrupted_pct"],
        bpe["new_2tok_clean_pct"],
        t3["ood_symbols"]["breakdown_1tok_vs_multitok"]["sympy_acc_multitok"],
        bpe["bspan_det_32kb_multitok_exact_pct"],
        bpe["bspan_det_32kb_all_ood_exact_pct"],
    ]
    colors = ["#dc2626", "#16a34a", "#f97316", "#059669", "#2563eb"]
    xb = np.arange(len(cats))
    bars = ax.bar(xb, vals, color=colors, width=0.56)
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Exact Clean / Recall Rate (%)")
    ax.set_ylim(0, 130)
    ax.set_title("B. Root Cause of 0.0% Multi-Tok OOD: 53.0% Operator-Merge Bug")
    ax.text(
        0.5, 0.915,
        "Old rule false-merged 503/949 syms after (, *, /  ->  New 2-tok rule: 0/949!",
        transform=ax.transAxes, ha="center", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef2f2", edgecolor="#fca5a5"),
    )

    # --- Panel C: Opus Idea #1 Best-of-N Kill Diagnostic ---
    ax = axes[1, 0]
    ns = [1, 4, 16, 64]
    xpos = np.arange(len(ns))
    splits = [
        ("id_val", "ID Val (1.16x)", "#2563eb", "o"),
        ("ood_symbols", "OOD-Symbols (1.40x)", "#dc2626", "s"),
        ("ood_combos", "OOD-Combos (1.17x)", "#d97706", "^"),
    ]
    for key, lbl, col, mk in splits:
        sp = t4["best_of_n_splits"][key]
        ys = [sp["pass@1"], sp["pass@4"], sp["pass@16"], sp["pass@64"]]
        ax.plot(xpos, ys, marker=mk, lw=2.2, ms=6.5, color=col, label=lbl)
        for xi, yi in zip(xpos, ys):
            dy = 2.8 if key != "ood_combos" else -5.4
            ax.text(xi, yi + dy, f"{yi:.1f}%", ha="center", fontsize=8.0, color=col, fontweight="bold")

    ax.axhline(t4["best_of_n_splits"]["ood_combos"]["pass@1"] * 2.0, color="#6b7280", ls="--", lw=1.2, label="Opus 2.0x Kill Bar (18.8%)")
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"N={n}" for n in ns])
    ax.set_ylabel("SymPy-Verified pass@N (%)")
    ax.set_ylim(0, 82)
    ax.set_title("C. Task 4 Best-of-N: KILL_SYSTEMATIC_ERROR (Max 1.40x < 2.0x)")
    ax.legend(loc="center right", fontsize=8.0, framealpha=0.92)
    ax.text(
        0.34, 0.44,
        "Zero new hits after N=16 on all 3 splits!\nErrors are systematic ->\nWire <CALL_SYMPY> + SC-049 STaR!",
        transform=ax.transAxes, ha="center", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#fcd34d"),
    )

    # --- Panel D: L2-Resident Dual-D4 PC Batched Scaling ---
    ax = axes[1, 1]
    bs = ["B1", "B4", "B16", "B64"]
    x4 = np.arange(len(bs))
    bf_seq = [t4["l2_dual_d4_benchmark"]["by_batch"][b]["bf16_seq128_tok_s"] / 1000.0 for b in bs]
    d4_seq = [t4["l2_dual_d4_benchmark"]["by_batch"][b]["d4pc_seq128_tok_s"] / 1000.0 for b in bs]
    w4 = 0.34
    r1 = ax.bar(x4 - w4 / 2, bf_seq, width=w4, color="#64748b", label="BF16 seq-128 (k tok/s)")
    r2 = ax.bar(x4 + w4 / 2, d4_seq, width=w4, color="#059669", label="Dual-D4 PC L2 (3.90 MB)")
    for rect, v in list(zip(r1, bf_seq)) + list(zip(r2, d4_seq)):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 3.8, f"{v:.1f}k", ha="center", va="bottom", fontsize=8.1, fontweight="bold")
    ax.set_xticks(x4)
    ax.set_xticklabels(bs)
    ax.set_ylabel("Throughput (k tok/s, seq=128)")
    ax.set_ylim(0, 232)
    ax.set_title("D. Batched L2 Scaling: Dual-D4 Hits 193.5k tok/s (> BF16!)")
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.92)
    ax.text(
        0.37, 0.66,
        "B=1->64 scaling: 44x-53x!\nB=64 Dual-D4 beats BF16 by 1.13x\n(1-tok decode: 80.3 -> 3,543 tok/s)",
        transform=ax.transAxes, ha="center", fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = OUT_DIR / "audit_round15_exp36c_v4_lock.png"
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    shutil.copy2(out_png, ARTIFACT_PNG)
    print(f"Saved {out_png} and copied to {ARTIFACT_PNG}")


if __name__ == "__main__":
    main()
