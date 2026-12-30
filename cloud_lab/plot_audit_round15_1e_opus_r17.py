"""
4-Panel Synthesis Figure for Round 15.1e Opus R17 Cross-Audit & Real Trained M3c-E Probes
(`audit_round15_1e_opus_r17.png`)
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
_OUT_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round15_1e_opus_r17_audit")
_ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"


def main() -> None:
    with open(os.path.join(_OUT_DIR, "audit_round15_1e_opus_r17.json"), "r", encoding="utf-8") as f:
        aud = json.load(f)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFAFC",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=180)
    fig.suptitle(
        "Round 15.1e Hostile Audit: Opus R17 Q1-Q4 vs. Real Trained Spinor v4 (M3c-E) Checkpoints",
        fontsize=12.5, fontweight="bold", y=0.975, color="#14213D",
    )

    pb = aud["trained_m3ce_base_s42"]
    pa = aud["trained_arm2_fix_s42"]

    # ------------------------------------------------------------------
    # Panel A: Constant-Head ("Bias Head") Polarization in Trained M3c-E
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    cats = ["Embed\ns0", "Blk 0\n(bGLU)", "Blk 1\n(bGLU)", "Blk 2\n(bGLU)", "Blk 3\n(Hopf.)"]
    xb = np.arange(len(cats))
    b_max = [pb["embed_const_head"]["max"]] + [b["const_head"]["max"] for b in pb["blocks"]]
    b_med = [pb["embed_const_head"]["median"]] + [b["const_head"]["median"] for b in pb["blocks"]]
    a_max = [pa["embed_const_head"]["max"]] + [b["const_head"]["max"] for b in pa["blocks"]]
    w = 0.25
    bars1 = ax.bar(xb - w, b_med, w, label="Base m3ce median ||E[s_h]||", color="#CBD5E1", edgecolor="#64748B", linewidth=0.6)
    bars2 = ax.bar(xb, b_max, w, label="Base m3ce max ||E[s_h]||", color="#2563EB", edgecolor="#1E40AF", linewidth=0.6)
    bars3 = ax.bar(xb + w, a_max, w, label="Arm2-fix max ||E[s_h]||", color="#059669", edgecolor="#047857", linewidth=0.6)
    ax.axhline(0.70, color="#DC2626", linestyle="--", linewidth=1.2, label="Bias-head threshold (0.70)")

    for i, b_i in enumerate(pb["blocks"]):
        nh = b_i["const_head"]["n_heads_gt_070"]
        if nh > 0:
            ax.text(i + 1, b_max[i + 1] + 0.03, f"{nh} h\n>0.70", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E3A8A")
    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.20:
                ax.text(bar.get_x() + bar.get_width() / 2.0, h * 0.50, f"{h:.2f}", ha="center", va="center", fontsize=6.4, color="white" if h > 0.35 else "#1E293B", fontweight="bold", rotation=90)

    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Resultant Length ||E[s_h]||_2")
    ax.set_title("A. Q1 Confirmed: Trained M3c-E Spends Heads as Makeshift Bias")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel B: Trained Rapidity `a` Quantiles vs Smooth Cap 1.2 + FFN Sat
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    t_labels = [f"B{b['block']}\n{wh}" for b in pb["blocks"] for wh in ("sp", "loc")]
    a_med = [b[wh]["a_med"] for b in pb["blocks"] for wh in ("sp", "loc")]
    a_p95 = [b[wh]["a_p95"] for b in pb["blocks"] for wh in ("sp", "loc")]
    a_mx = [b[wh]["a_max"] for b in pb["blocks"] for wh in ("sp", "loc")]
    xt = np.arange(len(t_labels))

    ax.plot(xt, a_mx, "o--", color="#DC2626", linewidth=1.8, markersize=5.5, label="Max rapidity a (outlier spike!)")
    ax.plot(xt, a_p95, "s-", color="#F59E0B", linewidth=2.0, markersize=5.5, label="p95 rapidity a")
    ax.plot(xt, a_med, "D-", color="#059669", linewidth=2.2, markersize=5.8, label="Median rapidity a")
    ax.axhline(1.2, color="#7C3AED", linestyle="-.", linewidth=1.6, label="Smooth cap a_max = 1.2")

    for i in (1, 4):
        ax.annotate(f"{a_mx[i]:.2f}", (i, a_mx[i]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.4, fontweight="bold", color="#991B1B")

    ax.set_xticks(xt)
    ax.set_xticklabels(t_labels, fontsize=8.0)
    ax.set_ylim(0, 5.45)
    ax.set_ylabel("Per-Tick Boost Rapidity a")
    ax.set_title("B. Q2 Trained Rapidity Profile: Median << 1.2, Outliers Hit 4.41")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.text(
        0.985, 0.72,
        f"bGLU max |z|>2: {pb['summary']['max_bglu_sat_gt2_pct']:.2f}% (<<10%)\n"
        f"W_down col <10% med: {pb['summary']['wdown_dead_10pct_max']:.2f}%\n"
        f"W_down min/med: {pb['summary']['wdown_min_over_med_min']:.3f}\n"
        f"Trained chi/tick: {pb['summary']['chi_per_tick']:+.4f} (|chi|<=0.05)",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F5F3FF", edgecolor="#7C3AED", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel C: Q3 Muon RMS->RMS Equilibrium Operator Norm (d=96 vs d=192)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    q3 = aud["math_verifications"]["q3_muon_rms_to_rms_equilibrium"]
    q_labels = [f"{r['shape_type'].replace('_8_3', '')}\nd={r['d']}" for r in q3]
    xq = np.arange(len(q_labels))
    raw_sv = [r["raw_sigma_max"] for r in q3]
    rms_op = [r["rms_to_rms_op_norm"] for r in q3]
    wq = 0.34
    r1 = ax.bar(xq - wq / 2, raw_sv, wq, label="Raw sigma_max(W) (misleading units)", color="#94A3B8", edgecolor="#475569", linewidth=0.6)
    r2 = ax.bar(xq + wq / 2, rms_op, wq, label="RMS->RMS op norm (sqrt(din/dout)*sigma)", color="#059669", edgecolor="#047857", linewidth=0.6)
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.16, f"{h:.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1E293B")
    ax.set_xticks(xq)
    ax.set_xticklabels(q_labels, fontsize=8.0)
    ax.set_ylim(0, max(raw_sv) * 1.28)
    ax.set_ylabel("Operator Norm at WD Equilibrium")
    ax.set_title("C. Q3 Resolved: V32HybridMuonAdamW Is Already Exact muP!")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel D: Q4 DeltaProduct Loop Parity Oscillation & Fused Core
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    q4 = aud["math_verifications"]["q4_fused_core_and_dp_parity"]
    rs = np.arange(1, 7)
    ax.plot(rs, q4["deltaproduct_beta1p9_eff_r1_to_r6"], "o-", color="#DC2626", linewidth=2.3, markersize=7, label="beta=1.9 repeated write: beta_eff(r)")
    ax.plot(rs, [1.0 - (1.0 - 0.5) ** r for r in rs], "s--", color="#3B82F6", linewidth=1.8, markersize=5.5, label="beta=0.5 repeated write")
    ax.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.1, label="Exact overwrite (beta=1.0)")
    for r, v in zip(rs, q4["deltaproduct_beta1p9_eff_r1_to_r6"]):
        dy = 9 if (v > 1.0 or r == 2) else -14
        ax.annotate(f"{v:.2f}", (r, v), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.4, fontweight="bold", color="#991B1B")

    ax.set_xticks(rs)
    ax.set_xticklabels([f"r={r}" for r in rs])
    ax.set_ylim(-0.56, 2.52)
    ax.set_ylabel("Effective Householder Step beta_eff")
    ax.set_xlabel("Repeated Loop Writes r on Shared DeltaProduct State")
    ax.set_title("D. Q4 Proof: Never Write DeltaProduct Inside a Loop (K=1->2 S3 Trap)")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    e36 = aud["exp36b_historical_context"]
    ax.text(
        0.02, 0.025,
        f"Fused-core fp spread: {q4['fused_fixed_point_spread_across_ablam']:.1e} vs seq {q4['sequential_sp_loc_spread_across_ablam']:.3f}  |  "
        f"M0 s42 4x S3 K1->K2: {e36['m0_s42_s3_4x_k1_to_k2'][0]:.1f}%->{e36['m0_s42_s3_4x_k1_to_k2'][1]:.1f}%\n"
        f"M3_fix s42 4x S3 K1->K2: {e36['m3_fixed_s42_s3_4x_k1_to_k2'][0]:.1f}%->{e36['m3_fixed_s42_s3_4x_k1_to_k2'][1]:.1f}%  |  "
        f"beta=1.9 parity flips every loop!",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF2F2", edgecolor="#DC2626", alpha=0.95),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    out_repo = os.path.join(_OUT_DIR, "audit_round15_1e_opus_r17.png")
    out_art = os.path.join(_ART_DIR, "audit_round15_1e_opus_r17.png")
    fig.savefig(out_repo, dpi=180)
    plt.close(fig)
    shutil.copy2(out_repo, out_art)
    print(f"Saved figure -> {out_repo} and {out_art}")


if __name__ == "__main__":
    main()
