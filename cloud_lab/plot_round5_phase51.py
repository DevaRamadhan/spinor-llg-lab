"""
Plot Round 5 Phase 5.1 Results:
  Panel A: Track 4B 28.00M Independent Hostile Audit (Zero-Cal 4-Bit, SKIP ff_out, K=1..32 Tube)
  Panel B: Track 4B ConvexHashFusionWrapper Gate-Fairness Forensics (Raw vs RMSNorm Gradient Swamping)
  Panel C: Track 5B (Exp 15) Spinor-ACT Adaptive Depth Pareto Frontier & Expected-Risk Discovery
  Panel D: Track 5C (Exp 16) CarbonBrain v4 256-Bit Binary Spherical SimHash — Gate 5C PASSED!

Produces:
  cloud_lab/figures/round5_phase51_audit4b_exp15_exp16.png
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
_RES_DIR = os.path.join(_THIS_DIR, "results", "round5")
_FIG_DIR = os.path.join(_THIS_DIR, "figures")
os.makedirs(_FIG_DIR, exist_ok=True)


def main():
    a4b = json.load(open(os.path.join(_RES_DIR, "audit_track4b_28m.json")))
    e15 = json.load(open(os.path.join(_RES_DIR, "exp15_summary.json")))
    e16 = json.load(open(os.path.join(_RES_DIR, "exp16_summary.json")))

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.8), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    # =========================================================================
    # PANEL A — Track 4B 28.00M Pure-Neural 4-Bit & SKIP ff_out + K=1..32 Inset
    # =========================================================================
    ax = axes[0, 0]
    mkeys = ["carbonbrain_v3_fast", "alibi_gpt_28m", "flat_deltanet_28m"]
    mlbls = ["CarbonBrain v3-Fast\n(28M Spinor, κ₄=-0.2)", "ALiBi-GPT 28M\n(κ₄=+1,174!)", "Flat-DeltaNet 28M\n(κ₄=+668!)"]
    x = np.arange(len(mkeys))
    w = 0.20

    fp32 = [a4b["models"][k]["zero_shot_bpb_fp32"] for k in mkeys]
    skff = [a4b["models"][k]["skip_ff_out_pc_ptk_bpb"] for k in mkeys]
    pcw4 = [a4b["models"][k]["pc_ptk_w4a4_bpb"] for k in mkeys]
    ptw4 = [a4b["models"][k]["pt_w4a4_bpb"] for k in mkeys]

    b0 = ax.bar(x - 1.5 * w, fp32, w, label="FP32 (WikiText Prose)", color="#4c78a8", edgecolor="#1e3a5f", lw=0.6)
    b1 = ax.bar(x - 0.5 * w, skff, w, label="SKIP ff_out (PC/PTk-W4)", color="#2ca02c", edgecolor="#145214", lw=0.6)
    b2 = ax.bar(x + 0.5 * w, pcw4, w, label="Full PC/PTk-W4A4", color="#f59f00", edgecolor="#8c5800", lw=0.6)
    b3 = ax.bar(x + 1.5 * w, ptw4, w, label="Zero-Cal PT-W4A4", color="#e03131", edgecolor="#7f1515", lw=0.6)

    for bars, vals in [(b0, fp32), (b1, skff), (b2, pcw4), (b3, ptw4)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax.annotate(
        "Pure-Neural PC/PTk-W4:\nSpinor (1.749, +0.004)\nBEATS DeltaNet (1.832)\nby -0.083 bpb!",
        xy=(0 + 0.5 * w, pcw4[0] + 0.14), xytext=(-0.38, 2.15),
        fontsize=7.3, fontweight="bold", color="#087f5b",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#eafaf1", edgecolor="#2ca02c", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.1),
    )

    # Inset: K=1..32 4-bit Contraction Tube on 28M carbonbrain_v3_fast!
    ins = ax.inset_axes([0.39, 0.62, 0.33, 0.33])
    ks = [1, 2, 4, 6, 8, 12, 16, 32]
    tfp = [a4b["models"]["carbonbrain_v3_fast"]["k_contraction_tube_fp32"][f"K{k}"] for k in ks]
    tpt = [a4b["models"]["carbonbrain_v3_fast"]["k_contraction_tube_pt_w4a4"][f"K{k}"] for k in ks]
    ins.plot(ks, tfp, "o-", color="#1971c2", lw=1.5, ms=3.5, label="FP32")
    ins.plot(ks, tpt, "s--", color="#e03131", lw=1.4, ms=3.5, label="PT-W4")
    ins.set_xscale("log", base=2)
    ins.set_xticks([1, 2, 4, 8, 16, 32])
    ins.set_xticklabels(["1", "2", "4", "8", "16", "32"], fontsize=6.6)
    ins.tick_params(axis="y", labelsize=6.6)
    ins.set_title("28M K=1..32 4-Bit Tube", fontsize=7.5, fontweight="bold", pad=2)
    ins.grid(True, linestyle=":", alpha=0.4)
    ins.legend(fontsize=6.4, loc="upper center", ncol=2, frameon=False)
    ins.set_facecolor("#f8f9fa")

    ax.set_xticks(x)
    ax.set_xticklabels(mlbls)
    ax.set_ylabel("In-Distribution WikiText Val BPB (↓ lower is better)")
    ax.set_ylim(1.2, 3.60)
    ax.set_title("A. Track 4B (28.00M) Hostile Audit: Zero-Cal 4-Bit, SKIP ff_out & K=32 Tube")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, ncol=1, fontsize=7.1)

    # =========================================================================
    # PANEL B — Track 4B Gate-Fairness Forensics (Local PC Hostile-Referee Flag!)
    # =========================================================================
    ax = axes[0, 1]
    g_raw = [a4b["models"][k]["gate_proj_forensics"]["grad_ratio_raw_state_over_hent"] for k in mkeys]
    g_rms = [a4b["models"][k]["gate_proj_forensics"]["grad_ratio_rmsnorm_state_over_hent"] for k in mkeys]
    l2s = [a4b["models"][k]["gate_proj_forensics"]["state_mean_l2"] for k in mkeys]
    sts = [a4b["models"][k]["gate_proj_forensics"]["state_s_act"] for k in mkeys]

    wb = 0.34
    ax.bar(x - wb / 2, g_raw, wb, label="Raw out['state'] (Track 4B Stage B)", color=["#20c997", "#ff6b6b", "#e03131"], edgecolor="#222222", lw=0.7)
    ax.bar(x + wb / 2, g_rms, wb, label="Fixed RMSNorm(out['state']) (Round 5)", color="#339af0", edgecolor="#1864ab", lw=0.7)

    for i, (gr, gn, l2v, ssv) in enumerate(zip(g_raw, g_rms, l2s, sts)):
        ax.text(x[i] - wb / 2, gr + 5, f"{gr:.1f}×", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#a61e4d" if i > 0 else "#087f5b")
        ax.text(x[i] + wb / 2, gn + 5, f"{gn:.1f}×", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#1864ab")
        ax.text(x[i], -38, f"‖s‖₂={l2v:.1f} | S={ssv:.1f}", ha="center", va="top", fontsize=7.5, color="#495057")

    ax.annotate(
        "HOSTILE-REFEREE FLAG CONFIRMED!\nUnnormalized residuals (‖h‖₂≈205–210)\nswamp h_ent gradients 230×–259×\n(13×–15× worse than Spinor 17.7×).\nRMSNorm restores exact ~29× parity!",
        xy=(1 - wb / 2, g_raw[1] - 5), xytext=(-0.44, 118),
        fontsize=7.3, fontweight="bold", color="#7f1515",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff5f5", edgecolor="#e03131", lw=0.95),
        arrowprops=dict(arrowstyle="->", color="#e03131", lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(["CarbonBrain v3-Fast\n(Unit Sphere S²)", "ALiBi-GPT 28M\n(Pre-Norm Residual)", "Flat-DeltaNet 28M\n(Pre-Norm Residual)"])
    ax.set_ylabel("Gradient Swamping Ratio ‖∂L/∂w_state‖ / |∂L/∂w_H_hash|  (↓ fairer)")
    ax.set_ylim(0, 325)
    ax.set_title("B. Track 4B Stage B Gate-Fairness Forensics: Why Flat Gained Less From DDR5")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94)

    # =========================================================================
    # PANEL C — Track 5B (Exp 15): Spinor-ACT Adaptive Depth Pareto Frontier
    # =========================================================================
    ax = axes[1, 0]
    fk = e15["exp15b_bytelm_160k"]["spinor_lm_fixed_k4"]["fixed_k_curve"]
    fk_x = [1, 2, 3, 4, 5, 6]
    fk_y = [fk[f"K{k}"] for k in fk_x]

    tq_sw = e15["exp15b_bytelm_160k"]["spinor_lm_act_torque"]["pareto_sweep"]
    ln_sw = e15["exp15b_bytelm_160k"]["spinor_lm_act_linear"]["pareto_sweep"]

    ax.plot(fk_x, fk_y, "o--", color="#495057", lw=2.0, ms=6.5, label="Fixed-Depth Spinor (K=1..6)")
    ax.plot([p["avg_k"] for p in tq_sw], [p["bpb"] for p in tq_sw], "D-", color="#0b7285", lw=2.2, ms=6.0, label="Spinor-ACT-Torque (2-scalar τ halt)")
    ax.plot([p["avg_k"] for p in ln_sw], [p["bpb"] for p in ln_sw], "s:", color="#f08c00", lw=1.8, ms=5.5, label="Spinor-ACT-Linear (1-head control)")

    op = e15["exp15b_bytelm_160k"]["spinor_lm_act_torque"]["best_operating_point"]
    ax.scatter([op["avg_k"]], [op["bpb"]], s=140, color="#20c997", edgecolors="#087f5b", linewidths=1.5, zorder=6)
    ax.axhline(fk["K4"], color="#495057", linestyle=":", lw=1.0, alpha=0.7)
    ax.annotate(
        f"K̄ = {op['avg_k']:.2f} (-36.1% ticks!)\nBPB = {op['bpb']:.4f} (+0.0038 vs K=4)\nAt K=2.0: -0.211 bpb better than Fixed K=2!",
        xy=(op["avg_k"], op["bpb"]), xytext=(2.85, 3.63),
        fontsize=7.6, fontweight="bold", color="#087f5b",
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#eafaf1", edgecolor="#20c997", lw=0.95),
        arrowprops=dict(arrowstyle="->", color="#087f5b", lw=1.2),
    )
    ax.text(
        0.98, 0.96,
        "HONEST GATE 5B PIVOT FINDING:\n"
        "• Exp 15A Mixed Algo: Torque saved 48.2% ticks\n"
        "  (80.3% vs 78.0% K=4!), but K_hard/K_easy = 1.08×\n"
        "• Exp 15B Byte-LM: r(NLL,K) = -0.17 (weak selectivity)\n"
        "• Takeaway: Expected-risk loss compresses depth;\n"
        "  SKIP complex dynamic-K Triton — use Trotter 4×1!",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff9db", edgecolor="#f59f00", lw=0.9),
    )

    ax.set_xlabel("Average Active LLG Ticks per Token  K̄  (↓ faster / fewer GEMMs)")
    ax.set_ylabel("160K Byte-LM Val BPB (↓ lower is better)")
    ax.set_xlim(0.85, 6.15)
    ax.set_ylim(3.36, 4.18)
    ax.set_title("C. Track 5B (Exp 15): Spinor-ACT Depth Pareto & Dynamic-K Pivot Verdict")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94)

    # =========================================================================
    # PANEL D — Track 5C (Exp 16): CarbonBrain v4 256-Bit Binary Spherical SimHash
    # =========================================================================
    ax = axes[1, 1]
    skeys = ["pure_neural", "carbonbrain_v3_exact", "v4_raw_spinor_only", "carbonbrain_v4_static", "carbonbrain_v4_torque"]
    slbls = ["Pure\nNeural", "v3 Exact\nSuffix", "v4 Raw\nSpinor", "v4 Dual\nStatic", "v4 Torque\nDual-Sphere ★"]
    xs = np.arange(len(skeys))
    ws = 0.25

    fp_sys = e16["fp32"]["systems"]
    p1st = [fp_sys[k]["paraphrase_first_byte"]["top1_pct"] for k in skeys]
    pall = [fp_sys[k]["paraphrase_all"]["top1_pct"] for k in skeys]
    vall = [fp_sys[k]["verbatim_all"]["top1_pct"] for k in skeys]

    ax.bar(xs - ws, p1st, ws, label="Paraphrase 1st-Byte Top-1 %", color="#0ca678", edgecolor="#087f5b", lw=0.6)
    ax.bar(xs, pall, ws, label="Paraphrase Full-Answer Top-1 %", color="#339af0", edgecolor="#1864ab", lw=0.6)
    ax.bar(xs + ws, vall, ws, label="Verbatim Factual Top-1 %", color="#845ef7", edgecolor="#5f3dc4", lw=0.6)

    for i in range(len(skeys)):
        ax.text(xs[i] - ws, p1st[i] + 1.5, f"{p1st[i]:.0f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#087f5b")
        ax.text(xs[i], pall[i] + 1.5, f"{pall[i]:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1864ab")
        ax.text(xs[i] + ws, vall[i] + 1.5, f"{vall[i]:.0f}%", ha="center", va="bottom", fontsize=7.0, color="#5f3dc4")

    ax.annotate(
        "Static blend blows up\nprose +0.265 bpb!",
        xy=(3.0, pall[3] + 8), xytext=(2.58, 114),
        fontsize=7.2, fontweight="bold", color="#c92a2a",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#e03131", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#e03131", lw=1.0),
    )
    ax.annotate(
        "GATE 5C PASSED 100%!\n• Paraphrase: 40.0% 1st (+25%), 74.6% all\n• -1.094 bpb vs v3 (1.761 vs 2.855!)\n• Prose drift: +0.0047 bpb (≤ +0.005!)\n• 0.63 ms/query | 4-Bit: 40.0% / 1.780!",
        xy=(4 - ws, p1st[4] + 8), xytext=(-0.38, 108),
        fontsize=7.3, fontweight="bold", color="#087f5b",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#eafaf1", edgecolor="#0ca678", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#0ca678", lw=1.2, connectionstyle="arc3,rad=-0.16"),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(slbls, fontsize=7.9)
    ax.set_ylabel("Top-1 Retrieval Accuracy % (↑ higher is better)")
    ax.set_ylim(0, 144)
    ax.set_title("D. Track 5C (Exp 16, Real 28M Encoder): CarbonBrain v4 Crushes Paraphrase Blindness")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.56), frameon=True, framealpha=0.93, fontsize=7.3)

    fig.suptitle(
        "Round 5 Phase 5.1 — Track 4B 28.00M Hostile Audit, Track 5B Spinor-ACT Pivot, & Track 5C CarbonBrain v4 Gate Pass",
        fontsize=12.8, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.962])

    out_png = os.path.join(_FIG_DIR, "round5_phase51_audit4b_exp15_exp16.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[SAVED] {out_png}")

    art_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"
    if os.path.isdir(art_dir):
        dst = os.path.join(art_dir, "round5_phase51_audit4b_exp15_exp16.png")
        shutil.copy2(out_png, dst)
        print(f"[MIRRORED] {dst}")


if __name__ == "__main__":
    main()
