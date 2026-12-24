"""
Sprint 3 (Cloud) & Gate-2 Local PC Post-Hoc Audit — Publication-Grade Synthesis Figures.

Reads ONLY verified JSON receipts from:
  - `cloud_lab/results/sprint3/*.result_v2.json`
  - `cloud_lab/results/sprint1/exp6c_phase_osc_*.result_v2.json`
  - `cloud_lab/results/sprint2/gpu_sprint2_posthoc_audit.json`
  - `results/gpu/track2a/track2a_summary_s42.json`
  - `results/gpu/track2b/track2b_summary_s42.json`
  - `results/gpu/track2b/equal_wallclock_35ms.json`

Writes:
  1. `cloud_lab/figures/sprint3_upgrades_and_s3.png`
  2. `cloud_lab/figures/sprint2_gate2_local_audit.png`
(and optionally mirrors to `--artifact_dir` for user-facing report embedding).
"""

from __future__ import annotations
import argparse
import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_S1_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "sprint1")
_S2_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "sprint2")
_S3_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "sprint3")
_GPU_2A = os.path.join(_REPO_ROOT, "results", "gpu", "track2a")
_GPU_2B = os.path.join(_REPO_ROOT, "results", "gpu", "track2b")
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")


def _load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_sprint3_upgrades_and_s3(out_path: str):
    """3-panel Sprint 3 synthesis: (A) Causal 4-bit + S_act fix, (B) 160K Byte-LM, (C) S^3 vs S^2 algo."""
    lm_base = _load(os.path.join(_S3_DIR, "exp8_bytelm160k_su2_hybrid_baseline_s42.result_v2.json"))
    lm_bnd = _load(os.path.join(_S3_DIR, "exp8_bytelm160k_su2_hybrid_bounded_ex_s42.result_v2.json"))
    lm_f0 = _load(os.path.join(_S3_DIR, "exp8_bytelm160k_su2_hybrid_f0_stripped_s42.result_v2.json"))
    lm_s3 = _load(os.path.join(_S3_DIR, "exp8_bytelm160k_s3_quat_overdamped_s42.result_v2.json"))

    s3_base = _load(os.path.join(_S3_DIR, "exp8_s3_group_su2_hybrid_baseline_s42.result_v2.json"))
    s3_bnd = _load(os.path.join(_S3_DIR, "exp8_s3_group_su2_hybrid_bounded_ex_s42.result_v2.json"))
    s3_q_ov = _load(os.path.join(_S3_DIR, "exp8_s3_group_s3_quat_overdamped_s42.result_v2.json"))
    s3_q_bk = _load(os.path.join(_S3_DIR, "exp8_s3_group_s3_quat_braket_hybrid_s42.result_v2.json"))

    ph_flat = _load(os.path.join(_S1_DIR, "exp6c_phase_osc_flat_deltanet_looped_s42.result_v2.json"))
    ph_su2_g = _load(os.path.join(_S1_DIR, "exp6c_phase_osc_su2_gated_llg_s42.result_v2.json"))
    ph_su2_b = _load(os.path.join(_S3_DIR, "exp8_phase_osc_su2_hybrid_bounded_ex_s42.result_v2.json"))
    ph_s3 = _load(os.path.join(_S3_DIR, "exp8_phase_osc_s3_quat_overdamped_s42.result_v2.json"))

    plt.rcParams.update({
        "font.size": 9.8,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(17.8, 6.1), dpi=200)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.08, 1.10], wspace=0.28)

    # =========================================================================
    # Panel A: 160K Byte-LM Causal 4-Bit Drop (dW4A16, dW16A4, dW4A4) + S_act
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    models = [
        ("SU(2) Base\n(SwiGLU)", lm_base),
        ("SU(2)+Upg.A\n(tanh*tanh)", lm_bnd),
        ("SU(2)+A+B\n(f0-Strip)", lm_f0),
        ("4D S³ Quat\n(Overdamped)", lm_s3),
    ]
    x = np.arange(len(models))
    w = 0.27
    d_w4a16 = [m["metrics"]["delta_4x_w4a16"] for _, m in models]
    d_w16a4 = [m["metrics"]["delta_4x_w16a4"] for _, m in models]
    d_w4a4 = [m["metrics"]["delta_4x_w4a4"] for _, m in models]
    s_out = [m["physics_audit"]["out_field_s_act"] for _, m in models]

    b1 = ax.bar(x - w, d_w4a16, width=w * 0.94, color="#60A5FA", label="ΔW4A16 (Weights 4b)")
    b2 = ax.bar(x, d_w16a4, width=w * 0.94, color="#F59E0B", label="ΔW16A4 (Acts 4b)")
    b3 = ax.bar(x + w, d_w4a4, width=w * 0.94, color="#DC2626", label="ΔW4A4 (Full 4-bit)")

    for bi, bars in enumerate((b1, b2, b3)):
        for ji, bar in enumerate(bars):
            h = bar.get_height()
            y_off = 0.008 if (ji == 3 and bi == 0) else 0.004
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + y_off,
                f"+{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
                color="#1E293B",
            )

    # Annotate out_field S_act cleanly at the top
    for i, sv in enumerate(s_out):
        col = "#B91C1C" if sv > 10 else "#047857"
        bg = "#FEF2F2" if sv > 10 else "#ECFDF5"
        ax.text(
            i, 0.258, f"out_field\nS_act={sv:.1f}",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.25", fc=bg, ec=col, lw=0.8),
        )

    ax.annotate(
        "10.1× lower A4 noise!",
        xy=(2, d_w16a4[2] + 0.028),
        xytext=(1.15, 0.165),
        fontsize=8.4,
        fontweight="bold",
        color="#047857",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.4),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in models], fontsize=8.8)
    ax.set_ylabel("4× Zero-Calibration Quantization Drop (Δ BPB ↓)")
    ax.set_ylim(0.0, 0.295)
    ax.set_title("A. 160K Byte-LM Causal 4-Bit Attribution")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.80), fontsize=8.0, frameon=True)

    # =========================================================================
    # Panel B: 160K Byte-LM Context Extrapolation (1x/2x/4x FP32 + 4x W4A4)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    x_ctx = np.array([0, 1, 2, 3.2])
    ctx_labels = ["1× FP32\n(128 B)", "2× FP32\n(256 B)", "4× FP32\n(512 B)", "4× W4A4\n(Zero-Cal)"]

    series = [
        ("SU(2) Baseline (160.3K)", lm_base, "#64748B", "--", "o"),
        ("SU(2) + tanh*tanh (160.3K)", lm_bnd, "#2563EB", "-.", "s"),
        ("SU(2) + f0-Strip + tanh*tanh (160.0K)", lm_f0, "#059669", "-", "D"),
        ("4D S³ Quat Overdamped (160.5K)", lm_s3, "#9333EA", ":", "^"),
    ]
    for label, rec, col, ls, mk in series:
        m = rec["metrics"]
        ys = [m["bpb_1x"], m["bpb_2x"], m["bpb_4x"], m["bpb_4x_w4a4"]]
        lw = 2.6 if "f0-Strip" in label else 1.8
        ms = 7.0 if "f0-Strip" in label else 5.8
        ax.plot(x_ctx[:3], ys[:3], linestyle=ls, marker=mk, color=col, lw=lw, ms=ms, label=label)
        # Connect 4x FP32 -> 4x W4A4 with dotted transition
        ax.plot([x_ctx[2], x_ctx[3]], [ys[2], ys[3]], linestyle=":", color=col, lw=1.5, alpha=0.85)
        ax.scatter([x_ctx[3]], [ys[3]], color=col, marker=mk, s=ms * 9.5, zorder=5, edgecolor="white", lw=0.7)

    # Direct endpoint labels at 4x W4A4 (spaced cleanly)
    ax.text(3.30, lm_base["metrics"]["bpb_4x_w4a4"], "3.074", va="center", fontsize=8.3, fontweight="bold", color="#475569")
    ax.text(3.30, lm_s3["metrics"]["bpb_4x_w4a4"] + 0.008, "2.960", va="center", fontsize=8.3, fontweight="bold", color="#7E22CE")
    ax.text(3.30, lm_bnd["metrics"]["bpb_4x_w4a4"] - 0.011, "2.957", va="center", fontsize=8.3, fontweight="bold", color="#1D4ED8")
    ax.text(3.30, lm_f0["metrics"]["bpb_4x_w4a4"], "2.874 ★", va="center", fontsize=8.8, fontweight="bold", color="#047857")
    ax.text(2.0, lm_f0["metrics"]["bpb_4x"] - 0.019, "2.811", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#047857")

    ax.axvline(2.6, color="#94A3B8", linestyle=":", lw=1.1)
    ax.text(2.63, 3.095, "4-bit\nquant", fontsize=7.8, color="#64748B", va="top")

    ax.set_xticks(x_ctx)
    ax.set_xticklabels(ctx_labels, fontsize=8.6)
    ax.set_xlim(-0.25, 3.85)
    ax.set_ylim(2.71, 3.12)
    ax.set_ylabel("TinyShakespeare Validation BPB (↓ better)")
    ax.set_title("B. 160K Byte-LM: f0-Stripping Wins FP32 & W4A4")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.9, frameon=True)

    # =========================================================================
    # Panel C: 4D S^3 vs 3D S^2 Algorithmic Reality Check (S_3 Group + SO(2))
    # =========================================================================
    ax = fig.add_subplot(gs[0, 2])
    # Split vertically into two clean mini-bars using twin or grouped sub-axes via nested gridspec
    ax.set_axis_off()
    sub_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.46)

    # Top mini-panel: Non-Abelian S_3 4x OOD Accuracy (FP32 vs W4A4)
    ax1 = fig.add_subplot(sub_gs[0, 0])
    s3_items = [
        ("3D S² Base", s3_base["metrics"]["acc_4x_64"], s3_base["metrics"]["acc_4x_64_w4a4"], "#2563EB"),
        ("3D S² tanh", s3_bnd["metrics"]["acc_4x_64"], s3_bnd["metrics"]["acc_4x_64_w4a4"], "#059669"),
        ("4D S³ Over", s3_q_ov["metrics"]["acc_4x_64"], s3_q_ov["metrics"]["acc_4x_64_w4a4"], "#9333EA"),
        ("4D S³ BraKet", s3_q_bk["metrics"]["acc_4x_64"], s3_q_bk["metrics"]["acc_4x_64_w4a4"], "#C026D3"),
    ]
    xs = np.arange(len(s3_items))
    bw = 0.34
    fp_vals = [it[1] for it in s3_items]
    q4_vals = [it[2] for it in s3_items]
    cols = [it[3] for it in s3_items]
    ax1.bar(xs - bw / 2, fp_vals, width=bw, color=cols, alpha=0.92, label="4× FP32")
    ax1.bar(xs + bw / 2, q4_vals, width=bw, color=cols, alpha=0.42, hatch="//", edgecolor=cols, label="4× W4A4")
    for i, (f, q) in enumerate(zip(fp_vals, q4_vals)):
        ax1.text(i - bw / 2, f + 2.0, f"{f:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax1.text(i + bw / 2, q + 2.0, f"{q:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#334155")
    ax1.axhline(16.67, color="#94A3B8", linestyle=":", lw=1.0)
    ax1.text(2.5, 62, "Spin-½ (−I) double-cover\nsign-flip trap on S₃!", ha="center", va="center",
             fontsize=7.8, fontweight="bold", color="#7E22CE",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FAF5FF", ec="#9333EA", lw=0.8))
    ax1.set_xticks(xs)
    ax1.set_xticklabels([it[0] for it in s3_items], fontsize=8.2)
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("4× Acc (%) ↑", fontsize=8.8)
    ax1.set_title("C1. Non-Abelian S₃ (45K, 4× OOD)", fontsize=10.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True)

    # Bottom mini-panel: Abelian SO(2) Phase 4x Angular Error (FP32 vs W4A4)
    ax2 = fig.add_subplot(sub_gs[1, 0])
    ph_items = [
        ("Flat-DeltaNet", ph_flat["metrics"]["ang_err_deg_4x_64"], ph_flat["metrics"]["ang_err_deg_4x_64_w4a4"], "#64748B"),
        ("3D S² Gated", ph_su2_g["metrics"]["ang_err_deg_4x_64"], ph_su2_g["metrics"]["ang_err_deg_4x_64_w4a4"], "#2563EB"),
        ("3D S² tanh", ph_su2_b["metrics"]["ang_err_deg_4x_64"], ph_su2_b["metrics"]["ang_err_deg_4x_64_w4a4"], "#059669"),
        ("4D S³ Quat", ph_s3["metrics"]["ang_err_deg_4x_64"], ph_s3["metrics"]["ang_err_deg_4x_64_w4a4"], "#9333EA"),
    ]
    xp = np.arange(len(ph_items))
    fp_p = [it[1] for it in ph_items]
    q4_p = [it[2] for it in ph_items]
    cols_p = [it[3] for it in ph_items]
    ax2.bar(xp - bw / 2, fp_p, width=bw, color=cols_p, alpha=0.92, label="4× FP32")
    ax2.bar(xp + bw / 2, q4_p, width=bw, color=cols_p, alpha=0.42, hatch="//", edgecolor=cols_p, label="4× W4A4")
    for i, (f, q) in enumerate(zip(fp_p, q4_p)):
        ax2.text(i - bw / 2, f + 1.8, f"{f:.1f}°", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax2.text(i + bw / 2, q + 1.8, f"{q:.1f}°", ha="center", va="bottom", fontsize=7.2, color="#334155")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([it[0] for it in ph_items], fontsize=8.2)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("4× Err (°) ↓", fontsize=8.8)
    ax2.set_title("C2. Modular SO(2) Phase (47K, 4× OOD)", fontsize=10.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Cloud Sprint 3 (Exp 8): Bounded Exchange + Analytical f0-Stripping Slash 4-Bit Noise 10×; 3D S² Beats 4D S³",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    plt.subplots_adjust(top=0.86, bottom=0.12, left=0.055, right=0.985)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_sprint2_gate2_local_audit(out_path: str):
    """3-panel Independent Gate-2 Audit of Local PC Sprint 2 (792f4da) Track 2A & Track 2B."""
    t2a = _load(os.path.join(_GPU_2A, "track2a_summary_s42.json"))
    t2b = _load(os.path.join(_GPU_2B, "track2b_summary_s42.json"))
    eq35 = _load(os.path.join(_GPU_2B, "equal_wallclock_35ms.json"))
    audit = _load(os.path.join(_S2_DIR, "gpu_sprint2_posthoc_audit.json"))

    p_by_m = {r["model"]: r for r in t2a["poisson"]}
    o_by_m = {r["model"]: r for r in t2b["models"]}
    ck = audit["checkpoints"]

    plt.rcParams.update({
        "font.size": 9.6,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(17.8, 6.2), dpi=200)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.15, 1.10], wspace=0.28)

    # =========================================================================
    # Panel A: Track 2A Poisson K-Tick Extrapolation (K=2..16) + Contraction
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    ks = [2, 4, 6, 8, 12, 16]
    k_keys = [f"K{k}" for k in ks]

    curves = [
        ("SU(2) Unburied (λ=−0.50, W4=0.296)", "su2_unburied", "#2563EB", "-", "o"),
        ("SU(2) Buried (λ=−0.54, W4=0.357)", "su2_buried", "#60A5FA", "--", "s"),
        ("D4-CNN Unburied (λ=+0.02, W4=0.393)", "d4cnn_unburied", "#D97706", "-", "^"),
        ("D4-CNN Buried (λ=+0.03, W4=0.535)", "d4cnn_buried", "#F59E0B", "--", "v"),
    ]
    for label, mname, col, ls, mk in curves:
        ys = [p_by_m[mname]["extra"]["k_curve_16x16"][kk] for kk in k_keys]
        lw = 2.5 if "Unburied" in label else 1.7
        ax.plot(ks, ys, linestyle=ls, marker=mk, color=col, lw=lw, ms=6.0, label=label)

    ax.axvspan(4, 8, color="#EFF6FF", alpha=0.75, zorder=0)
    ax.text(6.0, 0.365, "Train K ∈ [4,8]", ha="center", va="top", fontsize=8.0, color="#1D4ED8", fontweight="bold")

    ax.annotate(
        "D4-CNN blows up\n15.6× at K=16!",
        xy=(16, p_by_m["d4cnn_unburied"]["extra"]["k_curve_16x16"]["K16"]),
        xytext=(10.2, 0.312),
        fontsize=8.1,
        fontweight="bold",
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFFBEB", ec="#D97706", lw=0.7, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.4),
    )
    ax.annotate(
        "SU(2) locked\n(0.032 at K=16)",
        xy=(16, p_by_m["su2_unburied"]["extra"]["k_curve_16x16"]["K16"]),
        xytext=(11.3, 0.088),
        fontsize=8.1,
        fontweight="bold",
        color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.20", fc="#EFF6FF", ec="#2563EB", lw=0.7, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.4),
    )

    ax.set_xlabel("Test-Time Equilibrium Ticks K")
    ax.set_ylabel("2D Poisson 16×16 Relative L2 Error (↓)")
    ax.set_xticks(ks)
    ax.set_ylim(0.0, 0.380)
    ax.set_title("A. Track 2A Poisson: Contraction Stability vs. K")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=7.1, frameon=True, framealpha=0.95)

    # =========================================================================
    # Panel B: Track 2B Othello — Paired Matches (Top) + Boundary Green's (Bottom)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 1])
    ax.set_axis_off()
    sub_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.05, 1.0], hspace=0.52)

    # B1: Head-to-head match win rates with 95% Wilson CIs
    ax_m = fig.add_subplot(sub_b[0, 0])
    h2h = t2b["head_to_head"]
    matches = [
        ("16K 0-ply:\nSU(2) vs CNN", h2h["0ply_16k_su2_vs_d4cnn"], "#2563EB"),
        ("6K 0-ply:\nSU(2) vs CNN", h2h["0ply_6k_su2_vs_d4cnn"], "#3B82F6"),
        ("35ms Search:\nSU(2) vs CNN", eq35, "#6366F1"),
        ("16K CNN:\nUnbur vs Bur", h2h["0ply_16k_d4cnn_unburied_vs_buried"], "#D97706"),
    ]
    ym = np.arange(len(matches))
    for i, (lbl, rec, col) in enumerate(matches):
        sc = rec["score_pct"]
        lo = sc - rec["wilson95_lo"]
        hi = rec["wilson95_hi"] - sc
        ax_m.errorbar(sc, i, xerr=[[lo], [hi]], fmt="o", color=col, ecolor=col, capsize=4, lw=2.0, ms=6.8)
        ax_m.text(rec["wilson95_hi"] + 1.5, i, f"{sc:.1f}%", va="center", fontsize=8.0, fontweight="bold", color=col)
    ax_m.axvline(50.0, color="#64748B", linestyle="--", lw=1.1)
    ax_m.set_yticks(ym)
    ax_m.set_yticklabels([m[0] for m in matches], fontsize=8.0)
    ax_m.invert_yaxis()
    ax_m.set_xlim(30, 77)
    ax_m.set_xlabel("Win Rate % (with 95% Wilson CI)", fontsize=8.4)
    ax_m.set_title("B1. Othello Paired Matches: Statistically Tied", fontsize=9.8)
    ax_m.grid(axis="x", linestyle="--", alpha=0.35)

    # B2: Cloud Independent Corner/Center Ratio (Dirichlet < 1 vs Neumann > 1)
    ax_g = fig.add_subplot(sub_b[1, 0])
    oth_models = [
        ("SU2 16K\nUnbur", "results/gpu/track2b/othello_su2_16k_unburied_s42.pt", "#2563EB"),
        ("SU2 16K\nBuried", "results/gpu/track2b/othello_su2_16k_buried_s42.pt", "#93C5FD"),
        ("SU2 6K\nUnbur", "results/gpu/track2b/othello_su2_6k_unburied_s42.pt", "#059669"),
        ("CNN 16K\nUnbur", "results/gpu/track2b/othello_d4cnn_16k_unburied_s42.pt", "#D97706"),
        ("CNN 16K\nBuried", "results/gpu/track2b/othello_d4cnn_16k_buried_s42.pt", "#FCD34D"),
        ("CNN 6K\nUnbur", "results/gpu/track2b/othello_d4cnn_6k_unburied_s42.pt", "#EA580C"),
    ]
    xg = np.arange(len(oth_models))
    cc_vals = [ck[p]["empirical_greens_cloud"]["corner_over_center_ratio"] for _, p, _ in oth_models]
    g_cols = [c for _, _, c in oth_models]
    ax_g.bar(xg, cc_vals, width=0.62, color=g_cols, edgecolor="#334155", lw=0.6)
    ax_g.axhline(1.0, color="#DC2626", linestyle="--", lw=1.2)
    ax_g.text(0.50, 1.48, "Neumann (>1) ↑", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#B91C1C")
    ax_g.text(1.98, 0.62, "Dirichlet (<1) ↓", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1D4ED8")
    for i, v in enumerate(cc_vals):
        ax_g.text(i, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax_g.set_xticks(xg)
    ax_g.set_xticklabels([m[0] for m in oth_models], fontsize=7.5)
    ax_g.set_ylim(0.0, 3.85)
    ax_g.set_ylabel("Corner / Center", fontsize=8.4)
    ax_g.set_title("B2. Cloud Impulse Probe: Only SU(2) Absorbs Corners", fontsize=9.8)
    ax_g.grid(axis="y", linestyle="--", alpha=0.35)

    # =========================================================================
    # Panel C: Cloud Causal 4-Bit Attribution on Local PC Sprint 2 Checkpoints
    # =========================================================================
    ax = fig.add_subplot(gs[0, 2])
    ax.set_axis_off()
    sub_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.52)

    # C1: Track 2A Poisson 16x16 Causal W4A16 vs W16A4 vs W4A4
    ax_p = fig.add_subplot(sub_c[0, 0])
    p_items = [
        ("SU2 Unb", "results/gpu/track2a/poisson_su2_unburied_s42.pt"),
        ("SU2 Bur", "results/gpu/track2a/poisson_su2_buried_s42.pt"),
        ("CNN Unb", "results/gpu/track2a/poisson_d4cnn_unburied_s42.pt"),
        ("CNN Bur", "results/gpu/track2a/poisson_d4cnn_buried_s42.pt"),
    ]
    xp = np.arange(len(p_items))
    bw = 0.25
    v_w4 = [ck[p]["causal_quant_4bit"]["rel_l2_16_w4a16"] for _, p in p_items]
    v_a4 = [ck[p]["causal_quant_4bit"]["rel_l2_16_w16a4"] for _, p in p_items]
    v_b4 = [ck[p]["causal_quant_4bit"]["rel_l2_16_w4a4"] for _, p in p_items]
    sp_out = [ck[p]["crest_profile"]["out_field_s_act"] for _, p in p_items]

    ax_p.bar(xp - bw, v_w4, width=bw, color="#60A5FA", label="W4A16")
    ax_p.bar(xp, v_a4, width=bw, color="#F59E0B", label="W16A4")
    ax_p.bar(xp + bw, v_b4, width=bw, color="#DC2626", label="W4A4")
    for i, sv in enumerate(sp_out):
        ax_p.text(i, max(v_w4[i], v_a4[i], v_b4[i]) + 0.025, f"S={sv:.1f}", ha="center", va="bottom",
                  fontsize=7.4, fontweight="bold", color="#B91C1C")
    ax_p.set_xticks(xp)
    ax_p.set_xticklabels([x[0] for x in p_items], fontsize=8.0)
    ax_p.set_ylim(0, 0.78)
    ax_p.set_ylabel("Rel L2 (↓)", fontsize=8.4)
    ax_p.set_title("C1. Poisson Causal 4-Bit (SwiGLU out_field S_act)", fontsize=9.6)
    ax_p.grid(axis="y", linestyle="--", alpha=0.35)
    ax_p.legend(loc="upper left", fontsize=7.3, ncol=3, frameon=True)

    # C2: Track 2B Othello Policy Agreement % (W4A16 vs W16A4 vs W4A4)
    ax_o = fig.add_subplot(sub_c[1, 0])
    o_items = [
        ("SU2 16K U", "results/gpu/track2b/othello_su2_16k_unburied_s42.pt"),
        ("SU2 16K B", "results/gpu/track2b/othello_su2_16k_buried_s42.pt"),
        ("CNN 16K U", "results/gpu/track2b/othello_d4cnn_16k_unburied_s42.pt"),
        ("CNN 16K B", "results/gpu/track2b/othello_d4cnn_16k_buried_s42.pt"),
    ]
    xo = np.arange(len(o_items))
    o_w4 = [ck[p]["causal_quant_4bit"]["policy_agree_w4a16_pct"] for _, p in o_items]
    o_a4 = [ck[p]["causal_quant_4bit"]["policy_agree_w16a4_pct"] for _, p in o_items]
    o_b4 = [ck[p]["causal_quant_4bit"]["policy_agree_w4a4_pct"] for _, p in o_items]
    so_out = [ck[p]["crest_profile"]["out_field_s_act"] for _, p in o_items]

    ax_o.bar(xo - bw, o_w4, width=bw, color="#60A5FA", label="W4A16")
    ax_o.bar(xo, o_a4, width=bw, color="#F59E0B", label="W16A4")
    ax_o.bar(xo + bw, o_b4, width=bw, color="#DC2626", label="W4A4")
    for i, sv in enumerate(so_out):
        ax_o.text(i, o_w4[i] + 1.8, f"S={sv:.1f}", ha="center", va="bottom",
                  fontsize=7.4, fontweight="bold", color="#B91C1C")
    ax_o.set_xticks(xo)
    ax_o.set_xticklabels([x[0] for x in o_items], fontsize=8.0)
    ax_o.set_ylim(40, 102)
    ax_o.set_ylabel("FP32 Agree % (↑)", fontsize=8.4)
    ax_o.set_title("C2. Othello Causal 4-Bit: A4 Drop Driven by out_field", fontsize=9.6)
    ax_o.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Gate-2 Independent Post-Hoc Audit of Local PC Sprint 2 (792f4da): Contraction & Dirichlet Boundaries vs. Tied Elo",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    plt.subplots_adjust(top=0.87, bottom=0.11, left=0.055, right=0.985)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact_dir", type=str, default="")
    args = p.parse_args()

    os.makedirs(_FIG_DIR, exist_ok=True)
    f1 = os.path.join(_FIG_DIR, "sprint3_upgrades_and_s3.png")
    f2 = os.path.join(_FIG_DIR, "sprint2_gate2_local_audit.png")
    plot_sprint3_upgrades_and_s3(f1)
    plot_sprint2_gate2_local_audit(f2)

    if args.artifact_dir:
        os.makedirs(args.artifact_dir, exist_ok=True)
        for fp in (f1, f2):
            dst = os.path.join(args.artifact_dir, os.path.basename(fp))
            shutil.copy2(fp, dst)
            print(f"Mirrored -> {dst}")


if __name__ == "__main__":
    main()
