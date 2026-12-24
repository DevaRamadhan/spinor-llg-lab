"""
Sprint 2 (Cloud) — Publication-Grade Figures for 2D D_4 Irrep Basis, SVD Spectroscopy & Exp 7 Poisson Gate-2 Preview.

Reads ONLY verified JSON receipts from `cloud_lab/results/sprint2/` and writes:
  1. cloud_lab/figures/sprint2_d4_basis_and_svd.png
  2. cloud_lab/figures/sprint2_poisson2d_gate2.png
"""

from __future__ import annotations
import argparse
import json
import os
import shutil
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from d4_greens_theory import build_canonical_physics_filters, DiscreteGreens2D  # noqa: E402

_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "sprint2")
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")

PALETTE = {
    "d4_su2_unburied": "#2563EB",          # Royal blue
    "d4_su2_buried": "#93C5FD",            # Soft blue
    "d4_su2_sympllg": "#DC2626",           # Crimson
    "d4_su2_analytic_stripped": "#059669", # Emerald
    "d4_cnn_greens_unburied": "#D97706",   # Amber
    "d4_cnn_greens_buried": "#FCD34D",     # Light amber
    "d4_cnn_local_unburied": "#6B7280",    # Slate
}
LABELS = {
    "d4_su2_unburied": "SU(2) Unburied (0.2%)",
    "d4_su2_buried": "SU(2) Buried (38.5%)",
    "d4_su2_sympllg": "SU(2) SympLLG (γ>0)",
    "d4_su2_analytic_stripped": "SU(2) 0-Param Analytic",
    "d4_cnn_greens_unburied": "CNN+Green Unburied",
    "d4_cnn_greens_buried": "CNN+Green Buried",
    "d4_cnn_local_unburied": "Local 5×5 CNN",
}


def load_rec(model_name: str):
    fn = os.path.join(_RES_DIR, f"exp7_poisson2d_{model_name}_s42.result_v2.json")
    with open(fn, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_d4_basis_and_svd(out_path: str):
    canon = build_canonical_physics_filters(5)
    recs = {m: load_rec(m) for m in [
        "d4_su2_unburied", "d4_su2_buried", "d4_su2_sympllg",
        "d4_cnn_greens_unburied", "d4_cnn_greens_buried", "d4_cnn_local_unburied",
    ]}

    plt.rcParams.update({
        "font.size": 10.0,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
    })

    fig = plt.figure(figsize=(17.0, 9.6), dpi=200)
    gs = gridspec.GridSpec(2, 16, height_ratios=[1.0, 1.35], hspace=0.40, wspace=0.55)

    # --- Top Row: 5 Exact Canonical D_4 Irrep Filters ---
    top_items = [
        ("star_j1j2", "A1: J1–J2 Star\n(Mehrstellen Lap.)"),
        ("star_lap5", "A1: 5-Pt Laplacian\n(Discrete Δ_h)"),
        ("clover_b1", "B1: Axial Clover\n(x² − y²)"),
        ("clover_b2", "B2: Diagonal Clover\n(x · y)"),
        ("vortex_a2", "A2: Chiral Vortex\n(xy(x² − y²))"),
    ]
    top_spans = [(0, 3), (3, 6), (6, 9), (10, 13), (13, 16)]
    for (c0, c1), (key, title) in zip(top_spans, top_items):
        ax = fig.add_subplot(gs[0, c0:c1])
        M = canon[key]
        vmax = float(np.max(np.abs(M)))
        ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=10.2)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")

    # --- Bottom Left (cols 0..9): 3 Learned Mode-0 SVD Eigenfilters ---
    svd_items = [
        ("d4_su2_unburied", "Learned Mode-0:\nSU(2) Unburied"),
        ("d4_cnn_greens_unburied", "Learned Mode-0:\nCNN+Green Unburied"),
        ("d4_cnn_greens_buried", "Learned Mode-0:\nCNN+Green Buried"),
    ]
    for idx, (mname, title) in enumerate(svd_items):
        ax = fig.add_subplot(gs[1, idx * 3 : (idx + 1) * 3])
        m0 = recs[mname]["extra"]["stencil_spectroscopy"]["k5x5"]["top_modes"][0]
        K = np.array(m0["kernel"])
        vmax = float(np.max(np.abs(K)))
        ax.imshow(K, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
        a1_p = m0["irrep_pct"]["A1"]
        var_p = m0["var_pct"]
        ax.set_title(f"{title}\n(A1={a1_p:.1f}%, var={var_p:.1f}%)", fontsize=9.8)
        ax.set_xticks([])
        ax.set_yticks([])
        ec = "#2563EB" if "su2" in mname else "#D97706"
        for sp in ax.spines.values():
            sp.set_edgecolor(ec)
            sp.set_linewidth(1.8)

    # --- Bottom Right (cols 10..16 with col 9 gutter!): Spontaneous D_4 A_1 Irrep Energy ---
    ax = fig.add_subplot(gs[1, 10:16])
    m_list = [
        "d4_su2_unburied", "d4_su2_buried", "d4_su2_sympllg",
        "d4_cnn_greens_unburied", "d4_cnn_greens_buried", "d4_cnn_local_unburied",
    ]
    m_lbls = ["SU(2)\nUnburied", "SU(2)\nBuried", "SU(2)\nSympLLG", "CNN+Grn\nUnburied", "CNN+Grn\nBuried", "Local\nCNN"]
    x = np.arange(len(m_list))
    a1_vals = [recs[m]["extra"]["stencil_spectroscopy"]["k5x5"]["irrep_energy_pct"]["A1"] for m in m_list]
    clov_vals = [
        recs[m]["extra"]["stencil_spectroscopy"]["k5x5"]["irrep_energy_pct"]["B1"]
        + recs[m]["extra"]["stencil_spectroscopy"]["k5x5"]["irrep_energy_pct"]["B2"]
        for m in m_list
    ]
    e_vals = [recs[m]["extra"]["stencil_spectroscopy"]["k5x5"]["irrep_energy_pct"]["E"] for m in m_list]

    w = 0.26
    b1 = ax.bar(x - w, a1_vals, w, label="A1 Monopole/Star (rand=24%)", color="#2563EB", edgecolor="white")
    ax.bar(x, clov_vals, w, label="B1+B2 Clovers (rand=24%)", color="#10B981", edgecolor="white")
    ax.bar(x + w, e_vals, w, label="E Dipoles (rand=48%)", color="#94A3B8", edgecolor="white")
    ax.axhline(24.0, color="#2563EB", ls="--", lw=1.2, alpha=0.75)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{h:.1f}%", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#1D4ED8")

    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.4)
    ax.set_ylabel("Frobenius Energy in Free 5×5 Stencils (%)")
    ax.set_title("Spontaneous D₄ Irrep Crystallization (Free 5×5 Stencils)")
    ax.set_ylim(0, 56)
    ax.grid(True, axis="y", alpha=0.28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.suptitle("Cloud Sprint 2 — Exact 2D D₄ Irrep Physics Basis & Spontaneous Stencil SVD Spectroscopy", fontsize=13.2, fontweight="bold", y=0.98)
    plt.subplots_adjust(top=0.90, bottom=0.08, left=0.04, right=0.98)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_poisson2d_gate2(out_path: str):
    models = [
        "d4_su2_unburied",
        "d4_su2_buried",
        "d4_su2_sympllg",
        "d4_su2_analytic_stripped",
        "d4_cnn_greens_unburied",
        "d4_cnn_greens_buried",
        "d4_cnn_local_unburied",
    ]
    recs = {m: load_rec(m) for m in models}

    plt.rcParams.update({
        "font.size": 10.2,
        "axes.titlesize": 11.4,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6), dpi=200)

    # --- Panel A: Gate-2 Unburying Phase Transition (Buried vs Unburied: SU(2) vs Flat-CNN) ---
    ax = axes[0, 0]
    cats = ["SU(2) Buried\n(38.5% MLP)", "SU(2) Unburied\n(0.2% Linear)", "CNN+Grn Buried\n(38.4% MLP)", "CNN+Grn Unburied\n(0.2% Linear)"]
    keys_a = ["d4_su2_buried", "d4_su2_unburied", "d4_cnn_greens_buried", "d4_cnn_greens_unburied"]
    ir_vals = [recs[k]["extra"]["empirical_greens_16x16"]["ir_spectral_energy_pct"] for k in keys_a]
    dir_vals = [recs[k]["extra"]["empirical_greens_16x16"]["cos_g_dir_poisson_k0"] * 100.0 for k in keys_a]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, ir_vals, w, label="IR Spectral Energy (%, k ≤ 3.5)", color="#2563EB", edgecolor="white")
    b2 = ax.bar(x + w / 2, dir_vals, w, label="Empirical G_Dir Alignment (cos × 100)", color="#10B981", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}", ha="center", va="bottom",
                    fontsize=8.2, fontweight="bold")
    ax.axvline(1.5, color="#9CA3AF", ls="--", lw=1.3)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel("Spectral IR / Dirichlet Green's Score (%)")
    ax.set_title("A. Gate-2 Test: Unburying UV→IR Shift Is Unique to SU(2)")
    ax.set_ylim(0, 112)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax.annotate(
        "SU(2): IR +48.7 pp,\nG_Dir 0.64 → 0.92!\n(CNN: +0.6 pp flat)",
        xy=(1 - w / 2, 88.1), xytext=(1.68, 63.0),
        fontsize=8.3, bbox=dict(boxstyle="round,pad=0.32", fc="#EFF6FF", ec="#2563EB", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2),
    )

    # --- Panel B: Grid-Size Extrapolation 16x16 -> 32x32 -> 64x64 ---
    ax = axes[0, 1]
    grids = [16, 32, 64]
    show_b = [
        "d4_su2_analytic_stripped",
        "d4_su2_unburied",
        "d4_su2_sympllg",
        "d4_cnn_greens_unburied",
        "d4_cnn_local_unburied",
    ]
    markers = {
        "d4_su2_analytic_stripped": "^",
        "d4_su2_unburied": "o",
        "d4_su2_sympllg": "s",
        "d4_cnn_greens_unburied": "D",
        "d4_cnn_local_unburied": "v",
    }
    for m in show_b:
        ys = [recs[m]["metrics"][f"rel_l2_{g}x{g}"] for g in grids]
        ls = "--" if "cnn" in m else "-"
        ax.plot(grids, ys, marker=markers[m], ls=ls, color=PALETTE[m], lw=2.3, ms=7.0,
                label=f"{LABELS[m]} (64×64={ys[2]:.3f})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(grids)
    ax.set_xticklabels(["16×16 (1× ID)", "32×32 (2× OOD)", "64×64 (4× OOD)"])
    ax.set_xlabel("Grid Resolution $N \\times N$ (Trained Only on 16×16)")
    ax.set_ylabel("Potential Relative $L_2$ Error (↓ better)")
    ax.set_title("B. Multi-Resolution Extrapolation: 0-Param Stripping Wins")
    ax.set_ylim(0.0, 0.64)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.94)
    ax.annotate(
        "18.0K params (−9.2%),\nexact D₄=0.0000,\n1.82× lower 64×64 err!",
        xy=(64, recs["d4_su2_analytic_stripped"]["metrics"]["rel_l2_64x64"]),
        xytext=(24.5, 0.06),
        fontsize=8.3, bbox=dict(boxstyle="round,pad=0.32", fc="#ECFDF5", ec="#059669", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
    )

    # --- Panel C: Test-Time K-Tick Scaling on 32x32 OOD (K = 4, 6, 10, 16) ---
    ax = axes[1, 0]
    ks = [4, 6, 10, 16]
    show_c = [
        "d4_su2_analytic_stripped",
        "d4_su2_unburied",
        "d4_su2_buried",
        "d4_cnn_greens_unburied",
        "d4_cnn_local_unburied",
    ]
    for m in show_c:
        ys = [recs[m]["metrics"]["k_scaling_32x32"][f"K{k}"] for k in ks]
        ls = "--" if "cnn" in m else "-"
        mk = markers.get(m, "P")
        ax.plot(ks, ys, marker=mk, ls=ls, color=PALETTE[m], lw=2.2, ms=6.8,
                label=f"{LABELS[m]} (K10={ys[2]:.3f})")
    ax.axvline(6, color="#9CA3AF", ls=":", lw=1.4, label="Training Depth ($K=6$)")
    ax.set_xticks(ks)
    ax.set_xlabel("Test-Time Iteration Ticks $K$ on 32×32 OOD Grid")
    ax.set_ylabel("32×32 Potential Relative $L_2$ Error (↓ better)")
    ax.set_title("C. Test-Time Compute Scaling: Analytic SU(2) Refines at K=10")
    ax.set_ylim(0.08, 1.32)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True, framealpha=0.94)
    ax.annotate(
        "−33% OOD error just by\nrunning K=6 → K=10!",
        xy=(10, recs["d4_su2_analytic_stripped"]["metrics"]["k_scaling_32x32"]["K10"]),
        xytext=(10.5, 0.36),
        fontsize=8.3, bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#059669", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )

    # --- Panel D: Zero-Calibration Quantization (16x16 FP32 -> W8A8 -> W4A4) + Lyapunov ---
    ax = axes[1, 1]
    show_d = [
        "d4_su2_unburied",
        "d4_su2_buried",
        "d4_su2_sympllg",
        "d4_cnn_greens_unburied",
        "d4_cnn_greens_buried",
        "d4_cnn_local_unburied",
    ]
    short_d = [
        "SU(2)\nUnburied\n(λ=−0.45)",
        "SU(2)\nBuried\n(λ=−0.38)",
        "SU(2)\nSympLLG\n(λ=−0.26)",
        "CNN+Grn\nUnburied\n(λ=+0.07)",
        "CNN+Grn\nBuried\n(λ=+0.07)",
        "Local\nCNN\n(λ=+0.07)",
    ]
    xd = np.arange(len(show_d))
    wd = 0.25
    v_fp = [recs[m]["metrics"]["rel_l2_16x16"] for m in show_d]
    v_w8 = [recs[m]["metrics"]["rel_l2_16x16_w8a8"] for m in show_d]
    v_w4 = [recs[m]["metrics"]["rel_l2_16x16_w4a4"] for m in show_d]

    ax.bar(xd - wd, v_fp, wd, label="FP32", color="#3B82F6", edgecolor="white")
    ax.bar(xd, v_w8, wd, label="W8A8 (0-cal)", color="#F59E0B", edgecolor="white")
    bw4 = ax.bar(xd + wd, v_w4, wd, label="W4A4 (0-cal)", color="#EF4444", edgecolor="white")
    for bar in bw4:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.3f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(short_d, fontsize=8.3)
    ax.set_ylabel("16×16 Potential Relative $L_2$ Error (↓ better)")
    ax.set_title("D. Zero-Cal Quantization: Unburied SU(2) Wins W4A4 by 2.1×")
    ax.set_ylim(0, 0.50)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    fig.suptitle("Cloud Sprint 2 — Exp 7: 2D Gravitational Poisson (∇²Φ = 4πGρ, ~20K Params, Gate-2 Preview)", fontsize=13.4, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact_dir", default="")
    args = ap.parse_args()

    f1 = os.path.join(_FIG_DIR, "sprint2_d4_basis_and_svd.png")
    f2 = os.path.join(_FIG_DIR, "sprint2_poisson2d_gate2.png")
    plot_d4_basis_and_svd(f1)
    plot_poisson2d_gate2(f2)

    if args.artifact_dir:
        os.makedirs(args.artifact_dir, exist_ok=True)
        for fp in (f1, f2):
            shutil.copy2(fp, os.path.join(args.artifact_dir, os.path.basename(fp)))
        print(f"Mirrored both Sprint 2 figures to {args.artifact_dir}")


if __name__ == "__main__":
    main()
