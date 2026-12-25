"""
Round 4 Cloud Theory Publication Figure Generator (`cloud_lab/figures/round4_theory_and_remedies.png`).

Reads strictly from:
  - `cloud_lab/results/round4/exp12_quant_lyapunov_theory.json`
  - `cloud_lab/results/round4/exp10_summary.json`
  - `cloud_lab/results/round4/exp11_summary.json`
  - `cloud_lab/results/round4/exp13_poisson2d_precheck.json`

Produces a clean 2x2 publication figure (16.5 x 10.6 in, 180 dpi):
  - Panel A: Theorem 2 — 12.00M Crest Factor S_act, SmoothQuant Lower Bound S_resid, & 4-Bit SQNR
  - Panel B: Theorem 1 — 12.00M Multi-Tick K=1..32 4-Bit Geodesic Drift vs RMS Contraction Tube
  - Panel C: Exp 11 — Curing the Ewald Shortcut via RG Timescale Separation (lam >= 0.20)
  - Panel D: Exp 13 — Track 4C Bounded-Gate 2D Poisson Contraction & W4A4 Pre-Verification
"""

from __future__ import annotations
import json
import math
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_RES_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round4")
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
_ARTIFACT_DIR = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/"
    "jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"
)


def main():
    os.makedirs(_FIG_DIR, exist_ok=True)
    with open(os.path.join(_RES_DIR, "exp12_quant_lyapunov_theory.json"), "r", encoding="utf-8") as f:
        exp12 = json.load(f)
    with open(os.path.join(_RES_DIR, "exp10_summary.json"), "r", encoding="utf-8") as f:
        exp10 = json.load(f)
    with open(os.path.join(_RES_DIR, "exp11_summary.json"), "r", encoding="utf-8") as f:
        exp11 = json.load(f)
    with open(os.path.join(_RES_DIR, "exp13_poisson2d_precheck.json"), "r", encoding="utf-8") as f:
        exp13 = json.load(f)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.8), dpi=180)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PANEL A: Theorem 2 — S_act, SmoothQuant Lower Bound S_resid, & 4-bit SQNR
    # =========================================================================
    ax = axes[0, 0]
    g12 = exp12["theorem2_activation_geometry"]
    items = [
        ("ALiBi-GPT\nff_out", g12["alibi_gpt_stacked"]["per_module"]["layers.3.ff_out"]),
        ("Flat-DeltaNet\nff_out", g12["flat_deltanet_stacked"]["per_module"]["layers.0.ff_out"]),
        ("Flat-DeltaNet\no_proj (no-FF)", g12["flat_deltanet_stacked"]["per_module"]["layers.3.o_proj"]),
        ("SU(2) Hybrid\nmem_out (peak)", g12["su2_hybrid_v2"]["per_module"]["glial.mem_out"]),
        ("SU(2) Ewald\nin_fuse (peak)", g12["su2_ewald_v2"]["per_module"]["in_fuse"]),
        ("SU(2) Ewald\nout_field (tanh²)", g12["su2_ewald_v2"]["per_module"]["out_field"]),
        ("SU(2) Ewald\nreadout (S²)", g12["su2_ewald_v2"]["per_module"]["readout"]),
    ]

    xa = np.arange(len(items))
    bw = 0.27
    s_acts = [it[1]["s_act"] for it in items]
    s_res = [it[1]["s_resid_sq_lower_bound"] for it in items]
    sqnrs = [it[1]["sqnr_ptk_a4_db"] for it in items]
    kurts = [it[1]["excess_kurtosis"] for it in items]

    b1 = ax.bar(xa - bw / 2, s_acts, width=bw, color="#E74C3C", edgecolor="#222", lw=0.5, label="Measured Peak Crest S_act")
    b2 = ax.bar(xa + bw / 2, s_res, width=bw, color="#2980B9", edgecolor="#222", lw=0.5, label="SmoothQuant Impossibility Floor S_resid")
    ax.set_yscale("log")
    ax.set_ylim(1.1, 170)
    ax.axhline(math.sqrt(3.0), color="#1B998B", linestyle="--", lw=1.3, label="Uniform Bloch Sphere S² (√3 = 1.73, κ₄ = -1.20)")

    for i, (r1, r2, k4, snr) in enumerate(zip(b1, b2, kurts, sqnrs)):
        ax.text(r1.get_x() + r1.get_width() / 2, r1.get_height() * 1.07, f"{s_acts[i]:.1f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#A93226")
        ax.text(r2.get_x() + r2.get_width() / 2, r2.get_height() * 1.07, f"{s_res[i]:.1f}",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1F618D")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xa, sqnrs, color="#16A085", marker="D", markersize=6.5, linewidth=1.8, label="Per-Tok A4 SQNR (dB)")
    for i, (snr, k4) in enumerate(zip(sqnrs, kurts)):
        dy = 1.0 if i not in (0, 1, 2) else -1.8
        ax2.text(xa[i], snr + dy, f"{snr:.1f} dB\n(κ₄={k4:+.1f})",
                 ha="center", va="bottom" if dy > 0 else "top", fontsize=6.6, fontweight="bold", color="#0E6251",
                 bbox=dict(boxstyle="round,pad=0.14", facecolor="#E8F8F5", edgecolor="#16A085", alpha=0.88))
    ax2.set_ylim(2.5, 32.5)
    ax2.set_ylabel("4-Bit Activation SQNR (dB, Higher is Better)", color="#0E6251")
    ax2.tick_params(axis="y", colors="#0E6251")

    ax.set_xticks(xa)
    ax.set_xticklabels([it[0] for it in items], fontsize=7.6)
    ax.set_ylabel("Crest Factor (Log Scale, Lower is Better)")
    ax.set_title("A. Theorem 2 (12.00M): SmoothQuant Impossibility Floor & S² Kurtosis\n(Even Oracle Channel Scaling Cannot Push Flat Models Below S_resid ≈ 10.7–11.2)")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.2, framealpha=0.94)

    # =========================================================================
    # PANEL B: Theorem 1 — Multi-Tick K=1..32 4-Bit Geodesic Drift vs Contraction Tube
    # =========================================================================
    ax = axes[0, 1]
    tubes = exp12["theorem1_contraction_tubes"]
    ks = [r["K"] for r in tubes["su2_ewald_v2"]["quant_tubes"]["pc_ptk_w4a4"]["trajectory"]]
    ew_pc = [r["geodesic_deg"] for r in tubes["su2_ewald_v2"]["quant_tubes"]["pc_ptk_w4a4"]["trajectory"]]
    ew_pt = [r["geodesic_deg"] for r in tubes["su2_ewald_v2"]["quant_tubes"]["pt_w4a4"]["trajectory"]]
    hy_pc = [r["geodesic_deg"] for r in tubes["su2_hybrid_v2"]["quant_tubes"]["pc_ptk_w4a4"]["trajectory"]]
    hy_pt = [r["geodesic_deg"] for r in tubes["su2_hybrid_v2"]["quant_tubes"]["pt_w4a4"]["trajectory"]]

    ew_info = tubes["su2_ewald_v2"]
    rho_ew = ew_info["empirical_contraction_rho"]
    step_tan_deg = math.degrees(ew_info["dt"] * ew_info["alpha_rms"] * math.sqrt(2.0) * ew_info["quant_tubes"]["pc_ptk_w4a4"]["mean_field_err_rms"])
    k_dense = np.linspace(1, 32, 120)
    rms_upper_ew = [step_tan_deg * math.sqrt((1.0 - rho_ew ** (2.0 * kk)) / (1.0 - rho_ew ** 2)) for kk in k_dense]

    ax.plot(ks, ew_pc, "-o", color="#1B998B", lw=2.2, ms=6, label=f"SU(2) Ewald PC/PTk-W4 (λ_L={ew_info['empirical_lyap_lambda']:+.3f})")
    ax.plot(ks, ew_pt, "--s", color="#2E86AB", lw=1.7, ms=5, label="SU(2) Ewald PT-W4A4 (1 scalar/tensor)")
    hy_info = tubes["su2_hybrid_v2"]
    ax.plot(ks, hy_pc, "-^", color="#8E44AD", lw=2.0, ms=6, label=f"SU(2) Hybrid PC/PTk-W4 (λ_L={hy_info['empirical_lyap_lambda']:+.3f})")
    ax.plot(ks, hy_pt, ":v", color="#C0392B", lw=1.6, ms=5, label="SU(2) Hybrid PT-W4A4")
    ax.plot(k_dense, rms_upper_ew, color="#117864", linestyle="-.", lw=1.5, alpha=0.85,
            label=r"Exact Quadrature Tube $\frac{\Delta t\,\alpha\sqrt{2}\,\sigma_{\delta h}}{\sqrt{1-e^{2\lambda_L}}}$ (Ewald)")

    lin_ref = [ew_pc[0] * kk for kk in k_dense]
    ax.plot(k_dense, lin_ref, color="#7F8C8D", linestyle=":", lw=1.3, alpha=0.8, label="Uncontracted O(K) Linear Drift Reference")

    ax.annotate(
        "8× training depth (K=32):\nEwald PC/PTk = 20.1° (O(K^0.38))\nRadial drift ≤ 1.5×10⁻⁶ (exact S²!)",
        xy=(32, ew_pc[-1]), xytext=(16.5, 42),
        fontsize=7.6, fontweight="bold", color="#0E6251",
        arrowprops=dict(arrowstyle="->", color="#1B998B", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F8F5", edgecolor="#1B998B", alpha=0.94),
    )

    ax.set_xlabel("Inference Depth K Ticks (Trained at K=4 → Tested up to 8× Depth = 32 Ticks)")
    ax.set_ylabel("Mean Geodesic Spinor Error on S² (Degrees)")
    ax.set_title("B. Theorem 1 (12.00M): Multi-Tick 4-Bit Contraction Tube\n(Overdamped Cayley-LLG Bounds 4-Bit Drift Sub-Linearly With Zero Radial Blowup)")
    ax.set_xlim(0.5, 33.5)
    ax.set_ylim(0, 56)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.94)

    # =========================================================================
    # PANEL C: Exp 11 — Curing the Ewald Shortcut via RG Timescale Separation
    # =========================================================================
    ax = axes[1, 0]
    xc = np.arange(4)
    w = 0.19
    c_labels = [
        "fast_50_25_25\nUnseparated\n(λ ≥ 10⁻³)",
        "fast_50_25_25\n+ 25% Dropout\n(λ ≥ 10⁻³)",
        "fast_50_25_25\nRG Scale-Sep\n(λ ≥ 0.20, 0 drop!)",
        "full_hybrid_v2\n(0% Ewald,\n1.53× slower)",
    ]

    mq4_fp = [
        exp10["mqar_4q"]["fast_50_25_25"]["acc_4x"] * 100.0,
        exp11["mqar_4q"]["ewald_drop_25"]["acc_4x"] * 100.0,
        exp11["mqar_4q"]["scale_sep_ewald"]["acc_4x"] * 100.0,
        exp10["mqar_4q"]["full_hybrid_v2"]["acc_4x"] * 100.0,
    ]
    mq4_w4 = [
        exp10["mqar_4q"]["fast_50_25_25"]["w4a4_4x"] * 100.0,
        exp11["mqar_4q"]["ewald_drop_25"]["w4a4_4x"] * 100.0,
        exp11["mqar_4q"]["scale_sep_ewald"]["w4a4_4x"] * 100.0,
        exp10["mqar_4q"]["full_hybrid_v2"]["w4a4_4x"] * 100.0,
    ]
    s34_fp = [
        exp10["s3_group"]["fast_50_25_25"]["acc_4x"] * 100.0,
        0.0,
        exp11["s3_group"]["scale_sep_ewald"]["acc_4x"] * 100.0,
        exp10["s3_group"]["full_hybrid_v2"]["acc_4x"] * 100.0,
    ]
    s34_w4 = [
        exp10["s3_group"]["fast_50_25_25"]["w4a4_4x"] * 100.0,
        0.0,
        exp11["s3_group"]["scale_sep_ewald"]["w4a4_4x"] * 100.0,
        exp10["s3_group"]["full_hybrid_v2"]["w4a4_4x"] * 100.0,
    ]

    r1 = ax.bar(xc - 1.5 * w, mq4_fp, width=w * 0.92, color="#E67E22", edgecolor="#222", lw=0.5, label="MQAR 4× FP32 (L=96)")
    r2 = ax.bar(xc - 0.5 * w, mq4_w4, width=w * 0.92, color="#F5B041", edgecolor="#222", lw=0.5, label="MQAR 4× Zero-Cal W4A4")
    r3 = ax.bar(xc + 0.5 * w, s34_fp, width=w * 0.92, color="#1B998B", edgecolor="#222", lw=0.5, label="S₃ 4× FP32 (L=64)")
    r4 = ax.bar(xc + 1.5 * w, s34_w4, width=w * 0.92, color="#76D7C4", edgecolor="#222", lw=0.5, label="S₃ 4× Zero-Cal W4A4")

    for bars, col in [(r1, "#A04000"), (r2, "#B9770E"), (r3, "#0E6251"), (r4, "#148F77")]:
        for b in bars:
            h = b.get_height()
            if h > 1.0:
                ax.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.1f}%",
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    ax.annotate(
        "+73.9% MQAR 4× & +22.6% S₃ W4A4\nfrom ONE constant (λ ≥ 0.20)!\nZero extra params, zero extra FLOPs!",
        xy=(2 - 1.5 * w, 92.5), xytext=(0.62, 102.5),
        fontsize=7.6, fontweight="bold", color="#0E6251", ha="center",
        arrowprops=dict(arrowstyle="->", color="#1B998B", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F8F5", edgecolor="#1B998B", alpha=0.95),
    )

    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=8.0)
    ax.set_ylim(0, 118)
    ax.set_ylabel("4× OOD Held-Out Accuracy (%)")
    ax.set_title("C. Exp 11 (Track 4B Cure): RG Timescale Separation (λ ≥ 0.20)\n(Decoupling UV/Meso Ewald From IR Delta/Gauge Beats Full Hybrid at 1.53× Speed!)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.3, ncol=2, framealpha=0.94)

    # =========================================================================
    # PANEL D: Exp 13 — Track 4C Bounded-Gate 2D Poisson Pre-Verification
    # =========================================================================
    ax = axes[1, 1]
    p_order = ["su2_unburied_silu", "su2_overdamped_bg", "d4cnn_unburied_bg"]
    p_labels = [
        f"SU(2) Sprint 2\n(SiLU, Precess)\nλ_L={exp13['su2_unburied_silu']['lyap_lambda']:+.3f}, S={exp13['su2_unburied_silu']['peak_s_act']:.1f}",
        f"SU(2) Track 4C\n(Overdamped, tanh²)\nλ_L={exp13['su2_overdamped_bg']['lyap_lambda']:+.3f}, S={exp13['su2_overdamped_bg']['peak_s_act']:.1f}",
        f"D₄-CNN Fair Ctrl\n(Flat R^D, tanh²)\nλ_L={exp13['d4cnn_unburied_bg']['lyap_lambda']:+.3f}, S={exp13['d4cnn_unburied_bg']['peak_s_act']:.1f}",
    ]
    xd = np.arange(len(p_order))
    wd = 0.19
    m_fp32 = [exp13[k]["e32_k6"] for k in p_order]
    m_k16 = [exp13[k]["e32_k16"] for k in p_order]
    m_pt4 = [exp13[k]["pt_w4_32"] for k in p_order]
    m_pc4 = [exp13[k]["pc_ptk_w4_32"] for k in p_order]

    ycap_d = max(0.35, min(0.85, max(m_fp32 + m_k16 + m_pt4 + m_pc4) * 1.25))
    b_d1 = ax.bar(xd - 1.5 * wd, [min(v, ycap_d) for v in m_fp32], width=wd * 0.92, color="#2E86AB", edgecolor="#222", lw=0.5, label="32×32 FP32 (K=6)")
    b_d2 = ax.bar(xd - 0.5 * wd, [min(v, ycap_d) for v in m_k16], width=wd * 0.92, color="#1B998B", edgecolor="#222", lw=0.5, label="32×32 K=16 Extrap")
    b_d3 = ax.bar(xd + 0.5 * wd, [min(v, ycap_d) for v in m_pt4], width=wd * 0.92, color="#E74C3C", edgecolor="#222", lw=0.5, label="32×32 PT-W4A4")
    b_d4 = ax.bar(xd + 1.5 * wd, [min(v, ycap_d) for v in m_pc4], width=wd * 0.92, color="#F39C12", edgecolor="#222", lw=0.5, label="32×32 PC/PTk-W4A4")

    for bars, vals, col in [(b_d1, m_fp32, "#1B4F72"), (b_d2, m_k16, "#0E6251"), (b_d3, m_pt4, "#922B21"), (b_d4, m_pc4, "#9A7D0A")]:
        for b, v in zip(bars, vals):
            if v > ycap_d:
                ax.text(b.get_x() + b.get_width() / 2, ycap_d - 0.015, f"{v:.3f}↑",
                        ha="center", va="top", fontsize=7.0, fontweight="bold", color="white", rotation=90)
            else:
                ax.text(b.get_x() + b.get_width() / 2, v + ycap_d * 0.018, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    ax.text(
        1.52, ycap_d * 0.87,
        "Matched S_act = 5.04 causal isolation:\n"
        "• SU(2) Track 4C refines -8.0% at K=16 (λ_L = -0.162)\n"
        "• Flat D₄-CNN diverges +55.7% at K=16 (λ_L = +0.028)\n"
        "  & suffers 2.75× worse PT-W4A4 drift (+0.224 vs +0.081)!",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0E6251",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#E8F8F5", edgecolor="#1B998B", alpha=0.95),
    )

    ax.set_xticks(xd)
    ax.set_xticklabels(p_labels, fontsize=8.0)
    ax.set_ylim(0, ycap_d * 1.15)
    ax.set_ylabel("32×32 OOD Rel-L2 Error (Lower is Better)")
    ax.set_title("D. Exp 13 (Track 4C Pre-Check): 2D Gravitational Poisson (24K)\n(Bounded-Gate Overdamped Spinor-LLG Contraction & 4-Bit Stability)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.3, ncol=2, framealpha=0.94)

    fig.suptitle(
        "Round 4 Cloud Theory & Pre-Flight Discoveries: Quantization Geometry, Contraction Tubes, RG Scale Separation & 2D PDEs",
        fontsize=13.0, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])

    out_png = os.path.join(_FIG_DIR, "round4_theory_and_remedies.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    if os.path.isdir(_ARTIFACT_DIR):
        shutil.copy2(out_png, os.path.join(_ARTIFACT_DIR, "round4_theory_and_remedies.png"))
    print(f"[SAVED] {out_png}")


if __name__ == "__main__":
    main()
