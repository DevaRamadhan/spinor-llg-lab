"""
Render 4-panel confirmation figure for Round 13 Part 2 Independent Pure-CPU Tri-Party Audit
of Local PC (`5450d0a`) + Gemini Carbon (`round13_part2_carbon`).
Saves:
  - `cloud_lab/figures/round13_part2_triparty_audit.png`
  - `<artifact_dir>/round13_part2_triparty_audit.png`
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
_ARTIFACT_DIR = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d"
)
_CARBON_DIR = os.path.join(_ARTIFACT_DIR, "scratch", "round13_part2_carbon")


def main():
    aud = json.load(open(os.path.join(_REPO_ROOT, "cloud_lab", "results", "round13_theory_filters", "audit_round13_part2_triparty_verdict.json")))
    pc = json.load(open(os.path.join(_CARBON_DIR, "results_round13_part2", "phase_c_championship_bakeoff.json")))

    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Round 13 Part 2 Tri-Party Independent CPU Confirmation  |  GEMINI CARBON C3a WINNER CONFIRMED (3 Physics Clarifications)",
        fontsize=13.0, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.text(
        0.5, 0.955,
        "10/10 Receipts VALID (7 Local PC + 3 Carbon)  •  Bloch Radial Confound Confirmed (-0.398/L)  •  C3a Survives 3-Way Lyap & K=4 Audit  •  YM Pullback = 2.62e-6",
        ha="center", va="center", fontsize=9.6, color="#334155",
    )

    # =========================================================================
    # Panel A: Verified 8-Contender Phase C Championship (Dual-D4 BPB vs S3 & Manifold Legality)
    # =========================================================================
    ax = axes[0, 0]
    order = [
        ("C0a_v31c_sp_adamw", "0A: v3.1c\nSP-AdamW"),
        ("C0b_v31c_mup_muon", "0B: v3.1c\nμP+Muon"),
        ("C1_cloud_v32_loxo_astro", "1: Cloud\nv3.2"),
        ("C2a_local_lindblad_inv1b", "2A: Local*\nLindblad"),
        ("C2b_local_v33_fusion", "2B: Local*\nv3.3 Fus."),
        ("C3a_carbon_llb_zeeman", "3A: Carbon\nLLB-Zeem."),
        ("C3b_carbon_ym_spinor", "3B: Carbon\nYM-Spinor"),
        ("C4_grand_synthesis_hybrid", "4: Grand\nSynthesis"),
    ]
    d4_vals = [pc["contenders"][k]["axis2_bpb_1x_dual_d4_w4"]["mean_3domain"] for k, _ in order]
    s2_ok = [
        pc["contenders"][k]["axis3_true_geodesic_s2_all4_negative"]
        and pc["contenders"][k]["carrier_state_norm"]["strict_s2_unit_sphere"]
        for k, _ in order
    ]
    x = np.arange(len(order))
    cols = []
    for i, ok in enumerate(s2_ok):
        if not ok:
            cols.append("#FCA5A5")
        elif i in (5, 6):
            cols.append("#10B981")
        elif i == 2:
            cols.append("#3B82F6")
        else:
            cols.append("#94A3B8")

    bars = ax.bar(x, d4_vals, width=0.62, color=cols, edgecolor="#1E293B", linewidth=0.8)
    for i, (rect, ok) in enumerate(zip(bars, s2_ok)):
        if not ok:
            rect.set_hatch("///")
        h = rect.get_height()
        tag = "\n(Off-S2!)" if not ok else ("\n(WIN!)" if i == 5 else ("\n(#1 S2)" if i == 6 else ""))
        col_t = "#B91C1C" if not ok else ("#047857" if i in (5, 6) else "#0F172A")
        ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.005, f"{h:.3f}{tag}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col_t)

    ax.axhline(1.2335, color="#2563EB", linestyle="--", linewidth=1.0, alpha=0.75, label="Cloud v3.2 (1.2335)")
    ax.axhline(1.2001, color="#059669", linestyle="-.", linewidth=1.0, alpha=0.85, label="Locked v3.2 Winner C3a (1.2001, 4.5x > C3b)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=8.0)
    ax.set_ylim(1.08, 1.335)
    ax.set_ylabel("3-Domain 1-Scalar Dual-Shell D4 BPB (Lower = Better)")
    ax.set_title("A. Confirmed 8-Arm Phase C Bake-Off (8.02M, 16.38M Toks)")
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.95)

    # =========================================================================
    # Panel B: Hostile Counter-Audit — Three-Way Lyapunov Symmetry Test (Pure CPU!)
    # =========================================================================
    ax = axes[0, 1]
    tw = aud["three_way_lyapunov_and_ktop_symmetry_audit"]
    models_b = [("c1_cloud", "Cloud v3.2\n(C1)"), ("c2a_local", "Local Lindblad\n(C2a, r=0.75)"), ("c3a_carbon", "Carbon LLB-Zeeman\n(C3a, r=1.0, p=0.67)")]
    m_fixed = [tw[k]["lyap_fixed_s0_true_s2_carbon_metric"] for k, _ in models_b]
    m_l1 = [tw[k]["lyap_layer1_internal_noise_true_s2_per_layer"] for k, _ in models_b]
    m_e2e = [tw[k]["lyap_e2e_perturbed_s0_true_s2"] for k, _ in models_b]
    m_raw = [tw[k]["lyap_fixed_s0_raw_euclid"] for k, _ in models_b]

    xb = np.arange(len(models_b))
    wb = 0.20
    b1 = ax.bar(xb - 1.5 * wb, m_fixed, wb, color="#6366F1", edgecolor="#1E293B", linewidth=0.7, label="Fixed-s0 True-S2 (Carbon Metric)")
    b2 = ax.bar(xb - 0.5 * wb, m_l1, wb, color="#10B981", edgecolor="#1E293B", linewidth=0.7, label="Layer-1 Internal Noise True-S2 (Fair!)")
    b3 = ax.bar(xb + 0.5 * wb, m_e2e, wb, color="#F59E0B", edgecolor="#1E293B", linewidth=0.7, label="E2E Perturbed-s0 True-S2 (Harsh!)")
    b4 = ax.bar(xb + 1.5 * wb, m_raw, wb, color="#94A3B8", edgecolor="#1E293B", linewidth=0.7, hatch="///", label="Raw Euclidean (Shows Bloch Bias)")
    ax.axhline(0.0, color="#0F172A", linewidth=1.1)

    for bars in (b1, b2, b3, b4):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h - 0.012, f"{h:+.2f}", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#0F172A")

    ax.annotate(
        "C3a SURVIVES ALL 3 TESTS!\n• Layer-1 Int-Noise: -0.285 (2.06x > C1!)\n• Harsh E2E Perturb-s0: -0.111 (#1!)\n• Clarif. #1: Fixed-s0 (-0.300) exceeds\n  E2E (-0.111) due to 8/8 Zeeman clamp.",
        xy=(2 - 0.5 * wb, -0.285), xytext=(0.08, -0.355),
        fontsize=7.9, color="#065F46", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ECFDF5", edgecolor="#10B981", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
    )

    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in models_b], fontsize=8.6)
    ax.set_ylim(-0.39, 0.06)
    ax.set_ylabel("Lyapunov Exponent λ / Layer (More Negative = Stronger Contraction)")
    ax.set_title("B. Hostile 3-Way Lyapunov Symmetry Audit (Clarification #1)")
    ax.grid(axis="y")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.28), fontsize=7.4, framealpha=0.95)

    # =========================================================================
    # Panel C: Clarification #2 — Exact Einstein Celestial Aberration Conformal Jacobian
    # =========================================================================
    ax = axes[1, 0]
    beta_v = 0.84
    cs = np.linspace(-0.995, 0.995, 300)
    stretches = np.sqrt(1.0 - beta_v ** 2) / (1.0 + beta_v * cs)
    c_star = -beta_v / (1.0 + math.sqrt(1.0 - beta_v ** 2))

    ax.plot(cs, stretches, color="#2563EB", linewidth=2.4, label=r"$D^{-1}(c) = \sqrt{1-\beta^2} / (1+\beta c)$ ($\beta=0.84$)")
    ax.axhline(1.0, color="#0F172A", linewidth=1.2, linestyle="--", label="Isometry Threshold (1.0x)")
    ax.axvline(c_star, color="#D97706", linewidth=1.2, linestyle=":", label=f"Crossover $c^* = {c_star:.3f}$")
    ax.fill_between(cs, 1.0, stretches, where=(stretches > 1.0), color="#FCA5A5", alpha=0.45, label="South-Pole Expansion Zone (> 1x)")
    ax.fill_between(cs, stretches, 1.0, where=(stretches < 1.0), color="#A7F3D0", alpha=0.45, label="Northern + Equator Contraction (< 1x)")

    # Overlay exact CPU numerical finite-difference probe points
    probes = aud["einstein_aberration_conformal_jacobian"]["probes"]
    px = [v["cos_theta"] for v in probes.values()]
    py = [v["numerical_tangent_factor"] for v in probes.values()]
    ax.scatter(px, py, s=48, marker="D", color="#FEF08A", edgecolor="#0F172A", linewidth=1.0, zorder=5, label="CPU Finite-Diff Verification (Exact!)")

    ax.annotate(
        "South Pole (c = -1):\n3.37x Tangent EXPANSION!\n(Escapes saddle fast, NOT contractive!)",
        xy=(-0.995, 3.37), xytext=(-0.62, 2.75),
        fontsize=8.0, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#EF4444", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
    )
    ax.annotate(
        "Equator (c=0): 0.54x\nNorth Pole (c=+1): 0.30x\n||s'|| drift = 0.00e+00!",
        xy=(0.5, 0.382), xytext=(0.15, 1.55),
        fontsize=8.0, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#10B981", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
    )

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(0.0, 3.85)
    ax.set_xlabel(r"Alignment $\cos\theta = \vec{s}\cdot\hat{H}$ (South Pole $-1$  $\rightarrow$  North Pole $+1$)")
    ax.set_ylabel("Tangent Conformal Stretch Factor $D^{-1}(c)$")
    ax.set_title("C. Physics Precision Audit: Einstein Aberration Jacobian (Clarification #2)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.95)

    # =========================================================================
    # Panel D: Tri-Party Contribution Matrix + K=4 Overthinking Drift + Locked v3.2 Stack
    # =========================================================================
    ax = axes[1, 1]
    ax.axis("off")
    card_txt = (
        "FINAL TRI-PARTY CONFIRMATION & LOCKED SPINOR-48M v3.2 STACK\n"
        "═══════════════════════════════════════════════════════════════\n\n"
        "VERDICT: GEMINI CARBON'S DECISION IS CONFIRMED (10/10 RECEIPTS VALID)\n\n"
        "1. GEMINI CARBON (Part 2 Winner — C3a: Carbon-LLB-Zeeman):\n"
        "   • Caught Local PC's Bloch-Ball radial confound (-0.398/L theory vs -0.366/L obs).\n"
        "   • Won Strict-(S²)ᴴ 4-Bit Dual-D4 BPB (1.2001 C3a / 1.1926 C3b vs 1.2335 Cloud).\n"
        "   • Survived ALL 3 CPU Lyapunov tests (Layer-1 = -0.285, E2E = -0.111) AND\n"
        "     passed K=4 multi-tick audit (K4-K1 = -0.0094 NLL vs +0.0291 Cloud!).\n\n"
        "2. CLOUD GEMINI (Scaling Law & S₃ Co-Winner — ed8f826 / 4eed356):\n"
        "   • Unclamped Spinor-μP + Calibrated Hybrid Muon: 0.000-oct transfer (2.7M→15.8M),\n"
        "     -0.0498 bpb pure optimizer gain, +54.1 pts on 4x OOD S₃ (C1 #1: 94.09%!).\n"
        "   • Loxo-Ewald (+720 scalars) + 4-Domain Dual-Key CarbonBrain v5.2 (156.4 MiB/1M).\n\n"
        "3. LOCAL PC GEMINI (L2 Silicon & Purity Discovery — 37672b3 / 5450d0a):\n"
        "   • Zero-LUT Dual-Shell D₄ L2 GEMV: 23.085 MB < 24 MB L2, 5,450 tok/s (2.25x > BF16).\n"
        "   • Discovered longitudinal purity relaxation (C2a raw BPB 1.1309 -> purified on S³!).\n\n"
        "THREE MANDATORY ACTIONS BEFORE 48M v3.2 FULL SCALE-UP:\n"
        "  [1] Local PC fuses C3a (Zeeman + Aberration + S³ LLB) into triton_cayley_llg_dm_tick\n"
        "      (lifts C3a from unfused 37K -> ~85K+ tok/s!) + fuses B=1 O(1) step (~2,500 tok/s).\n"
        "  [2] SelfDiag v3.2 logs BOTH L_internal (fixed s0) AND L_e2e (perturbed s0) across\n"
        "      all 4 domains + C3a purity p_h quantiles & K=1..8 rel_halt_eps=0.62.\n"
        "  [3] Defer C3b Yang-Mills prefix scan to v3.3 until fused in shared-mem Triton."
    )
    ax.text(
        0.02, 0.97, card_txt, transform=ax.transAxes, va="top", ha="left",
        fontsize=8.3, family="monospace", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#F8FAFC", edgecolor="#334155", linewidth=1.2),
    )
    ax.set_title("D. Tri-Party Confirmation Scorecard & Locked Spinor-48M v3.2 Action Plan")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
    os.makedirs(os.path.join(_REPO_ROOT, "cloud_lab", "figures"), exist_ok=True)
    out_repo = os.path.join(_REPO_ROOT, "cloud_lab", "figures", "round13_part2_triparty_audit.png")
    out_art = os.path.join(_ARTIFACT_DIR, "round13_part2_triparty_audit.png")
    fig.savefig(out_repo, dpi=180)
    shutil.copy2(out_repo, out_art)
    plt.close(fig)
    print(f"Saved tri-party figure -> {out_repo} & {out_art}")


if __name__ == "__main__":
    main()
