"""Plot 4-panel publication-grade audit figure for Local PC Stage 14.5A (5e72e86 / d11113c / 1bee15b)."""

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
_GPU_DIR = os.path.join(_REPO_ROOT, "results", "gpu", "round14_5_local")
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
os.makedirs(_FIG_DIR, exist_ok=True)


def main():
    with open(os.path.join(_GPU_DIR, "exp31_local_brain_organ_unification.json"), "r", encoding="utf-8") as f:
        e31 = json.load(f)
    with open(os.path.join(_GPU_DIR, "exp31b_vainberg_and_rank2_cayley_sod.json"), "r", encoding="utf-8") as f:
        e31b = json.load(f)
    with open(os.path.join(_GPU_DIR, "brain_os_free_energy_l1.json"), "r", encoding="utf-8") as f:
        l1 = json.load(f)
    with open(os.path.join(_GPU_DIR, "brain_os_lifelong_neurogenesis_l3.json"), "r", encoding="utf-8") as f:
        l3 = json.load(f)
    with open(os.path.join(_GPU_DIR, "brain_os_entorhinal_dmn_l2.json"), "r", encoding="utf-8") as f:
        l2 = json.load(f)

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8), dpi=160)
    fig.suptitle(
        "Round 14.5 Stage 14.5A Audit (5e72e86 / d11113c / 1bee15b): Pillars 2–3 Locked on 48M + 9-Arm 5.15M Pillar-1 Showdown",
        fontsize=13.0, fontweight="bold", y=0.98, color="#0f172a",
    )

    # ------------------------------------------------------------------
    # Panel A: 9-Contender 5.15M RTX 4060 Showdown — BF16 K=2 vs Dual-D4 K=2
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    lm_all = dict(e31["lm_5m_suite"])
    lm_all.update(e31b["lm_5m_suite"])
    arms_a = [
        ("c0_v32_control", "C0: C3a v3.2\n(Locked ★D₄)"),
        ("cloud_p1ab_thalamus_gaba", "Cloud P1ab\n(Thal+GABA)"),
        ("cloud_p1ab_plus_zb_ne", "Cloud P1ab\n+ ZB-NE"),
        ("local_L4a_cerebellum_ts2", "L4a: Cereb.\nT(S²)ᴴ"),
        ("local_L4b_claustrum_kuramoto", "L4b: Claustr.\n(★BF16)"),
        ("local_L4c_grand_unified_ts2", "L4c: Grand\nUnified"),
        ("L4d_vainberg_nonrecip_gaba", "L4d: Vainb.\nJ_sym+asym"),
        ("L4e_rank2_cayley_sod_context", "L4e: Rank-2\nCayley"),
        ("L4f_vainberg_cayley_cerebellum", "L4f: Vainb.+\nCayl.+Cb"),
    ]
    x = np.arange(len(arms_a))
    w = 0.36
    bf_k2 = [lm_all[k]["bf16_k2_bpb"] for k, _ in arms_a]
    d4_k2 = [lm_all[k]["dual_d4_k2_bpb"] for k, _ in arms_a]
    c0_d4 = lm_all["c0_v32_control"]["dual_d4_k2_bpb"]

    ax.bar(x - w / 2, bf_k2, w, label="BF16 K=2 BPB (↓)", color="#60a5fa", edgecolor="#1e3a8a", linewidth=0.7)
    cols_d4 = ["#16a34a" if i == 0 else ("#0d9488" if i in (4, 7) else "#94a3b8") for i in range(len(arms_a))]
    ax.bar(x + w / 2, d4_k2, w, label="Dual-D₄ K=2 BPB (↓)", color=cols_d4, edgecolor="#0f172a", linewidth=0.7)
    ax.axhline(c0_d4, color="#dc2626", linestyle=":", linewidth=1.2, label=f"C0 Dual-D₄ K=2 ({c0_d4:.4f})")

    # Highlight the 2 standout numbers cleanly with zero bar overlap
    ax.text(0 + w / 2, d4_k2[0] + 0.0012, f"{d4_k2[0]:.4f}\n#1 D₄", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#15803d")
    ax.annotate(
        f"{bf_k2[4]:.4f}\n#1 BF16",
        xy=(4 - w / 2, bf_k2[4] + 0.0005),
        xytext=(4.12, 1.8475),
        ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.20", fc="#eff6ff", ec="#3b82f6", lw=0.7),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=0.95, connectionstyle="arc3,rad=0.18"),
    )
    ax.text(4 + w / 2 + 0.04, d4_k2[4] + 0.0010, f"{d4_k2[4]:.4f}", ha="center", va="bottom", fontsize=7.0, color="#0f766e")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms_a], fontsize=7.0)
    ax.set_ylim(1.815, 1.862)
    ax.set_ylabel("Validation BPB (Lower is Better)")
    ax.set_title("A. 9-Contender 5.15M RTX 4060 Showdown (Exp 31 + 31b): All 9/9 ALL GREEN")
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)
    ax.text(0.02, 0.96, "Stage 14.5B Target: Isolate Claustrum & Rank-2 Cayley!", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.5, bbox=dict(boxstyle="round,pad=0.25", fc="#fef3c7", ec="#d97706"))

    # ------------------------------------------------------------------
    # Panel B: 9-Contender 4x OOD Algorithmic Generalization (S3 vs KV Overwrite)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ood_all = dict(e31["ood_algo_gpu_suite"])
    ood_all.update(e31b["ood_algo_gpu_suite"])
    s3_v = [ood_all[k]["s3_4x_ood_acc_pct"] for k, _ in arms_a]
    kv_v = [ood_all[k]["kv_4x_ood_acc_pct"] for k, _ in arms_a]

    ax.bar(x - w / 2, s3_v, w, label="4× OOD Non-Abelian S₃ (%)", color="#6366f1", edgecolor="#1e1b4b", linewidth=0.7)
    ax.bar(x + w / 2, kv_v, w, label="4× OOD KV Overwrite (%)", color="#0ea5e9", edgecolor="#0c4a6e", linewidth=0.7)
    ax.axhline(kv_v[0], color="#0284c7", linestyle=":", linewidth=1.1)

    ax.text(x[0] + w / 2, kv_v[0] + 1.2, f"{kv_v[0]:.1f}%", ha="center", va="bottom", fontsize=7.3,
            fontweight="bold", color="#0369a1")
    for i in (2, 4, 7):
        ax.text(x[i] + w / 2, kv_v[i] - 2.2, f"{kv_v[i]:.1f}", ha="center", va="top", fontsize=6.8,
                fontweight="bold", color="#ffffff")
    for i in (0, 2, 4, 5):
        ax.text(x[i] - w / 2, s3_v[i] + 1.2, f"{s3_v[i]:.1f}%", ha="center", va="bottom", fontsize=7.0,
                fontweight="bold" if i in (2, 5) else "normal", color="#3730a3")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms_a], fontsize=7.0)
    ax.set_ylim(0, 104)
    ax.set_ylabel("4× OOD Accuracy (%) — Higher is Better")
    ax.set_title("B. 9-Contender 4× OOD Algorithmic Generalization (RTX 4060)")
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)
    ax.text(0.02, 0.96, "C0 wins 4× KV (89.1%); P1ab+ZB-NE wins 4× S₃ (41.0%)", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.5, bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#3b82f6"))

    # ------------------------------------------------------------------
    # Panel C: Real 48M Track L3a (5-Cycle SC-049 + DA-RPE + NREM-SHY)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    a_l3 = l3["l3a_real48m_5cycle_da_rpe_shy"]["arms"]
    arm3_names = ["Vanilla\nSC-049", "SC-049 +\nDA-RPE", "SC-049 + DA-RPE\n+ NREM-SHY ★"]
    arm3_keys = ["vanilla_sc049", "sc049_plus_da_rpe", "sc049_da_rpe_plus_nullspace_shy"]
    x3 = np.arange(3)
    ax_r = ax.twinx()

    d4_drifts = [a_l3[k]["wiki4_dual_d4_drift"] * 1000.0 for k in arm3_keys]  # milli-bpb
    d4_mses = [a_l3[k]["final_dual_d4_weight_mse"] * 1e4 for k in arm3_keys]  # x1e-4

    ax.bar(x3 - 0.18, d4_drifts, 0.34, color=["#94a3b8", "#f59e0b", "#16a34a"], edgecolor="#0f172a", label="Real 48M Wiki4 Dual-D₄ Drift (m-bpb ↓)")
    ax_r.bar(x3 + 0.18, d4_mses, 0.34, color=["#cbd5e1", "#fb923c", "#4ade80"], edgecolor="#0f172a", hatch="//", label="34-Linear Dual-D₄ Weight MSE (×1e-4 ↓)")

    for i in range(3):
        ax.text(x3[i] - 0.18, d4_drifts[i] + 0.6, f"+{d4_drifts[i]:.1f}", ha="center", va="bottom", fontsize=8.0,
                fontweight="bold" if i == 2 else "normal", color="#15803d" if i == 2 else "#1e293b")
        ax_r.text(x3[i] + 0.18, d4_mses[i] + 0.05, f"{d4_mses[i]:.2f}", ha="center", va="bottom", fontsize=8.0,
                  fontweight="bold" if i == 2 else "normal", color="#15803d" if i == 2 else "#1e293b")

    ax.set_xticks(x3)
    ax.set_xticklabels(arm3_names, fontsize=8.8)
    ax.set_ylim(0, 29)
    ax_r.set_ylim(0, 2.35)
    ax.set_ylabel("Real 48M Wiki4 Dual-D₄ Drift (milli-bpb) ↓", color="#0f172a")
    ax_r.set_ylabel("Dual-D₄ Weight MSE (×1e-4) ↓", color="#15803d")
    ax.set_title("C. Real 48.04M Lifelong Sleep (Track L3a): 12.2× Lower 4-Bit Drift")
    ax.grid(axis="y")
    ax.text(0.50, 0.96, "5 Cycles on 34 Real 48M Linears | Interf = 2.17e-8 | k₄: +0.27 → -0.03\nL3c Oblique Forget: 3.44e-16 err in 357ms | Mitosis Cycle 7 (54.6%)",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#16a34a"))

    # ------------------------------------------------------------------
    # Panel D: Real 48M Track L1 Silicon Pareto + Track L2 Single-Basis Key B
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    p1 = l1["pareto_showdown_120_live_queries"]
    stat_l1 = [
        ("Always G0\n(8.8 ms)", p1["static_always_gear0_d4_k1"], "#64748b", (8, 4)),
        ("Always G1\n(20.0 ms)", p1["static_always_gear1_d4_ddr5_wsp"], "#0284c7", (8, -14)),
        ("Always G2\n(46.4 ms)", p1["static_always_gear2_bf16_oracle"], "#dc2626", (-68, -28)),
    ]
    fe_l1 = [
        ("FE Frugal\n(λ=0.35, 16ms)", p1["fe_frugal_lam035"], (-68, 10)),
        ("FE Researcher ★\n(λ=0.18, 25ms, 96.7%)", p1["fe_researcher_lam018"], (-56, 14)),
        ("FE Deep\n(λ=0.10, 27.5ms)", p1["fe_deep_lam010"], (8, -22)),
    ]

    sx = [v["mean_silicon_ms_per_query"] for _, v, _, _ in stat_l1]
    sy = [v["overall_acc_pct"] for _, v, _, _ in stat_l1]
    ax.plot(sx, sy, "--", color="#94a3b8", linewidth=1.4, label="Static Single-Gear (Real RTX 4060 ms)")
    for lbl, v, col, offs in stat_l1:
        ax.scatter(v["mean_silicon_ms_per_query"], v["overall_acc_pct"], s=80, color=col, marker="s", zorder=5, edgecolor="#0f172a")
        ax.annotate(lbl, (v["mean_silicon_ms_per_query"], v["overall_acc_pct"]), xytext=offs, textcoords="offset points",
                    fontsize=7.5, color="#1e293b", arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7))

    fx = [v["mean_silicon_ms_per_query"] for _, v, _ in fe_l1]
    fy = [v["overall_acc_pct"] for _, v, _ in fe_l1]
    ax.plot(fx, fy, "-o", color="#16a34a", linewidth=2.3, markersize=8, markeredgecolor="#052e16", zorder=6,
            label="SiliconFreeEnergyController (5-HT λ_met)")
    for lbl, v, offs in fe_l1:
        ax.annotate(lbl, (v["mean_silicon_ms_per_query"], v["overall_acc_pct"]), xytext=offs, textcoords="offset points",
                    fontsize=7.5, fontweight="bold" if "★" in lbl else "normal", color="#14532d",
                    arrowprops=dict(arrowstyle="->", color="#16a34a", lw=0.9))

    ax.set_xlim(4, 52)
    ax.set_ylim(25, 118)
    ax.set_xlabel("Measured RTX 4060 Query Latency (ms) — Lower is Better")
    ax.set_ylabel("Overall 120-Query Accuracy (%) — Higher is Better")
    ax.set_title("D. Real 48M Silicon Pareto (L1) & L0/L2 Highlights")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.92)
    ax.text(0.03, 0.23,
            f"L0 stream_gen: 484.5 → 2,990 tok/s (6.17×)\n"
            f"L2 Real-48M KeyB 1M L3: 75.0% T1 / 96.9% T3 @ 0.054ms p95",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.25", fc="#f0f9ff", ec="#0284c7"))

    plt.tight_layout(rect=[0, 0.0, 1, 0.955])
    out_repo = os.path.join(_FIG_DIR, "round14_5_stage14_5a_1bee15b_audit.png")
    fig.savefig(out_repo, dpi=160)
    plt.close(fig)
    print(f"Saved -> {out_repo}")

    art_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"
    if os.path.isdir(art_dir):
        shutil.copy2(out_repo, os.path.join(art_dir, "round14_5_stage14_5a_1bee15b_audit.png"))


if __name__ == "__main__":
    main()
