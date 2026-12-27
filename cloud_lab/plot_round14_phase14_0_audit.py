"""
Render 4-panel verification figure for Round 14 Phase 14.0 Independent Pure-CPU Hostile Audit
of Local PC Commit `39586e0` (Tracks 14A, 14B, 14C & Cloud Causal Colab v3.2 Lock).
Saves:
  - `cloud_lab/figures/round14_phase14_0_39586e0_audit.png`
  - `<artifact_dir>/round14_phase14_0_39586e0_audit.png`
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
_ARTIFACT_DIR = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d"
)


def main():
    r_gpu = os.path.join(_REPO_ROOT, "results", "gpu", "round14_local")
    j14a = json.load(open(os.path.join(r_gpu, "bench_round14_track14a_c3a_triton.json")))
    j14b = json.load(open(os.path.join(r_gpu, "bench_round14_track14b_o1_decode.json")))
    j14c = json.load(open(os.path.join(r_gpu, "exp28_round14_track14c_c3a_gate.json")))
    aud = json.load(open(os.path.join(_REPO_ROOT, "cloud_lab", "results", "round14_audit", "audit_round14_phase14_0_39586e0.json")))

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Round 14 Phase 14.0 Pure-CPU Hostile Audit of 39586e0  |  PASS (3.88x Fused C3a, 3,841 tok/s O(1) Decode, 0/5 ALL GREEN)",
        fontsize=12.6, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.text(
        0.5, 0.955,
        "3/3 GPU Receipts VALID  •  All 3 Triton Kernels Exact to 1.4e-6 (5/5 Adversarial Finite)  •  48,116,649p = 23.16 MB < 24 MB L2  •  Colab v3.2 Lock Cuts K=8 Drift -64.5%",
        ha="center", va="center", fontsize=9.4, color="#334155",
    )

    # =========================================================================
    # Panel A: Track 14A — Fused SM 8.9 Triton C3a Speedup & VRAM Cut
    # =========================================================================
    ax = axes[0, 0]
    b8 = j14a["bench_8m_H128_B32x256"]
    b48 = j14a["bench_48m_H352_T1024"]
    labels_a = [
        "8.0M C3a\nUnfused",
        "8.0M C3a\nFused Triton",
        "8.0M v2.2\nRef Ceiling",
        "48.1M C3a\nUnfused",
        "48.1M C3a\nFused Triton",
    ]
    toks_a = [
        b8["c3a_unfused"]["tok_per_sec"] / 1e3,
        b8["c3a_fused_triton"]["tok_per_sec"] / 1e3,
        b8["v22_baseline"]["tok_per_sec"] / 1e3,
        b48["c3a_unfused_b2x1024_ga4"]["tok_per_sec"] / 1e3,
        b48["c3a_fused_b2x1024_ga4"]["tok_per_sec"] / 1e3,
    ]
    vrams_a = [
        b8["c3a_unfused"]["peak_vram_mb"] / 1024.0,
        b8["c3a_fused_triton"]["peak_vram_mb"] / 1024.0,
        b8["v22_baseline"]["peak_vram_mb"] / 1024.0,
        b48["c3a_unfused_b2x1024_ga4"]["peak_vram_mb"] / 1024.0,
        b48["c3a_fused_b2x1024_ga4"]["peak_vram_mb"] / 1024.0,
    ]
    cols_a = ["#94A3B8", "#10B981", "#60A5FA", "#94A3B8", "#059669"]
    xa = np.arange(len(labels_a))
    bars_a = ax.bar(xa, toks_a, width=0.58, color=cols_a, edgecolor="#1E293B", linewidth=0.85)
    for i, (rect, tk, vr) in enumerate(zip(bars_a, toks_a, vrams_a)):
        extra = " (3.88x)" if i == 1 else (" (3.78x)" if i == 4 else "")
        ax.text(
            rect.get_x() + rect.get_width() / 2.0, tk + 1.8,
            f"{tk:.1f}k{extra}\n{vr:.2f} GB",
            ha="center", va="bottom", fontsize=7.9, fontweight="bold",
            color="#047857" if i in (1, 4) else "#0F172A",
        )
    ax.axvline(2.5, color="#64748B", linestyle=":", linewidth=1.2)
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a, fontsize=8.3)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Training Throughput (k tok/s, RTX 4060 SM 8.9)")
    ax.set_title("A. Track 14A: Fused Triton C3a Recovers 91.5% Speed & -2.36x VRAM")
    ax.grid(axis="y")
    ax.text(
        3.5, 68,
        "48.12M B8x1024 (ga=1)\nfits in 5.88 GB VRAM!\nCPU Math Parity:\nLoxo: 6.72e-6\nDM+Tri: 4.77e-7\nC3a 14t: 1.43e-6",
        ha="center", va="center", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F0FDF4", edgecolor="#10B981", linewidth=0.9),
    )

    # =========================================================================
    # Panel B: Track 14B — Steady-Clock CUDA-Graphed 48.12M B=1 O(1) Decode
    # =========================================================================
    ax = axes[0, 1]
    labels_b = [
        "R13 Unfused\nDual-D4 K=1",
        "R14 Fused\nBF16 K=2",
        "R14 Fused\nBF16 K=1",
        "R14 Fused\nDual-D4 K=2",
        "R14 Fused\nDual-D4 K=1",
    ]
    toks_b = [
        724.0,  # R13 1.38ms E2E ref (1.168ms non-GEMV + 0.21ms GEMV)
        j14b["bf16"]["e2e_k2"]["graph_tok_s"],
        j14b["bf16"]["e2e_k1"]["graph_tok_s"],
        j14b["dual_d4_l2"]["e2e_k2"]["graph_tok_s"],
        j14b["dual_d4_l2"]["e2e_k1"]["graph_tok_s"],
    ]
    ms_b = [
        1.381,
        j14b["bf16"]["e2e_k2"]["graph_ms_per_tok"],
        j14b["bf16"]["e2e_k1"]["graph_ms_per_tok"],
        j14b["dual_d4_l2"]["e2e_k2"]["graph_ms_per_tok"],
        j14b["dual_d4_l2"]["e2e_k1"]["graph_ms_per_tok"],
    ]
    cols_b = ["#CBD5E1", "#93C5FD", "#3B82F6", "#34D399", "#059669"]
    xb = np.arange(len(labels_b))
    bars_b = ax.bar(xb, toks_b, width=0.58, color=cols_b, edgecolor="#1E293B", linewidth=0.85)
    for i, (rect, tk, ms) in enumerate(zip(bars_b, toks_b, ms_b)):
        spd = " (2.08x)" if i == 3 else (" (2.09x!)" if i == 4 else "")
        ax.text(
            rect.get_x() + rect.get_width() / 2.0, tk + 90,
            f"{tk:,.0f} tok/s{spd}\n({ms:.3f} ms/tok)",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold",
            color="#047857" if i >= 3 else "#0F172A",
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=8.3)
    ax.set_ylim(0, 4750)
    ax.set_ylabel("True End-to-End B=1 Streaming Decode (tok/s)")
    ax.set_title("B. Track 14B: 48.12M O(1) Decode (23.16 MB L2, 76.9 MB VRAM, 0 KV)")
    ax.grid(axis="y")
    ax.text(
        1.05, 3650,
        "Non-GEMV Overhead:\n1.168 ms -> 0.0535 ms\n(21.83x COLLAPSE!)\n\nStrict FP32 O(1) Parity:\nK1 = 1.43e-6 (CPU)\nK2 = 1.91e-6 (CPU)\nState = 1,092.5 KB",
        ha="center", va="center", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#EFF6FF", edgecolor="#3B82F6", linewidth=0.9),
    )

    # =========================================================================
    # Panel C: Track 14C — 4-Domain Dual-Lyapunov SelfDiag v3.2 (No-Hinge vs Hinge)
    # =========================================================================
    ax = axes[1, 0]
    doms = [("wiki_4blk", "Wiki4"), ("stem", "STEM"), ("math", "Unseen\nMath"), ("python_code", "Unseen\nPython Code")]
    dl0 = j14c["arm_c3a_no_hinge"]["check_c_dual_lyap_selfdiag_v32"]["dual_lyap_4domain"]["by_domain"]
    dl1 = j14c["arm_c3a_with_perturbed_s0_hinge"]["check_c_dual_lyap_selfdiag_v32"]["dual_lyap_4domain"]["by_domain"]

    fix0 = [dl0[k]["eps005"]["true_geodesic_s2_fixed_s0"] for k, _ in doms]
    prt0 = [dl0[k]["eps005"]["true_geodesic_s2_perturbed_s0"] for k, _ in doms]
    fix1 = [dl1[k]["eps005"]["true_geodesic_s2_fixed_s0"] for k, _ in doms]
    prt1 = [dl1[k]["eps005"]["true_geodesic_s2_perturbed_s0"] for k, _ in doms]

    xc = np.arange(len(doms))
    w = 0.19
    ax.bar(xc - 1.5 * w, fix0, width=w, color="#93C5FD", edgecolor="#1E293B", linewidth=0.7, label="No-Hinge Fixed-s0 (Internal)")
    ax.bar(xc - 0.5 * w, prt0, width=w, color="#F87171", edgecolor="#1E293B", linewidth=0.7, label="No-Hinge Perturbed-s0 (FAILS 2/4!)")
    ax.bar(xc + 0.5 * w, fix1, width=w, color="#1D4ED8", edgecolor="#1E293B", linewidth=0.7, label="+Unsup Hinge Fixed-s0 (All < 0)")
    bars_p1 = ax.bar(xc + 1.5 * w, prt1, width=w, color="#10B981", edgecolor="#1E293B", linewidth=0.7, label="+Unsup Hinge Perturbed-s0 (0/5 GREEN!)")

    for i in range(len(doms)):
        v0 = prt0[i]
        v1 = prt1[i]
        pill = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88)
        ax.text(
            xc[i] - 0.5 * w, v0 + (0.006 if v0 >= 0 else -0.008), f"{v0:+.3f}",
            ha="center", va="bottom" if v0 >= 0 else "top", fontsize=7.0, fontweight="bold",
            color="#B91C1C" if v0 > 0 else "#334155", bbox=pill, zorder=6,
        )
        ax.text(
            xc[i] + 1.5 * w, v1 - 0.008, f"{v1:+.3f}",
            ha="center", va="top", fontsize=7.0, fontweight="bold",
            color="#047857", bbox=pill, zorder=6,
        )

    ax.axhline(0.0, color="#0F172A", linewidth=1.2)
    ax.axhspan(0.0, 0.085, color="#FEE2E2", alpha=0.35, zorder=0)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in doms], fontsize=8.6)
    ax.set_ylim(-0.205, 0.085)
    ax.set_ylabel("True Geodesic (S^2)^H Lyapunov / Layer (eps=0.05)")
    ax.set_title("C. Track 14C: Unsupervised Perturbed-s0 Hinge Flips 4/4 Domains < 0")
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=7.4, ncol=2, framealpha=0.95)

    # =========================================================================
    # Panel D: Cloud Pure-CPU Causal Verification — Colab v3.2 Lock (K=1..8 Drift!)
    # =========================================================================
    ax = axes[1, 1]
    c4 = aud["check4_leakage_and_causal_colab_lock"]["cpu_3arm_causal_ablation"]
    ks = [1, 2, 4, 8]
    a0_vals = [c4["arm0_no_hinge"]["bpb_by_K"][f"K{k}"] - c4["arm0_no_hinge"]["bpb_by_K"]["K1"] for k in ks]
    a2_vals = [c4["arm2_colab_v32_lock"]["bpb_by_K"][f"K{k}"] - c4["arm2_colab_v32_lock"]["bpb_by_K"]["K1"] for k in ks]

    ax.plot(ks, a0_vals, marker="o", linewidth=2.3, markersize=7.5, color="#EF4444", label="Track 14C Setup (loop@0.75, no arm2 fp): dK8 = +0.0414")
    ax.plot(ks, a2_vals, marker="s", linewidth=2.5, markersize=7.5, color="#059669", label="Colab 48M v3.2 Lock (loop@0.50 + arm2 + hinge): dK8 = +0.0147 (-64.5%!)")
    for k, y0, y2 in zip(ks, a0_vals, a2_vals):
        ax.text(k, y0 + 0.0022, f"{y0:+.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#B91C1C")
        ax.text(k, y2 - 0.0028 if k > 1 else y2 - 0.0038, f"{y2:+.4f}", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#047857")

    ax.axhline(0.0, color="#475569", linestyle="--", linewidth=0.9)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"K={k}" for k in ks], fontsize=8.8)
    ax.set_xlim(0.55, 8.65)
    ax.set_ylim(-0.013, 0.056)
    ax.set_ylabel("Multi-Tick Drift: BPB(K) - BPB(K=1)  (Lower = Better)")
    ax.set_title("D. Cloud Pure-CPU Causal Proof: Early-Plateau arm2 Cuts K=8 Drift -64.5%")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.9, framealpha=0.95)
    ax.text(
        6.45, -0.0035,
        "Cloud Audit Catches Closed:\n1. Zero Eval Leakage (0/0 6-grams)\n2. arm2 Cuts Dual-D4 Drift & Lyap\n3. 0x4888 = (0,0,0,0) NaN-Safe\n4. Track 14C Receipt pr0 vs pr1 Noted",
        ha="center", va="center", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#FFFBEB", edgecolor="#D97706", linewidth=0.9),
    )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
    out_repo = os.path.join(_REPO_ROOT, "cloud_lab", "figures", "round14_phase14_0_39586e0_audit.png")
    os.makedirs(os.path.dirname(out_repo), exist_ok=True)
    fig.savefig(out_repo, dpi=180)
    plt.close(fig)
    out_art = os.path.join(_ARTIFACT_DIR, "round14_phase14_0_39586e0_audit.png")
    shutil.copy2(out_repo, out_art)
    print(f"Saved figure -> {out_repo} and {out_art}")


if __name__ == "__main__":
    main()
