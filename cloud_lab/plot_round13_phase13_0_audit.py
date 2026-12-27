"""
Render clean 4-panel figure for Round 13 Phase 13.0 Pure-CPU Hostile Audit of Local PC Commit `37672b3`.
Saves both:
  - `cloud_lab/figures/round13_phase13_0_37672b3_audit.png`
  - `<artifact_dir>/round13_phase13_0_37672b3_audit.png`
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
    with open(os.path.join(_REPO_ROOT, "cloud_lab", "results", "round13_theory_filters", "audit_round13_phase13_0_37672b3.json")) as f:
        aud = json.load(f)
    with open(os.path.join(_REPO_ROOT, "results", "gpu", "round13_local", "bench_round13_track13d_dual_d4_silicon.json")) as f:
        loc_13d = json.load(f)
    with open(os.path.join(_REPO_ROOT, "results", "gpu", "round13_local", "bench_round13_track13a_loxo_so3_wy.json")) as f:
        loc_13a = json.load(f)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Round 13 Phase 13.0 Pure-CPU Hostile Audit of Local PC Commit 37672b3  |  VERDICT: PASS (4 Actionable Catches)",
        fontsize=13.5, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.text(
        0.5, 0.955,
        "3/3 GPU Receipts VALID  •  35/35 Dual-D4 Linears Bit-Exact (0 diffs, 23.085 MB < 24 MB L2)  •  O(1) FP32 Parity = 1.10e-5  •  Track 13A Algebra = 2.53e-7",
        ha="center", va="center", fontsize=9.8, color="#334155",
    )

    # =========================================================================
    # Panel A: Track 13D B=1 GEMV vs Full E2E O(1) Streaming Amdahl Breakdown
    # =========================================================================
    ax = axes[0, 0]
    amd = aud["amdahl_b1_decode_audit"]
    labels_a = [
        "35-GEMV: Uniform PT4",
        "35-GEMV: BF16 (91 MB)",
        "35-GEMV: Dual-D4 L2 (23 MB)",
        "E2E O(1) K=2: BF16",
        "E2E O(1) K=2: Dual-D4 L2",
        "E2E O(1) K=1: BF16",
        "E2E O(1) K=1: Dual-D4 (Meas.*)",
        "E2E O(1) K=1: Dual-D4 (Steady)",
        "E2E O(1) K=1: Fused Step (Proj.)",
    ]
    gemv_part = [
        amd["gemv35_uniform_pt4_ms"],
        amd["gemv35_bf16_ms"],
        amd["gemv35_dual_d4_ms"],
        amd["gemv35_bf16_ms"],
        amd["gemv35_dual_d4_ms"],
        amd["gemv35_bf16_ms"],
        amd["gemv35_dual_d4_ms"],
        amd["gemv35_dual_d4_ms"],
        amd["gemv35_dual_d4_ms"],
    ]
    non_gemv_part = [
        0.0,
        0.0,
        0.0,
        round(amd["o1_k2_bf16_ms"] - amd["gemv35_bf16_ms"], 4),
        round(amd["o1_k2_dual_d4_ms"] - amd["gemv35_dual_d4_ms"], 4),
        amd["non_gemv_micro_op_overhead_bf16_k1_ms"],
        round(amd["o1_k1_dual_d4_ms"] - amd["gemv35_dual_d4_ms"], 4),
        amd["non_gemv_micro_op_overhead_bf16_k1_ms"],
        0.18,
    ]
    totals_a = [g + ng for g, ng in zip(gemv_part, non_gemv_part)]
    y_pos = np.arange(len(labels_a))
    gemv_colors = [
        "#94A3B8", "#3B82F6", "#10B981",
        "#3B82F6", "#10B981",
        "#3B82F6", "#EF4444", "#10B981", "#059669",
    ]
    non_gemv_colors = [
        "#CBD5E1", "#CBD5E1", "#CBD5E1",
        "#BFDBFE", "#A7F3D0",
        "#BFDBFE", "#FCA5A5", "#FDE68A", "#6EE7B7",
    ]

    ax.barh(y_pos, gemv_part, height=0.62, color=gemv_colors, edgecolor="#1E293B", linewidth=0.7, label="35-Linear GEMV (ms)")
    ax.barh(y_pos, non_gemv_part, left=gemv_part, height=0.62, color=non_gemv_colors, edgecolor="#1E293B", linewidth=0.7, hatch="///", label="Non-GEMV O(1) Ops / Overhead")
    ax.axhline(2.5, color="#64748B", linestyle=":", linewidth=1.0)
    ax.axhline(4.5, color="#64748B", linestyle=":", linewidth=1.0)

    notes_a = [
        f"{totals_a[0]:.3f} ms (1,379 tok/s)",
        f"{totals_a[1]:.3f} ms (2,239 tok/s)",
        f"{totals_a[2]:.3f} ms (4,624 tok/s, 2.07x!)",
        f"{totals_a[3]:.3f} ms (509 tok/s)",
        f"{totals_a[4]:.3f} ms (578 tok/s, 1.14x!)",
        f"{totals_a[5]:.3f} ms (619 tok/s)",
        f"{totals_a[6]:.3f} ms (*K1>K2 clock dip)",
        f"{totals_a[7]:.3f} ms (722 tok/s, 84% non-GEMV)",
        f"{totals_a[8]:.3f} ms (~2,524 tok/s!)",
    ]
    for i, (tot, note) in enumerate(zip(totals_a, notes_a)):
        fw = "bold" if i in (2, 4, 6, 8) else "normal"
        col = "#B91C1C" if i == 6 else ("#047857" if i in (2, 4, 8) else "#0F172A")
        ax.text(tot + 0.04, i, note, va="center", ha="left", fontsize=8.1, fontweight=fw, color=col)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(0, 3.38)
    ax.set_xlabel("Latency per Token (ms, CUDA-Graphed B=1 on RTX 4060 — Lower is Better)")
    ax.set_title("A. Track 13D B=1 Decode Amdahl Audit (Catch #1: 84% Non-GEMV Ceiling)")
    ax.grid(axis="x")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    # =========================================================================
    # Panel B: Real 48.04M v3.1c 4-Domain BPB — GPU Triton vs Cloud CPU Parity
    # =========================================================================
    ax = axes[0, 1]
    dom_labels = ["WikiR6\nrel0.62", "English\nSTEM", "Symbolic\nMath", "Python\nCode"]
    q_bpb = aud["quality_bpb_cpu_vs_gpu"]

    def _get_vals(key_cpu: str, which: str):
        d = q_bpb[key_cpu]
        if which == "gpu":
            return [
                d["local_wiki_r6_rel062"]["bpb"],
                d["local_multidomain_K1"]["english_stem"],
                d["local_multidomain_K1"]["symbolic_math"],
                d["local_multidomain_K1"]["python_code"],
            ]
        return [
            d["cpu_wiki_r6_rel062"]["bpb"],
            d["cpu_multidomain_K1"]["english_stem"],
            d["cpu_multidomain_K1"]["symbolic_math"],
            d["cpu_multidomain_K1"]["python_code"],
        ]

    gpu_bf16 = _get_vals("fp32", "gpu")
    cpu_fp32 = _get_vals("fp32", "cpu")
    gpu_u4 = _get_vals("uniform_full_pt4_dh32", "gpu")
    cpu_u4 = _get_vals("uniform_full_pt4_dh32", "cpu")
    gpu_d4 = _get_vals("dual_d4_w4_fp32a_dh32", "gpu")
    cpu_d4 = _get_vals("dual_d4_w4_fp32a_dh32", "cpu")
    gpu_d4wa = _get_vals("dual_d4_full_w4a4_dh32", "gpu")
    cpu_d4wa = _get_vals("dual_d4_full_w4a4_dh32", "cpu")

    x = np.arange(len(dom_labels))
    w = 0.20
    b1 = ax.bar(x - 1.5 * w, gpu_bf16, w, color="#3B82F6", edgecolor="#1E293B", linewidth=0.7, label="BF16 (GPU)")
    b2 = ax.bar(x - 0.5 * w, gpu_d4, w, color="#10B981", edgecolor="#1E293B", linewidth=0.7, label="Dual-D4 W4+BF16A (GPU)")
    b3 = ax.bar(x + 0.5 * w, gpu_d4wa, w, color="#14B8A6", edgecolor="#1E293B", linewidth=0.7, label="Dual-D4 Full W4A4 (GPU)")
    b4 = ax.bar(x + 1.5 * w, gpu_u4, w, color="#EF4444", edgecolor="#1E293B", linewidth=0.7, label="Uniform PT4+DH32 (GPU)")

    # Overlay Cloud CPU exact diamonds
    ax.scatter(x - 1.5 * w, cpu_fp32, marker="D", s=34, color="#FEF08A", edgecolor="#0F172A", linewidth=0.9, zorder=5, label="Cloud Pure-CPU Audit")
    ax.scatter(x - 0.5 * w, cpu_d4, marker="D", s=34, color="#FEF08A", edgecolor="#0F172A", linewidth=0.9, zorder=5)
    ax.scatter(x + 0.5 * w, cpu_d4wa, marker="D", s=34, color="#FEF08A", edgecolor="#0F172A", linewidth=0.9, zorder=5)
    ax.scatter(x + 1.5 * w, cpu_u4, marker="D", s=34, color="#FEF08A", edgecolor="#0F172A", linewidth=0.9, zorder=5)

    for bars, col in [(b1, "#1D4ED8"), (b2, "#047857"), (b4, "#B91C1C")]:
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, color=col, fontweight="bold")

    ax.annotate(
        "WikiR6 Exact 4-Dec Parity!\nGPU = 1.5857 | CPU = 1.5857\n(-83.0% drift vs Uniform PT4)\nLive Agent: 100% 6/6 Suites",
        xy=(0 - 0.5 * w, 1.59), xytext=(0.18, 2.52),
        fontsize=8.1, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ECFDF5", edgecolor="#10B981", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels, fontsize=9.0)
    ax.set_ylim(0, 4.18)
    ax.set_ylabel("Bits per Byte (BPB — Lower is Better)")
    ax.set_title("B. Real 48.04M v3.1c 4-Domain BPB: Triton GPU vs Cloud Pure-CPU")
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.8, ncol=2, framealpha=0.96)

    # =========================================================================
    # Panel C: Multi-Domain Lyap Audit (Catch #3) + O(1) Parity Diagnosis (Catch #2)
    # =========================================================================
    ax = axes[1, 0]
    ly_c = aud["lyap_and_selfdiag_audit"]["lyap_cpu_9entries"]
    ly_g = aud["lyap_and_selfdiag_audit"]["lyap_local_9entries"]

    ly_keys = [
        ("wiki_b0_eps005", "Wiki Block 0\n(SelfDiag Gate)"),
        ("wiki_4blk_pooled_eps005", "Wiki 4-Block\n(eps=0.05)"),
        ("wiki_4blk_pooled_eps025", "Wiki 4-Block\n(eps=0.25)"),
        ("stem_eps005", "English STEM\n(eps=0.05)"),
        ("math_eps005", "Symbolic Math\n(eps=0.05)"),
        ("python_code_eps005", "Python Code\n(eps=0.05)"),
    ]
    c_vals = [ly_c[k] for k, _ in ly_keys]
    g_vals = [ly_g[k] for k, _ in ly_keys]
    y_l = np.arange(len(ly_keys))
    bar_cols = ["#10B981" if v < 0 else "#EF4444" for v in c_vals]

    ax.barh(y_l, g_vals, height=0.56, color=bar_cols, alpha=0.82, edgecolor="#1E293B", linewidth=0.8, label="Local PC GPU Telemetry")
    ax.scatter(c_vals, y_l, marker="D", s=46, color="#FEF08A", edgecolor="#0F172A", linewidth=1.0, zorder=5, label="Cloud CPU Exact (max Δ=0.0006)")
    ax.axvline(0.0, color="#0F172A", linewidth=1.2, linestyle="-")

    for i, (cv, gv) in enumerate(zip(c_vals, g_vals)):
        xpos = max(cv, gv) + 0.006 if gv >= 0 else min(cv, gv) - 0.006
        ha = "left" if gv >= 0 else "right"
        tag = " (0/5 Green)" if i == 0 else (" (Rule #1!)" if i in (1, 5) else "")
        ax.text(xpos, i, f"{gv:+.4f}{tag}", va="center", ha=ha, fontsize=8.0, fontweight="bold", color="#065F46" if gv < 0 else "#991B1B")

    # Catch #2 O(1) Parity Diagnosis callout box placed cleanly in wide-open middle-right white space!
    o1 = aud["o1_streaming_audit"]
    box_txt = (
        "Catch #2 SOLVED — O(1) T=64 Parity:\n"
        f"• Strict FP32: K1={o1['K_top_1']['strict_fp32_stream_vs_fp32_seq_max_diff']:.2e}, "
        f"K2={o1['K_top_2']['strict_fp32_stream_vs_fp32_seq_max_diff']:.2e}\n"
        f"• Mismatch Repro: {o1['K_top_1']['repro_local_mismatch_fp32_stream_vs_bf16_seq_max_diff']:.3f} / "
        f"{o1['K_top_2']['repro_local_mismatch_fp32_stream_vs_bf16_seq_max_diff']:.3f}\n"
        "  (Local 0.167 / 0.159: FP32 dec vs BF16 seq)"
    )
    ax.text(
        0.985, 0.48, box_txt, transform=ax.transAxes, ha="right", va="center", fontsize=7.6,
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FEF9C3", edgecolor="#CA8A04", linewidth=1.0),
    )

    ax.set_yticks(y_l)
    ax.set_yticklabels([lbl for _, lbl in ly_keys], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlim(-0.105, 0.285)
    ax.set_xlabel("Geodesic Lyapunov Exponent λ / Layer (< 0 Strictly Contracting)")
    ax.set_title("C. Multi-Domain Lyap Gate (Catch #3) & O(1) Parity Root Cause (Catch #2)")
    ax.grid(axis="x")
    ax.legend(loc="upper right", fontsize=7.9, framealpha=0.95)

    # =========================================================================
    # Panel D: Track 13A Right-SO(3) WY C=32 Retention vs SM 8.9 Register Spills
    # =========================================================================
    ax = axes[1, 1]
    b1_d = loc_13a["benchmarks_h352_nc18"]["B1x2048_H352_Nc18"]
    b8_d = loc_13a["benchmarks_h352_nc18"]["B8x1024_H352_Nc18"]

    regimes = ["B1x2048\nIEEE", "B1x2048\nTF32", "B8x1024\nIEEE", "B8x1024\nTF32"]
    soa_ret = [
        b1_d["loxo_soa16_shared_ieee"]["projected_48m_4layer_retention_pct"],
        b1_d["loxo_soa16_shared_tf32"]["projected_48m_4layer_retention_pct"],
        b8_d["loxo_soa16_shared_ieee"]["projected_48m_4layer_retention_pct"],
        b8_d["loxo_soa16_shared_tf32"]["projected_48m_4layer_retention_pct"],
    ]
    vt12_ret = [
        b1_d["loxo_vtiled12_perspin_ieee"]["projected_48m_4layer_retention_pct"],
        b1_d["loxo_vtiled12_perspin_tf32"]["projected_48m_4layer_retention_pct"],
        b8_d["loxo_vtiled12_perspin_ieee"]["projected_48m_4layer_retention_pct"],
        b8_d["loxo_vtiled12_perspin_tf32"]["projected_48m_4layer_retention_pct"],
    ]
    vt15_ret = [
        b1_d["loxo_vtiled15_perspin_ieee"]["projected_48m_4layer_retention_pct"],
        b1_d["loxo_vtiled15_perspin_tf32"]["projected_48m_4layer_retention_pct"],
        b8_d["loxo_vtiled15_perspin_ieee"]["projected_48m_4layer_retention_pct"],
        b8_d["loxo_vtiled15_perspin_tf32"]["projected_48m_4layer_retention_pct"],
    ]

    x4 = np.arange(len(regimes))
    w4 = 0.25
    r1 = ax.bar(x4 - w4, soa_ret, w4, color="#F59E0B", edgecolor="#1E293B", linewidth=0.7, label="soa16_shared (634 spills!)")
    r2 = ax.bar(x4, vt12_ret, w4, color="#6366F1", edgecolor="#1E293B", linewidth=0.7, label="vtiled_12 (2 spills)")
    r3 = ax.bar(x4 + w4, vt15_ret, w4, color="#10B981", edgecolor="#1E293B", linewidth=0.7, label="vtiled_15 (0 spills!)")
    ax.axhline(100.0, color="#64748B", linestyle=":", linewidth=1.0)

    for bars in (r1, r2, r3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F172A")

    t13a_box = (
        "Track 13A Audit (Catch #4 + Exp 26A Synergy):\n"
        "• Pure-CPU Algebra vs Cloud Exp26A: 2.53e-7 (EXACT!)\n"
        "• Bug in vtiled lines 349-351: hardcoded 'ieee' on 3 m_pick tl.dot\n"
        "  throttles 0-spill vtiled_15 in TF32! (Stage 2 wy_prep: 130 spills)\n"
        "• Exp 26A: ungated Right-SO(3) DeltaNet drops KV to 0.8-4.7%\n"
        "  -> keep shelved; ship Loxo-Ewald (+96p) first in v3.2!"
    )
    ax.text(
        0.50, 0.03, t13a_box, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.55,
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#EEF2FF", edgecolor="#4F46E5", linewidth=1.0),
    )

    ax.set_xticks(x4)
    ax.set_xticklabels(regimes, fontsize=8.8)
    ax.set_ylim(38, 114)
    ax.set_ylabel("Projected 48M 4-Layer E2E Retention (%)")
    ax.set_title("D. Track 13A Right-SO(3) WY C=32: Retention vs Register Spills (Catch #4)")
    ax.grid(axis="y")
    ax.legend(loc="upper center", fontsize=7.7, ncol=3, framealpha=0.96)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
    os.makedirs(os.path.join(_REPO_ROOT, "cloud_lab", "figures"), exist_ok=True)
    out_repo = os.path.join(_REPO_ROOT, "cloud_lab", "figures", "round13_phase13_0_37672b3_audit.png")
    out_art = os.path.join(_ARTIFACT_DIR, "round13_phase13_0_37672b3_audit.png")
    fig.savefig(out_repo, dpi=180)
    shutil.copy2(out_repo, out_art)
    plt.close(fig)
    print(f"Saved audit figure -> {out_repo} & {out_art}")


if __name__ == "__main__":
    main()
