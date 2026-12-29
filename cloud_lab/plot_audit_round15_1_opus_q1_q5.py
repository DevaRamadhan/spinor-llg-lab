"""
Generate 4-panel diagnostic figure for Round 15.1 Q1-Q5 Hostile Cross-Audit
(`cloud_lab/results/round15_v4_theory/audit_round15_1_opus_q1_q5.png`).
"""

from __future__ import annotations
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    this_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(this_dir, "results", "round15_v4_theory")
    os.makedirs(out_dir, exist_ok=True)
    out_png = os.path.join(out_dir, "audit_round15_1_opus_q1_q5.png")

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=160)
    fig.suptitle(
        "Round 15.1 Hostile Cross-Audit of Opus Q1–Q5 vs. Real Exp 37C Traces & Spinor-LLG Physics",
        fontsize=12.5, fontweight="bold", y=0.98,
    )

    # Panel A: Q1 Exp 37C True Per-Family DC (n=150/fam) + Overwrite Diagnosis
    ax = axes[0, 0]
    fams = ["Work-\nEnergy", "Energy-\nConserv", "Euler-\nLagrange", "Cross-\nLLG"]
    arm1 = [100.0, 76.0, 78.7, 64.7]
    arm2 = [100.0, 100.0, 75.3, 44.0]
    x = np.arange(len(fams))
    w = 0.34
    b1 = ax.bar(x - w / 2, arm1, w, label="Arm 1: Alpha-Events (0 B state)", color="#3b82f6", alpha=0.9)
    b2 = ax.bar(x + w / 2, arm2, w, label="Arm 2: + 16 KB Role-Centered B", color="#10b981", alpha=0.9)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Direct-Commit Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(fams)
    ax.set_title("A. Q1: True Exp 37C OOD-Combos(600) Split & b=1 Overwrite (ρ* = 0.618)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    ax.annotate("+24.0 pts\n(p=1.6e-10)", xy=(1 + w / 2, 101), xytext=(1.02, 108),
                ha="center", fontsize=8, fontweight="bold", color="#047857")
    ax.annotate("-3.4 pts\n(p=0.49 NS)", xy=(2 + w / 2, 76), xytext=(2.0, 91),
                ha="center", fontsize=8, color="#475569")
    ax.annotate("-20.7 pts (p=3.3e-4)\n2nd c*vec overwrites 1st!", xy=(3 + w / 2, 49.5), xytext=(3.02, 86),
                ha="center", fontsize=8, fontweight="bold", color="#b91c1c",
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.0))
    ax.legend(loc="lower left", fontsize=8, framealpha=0.92)

    # Panel B: Q3 Copy Capacity (Delta-Rule State vs W=512 Hopfield Window + <COPY> Pointer)
    ax = axes[0, 1]
    W_vals = np.array([16, 32, 64, 128, 256, 512])
    delta_dk64 = np.array([100.0, 99.5, 85.7, 43.6, 23.1, 11.2])
    delta_dk128 = np.array([100.0, 100.0, 100.0, 89.7, 46.2, 22.5])
    hop_dk16 = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    ptr_16tok = np.array([96.3, 96.3, 96.3, 96.3, 96.3, 96.3])
    ax.plot(W_vals, hop_dk16, "o-", color="#059669", lw=2.2, label="1x W=512 Hopfield/LLG Window (192 KB, d_k=16)")
    ax.plot(W_vals, ptr_16tok, "s--", color="#7c3aed", lw=1.8, label="<COPY> 16-tok Anchor Pointer (out to T=50K)")
    ax.plot(W_vals, delta_dk128, "^-", color="#f59e0b", lw=1.8, label="Compressed Delta State (d_k=128)")
    ax.plot(W_vals, delta_dk64, "v-", color="#ef4444", lw=1.8, label="Compressed Delta State (d_k=64, v4 default)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(W_vals)
    ax.set_xticklabels([str(v) for v in W_vals])
    ax.set_ylim(0, 109)
    ax.set_xlabel("Verbatim Copy Span / Window Length W (tokens)")
    ax.set_ylabel("Exact Token Copy Accuracy (%)")
    ax.set_title("B. Q3: Why 3-Tier O(1) Copy Beats Delta State Alone", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.92)

    # Panel C: Q4 Clifford Algebra Cl(n) Precession Uniqueness & 2^3 Screen MDE
    ax = axes[1, 0]
    ns = np.arange(3, 9)
    tri_trace = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    gibbs_ok = np.ones_like(ns, dtype=float)
    bars_p = ax.bar(ns - 0.17, tri_trace, 0.32, color="#dc2626", label="Isometric Precession |Tr(ΓiΓjΓk)|/D")
    ax.bar(ns + 0.17, gibbs_ok, 0.32, color="#94a3b8", alpha=0.55, label="GENERIC tanh(|H|) Gibbs Law Exists")
    ax.set_ylim(0, 1.25)
    ax.set_xticks(ns)
    ax.set_xticklabels([f"n={n}\n(S^{n-1})" for n in ns])
    ax.set_ylabel("Algebraic Existence (Normalized)")
    ax.set_title("C. Q4: Clifford Cl(n) Theorem — Precession Exists ONLY for n = 3!", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.text(3 - 0.17, 1.04, "1.00\n(LOCKED)", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#b91c1c")
    for idx_n in range(1, len(ns)):
        ax.text(ns[idx_n] - 0.17, 0.03, "0.00", ha="center", va="bottom", fontsize=7.8, color="#991b1b")
    ax.text(
        5.8, 0.74,
        "2^3 Factorial 80%-Power MDE (r=2):\n• M3c base: 0.0083 BPB (6.3x sharper!)\n• M3c-E base: 0.0521 BPB\n-> Screen on M3c, match non-embed params!",
        fontsize=8.0, bbox=dict(boxstyle="round,pad=0.4", facecolor="#fef2f2", edgecolor="#fca5a5"),
        ha="center",
    )
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

    # Panel D: Q5 CarbonBrain Tombstones (1 MiB Bloom FP vs Exact 1-bit/doc Bitmap)
    ax = axes[1, 1]
    nd_vals = np.array([5e4, 1e5, 2.5e5, 5e5, 1e6, 2e6, 5e6])
    m_bits = 8 * (2**20)
    bloom_hidden_per_1m = []
    for nd in nd_vals:
        k = min(16, max(1, round((m_bits / nd) * math.log(2.0))))
        fp = (1.0 - math.exp(-k * nd / m_bits)) ** k
        bloom_hidden_per_1m.append(max(fp * 1e6, 1e-3))
    bitmap_hidden = np.full_like(nd_vals, 1e-3)
    ax.plot(nd_vals / 1e6, bloom_hidden_per_1m, "o-", color="#e11d48", lw=2.2,
            label="1 MiB Bloom Used on Doc IDs (17.8K hidden @ 1M del!)")
    ax.plot(nd_vals / 1e6, bitmap_hidden, "s-", color="#0284c7", lw=2.2,
            label="Exact 1-bit/doc Integer Bitmap (122 KB/1M, ZERO FP!)")
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 1e6)
    ax.set_xlabel("Cumulative Deleted / Superseded Documents (Millions)")
    ax.set_ylabel("Live Docs Falsely Hidden per 1M (log)")
    ax.set_title("D. Q5: Exact 1-Bit/Doc Tombstone Bitmap vs. 1 MiB Bloom", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.annotate("17,790 live docs\nfalsely hidden (1.8%)", xy=(1.0, 17790), xytext=(1.55, 2500),
                fontsize=8, fontweight="bold", color="#be123c",
                arrowprops=dict(arrowstyle="->", color="#be123c", lw=1.0))
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(out_png)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
