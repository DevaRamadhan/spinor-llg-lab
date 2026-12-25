"""
Plain-English Visual Explainer Figures for Round 3 (Sprints 0-3).

Designed for maximum intuition and zero-jargon clarity:
  1. `cloud_lab/figures/round3_eli5_intuition.png`:
       - Panel A: "Why 4-Bit Breaks Normal AI (Skyscrapers vs. Compass Needles)"
       - Panel B: "How CarbonBrain v2 Works (Small Clever Brain + Giant 1.5 GB Notebook)"
  2. `cloud_lab/figures/round3_eli5_results.png`:
       - Panel A: "The 12M 4-Bit Stress Test (Lower = Smarter; Normal AI Crashes, Ours Stays Sharp)"
       - Panel B: "What Worked vs. What Didn't (Simple Report Card across All 4 Sprints)"
"""

from __future__ import annotations
import argparse
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_FIG_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "figures")


def plot_eli5_intuition(out_path: str):
    """Visual analogy figure: (A) Skyscrapers vs. Compass Needles (4-bit), (B) Brain + Giant Notebook."""
    plt.rcParams.update({
        "font.size": 10.0,
        "axes.titlesize": 11.4,
        "axes.titleweight": "bold",
    })

    fig = plt.figure(figsize=(16.8, 6.6), dpi=200)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.0], wspace=0.22)

    # =========================================================================
    # Panel A: Skyscrapers vs. Compass Needles (Why 4-Bit Breaks Normal AI!)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    ax.set_axis_off()
    sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], hspace=0.48)

    # Top: Normal AI (Flat-DeltaNet / GPT) — Huge Outlier Spikes!
    ax1 = fig.add_subplot(sub[0, 0])
    rng = np.random.default_rng(7)
    x = np.arange(28)
    y_flat = rng.uniform(0.3, 2.2, size=28)
    y_flat[7] = 39.2    # o_proj spike
    y_flat[18] = 77.7   # ff_out skyscraper!
    cols_f = ["#DC2626" if v > 10 else "#94A3B8" for v in y_flat]
    ax1.bar(x, y_flat, color=cols_f, width=0.72, edgecolor="#334155", lw=0.4)
    # 4-bit ruler ticks (only 7 positive steps up to max = 77.7 -> step size ~11.1!)
    for lvl in np.linspace(11.1, 77.7, 7):
        ax1.axhline(lvl, color="#EF4444", linestyle=":", lw=0.75, alpha=0.55)
    ax1.annotate(
        "ONE giant spike (77.7×)\nstretches the 4-bit ruler!",
        xy=(18, 77.7), xytext=(19.5, 58),
        fontsize=8.3, fontweight="bold", color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#DC2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.4),
    )
    ax1.annotate(
        "Normal signals (0–2)\nget rounded to ZERO!",
        xy=(11, 2.0), xytext=(0.4, 44),
        fontsize=8.2, fontweight="bold", color="#475569",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#64748B", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.3),
    )
    ax1.set_xlim(-0.8, 28.0)
    ax1.set_ylim(0, 92)
    ax1.set_xticks([])
    ax1.set_ylabel("Signal Size", fontsize=8.8)
    ax1.set_title("Normal AI (GPT / DeltaNet): Skyscraper Spikes Ruin 4-Bit Rounding", color="#991B1B", fontsize=10.3)

    # Bottom: Our Spinor-LLG AI — All Compass Needles (Strictly Bounded!)
    ax2 = fig.add_subplot(sub[1, 0])
    y_spin = rng.uniform(0.35, 1.73, size=28)
    y_spin[18] = 2.41  # max out_field after Upgrade A!
    cols_s = ["#059669" if v <= 1.75 else "#2563EB" for v in y_spin]
    ax2.bar(x, y_spin, color=cols_s, width=0.72, edgecolor="#1E293B", lw=0.4)
    for lvl in np.linspace(0.35, 2.45, 7):
        ax2.axhline(lvl, color="#10B981", linestyle=":", lw=0.85, alpha=0.65)
    ax2.axhline(1.732, color="#047857", linestyle="--", lw=1.3)
    ax2.text(0.4, 2.70, "Every neuron is a 3D compass needle (length = 1, max = 1.73) + smooth tanh brake (max = 2.41)",
             fontsize=8.1, fontweight="bold", color="#047857",
             bbox=dict(boxstyle="round,pad=0.22", fc="#ECFDF5", ec="#059669", lw=0.8))
    ax2.set_xlim(-0.8, 28.0)
    ax2.set_ylim(0, 3.35)
    ax2.set_xticks([])
    ax2.set_ylabel("Signal Size", fontsize=8.8)
    ax2.set_xlabel("Different Neurons Inside the 12M Model →", fontsize=8.8)
    ax2.set_title("Our Spinor-LLG AI (Upgrades A+B): Every Ruler Tick Fits Cleanly!", color="#065F46", fontsize=10.3)

    # =========================================================================
    # Panel B: How CarbonBrain v2 Works (Small Clever Brain + Giant Notebook)
    # =========================================================================
    axb = fig.add_subplot(gs[0, 1])
    axb.set_xlim(0, 10)
    axb.set_ylim(0, 10)
    axb.axis("off")
    axb.set_title("How CarbonBrain v2 Works: Tiny 4-Bit Brain + Giant Cheap Notebook", color="#0F172A", fontsize=11.0, pad=10)

    # Input text box at top
    axb.add_patch(mpatches.FancyBboxPatch((1.3, 8.55), 7.4, 1.05, boxstyle="round,pad=0.12",
                                          fc="#F1F5F9", ec="#475569", lw=1.3))
    axb.text(5.0, 9.25, "INPUT TEXT (Raw Bytes, No Tokenizer!)", fontsize=8.5, fontweight="bold", color="#475569", ha="center", va="center")
    axb.text(5.0, 8.85, '"In 1969, Apollo 11 landed on the ____"', fontsize=9.8, fontweight="bold", color="#0F172A", ha="center", va="center")

    # Left Branch: Small Clever 4-Bit Spinor Brain
    axb.add_patch(mpatches.FancyBboxPatch((0.35, 4.45), 4.25, 3.25, boxstyle="round,pad=0.14",
                                          fc="#EFF6FF", ec="#2563EB", lw=1.6))
    axb.text(2.47, 7.35, "PART 1: THE 4-BIT BRAIN", fontsize=9.3, fontweight="bold", color="#1D4ED8", ha="center")
    axb.text(2.47, 6.95, "12M Spinor-LLG Core (only ~6 MB in 4-bit!)", fontsize=8.2, fontweight="bold", color="#0F172A", ha="center")
    axb.text(2.47, 6.32, "• Uses spinning 3D compass needles\n• Handles grammar, logic & flow\n• Survives 4-bit with almost ZERO\n  accuracy loss (+0.039 bpb!)\n• Stays calm & stable forever",
             fontsize=8.2, color="#1E293B", ha="center", va="top", linespacing=1.42)

    # Right Branch: Giant Cheap DDR5 Notebook
    axb.add_patch(mpatches.FancyBboxPatch((5.40, 4.45), 4.25, 3.25, boxstyle="round,pad=0.14",
                                          fc="#FFFBEB", ec="#D97706", lw=1.6))
    axb.text(7.52, 7.35, "PART 2: THE GIANT NOTEBOOK", fontsize=9.3, fontweight="bold", color="#B45309", ha="center")
    axb.text(7.52, 6.95, "1.53 GB DDR5 Memory Table (Cheap RAM)", fontsize=8.2, fontweight="bold", color="#0F172A", ha="center")
    axb.text(7.52, 6.32, "• Instant lookup of past phrases\n• Stores names, dates, trivia & facts\n• Costs $0 GPU VRAM (lives in PC RAM)\n• Trained with 'Leave-One-Out' rule\n  so the brain never gets lazy!",
             fontsize=8.2, color="#1E293B", ha="center", va="top", linespacing=1.42)

    # Arrows from Input to both boxes
    axb.annotate("", xy=(2.47, 7.82), xytext=(4.2, 8.48), arrowprops=dict(arrowstyle="->", color="#2563EB", lw=2.0))
    axb.annotate("", xy=(7.52, 7.82), xytext=(5.8, 8.48), arrowprops=dict(arrowstyle="->", color="#D97706", lw=2.0))

    # Smart Mixer Box
    axb.add_patch(mpatches.FancyBboxPatch((1.55, 2.25), 6.90, 1.35, boxstyle="round,pad=0.12",
                                          fc="#ECFDF5", ec="#059669", lw=1.6))
    axb.text(5.0, 3.28, "SMART TRUST MIXER (Convex Log-Prob Gate)", fontsize=9.1, fontweight="bold", color="#047857", ha="center")
    axb.text(5.0, 2.74, "Reads a normal sentence → trusts the Brain\nSees a rare name or year → trusts the Notebook",
             fontsize=8.4, color="#0F172A", ha="center", va="center", linespacing=1.38)

    axb.annotate("", xy=(3.6, 3.72), xytext=(2.47, 4.35), arrowprops=dict(arrowstyle="->", color="#059669", lw=2.0))
    axb.annotate("", xy=(6.4, 3.72), xytext=(7.52, 4.35), arrowprops=dict(arrowstyle="->", color="#059669", lw=2.0))

    # Final Outcome Pill
    axb.add_patch(mpatches.FancyBboxPatch((0.80, 0.35), 8.40, 1.20, boxstyle="round,pad=0.12",
                                          fc="#0F172A", ec="none"))
    axb.text(5.0, 1.15, 'RESULT: "Moon" — Best Factual Recall (1.464 BPB / 69.4% Top-1)',
             fontsize=9.2, fontweight="bold", color="#34D399", ha="center", va="center")
    axb.text(5.0, 0.68, "Even compressed to tiny 4-bit (1.637), it BEATS full-precision Flat-DeltaNet (1.641)!",
             fontsize=8.3, color="#E2E8F0", ha="center", va="center")

    axb.annotate("", xy=(5.0, 1.66), xytext=(5.0, 2.18), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=2.2))

    fig.suptitle(
        "The Big Ideas in Plain English: Why Spinor-LLG Survives 4-Bit & How CarbonBrain v2 Remembers Facts",
        fontsize=12.6, fontweight="bold", y=0.985, color="#0F172A",
    )
    plt.subplots_adjust(top=0.87, bottom=0.08, left=0.055, right=0.985)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_eli5_results(out_path: str):
    """Plain-English Results Figure: (A) The 4-Bit Crash Test, (B) Simple Report Card (Wins vs. Losses)."""
    plt.rcParams.update({
        "font.size": 9.8,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
    })

    fig = plt.figure(figsize=(16.8, 6.2), dpi=200)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.05], wspace=0.22)

    # =========================================================================
    # Panel A: The 12M 4-Bit Crash Test (Horizontal Dumbbell / Gap Plot!)
    # =========================================================================
    ax = fig.add_subplot(gs[0, 0])
    models = [
        ("CarbonBrain v2\n(Our 12M + Notebook)", 1.597, 1.637, "#059669"),
        ("Our Pure 12M AI\n(Spinor-LLG v2)", 1.704, 1.770, "#2563EB"),
        ("ALiBi-GPT\n(Standard Transformer)", 1.689, 2.633, "#64748B"),
        ("Flat-DeltaNet\n(Top Modern Rival)", 1.641, 3.272, "#D97706"),
    ]
    y = np.arange(len(models))

    for i, (lbl, fp, q4, col) in enumerate(models):
        # Connecting crash bar
        bar_col = "#DC2626" if (q4 - fp) > 0.5 else "#10B981"
        ax.plot([fp, q4], [i, i], color=bar_col, lw=5.5, alpha=0.35, solid_capstyle="round", zorder=2)
        ax.scatter([fp], [i], s=140, color=col, edgecolor="white", lw=1.2, zorder=4,
                   label="Full Precision (32-bit)" if i == 0 else "")
        ax.scatter([q4], [i], s=150, marker="D", color=bar_col, edgecolor="white", lw=1.2, zorder=5,
                   label="Compressed 4-Bit (No Fixing!)" if i == 0 else "")
        ax.text(fp - 0.04, i, f"{fp:.2f}", ha="right", va="center", fontsize=8.8, fontweight="bold", color=col)
        diff = q4 - fp
        tag = f"{q4:.2f} (+{diff:.2f} tiny!)" if diff < 0.1 else f"{q4:.2f} (+{diff:.2f} CRASH!)"
        ax.text(q4 + 0.05, i, tag, ha="left", va="center", fontsize=8.6, fontweight="bold",
                color="#047857" if diff < 0.1 else "#B91C1C")

    ax.axvline(1.641, color="#D97706", linestyle="--", lw=1.1, alpha=0.65)
    ax.text(1.655, 0.42, "Flat-Delta's 32-bit score (1.64)", fontsize=7.8, fontweight="bold", color="#B45309")

    ax.set_yticks(y)
    ax.set_yticklabels([m[0] for m in models], fontsize=9.2, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(1.30, 4.35)
    ax.set_xlabel("Mistake Score on WikiText-103 (BPB — LOWER IS SMARTER ←)", fontsize=9.2, fontweight="bold")
    ax.set_title("A. The 12M 4-Bit Crash Test: Lower Is Smarter", color="#0F172A")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Custom legend in wide open upper-right space
    h1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#334155", ms=8.5, label="Normal 32-bit Brain")
    h2 = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#10B981", ms=8.5, label="4-bit Brain (Stays Sharp)")
    h3 = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#DC2626", ms=8.5, label="4-bit Brain (Crashes)")
    ax.legend(handles=[h1, h2, h3], loc="upper right", fontsize=8.4, frameon=True)

    # =========================================================================
    # Panel B: Plain-English Honest Report Card (6 Big Questions)
    # =========================================================================
    axb = fig.add_subplot(gs[0, 1])
    axb.set_xlim(0, 10)
    axb.set_ylim(-0.4, 6.4)
    axb.axis("off")
    axb.set_title("B. Honest Report Card: What Actually Worked vs. What Didn't", color="#0F172A")

    cards = [
        ("BIG WIN", "#059669", "#ECFDF5", "Shrinking to 4-Bit Without Calibration",
         "Our 12M AI barely notices 4-bit (+0.065), while GPT (+0.95) & DeltaNet (+1.63) break."),
        ("BIG WIN", "#059669", "#ECFDF5", "Brain + 1.5 GB RAM Notebook (CarbonBrain v2)",
         "Best fact recall (1.464), zero laziness, and its 4-bit score beats 32-bit DeltaNet!"),
        ("BIG WIN", "#059669", "#ECFDF5", "Tracking Twists, Orbits & Extra Thinking Steps",
         "86% vs 33% on 3D-twist puzzles, 5× better on waves/orbits, never blows up at K=16."),
        ("TIE / SPLIT", "#D97706", "#FFFBEB", "8×8 Othello & 2D Gravity Grids",
         "A fair symmetric CNN ties us at Othello (53% vs 47%). Spinors aren't magic for Othello!"),
        ("BUST", "#DC2626", "#FEF2F2", "4D Complex Spinors (The S³ Idea)",
         "Failed twist puzzles (26% vs 83%) due to a sneaky minus-sign flip, and ran 2.8× slower."),
        ("NEED FIX", "#DC2626", "#FEF2F2", "Raw Speed on RTX 4060 Today",
         "GPT runs 8× faster & DeltaNet 5× faster in Python. Next step: custom fast GPU kernel!"),
    ]

    for idx, (badge, col, bg, heading, desc) in enumerate(cards):
        yc = 5.45 - idx * 0.98
        axb.add_patch(mpatches.FancyBboxPatch((0.1, yc - 0.36), 9.8, 0.80, boxstyle="round,pad=0.06",
                                              fc=bg, ec=col, lw=1.0))
        axb.add_patch(mpatches.FancyBboxPatch((0.26, yc - 0.18), 1.48, 0.44, boxstyle="round,pad=0.04",
                                              fc=col, ec="none"))
        axb.text(1.00, yc + 0.04, badge, fontsize=8.1, fontweight="bold", color="white", ha="center", va="center")
        axb.text(1.98, yc + 0.18, heading, fontsize=9.2, fontweight="bold", color="#0F172A", va="center")
        axb.text(1.98, yc - 0.14, desc, fontsize=8.0, color="#334155", va="center")

    fig.suptitle(
        "What Both AIs Proved Across All 4 Sprints: Real Superpowers & Honest Limits",
        fontsize=12.6, fontweight="bold", y=0.985, color="#0F172A",
    )
    plt.subplots_adjust(top=0.87, bottom=0.11, left=0.14, right=0.985)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifact_dir", type=str, default="")
    args = p.parse_args()

    os.makedirs(_FIG_DIR, exist_ok=True)
    f1 = os.path.join(_FIG_DIR, "round3_eli5_intuition.png")
    f2 = os.path.join(_FIG_DIR, "round3_eli5_results.png")
    plot_eli5_intuition(f1)
    plot_eli5_results(f2)

    if args.artifact_dir:
        os.makedirs(args.artifact_dir, exist_ok=True)
        for fp in (f1, f2):
            dst = os.path.join(args.artifact_dir, os.path.basename(fp))
            shutil.copy2(fp, dst)
            print(f"Mirrored -> {dst}")


if __name__ == "__main__":
    main()
