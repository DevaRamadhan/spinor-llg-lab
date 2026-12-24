"""
Publication-grade plotting for Round 2 experiments (#1 SVD Spectroscopy & f0_frozen,
#3 Stiffness Curriculum Before/After Crystallization, #2 Raw Byte-Level LM Showdown).
"""

from __future__ import annotations
import glob
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"
os.makedirs(ART_DIR, exist_ok=True)


def plot_svd_and_analytic():
    spec = json.load(open("/home/antigravity/spinor-lab/results/exp3_svd/spectroscopy.json"))
    f0_pure = json.load(open("/home/antigravity/spinor-lab/results/exp3_4/analytic_f0_pure_s42.json"))
    ov_full = json.load(open("/home/antigravity/spinor-lab/results/exp1/su2_overdamped_ewald_s42.json"))

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=160)

    # Panel (a): Emergent 1D D_1-parity spatial eigenmodes discovered by SGD on SU(2)-Overdamped
    ax = axes[0]
    taps = np.array([-2, -1, 0, +1, +2])
    modes = spec["models"]["su2_overdamped_ewald"]["stencil"]["modes"]
    cols = ["#1F77B4", "#2CA02C", "#D62728"]
    names = [
        f"Mode 0 ({modes[0]['var_pct']:.1f}% var, {modes[0]['even_pct']:.0f}% even)\n1D J₁–J₂ Frustrated Star",
        f"Mode 1 ({modes[1]['var_pct']:.1f}% var, {modes[1]['even_pct']:.0f}% even)\n2-Hop Symmetric Bridge",
        f"Mode 2 ({modes[2]['var_pct']:.1f}% var, {modes[2]['odd_pct']:.0f}% odd)\nAntisymmetric ∂/∂x",
    ]
    for i, (m, c, nm) in enumerate(zip(modes, cols, names)):
        ax.plot(taps, m["vec"], marker="o", linewidth=2.4, markersize=7, color=c, label=nm)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(taps)
    ax.set_xticklabels(["t−2", "t−1", "t", "t+1", "t+2"])
    ax.set_ylabel("Right Singular Vector Weight")
    ax.set_ylim(-0.65, 0.95)
    ax.set_title("(a) SVD X-Ray: Emergent D₁-Parity Propagators")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True)

    # Panel (b): Zero-shot full-core SVD compression curve
    ax2 = axes[1]
    styles = {
        "su2_overdamped_ewald": ("SU(2)-Overdamped (r/d=0.29)", "#2CA02C", "-", "D"),
        "su2_sympllg_ewald": ("SU(2)-SympLLG (r/d=0.34)", "#1F77B4", "-", "o"),
        "looped_tf_fixpt": ("Looped-TF+FixPt (r/d=0.47)", "#555555", "--", "s"),
        "su2_sympllg_buried": ("SU(2)-Buried MLP (40% MLP)", "#D62728", "-.", "x"),
    }
    for k, (lb, col, ls, mk) in styles.items():
        pts = spec["svd_surgery"][k]
        xs = [int(p["keep_frac"] * 100) for p in pts]
        ys = [p["ood_node"] for p in pts]
        ax2.plot(xs, ys, label=lb, color=col, linestyle=ls, marker=mk, lw=2.2, markersize=6)
    ax2.invert_xaxis()
    ax2.set_xlabel("Retained Core Weight Budget (% via Zero-Shot SVD)")
    ax2.set_ylabel("OOD (7–10 ops) All-Node Accuracy (%)")
    ax2.set_ylim(25, 90)
    ax2.set_title("(b) Zero-Shot SVD Strip-Out Resilience")
    ax2.legend(fontsize=7.5, loc="lower left", frameon=True)

    # Panel (c): Learned Ewald vs Zero-Param Analytical f0_frozen
    ax3 = axes[2]
    metrics = ["Step 300\nOOD Nodes", "ID Root\n(K=6)", "OOD Nodes\n(K=6)", "OOD Nodes\n(K=16)", "OOD Root\n(Best K)"]
    h300_ov = [h for h in ov_full["history"] if h["step"] == 300][0]["ood_node_acc"]
    h300_f0 = [h for h in f0_pure["history"] if h["step"] == 300][0]["ood_node_acc"]
    v_full = [h300_ov, ov_full["val_id_k6"], ov_full["k_sweep"]["6"]["ood_node_acc"], ov_full["k_sweep"]["16"]["ood_node_acc"], ov_full["ood_best_acc"]]
    v_f0 = [h300_f0, f0_pure["val_id_k6"], f0_pure["ood_node_k6"], f0_pure["ood_node_k16"], f0_pure["ood_root_best"]]
    x = np.arange(len(metrics))
    w = 0.35
    b1 = ax3.bar(x - w / 2, v_full, w, label="Full Learned Ewald (101.6K)", color="#4C78A8")
    b2 = ax3.bar(x + w / 2, v_f0, w, label="0-Param Analytic f0_frozen (101.1K)", color="#2CA02C")
    ax3.set_xticks(x)
    ax3.set_xticklabels(metrics, fontsize=7.8)
    ax3.set_ylabel("Accuracy (%)")
    ax3.set_ylim(0, 108)
    ax3.set_title("(c) Stripping Learned Propagators → Analytic f0")
    ax3.legend(fontsize=7.5, loc="upper right", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8)

    plt.tight_layout()
    out = os.path.join(ART_DIR, "exp3_svd_and_analytic.png")
    plt.savefig(out, dpi=160)
    plt.close()
    print("Saved", out)


def plot_curriculum():
    d = "/home/antigravity/spinor-lab/results/exp3_4"
    ov = json.load(open("/home/antigravity/spinor-lab/results/exp1/su2_overdamped_ewald_s42.json"))
    items = [
        ("Var A-After\n(Hard AFTER\nCryst.)", json.load(open(f"{d}/varA_after_s42.json"))),
        ("Var B\n(Sprinkled\nBefore)", json.load(open(f"{d}/varB_sprinkled_s42.json"))),
        ("Control\n(Uniform 1–5,\nNo Cryst.)", {
            "val_id_k6": ov["val_id_k6"], "val_id_k8": ov["k_sweep"]["8"]["id_acc"],
            "ood_node_k6": ov["k_sweep"]["6"]["ood_node_acc"], "ood_node_k16": ov["k_sweep"]["16"]["ood_node_acc"],
            "ood_root_best": ov["ood_best_acc"], "d10_node_k6": ov["k_sweep"]["6"]["d10_node_acc"],
            "k_sweep": ov["k_sweep"],
        }),
        ("Var A-Before\n(Easy→Hard\nBEFORE Cryst.)", json.load(open(f"{d}/varA_before_s42.json"))),
        ("Var C\n(Hard 4–5\nfrom Step 0)", json.load(open(f"{d}/varC_hard_only_s42.json"))),
        ("Analytic f0*\n(0-Param Phys.\n+ Uniform 1–5)", json.load(open(f"{d}/analytic_f0_pure_s42.json"))),
    ]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.2), dpi=160)

    ax = axes[0]
    x = np.arange(len(items))
    w = 0.21
    b1 = ax.bar(x - 1.5 * w, [r["val_id_k6"] for _, r in items], w, label="ID Root (K=6)", color="#4C78A8")
    b2 = ax.bar(x - 0.5 * w, [r["ood_node_k6"] for _, r in items], w, label="OOD Nodes (K=6)", color="#F58518")
    b3 = ax.bar(x + 0.5 * w, [r["ood_node_k16"] for _, r in items], w, label="OOD Nodes (K=16)", color="#2CA02C")
    b4 = ax.bar(x + 1.5 * w, [r["ood_root_best"] for _, r in items], w, label="OOD Root (Best K)", color="#72B7B2")
    ax.set_xticks(x)
    ax.set_xticklabels([nm for nm, _ in items], fontsize=7.8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("(a) Curriculum Before vs. After Crystallization (~101K SU(2)-Overdamped)")
    ax.legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.0)

    ax2 = axes[1]
    ks = [4, 6, 8, 10, 12, 16]
    pal = [
        ("#D62728", "--", "x"),
        ("#9467BD", "-.", "^"),
        ("#555555", ":", "s"),
        ("#1F77B4", "-", "o"),
        ("#F58518", "-", "D"),
        ("#2CA02C", "-", "*"),
    ]
    for (nm, r), (col, ls, mk) in zip(items, pal):
        ys = [r["k_sweep"][str(k)]["ood_node_acc"] for k in ks]
        ax2.plot(ks, ys, label=nm.replace("\n", " "), color=col, linestyle=ls, marker=mk, lw=2.2, markersize=6)
    ax2.axvline(6, color="gray", linestyle="--", lw=1)
    ax2.text(6.18, 86.2, "Train K=6", fontsize=8, color="gray")
    ax2.set_xlabel("Test-Time Recurrent Ticks K")
    ax2.set_ylabel("OOD (7–10 ops) All-Node Accuracy (%)")
    ax2.set_title("(b) Depth Extrapolation: Crystallizing Early Locks Short-Range UV")
    ax2.set_xticks(ks)
    ax2.set_ylim(58, 88)
    ax2.legend(fontsize=7.3, loc="lower left", frameon=True)

    plt.tight_layout()
    out = os.path.join(ART_DIR, "exp4_stiffness_curriculum.png")
    plt.savefig(out, dpi=160)
    plt.close()
    print("Saved", out)


def plot_byte_lm():
    d = "/home/antigravity/spinor-lab/results/exp5_lm"
    order = [
        ("byte_gpt", "Byte-GPT\n(RoPE, O(T²))"),
        ("byte_su2_ewald", "SU(2)+Ewald\n(Pure Neural)"),
        ("byte_su2_hybrid", "SU(2)+Hybrid*\n(Pure Neural)"),
        ("byte_carbonbrain", "CarbonBrain\n(Ewald+Hash+Copy)"),
        ("byte_su2_hybrid_hash", "SU(2)+Hybrid*\n+Cold Hash"),
    ]
    rows = [(lbl, json.load(open(f"{d}/{k}_s42.json"))) for k, lbl in order if os.path.exists(f"{d}/{k}_s42.json")]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=160)

    # Panel (a): Held-out Bits-Per-Byte at 1x, 2x, 4x context (LOWER IS BETTER!)
    ax = axes[0]
    x = np.arange(len(rows))
    w = 0.25
    b1 = ax.bar(x - w, [r["bpb_1x_64"] for _, r in rows], w, label="1× Context (64 B, ID)", color="#4C78A8")
    b2 = ax.bar(x, [r["bpb_2x_128"] for _, r in rows], w, label="2× Context (128 B, OOD)", color="#F58518")
    b3 = ax.bar(x + w, [r["bpb_4x_256"] for _, r in rows], w, label="4× Context (256 B, OOD)", color="#E45756")
    ax.set_xticks(x)
    ax.set_xticklabels([lb for lb, _ in rows], fontsize=7.6)
    ax.set_ylabel("Held-Out Bits-Per-Byte (BPB — Lower is Better)")
    ax.set_ylim(0, 4.75)
    ax.set_title("(a) Raw Byte-Level TinyShakespeare (~160K Neural)")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}", ha="center", va="bottom", fontsize=6.3)

    # Panel (b): Extrapolation Stability Curve (1x -> 2x -> 4x BPB)
    ax2 = axes[1]
    ctx = [64, 128, 256]
    pal = [
        ("#222222", "--", "o"),
        ("#4C78A8", "-", "s"),
        ("#2CA02C", "-", "D"),
        ("#F58518", "-.", "^"),
        ("#9467BD", "-", "*"),
    ]
    for (lb, r), (col, ls, mk) in zip(rows, pal):
        ys = [r["bpb_1x_64"], r["bpb_2x_128"], r["bpb_4x_256"]]
        ax2.plot(ctx, ys, label=lb.replace("\n", " "), color=col, linestyle=ls, marker=mk, lw=2.3, markersize=6.5)
    ax2.axvline(64, color="gray", linestyle=":", lw=1)
    ax2.set_xticks(ctx)
    ax2.set_xticklabels(["64 B\n(1× Train)", "128 B\n(2× OOD)", "256 B\n(4× OOD)"])
    ax2.set_ylabel("Held-Out BPB (Lower is Better)")
    ax2.set_ylim(2.15, 4.35)
    ax2.set_title("(b) Zero-Shot Length Extrapolation (RoPE Blowup vs O(1) Spinor)")
    ax2.legend(fontsize=7.4, loc="upper left", frameon=True)

    # Panel (c): English Byte-Level SVD Spectroscopy (Mode 0 of causal 4-tap stencil)
    ax3 = axes[2]
    taps = np.array([-3, -2, -1, 0])
    svd_items = [
        ("byte_su2_ewald", "SU(2)+Ewald (Pure)", "#4C78A8", "o"),
        ("byte_su2_hybrid", "SU(2)+Hybrid* (Pure)", "#2CA02C", "D"),
        ("byte_carbonbrain", "CarbonBrain (3-Tier)", "#F58518", "^"),
    ]
    for k, lb, col, mk in svd_items:
        fp = f"{d}/{k}_s42.json"
        if not os.path.exists(fp):
            continue
        r = json.load(open(fp))
        m0 = r["english_svd"]["modes"][0]
        ax3.plot(taps, m0["vec_t_minus_3_to_0"], marker=mk, lw=2.3, markersize=7, color=col,
                 label=f"{lb} (Mode 0: {m0['var_pct']:.1f}% var)")
    ax3.axhline(0.0, color="black", lw=0.9)
    ax3.set_xticks(taps)
    ax3.set_xticklabels(["t−3", "t−2", "t−1", "t"])
    ax3.set_ylabel("Mode 0 Singular Vector Weight")
    ax3.set_ylim(-0.35, 1.15)
    ax3.set_title("(c) English Byte SVD: Emergent δ(t−1) Shift Operator")
    ax3.legend(fontsize=7.5, loc="upper left", frameon=True)

    plt.tight_layout()
    out = os.path.join(ART_DIR, "exp5_byte_lm_showdown.png")
    plt.savefig(out, dpi=160)
    plt.close()
    print("Saved", out)


if __name__ == "__main__":
    plot_svd_and_analytic()
    plot_curriculum()
    plot_byte_lm()
