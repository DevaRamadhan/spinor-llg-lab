"""
Publication-grade plotting and summary table generator for Track 1 experiments.
Generates crisp figures saved into the artifacts directory.
"""

from __future__ import annotations
import glob
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_json_dir(d: str):
    out = []
    for fn in sorted(glob.glob(os.path.join(d, "*.json"))):
        with open(fn) as f:
            out.append(json.load(f))
    return out


def plot_exp1(exp1_dir: str, out_dir: str):
    rows = load_json_dir(exp1_dir)
    if not rows:
        print("No exp1 results found in", exp1_dir)
        return

    os.makedirs(out_dir, exist_ok=True)
    # Canonical ordering
    order = [
        "looped_tf",
        "looped_tf_fixpt",
        "su2_local_llg",
        "su2_sympllg_buried",
        "su2_sympllg_nofixpt",
        "su2_sympllg_gauge",
        "su2_sympllg_ewald_muon",
        "su2_sympllg_ewald",
        "su2_overdamped_ewald",
        "su2_gated_llg",
    ]
    labels = {
        "looped_tf": "Looped-TF\n(RoPE)",
        "looped_tf_fixpt": "Looped-TF\n+FixPt",
        "su2_local_llg": "SU(2)-Local\n(ℓ→0)",
        "su2_sympllg_buried": "SU(2)-LLG\nBuried MLP",
        "su2_sympllg_nofixpt": "SU(2)-LLG\nNo FixPt",
        "su2_sympllg_gauge": "SU(2)-LLG\n+SU(2)Gauge",
        "su2_sympllg_ewald_muon": "SU(2)-LLG\n+Muon",
        "su2_sympllg_ewald": "SU(2)-LLG\n+Ewald",
        "su2_overdamped_ewald": "SU(2)-Overd.\n(γ=0)+Ewald",
        "su2_gated_llg": "SU(2)-Gated*\nLLG+Ewald",
    }
    by_name = {r["model"]: r for r in rows}
    ordered = [by_name[k] for k in order if k in by_name]
    for r in rows:
        if r["model"] not in order:
            ordered.append(r)

    # --- Figure 1: Hierarchical EVAL mod 5 Accuracy & Depth Extrapolation ---
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8), dpi=150)

    ax = axes[0]
    x = np.arange(len(ordered))
    w = 0.21
    id_vals = [r["val_id_k6"] for r in ordered]
    ood_nd_vals = [r["k_sweep"]["6"].get("ood_node_acc", r["ood_k6"]) for r in ordered]
    d10_nd_vals = [r["k_sweep"]["6"].get("d10_node_acc", r["d10_k6"]) for r in ordered]
    ood_rt_vals = [r["ood_best_acc"] for r in ordered]

    b1 = ax.bar(x - 1.5 * w, id_vals, w, label="Val ID Root (1–5 ops)", color="#4C78A8")
    b2 = ax.bar(x - 0.5 * w, ood_nd_vals, w, label="OOD All-Nodes (7–10 ops)", color="#F58518")
    b3 = ax.bar(x + 0.5 * w, d10_nd_vals, w, label="Depth-10 All-Nodes", color="#E45756")
    b4 = ax.bar(x + 1.5 * w, ood_rt_vals, w, label="OOD Root (best K)", color="#72B7B2")
    ax.axhline(20.0, color="gray", linestyle="--", linewidth=1, label="Random Chance (20%)")
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(r["model"], r["model"]) for r in ordered], fontsize=7.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("(a) Hierarchical EVAL mod 5 (~101K Params Parity)")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            if h >= 22:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=5.8)

    # Panel (b): K-tick depth extrapolation curve on OOD (7-10 ops) All-Nodes
    ax2 = axes[1]
    ks = [4, 6, 8, 10, 12, 16]
    palette = {
        "looped_tf": ("#222222", "--", "o"),
        "looped_tf_fixpt": ("#777777", ":", "s"),
        "su2_local_llg": ("#9D755D", ":", "v"),
        "su2_sympllg_buried": ("#BAB0AC", "-.", "x"),
        "su2_sympllg_nofixpt": ("#E45756", "-.", "^"),
        "su2_sympllg_gauge": ("#F58518", "--", "*"),
        "su2_sympllg_ewald_muon": ("#B279A2", "-", "P"),
        "su2_sympllg_ewald": ("#4C78A8", "-", "o"),
        "su2_overdamped_ewald": ("#54A24B", "-", "D"),
        "su2_gated_llg": ("#D62728", "-", "H"),
    }
    for r in ordered:
        m = r["model"]
        if m not in palette:
            continue
        col, ls, mk = palette[m]
        ys = [r["k_sweep"][str(k)].get("ood_node_acc", r["k_sweep"][str(k)]["ood_acc"]) for k in ks]
        ax2.plot(ks, ys, label=labels[m].replace("\n", " "), color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5)
    ax2.axvline(6, color="gray", linestyle="--", linewidth=1, alpha=0.8)
    ax2.text(6.2, 26, "Train K=6", fontsize=8, color="gray")
    ax2.set_xlabel("Recurrent Ticks K (Test-Time Extrapolation)")
    ax2.set_ylabel("OOD (7–10 ops) All-Node Accuracy (%)")
    ax2.set_title("(b) Depth Extrapolation: Contracting Attractor vs Drift/Blowup")
    ax2.set_xticks(ks)
    ax2.set_ylim(20, 95)
    ax2.legend(fontsize=7.2, loc="lower right", ncol=2)

    plt.tight_layout()
    p1 = os.path.join(out_dir, "exp1_eval_mod5.png")
    plt.savefig(p1, dpi=150)
    plt.close()
    print("Saved", p1)

    # --- Figure 2: Dynamical Stability, Outliers, Linear Probe R^2 ---
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=150)
    names_1l = [labels.get(r["model"], r["model"]).replace("\n", " ") for r in ordered]
    lyaps = [r["lyap_lambda"] for r in ordered]
    s_acts = [r["s_act"] for r in ordered]
    r2s = [r["linear_probe_r2"] for r in ordered]

    cols_lyap = ["#2CA02C" if v < 0 else "#D62728" for v in lyaps]
    bars0 = axes[0].bar(x, lyaps, color=cols_lyap)
    axes[0].axhline(0.0, color="black", linewidth=1.2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names_1l, fontsize=7.5, rotation=32, ha="right")
    axes[0].set_ylabel("Lyapunov Exponent λ_L")
    axes[0].set_ylim(min(lyaps) - 0.05, max(0.04, max(lyaps) + 0.03))
    axes[0].set_title("(a) Attractor Stability (λ_L < 0 = Contracting)")
    for b, v in zip(bars0, lyaps):
        va = "top" if v < 0 else "bottom"
        off = -0.008 if v < 0 else 0.005
        axes[0].text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=6.5)

    cols_s = ["#D62728" if v > 3.0 else "#4C78A8" for v in s_acts]
    bars1 = axes[1].bar(x, s_acts, color=cols_s)
    axes[1].axhline(np.sqrt(3.0), color="#2CA02C", linestyle="--", linewidth=1, label="S² Bound √3 ≈ 1.732")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names_1l, fontsize=7.5, rotation=32, ha="right")
    axes[1].set_ylabel("Outlier Ratio S_act = max(|x|) / RMS(x)")
    axes[1].set_ylim(0, max(s_acts) * 1.15)
    axes[1].set_title("(b) Activation Outliers (Lower = Cleaner Quant)")
    axes[1].legend(fontsize=7.5, loc="upper right")
    for b, v in zip(bars1, s_acts):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)

    bars2 = axes[2].bar(x, r2s, color="#F58518")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names_1l, fontsize=7.5, rotation=32, ha="right")
    axes[2].set_ylabel("Linear Probe R² (All OOD Nodes)")
    axes[2].set_ylim(0, max(r2s) * 1.18)
    axes[2].set_title("(c) Top-Manifold Linear Readout R² (Unburied)")
    for b, v in zip(bars2, r2s):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)

    plt.tight_layout()
    p2 = os.path.join(out_dir, "exp1_physics_audit.png")
    plt.savefig(p2, dpi=150)
    plt.close()
    print("Saved", p2)


def plot_exp2(exp2_dir: str, out_dir: str):
    rows = load_json_dir(exp2_dir)
    if not rows:
        print("No exp2 results found in", exp2_dir)
        return
    os.makedirs(out_dir, exist_ok=True)

    s3_rows = [r for r in rows if r["task"] == "s3"]
    rec_rows = [r for r in rows if r["task"] == "recall"]

    model_order = ["looped_tf", "su2_ewald", "su2_gauge", "su2_delta", "su2_hybrid"]
    mlabel = {
        "looped_tf": "Looped-TF\n(RoPE, O(T²))",
        "su2_ewald": "SU(2)+Ewald\n(Abelian)",
        "su2_gauge": "SU(2)+Gauge*\n(Non-Abelian)",
        "su2_delta": "SU(2)+Delta*\n(Polariz.)",
        "su2_hybrid": "SU(2)+Hybrid*\n(Gauge+Delta)",
    }

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.4), dpi=150)

    def fmt_acc(h):
        return f"{h:.2f}" if (99.9 < h < 100.0) else f"{h:.1f}"

    if s3_rows:
        s3_map = {r["model"]: r for r in s3_rows}
        s3_ord = [s3_map[m] for m in model_order if m in s3_map]
        x = np.arange(len(s3_ord))
        w = 0.25
        b1 = axes[0].bar(x - w, [r["acc_1x_all"] for r in s3_ord], w, label="1x (L=16, ID)", color="#4C78A8")
        b2 = axes[0].bar(x, [r["acc_2x_all"] for r in s3_ord], w, label="2x (L=32, OOD)", color="#F58518")
        b3 = axes[0].bar(x + w, [r["acc_4x_all"] for r in s3_ord], w, label="4x (L=64, OOD)", color="#E45756")
        axes[0].axhline(100.0 / 6.0, color="gray", linestyle="--", linewidth=1, label="Random (16.7%)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([mlabel.get(r["model"], r["model"]) for r in s3_ord], fontsize=8.2)
        axes[0].set_ylabel("All-Position Accuracy (%)")
        axes[0].set_ylim(0, 122)
        axes[0].set_title("(a) Task 2A: Non-Abelian S₃ Word Problem (~45K Params)")
        axes[0].legend(fontsize=8, loc="upper left", ncol=2, frameon=True)
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.2, fmt_acc(h), ha="center", va="bottom", fontsize=6.5)

    if rec_rows:
        r_map = {r["model"]: r for r in rec_rows}
        r_ord = [r_map[m] for m in model_order if m in r_map]
        x = np.arange(len(r_ord))
        w = 0.25
        b1 = axes[1].bar(x - w, [r["acc_1x"] for r in r_ord], w, label="ID Gap (6–18)", color="#4C78A8")
        b2 = axes[1].bar(x, [r["acc_2x"] for r in r_ord], w, label="2x OOD Gap (32–48)", color="#F58518")
        b3 = axes[1].bar(x + w, [r["acc_4x"] for r in r_ord], w, label="4x OOD Gap (64–96)", color="#E45756")
        axes[1].axhline(12.5, color="gray", linestyle="--", linewidth=1, label="Random (12.5%)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([mlabel.get(r["model"], r["model"]) for r in r_ord], fontsize=8.2)
        axes[1].set_ylabel("4-Query Recall Accuracy (%)")
        axes[1].set_ylim(0, 122)
        axes[1].set_title("(b) Task 2B: Long-Range 4-Query MQAR (~45K Params)")
        axes[1].legend(fontsize=8, loc="upper center", ncol=2, frameon=True)
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.2, fmt_acc(h), ha="center", va="bottom", fontsize=6.5)

    plt.tight_layout()
    p3 = os.path.join(out_dir, "exp2_longrange_upgrades.png")
    plt.savefig(p3, dpi=150)
    plt.close()
    print("Saved", p3)


if __name__ == "__main__":
    art_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"
    plot_exp1("/home/antigravity/spinor-lab/results/exp1", art_dir)
    plot_exp2("/home/antigravity/spinor-lab/results/exp2", art_dir)
