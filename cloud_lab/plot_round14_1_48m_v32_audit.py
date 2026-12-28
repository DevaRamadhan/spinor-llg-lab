"""Generate 6-panel publication-grade synthesis figure for the Round 14.1 Spinor-48M v3.2 Colab Audit."""

from __future__ import annotations
import json
import os
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = "/home/antigravity/DevaRamadhan/spinor-llg-lab"
_AUDIT_DIR = os.path.join(_REPO, "cloud_lab", "results", "round14_48m_v32_audit")
_SCRATCH = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/round14_48m_v32"
_ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"


def parse_train_log(log_path: str):
    steps, ces, lyps = [], [], []
    pat = re.compile(r"\[S1\] step\s+(\d+)/13500 .*? ce=([0-9.]+) .*? ly_p=([+\-0-9.]+)")
    seen = {}
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            m = pat.search(line)
            if m:
                st = int(m.group(1))
                seen[st] = (float(m.group(2)), float(m.group(3)))
    for st in sorted(seen.keys()):
        if st >= 250:  # skip step 1 initial spike (8.85) for clear scale
            steps.append(st)
            ces.append(seen[st][0])
            lyps.append(seen[st][1])
    return np.array(steps), np.array(ces), np.array(lyps)


def main():
    with open(os.path.join(_AUDIT_DIR, "audit_round14_48m_v32_colab.json"), "r", encoding="utf-8") as f:
        aud = json.load(f)
    with open(os.path.join(_AUDIT_DIR, "round14_48m_v32_summary.json"), "r", encoding="utf-8") as f:
        col = json.load(f)
    with open(os.path.join(_REPO, "cloud_lab", "results", "round11_48m_v3_audit", "phase11_2_48m_v3_cpu_audit.json"), "r", encoding="utf-8") as f:
        r11 = json.load(f)

    steps, ces, lyps = parse_train_log(os.path.join(_SCRATCH, "train_colab.log"))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=160)
    fig.suptitle(
        "Round 14.1 Independent Pure-CPU Hostile Audit — Spinor-48M v3.2 (48.12M Params, 442.4M Tokens, L4 Colab)\n"
        "strict=True Reload (92.11 MB, 0 NaN) • O(1) Streaming Parity 8.6e-6 • Per-Channel Dual-D4 Fixes 1/5 -> 0/5 ALL GREEN (+0.0030 bpb)!",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Stage-1 Training Loss + Live Perturbed Lyapunov Trajectory
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax2 = ax.twinx()
    ax2.grid(False)
    l1 = ax.plot(steps, ces, color="#1d4ed8", lw=2.2, label="Train CE Loss")
    l2 = ax2.plot(steps, lyps, color="#059669", lw=1.4, alpha=0.82, ls="--", label="Live Perturbed λ_s0")
    ax2.axhline(0.0, color="#dc2626", lw=1.0, ls=":", alpha=0.7)
    for xv, yv, lbl, col_v in [
        (2000, 4.92, "Resume\n(0-spike)", "#7c3aed"),
        (6750, 4.92, "K=1→2", "#d97706"),
        (8775, 4.25, "T=512\n→1024", "#0284c7"),
        (10800, 3.65, "WSD\nQuench", "#dc2626"),
    ]:
        ax.axvline(xv, color=col_v, lw=1.1, ls=":", alpha=0.85)
        ax.text(xv + 140, yv, lbl, fontsize=7.6, color=col_v, fontweight="bold")
    ax.set_title("A. Stage-1 Trajectory (442.4M Tok, 5.14h L4 Resume)")
    ax.set_xlabel("Optimizer Step (32,768 tok/step)")
    ax.set_ylabel("Cross-Entropy Loss", color="#1d4ed8")
    ax2.set_ylabel("Live Geodesic λ (perturbed s0)", color="#059669")
    ax.set_ylim(1.82, 5.5)
    ax2.set_ylim(-0.095, 0.025)
    ax.annotate("Quench: 2.29 → 2.01", xy=(13450, 2.01), xytext=(6900, 2.02),
                arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3), fontsize=8.0, fontweight="bold", color="#1d4ed8",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#93c5fd", alpha=0.92))
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8.0, framealpha=0.9)

    # ------------------------------------------------------------------
    # Panel B: Apples-to-Apples Frozen 4-Domain Pure-CPU BPB Leap (v3 vs v3.2)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    doms = ["WikiR6\n(Base)", "STEM\n(Base)", "Code\n(Base)", "Math\n(Base)", "WikiR6\n(Agent)"]
    v3_vals = [
        r11["multidomain_bpb_quant_base"]["FP32_K1"]["wiki_r6_a2a"],
        r11["multidomain_bpb_quant_base"]["FP32_K1"]["english_stem"],
        r11["multidomain_bpb_quant_base"]["FP32_K1"]["python_code"],
        r11["multidomain_bpb_quant_base"]["FP32_K1"]["symbolic_math"],
        r11["wiki_r6_exp23a_by_ktop"]["agent"]["K1"]["bpb"],
    ]
    v32_vals = [
        aud["frozen_4domain_bpb_base"]["K1"]["wiki_r6"]["bpb"],
        aud["frozen_4domain_bpb_base"]["K1"]["stem"]["bpb"],
        aud["frozen_4domain_bpb_base"]["K1"]["code"]["bpb"],
        aud["frozen_4domain_bpb_base"]["K1"]["math"]["bpb"],
        aud["frozen_4domain_bpb_agent"]["K1"]["wiki_r6"]["bpb"],
    ]
    x = np.arange(len(doms))
    w = 0.37
    ax.bar(x - w / 2, v3_vals, w, color="#94a3b8", edgecolor="#334155", label="Old 48M v3 (R11, 265M tok)")
    ax.bar(x + w / 2, v32_vals, w, color="#2563eb", edgecolor="#1e3a8a", label="New 48M v3.2 (R14.1, 442M tok)")
    for i in range(len(doms)):
        d = v32_vals[i] - v3_vals[i]
        y_off = 0.08 if i == 2 else 0.03
        ax.text(x[i] + w / 2 + (0.04 if i == 2 else 0.0), v32_vals[i] + y_off, f"{v32_vals[i]:.3f}\n({d:+.3f})",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1e40af")
        ax.text(x[i] - w / 2 - (0.03 if i == 2 else 0.0), v3_vals[i] + 0.03, f"{v3_vals[i]:.3f}",
                ha="center", va="bottom", fontsize=7.3, color="#475569")
    ax.set_xticks(x)
    ax.set_xticklabels(doms)
    ax.set_ylabel("Bits-per-Byte (BPB, lower is better)")
    ax.set_ylim(0, 1.98)
    ax.set_title("B. Apples-to-Apples Pure-CPU BPB Leap (v3 → v3.2)")
    ax.legend(loc="upper left", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel C: 4-Domain True Geodesic (S^2)^H Dual-Lyapunov
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    ldoms = ["Wiki4", "STEM", "Math", "Code"]
    dkeys = ["wiki_4blk", "stem", "math", "python_code"]
    bfix = [aud["physics_base"]["lyap_eps005_by_domain"][k]["fixed_s0"] for k in dkeys]
    bprt = [aud["physics_base"]["lyap_eps005_by_domain"][k]["perturbed_s0"] for k in dkeys]
    afix = [aud["physics_agent"]["lyap_eps005_by_domain"][k]["fixed_s0"] for k in dkeys]
    aprt = [aud["physics_agent"]["lyap_eps005_by_domain"][k]["perturbed_s0"] for k in dkeys]
    x = np.arange(len(ldoms))
    w = 0.19
    ax.bar(x - 1.5 * w, bfix, w, color="#0ea5e9", label="Base fixed_s0")
    ax.bar(x - 0.5 * w, bprt, w, color="#0284c7", hatch="//", edgecolor="white", label="Base pert_s0 (ε=0.05)")
    ax.bar(x + 0.5 * w, afix, w, color="#10b981", label="Agent fixed_s0")
    ax.bar(x + 1.5 * w, aprt, w, color="#047857", hatch="//", edgecolor="white", label="Agent pert_s0 (ε=0.05)")
    ax.axhline(0.0, color="#dc2626", lw=1.6, ls="-")
    ax.axhline(+0.0262, color="#ef4444", lw=1.2, ls="--", label="Old 48M v3 Agent (+0.026 EXPANSIVE)")
    ax.fill_between([-0.6, 3.6], 0.0, 0.06, color="#fee2e2", alpha=0.45)
    ax.text(1.5, 0.036, "UNSTABLE ZONE (λ > 0)", ha="center", fontsize=8.0, color="#b91c1c", fontweight="bold")
    for i in range(len(ldoms)):
        ax.text(x[i] - 0.5 * w, bprt[i] - 0.008, f"{bprt[i]:.3f}", ha="center", va="top", fontsize=7.0, color="#0369a1", fontweight="bold")
        ax.text(x[i] + 1.5 * w, aprt[i] - 0.008, f"{aprt[i]:.3f}", ha="center", va="top", fontsize=7.0, color="#065f46", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ldoms)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(-0.27, 0.06)
    ax.set_ylabel("True Geodesic (S²)ᴴ λ / layer (negative = contractive)")
    ax.set_title("C. Pure-CPU 4-Domain Geodesic Contraction (8/8 < 0!)")
    ax.legend(loc="lower left", fontsize=7.4, ncol=2)

    # ------------------------------------------------------------------
    # Panel D: Forensic Real-Weight Quantization Showdown (Root Cause of 1/5 Flag!)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    qa = aud["quantization_forensic_showdown"]["arms"]
    aq = aud["agent_quant_pt_vs_pc"]
    qlabels = [
        "Base\nD4 PT\n23.16 MB",
        "Base\nD4 PC\n23.23 MB",
        "Base\nPC+DH32\n23.23 MB",
        "Base\nE8 2.25b\n13.53 MB",
        "Agent\nD4 PT\n23.16 MB",
        "Agent\nD4 PC\n23.23 MB",
    ]
    qdeltas = [
        qa["dual_d4_pt"]["delta_wiki"],
        qa["dual_d4_pc"]["delta_wiki"],
        qa["dual_d4_pc_dh32"]["delta_wiki"],
        qa["weyl_e8_225_vb"]["delta_wiki"],
        aq["dual_d4_pt"]["delta_wiki"],
        aq["dual_d4_pc"]["delta_wiki"],
    ]
    qsnrs = [
        f"{qa['dual_d4_pt']['mean_snr_db']:.1f} dB",
        f"{qa['dual_d4_pc']['mean_snr_db']:.1f} dB",
        f"{qa['dual_d4_pc_dh32']['mean_snr_db']:.1f} dB",
        f"{qa['weyl_e8_225_vb']['mean_snr_db']:.1f} dB",
        "FAIL",
        "PASS",
    ]
    qcols = ["#ef4444", "#10b981", "#059669", "#f59e0b", "#ef4444", "#10b981"]
    x = np.arange(len(qlabels))
    ax.bar(x, qdeltas, width=0.56, color=qcols, edgecolor="#1e293b")
    ax.axhline(0.025, color="#dc2626", lw=1.6, ls="--", label="SelfDiag Gate (Δ ≤ 0.025 bpb)")
    for i, (dv, snr) in enumerate(zip(qdeltas, qsnrs)):
        y_pos = 0.029 if i == 5 else dv + 0.004
        ax.text(i, y_pos, f"+{dv:.4f}\n({snr})", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                bbox=(dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85) if i == 5 else None))
    ax.set_xticks(x)
    ax.set_xticklabels(qlabels, fontsize=7.8)
    ax.set_ylim(0, 0.178)
    ax.set_ylabel("Δ WikiR6 BPB vs FP32 (lower = better)")
    ax.set_title("D. Root Cause of 1/5 Flag: Per-Channel Dual-D4 -> 0/5 GREEN!")
    ax.legend(loc="upper right", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel E: Stage-2 Closed-Loop Tool-Agent + Hostile CPU O(1) Streaming
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ev = col["stage2"]["eval_agent"]
    hl = aud["hostile_agent_cpu_live"]
    elabels = [
        "RegB\n1x/2x/4x\n(Colab)",
        "RegA OOV\n1x K2\n(Colab)",
        "RegA OOV\n2x/4x\n(Colab)",
        "CPU O(1)\nOOV 5-Fam\n(10 ep)",
        "CPU O(1)\nWestworld\nNormal",
        "CPU O(1)\nWestworld\nFLIPPED!",
        "CPU O(1)\nPath 2b\nRoute/Span",
    ]
    evals = [
        100.0 * ev["regime_b_id"]["4x"]["K2"]["all_acc"],
        100.0 * ev["regime_a_oov"]["1x"]["K2"]["all_acc"],
        100.0 * ev["regime_a_oov"]["4x"]["K2"]["all_acc"],
        100.0 * hl["oov_5family_10ep_acc"],
        100.0 * hl["westworld_normal_order_acc"],
        100.0 * hl["westworld_hostile_flipped_order_acc"],
        100.0 * hl["path2b_unseen_natural_prose_acc"],
    ]
    ecols = ["#2563eb", "#3b82f6", "#1d4ed8", "#10b981", "#059669", "#047857", "#f59e0b"]
    x = np.arange(len(elabels))
    ax.bar(x, evals, width=0.60, color=ecols, edgecolor="#1e293b")
    ax.bar([6], [100.0], width=0.60, color="none", edgecolor="#d97706", lw=1.6, ls="--", label="Path 2b Search Route (100%)")
    for i, val in enumerate(evals):
        txt = f"{val:.1f}%" if i < 6 else "100% rt\n50% span"
        ax.text(i, val + 2.0, txt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(elabels, fontsize=7.6)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Closed-Loop Exact Accuracy (%)")
    ax.set_title("E. Stage-2 Agent: 4x OOD & Hostile Flipped Westworld = 100%!")
    ax.legend(loc="lower right", fontsize=7.8)

    # ------------------------------------------------------------------
    # Panel F: Learned C3a Layer Physics Spectrum & O(1) Streaming Scorecard
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    bs = aud["physics_base"]["block_param_spectrum"]
    blks = np.arange(4)
    pmed = aud["physics_base"]["purity_medians_b0_b3"]
    zeta = [b["zeta_sp_mean"] for b in bs]
    vskip = [b["v_id_skip_max"] / 2.0 for b in bs]
    hlmax = [b["ewald_hl_min_max"][1] for b in bs]

    ax2f = ax.twinx()
    ax2f.grid(False)
    l_p = ax.plot(blks, pmed, "o-", color="#2563eb", lw=2.2, ms=7, label="Purity Median p_h")
    l_z = ax.plot(blks, zeta, "s--", color="#10b981", lw=2.0, ms=6.5, label="Zeeman ζ_sp")
    l_v = ax.plot(blks, vskip, "^:", color="#7c3aed", lw=1.8, ms=6.5, label="v_id_skip÷2")
    l_h = ax2f.bar(blks, hlmax, width=0.35, color="#f59e0b", alpha=0.28, edgecolor="#d97706", label="Ewald Max HL (tok)")
    for i, h in enumerate(hlmax):
        ax2f.text(i, h + 10, f"{h:.0f}t", ha="center", fontsize=8.0, color="#b45309", fontweight="bold")
    ax.set_xticks(blks)
    ax.set_xticklabels(["Block 0", "Block 1", "Block 2", "Block 3"])
    ax.set_ylim(0, 1.02)
    ax2f.set_ylim(0, 445)
    ax.set_ylabel("Manifold Scalar (Purity / ζ_sp / v_skip÷2)")
    ax2f.set_ylabel("Loxo-Ewald Max Half-Life (tokens)", color="#b45309")
    ax.set_title("F. Learned C3a Physics Spectrum + O(1) Parity Card")

    o1 = aud["o1_streaming_48m_parity"]
    box_txt = (
        f"O(1) CPU Streaming (0 KV Cache):\n"
        f"• K=1: diff={o1['K1']['max_abs_diff']:.2e}, {o1['K1']['state_kb']:.1f} KB, {o1['K1']['cpu_ms_per_tok']} ms/t\n"
        f"• K=2: diff={o1['K2']['max_abs_diff']:.2e}, {o1['K2']['state_kb']:.1f} KB, {o1['K2']['cpu_ms_per_tok']} ms/t\n"
        f"• ||s||-1 = {aud['physics_base']['s2_norm_max_err']:.2e} | S_act = {aud['physics_base']['S_act']:.1f}"
    )
    ax.text(0.03, 0.97, box_txt, transform=ax.transAxes, va="top", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#f8fafc", edgecolor="#64748b", alpha=0.94))
    all_l = l_p + l_z + l_v + [l_h]
    ax.legend(all_l, [l.get_label() for l in all_l], loc="upper left", bbox_to_anchor=(0.01, 0.67), fontsize=7.2, ncol=2, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.0, 1, 0.935])
    out_repo = os.path.join(_AUDIT_DIR, "round14_1_48m_v32_audit.png")
    out_art = os.path.join(_ART_DIR, "round14_1_48m_v32_audit.png")
    fig.savefig(out_repo, dpi=160)
    shutil.copy2(out_repo, out_art)
    print(f"Saved figure -> {out_repo} & {out_art}")


if __name__ == "__main__":
    main()
