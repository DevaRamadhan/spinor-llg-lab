"""
Generate Round 8 Phase 8.0 4-Panel Synthesis Figure:
  Panel A: Exp 21A 4x OOD Non-Markovian math_3tool & Overall Accuracy (v2_base vs v2.1 RG + Asymmetric 8/8/16/16 & 4/8/16/16)
  Panel B: Exp 21A Zero-Shot OOV (1x / 4x / Full-PT-W4) + Live <ERR_EVICTED> -> <CALL_COLD> vs <ERR_EMPTY> Discrimination
  Panel C: Local PC ea8602e SM 8.9 Silicon Pareto (32M & 48M B1x2048 T5E-W4 Throughput vs O(1) State & VRAM vs ALiBi-GPT 32M)
  Panel D: Clean-Room CarbonBrain v4.3 Audit (Exp 21B CPU 8-Regime v4.2 vs v4.3 FP32/4-Bit + ea8602e 1M DDR5 All-3-Class Latency)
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
_ARTIFACT_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d"


def main():
    r21a_path = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round8", "exp21_summary.json")
    r21b_path = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round8", "exp21b_summary.json")
    spd_path = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "phase80_prep", "asym_32m_48m_speed_vram_bench.json")
    cb_gpu_path = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "phase80_prep", "carbonbrain_v43_verified_bench.json")

    with open(r21a_path, "r", encoding="utf-8") as f:
        r21a = json.load(f)["models"]
    with open(r21b_path, "r", encoding="utf-8") as f:
        r21b = json.load(f)
    with open(spd_path, "r", encoding="utf-8") as f:
        spd = json.load(f)
    with open(cb_gpu_path, "r", encoding="utf-8") as f:
        cb_gpu = json.load(f)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "grid.alpha": 0.25,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    m_order = ["v2_base_g16", "v21_rg_g16", "v21_rg_asym_881616", "v21_rg_asym_481616"]
    m_labels = [
        "v2 Base\n(16/16/16/16)\nUniform gamma",
        "v2.1 RG\n(16/16/16/16)\nLog-spaced gamma",
        "v2.1 RG Asym\n(8/8/16/16)\n1.73x speed",
        "v2.1 RG Asym\n(4/8/16/16)\n1.77x speed",
    ]

    # =========================================================================
    # Panel A: Exp 21A 4x OOD Non-Markovian Recovery (v2_base vs v2.1 RG + Asym)
    # =========================================================================
    ax = axes[0, 0]
    x = np.arange(len(m_order))
    w = 0.19
    b_2x_math = [100.0 * r21a[m]["regime_b_2x_fp32"]["nonmarkov_math"] for m in m_order]
    b_4x_all = [100.0 * r21a[m]["regime_b_4x_fp32"]["all_acc"] for m in m_order]
    b_4x_v1 = [100.0 * r21a[m]["regime_b_4x_fp32"]["math_v1_acc"] for m in m_order]
    b_4x_pt4 = [100.0 * r21a[m]["regime_b_4x_t5e_pt_w4"]["all_acc"] for m in m_order]

    bars1 = ax.bar(x - 1.5 * w, b_2x_math, w, label="2x Non-Markovian math_3tool", color="#d62728", edgecolor="#1b2631", linewidth=0.5)
    bars2 = ax.bar(x - 0.5 * w, b_4x_all, w, label="RegB 4x OOD All (FP32)", color="#1f77b4", edgecolor="#1b2631", linewidth=0.5)
    bars3 = ax.bar(x + 0.5 * w, b_4x_v1, w, label="4x math v1 Slot Retention", color="#ff7f0e", edgecolor="#1b2631", linewidth=0.5)
    bars4 = ax.bar(x + 1.5 * w, b_4x_pt4, w, label="RegB 4x OOD (1-Scalar PT-W4)", color="#2ca02c", edgecolor="#1b2631", linewidth=0.5)

    for bars in (bars1, bars2, bars3, bars4):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 1.4, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    # Annotate Block-0 gamma^500 survival cleanly above bars
    for i, m in enumerate(m_order):
        hl0 = r21a[m]["gamma_horizon_by_block"][0]["max_halflife_tok"]
        s500 = 100.0 * r21a[m]["gamma_horizon_by_block"][0]["surv_at_500tok"]
        ax.text(i, 108.0, f"Blk0 HL={hl0:.0f}t\ng^500={s500:.0f}%", ha="center", va="bottom", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#f4f6f7" if i == 0 else "#e8f8f5", edgecolor="#7f8c8d", linewidth=0.6))

    ax.set_ylim(0, 144)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.3)
    ax.set_ylabel("Closed-Loop Episode / Slot Accuracy (%)")
    ax.set_title("A. Exp 21A: 4x OOD Non-Markovian Recovery (RG Multi-Scale gamma + Asym g)")
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper center", fontsize=7.5, framealpha=0.95, ncol=2)

    # =========================================================================
    # Panel B: Zero-Shot OOV + Live <ERR_EVICTED> vs <ERR_EMPTY> Discrimination
    # =========================================================================
    ax = axes[0, 1]
    a_1x = [100.0 * r21a[m]["regime_a_oov_1x_fp32"]["all_acc"] for m in m_order]
    a_4x = [100.0 * r21a[m]["regime_a_oov_4x_fp32"]["all_acc"] for m in m_order]
    a_f4 = [100.0 * r21a[m]["regime_a_oov_1x_full_pt_w4"]["all_acc"] for m in m_order]
    evict_1x = [100.0 * r21a[m]["regime_b_1x_fp32"]["evicted_escalate"] for m in m_order]
    empty_1x = [100.0 * r21a[m]["regime_b_1x_fp32"]["retry_err_empty"] for m in m_order]

    w5 = 0.162
    b1 = ax.bar(x - 2.0 * w5, a_1x, w5, label="RegA Zero-Shot OOV 1x", color="#6c3483", edgecolor="#1b2631", linewidth=0.5)
    b2 = ax.bar(x - 1.0 * w5, a_4x, w5, label="RegA Zero-Shot OOV 4x OOD", color="#a569bd", edgecolor="#1b2631", linewidth=0.5)
    b3 = ax.bar(x + 0.0 * w5, a_f4, w5, label="RegA OOV 1x Full-PT-W4", color="#16a085", edgecolor="#1b2631", linewidth=0.5)
    b4 = ax.bar(x + 1.0 * w5, evict_1x, w5, label="<ERR_EVICTED> -> <CALL_COLD>", color="#2980b9", edgecolor="#1b2631", linewidth=0.5)
    b5 = ax.bar(x + 2.0 * w5, empty_1x, w5, label="<ERR_EMPTY> -> Alias Retry", color="#e67e22", edgecolor="#1b2631", linewidth=0.5)

    for bi_idx, bars in enumerate((b1, b2, b3, b4, b5)):
        for b in bars:
            h = b.get_height()
            dy = 1.4 if bi_idx != 3 else 1.4
            ax.text(b.get_x() + b.get_width() / 2.0, h + dy, f"{h:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    # Add prose BPB parity pills above bars
    for i, m in enumerate(m_order):
        bpb = r21a[m]["prose_pre_fp32_bpb"]
        pt4 = r21a[m]["prose_pre_t5e_pt_w4_bpb"]
        ax.text(i, 108.0, f"Prose={bpb:.3f}\nPT4={pt4:.3f}", ha="center", va="bottom", fontsize=7.4,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef9e7", edgecolor="#b7950b", linewidth=0.6))

    ax.set_ylim(0, 144)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.3)
    ax.set_ylabel("Closed-Loop Accuracy (%)")
    ax.set_title("B. Zero-Shot OOV & Live <ERR_EVICTED> vs <ERR_EMPTY> Routing (%)")
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper center", fontsize=7.2, framealpha=0.95, ncol=2)

    # =========================================================================
    # Panel C: Local PC ea8602e SM 8.9 Silicon Speed & VRAM Pareto (32M & 48M)
    # =========================================================================
    ax = axes[1, 0]
    cands = spd["candidates"]
    alibi_ref = spd["alibi_32m_b1x2048_ref_tok_s"] / 1000.0  # 41.5k tok/s
    s_keys = [
        ("ALiBi-GPT 32M\n(36 MB KV ref)", alibi_ref, 36864.0, 5800.0, "#7f8c8d"),
        ("v2 32M\n16/16/16/16", cands["v2_32m_g16_all"]["infer_speed"]["t5e_bf16_pc_w4_B1x2048_tok_s"] / 1000.0,
         cands["v2_32m_g16_all"]["state_kb"], cands["v2_32m_g16_all"]["train_B8x1024"]["vram_mb"], "#3498db"),
        ("v2.1 32M\n8/16/16/16", cands["v21_32m_asym_8_16_16_16"]["infer_speed"]["t5e_int8_pc_w4_B1x2048_tok_s"] / 1000.0,
         cands["v21_32m_asym_8_16_16_16"]["state_kb"], cands["v21_32m_asym_8_16_16_16"]["train_B8x1024"]["vram_mb"], "#5dade2"),
        ("v2.1 32M\n8/8/16/16", cands["v21_32m_asym_8_8_16_16"]["infer_speed"]["t5e_int8_pc_w4_B1x2048_tok_s"] / 1000.0,
         cands["v21_32m_asym_8_8_16_16"]["state_kb"], cands["v21_32m_asym_8_8_16_16"]["train_B8x1024"]["vram_mb"], "#27ae60"),
        ("v2.1 32M\n4/8/16/16", cands["v21_32m_asym_4_8_16_16"]["infer_speed"]["t5e_int8_pc_w4_B1x2048_tok_s"] / 1000.0,
         cands["v21_32m_asym_4_8_16_16"]["state_kb"], cands["v21_32m_asym_4_8_16_16"]["train_B8x1024"]["vram_mb"], "#1e8449"),
        ("v2.1 48M 4x1\n8/8/16/16 (91.6MB)", cands["v21_48m_4x1_asym"]["infer_speed"]["t5e_int8_pc_w4_B1x2048_tok_s"] / 1000.0,
         cands["v21_48m_4x1_asym"]["state_kb"], cands["v21_48m_4x1_asym"]["train_B8x1024"]["vram_mb"], "#8e44ad"),
        ("v2.1 48M 6x1\n8/8/8/16/16/16", cands["v21_48m_6x1_asym"]["infer_speed"]["t5e_int8_pc_w4_B1x2048_tok_s"] / 1000.0,
         cands["v21_48m_6x1_asym"]["state_kb"], cands["v21_48m_6x1_asym"]["train_B8x1024"]["vram_mb"], "#c0392b"),
    ]
    y_pos = np.arange(len(s_keys))
    tok_s = [r[1] for r in s_keys]
    cols = [r[4] for r in s_keys]
    bars = ax.barh(y_pos, tok_s, height=0.60, color=cols, edgecolor="#1b2631", linewidth=0.6)
    ax.axvline(alibi_ref, color="#7f8c8d", linestyle="--", linewidth=1.2, label="ALiBi-GPT 32M (41.5k = 1.00x)")
    ax.axvline(2.0 * alibi_ref, color="#e74c3c", linestyle=":", linewidth=1.4, label="2.0x Stretch (83.0k -> WY Prefill)")

    for i, (lbl, spd_k, st_kb, vram_mb, _) in enumerate(s_keys):
        mult = spd_k / alibi_ref
        st_txt = "36 MB KV" if i == 0 else f"{st_kb:.0f} KB | {vram_mb/1024:.2f} GB"
        ax.text(spd_k + 1.2, i, f"{spd_k:.1f}k ({mult:.2f}x) [{st_txt}]", va="center", ha="left", fontsize=7.8, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in s_keys], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 128)
    ax.set_xlabel("RTX 4060 SM 8.9 B1x2048 Real 4-Bit Throughput (k tok/s)")
    ax.set_title("C. Local PC ea8602e Silicon Bench: 32M & 48M Speed, O(1) State, & B8x1024 VRAM")
    ax.grid(axis="x", linestyle="--")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.95)

    # =========================================================================
    # Panel D: Clean-Room CarbonBrain v4.3 Audit (Exp 21B CPU + ea8602e 1M DDR5)
    # =========================================================================
    ax = axes[1, 1]
    cats = ["Ans Cap\n(FP32)", "Ans Cap\n(4-Bit)", "Junk Rej\n(4-Bit)", "No Fact\nFShed (4b)", "8-Reg Adv\n(FP32)", "8-Reg Adv\n(4-Bit)"]
    v42_vals = [
        r21b["fp32"]["v42"]["fact_ans_capture_pct"],
        r21b["t5e_pc_ptk_w4a4"]["v42"]["fact_ans_capture_pct"],
        r21b["t5e_pc_ptk_w4a4"]["v42"]["junk_rejection_pct"],
        100.0 - r21b["t5e_pc_ptk_w4a4"]["v42"]["fact_segs_false_shed_pct"],
        r21b["fp32"]["v42"]["adv_total_acc_pct"],
        r21b["t5e_pc_ptk_w4a4"]["v42"]["adv_total_acc_pct"],
    ]
    v43_vals = [
        r21b["fp32"]["v43"]["fact_ans_capture_pct"],
        r21b["t5e_pc_ptk_w4a4"]["v43"]["fact_ans_capture_pct"],
        r21b["t5e_pc_ptk_w4a4"]["v43"]["junk_rejection_pct"],
        100.0 - r21b["t5e_pc_ptk_w4a4"]["v43"]["fact_segs_false_shed_pct"],
        r21b["fp32"]["v43"]["adv_total_acc_pct"],
        r21b["t5e_pc_ptk_w4a4"]["v43"]["adv_total_acc_pct"],
    ]
    xd = np.arange(len(cats))
    wd = 0.34
    bd1 = ax.bar(xd - wd / 2, v42_vals, wd, label="CarbonBrain v4.2 (Round 7)", color="#95a5a6", edgecolor="#1b2631", linewidth=0.5)
    bd2 = ax.bar(xd + wd / 2, v43_vals, wd, label="CarbonBrain v4.3 (W_min=24 + Bulk q75_F)", color="#1abc9c", edgecolor="#1b2631", linewidth=0.5)

    for b in bd1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 1.3, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#555555")
    for b in bd2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2.0, h + 1.3, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0e6251")

    # Add ea8602e honest all-3-class 1M DDR5 latency callout cleanly inside frame
    lat = cb_gpu["part_b_1m_honest_all3_latency"]["latency_ms_by_class"]
    lat_txt = (
        f"Local PC ea8602e 1M-Entry DDR5 All-3-Class E2E Latency (Ryzen 7600X):\n"
        f"Active={lat['active_median_ms']:.4f}ms | Evicted={lat['evicted_median_ms']:.4f}ms | OOKB={lat['ookb_median_ms']:.4f}ms\n"
        f"All-3 Median={lat['all_3class_median_ms']:.4f}ms (p95={lat['all_3class_p95_ms']:.4f}ms < 0.20ms) | 0.0% False <ERR_EMPTY>"
    )
    ax.text(0.5, 0.975, lat_txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#ebf5fb", edgecolor="#2980b9", linewidth=0.8))

    ax.set_ylim(0, 146)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(xd)
    ax.set_xticklabels(cats, fontsize=8.3)
    ax.set_ylabel("Pass / Retention / Accuracy (%)")
    ax.set_title("D. Clean-Room CarbonBrain v4.3 (Exp 21B 32M CPU + ea8602e 1M DDR5)")
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.805), fontsize=7.6, framealpha=0.95, ncol=2)

    fig.suptitle(
        "Round 8 Phase 8.0 Gate-8A Synthesis: TrotterSpinor v2.1 (RG Multi-Scale gamma + Asymmetric g) & CarbonBrain v4.3",
        fontsize=12.5, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.968])

    fig_dir = os.path.join(_REPO_ROOT, "cloud_lab", "figures")
    os.makedirs(fig_dir, exist_ok=True)
    out_png = os.path.join(fig_dir, "round8_phase80_v21_and_v43.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved figure -> {out_png}")

    if os.path.isdir(_ARTIFACT_DIR):
        art_png = os.path.join(_ARTIFACT_DIR, "round8_phase80_v21_and_v43.png")
        shutil.copy2(out_png, art_png)
        print(f"Copied figure -> {art_png}")


if __name__ == "__main__":
    main()
