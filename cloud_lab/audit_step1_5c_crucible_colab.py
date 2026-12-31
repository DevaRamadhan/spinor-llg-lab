"""Independent forensic audit & 6-panel diagnostic synthesis for Step 1.5c Crucible v2 (NVIDIA L4, 12.2 h).

Reads `cloud_lab/results/step1_5c_crucible_colab/step1_5c_crucible.json` and `.result_v2.json`,
recomputes all paired seed statistics, 3-way loss decomposition (win0 core vs W=512 extraction vs QAT-SWA tail),
Suite 3 muP coordinate-check ratios, Suite 4B 8-seed S_3 curves, and Suite 5A/5B diagnostics, and saves:
  - `cloud_lab/results/step1_5c_crucible_colab/audit_step1_5c_forensic.json`
  - `cloud_lab/results/step1_5c_crucible_colab/audit_step1_5c_forensic.png`
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO = "/home/antigravity/DevaRamadhan/spinor-llg-lab"
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from cloud_lab.receipt_v2 import validate_receipt_v2

_RES_DIR = os.path.join(_REPO, "cloud_lab", "results", "step1_5c_crucible_colab")
_JSON_IN = os.path.join(_RES_DIR, "step1_5c_crucible.json")
_REC_IN = os.path.join(_RES_DIR, "step1_5c_crucible.result_v2.json")
_OUT_JSON = os.path.join(_RES_DIR, "audit_step1_5c_forensic.json")
_OUT_PNG = os.path.join(_RES_DIR, "audit_step1_5c_forensic.png")


def _finite(vals: List[Any]) -> List[float]:
    return [float(v) for v in vals if v is not None and np.isfinite(float(v))]


def _mean(vals: List[Any]) -> float | None:
    fs = _finite(vals)
    return round(float(np.mean(fs)), 4) if fs else None


def main() -> None:
    d = json.load(open(_JSON_IN, "r", encoding="utf-8"))
    rec = json.load(open(_REC_IN, "r", encoding="utf-8"))
    ok_rec, err_rec = validate_receipt_v2(rec)
    assert ok_rec and err_rec == [], f"Receipt invalid: {err_rec}"

    s1 = d["suite_1"]
    s2 = d["suite_2"]
    s3 = d["suite_3"]
    s4 = d["suite_4"]
    s5 = d["suite_5"]

    def _by_arm(runs: List[Dict[str, Any]], aid: str) -> List[Dict[str, Any]]:
        return sorted([r for r in runs if r["arm_id"] == aid], key=lambda x: int(x["seed"]))

    # --- 1. Suite 1 & 2 Three-Way Decomposition ---
    s1_sp_w1 = _by_arm(s1["runs"], "Spinor_8M_L4_win1_sink")
    s1_fl_w1 = _by_arm(s1["runs"], "FlatGDN_8M_DP2_win1_sink")
    s1_sp_l8 = _by_arm(s1["runs"], "Spinor_8M_L8_depth_mup_win1_sink")
    s1_sp_w0 = _by_arm(s1["runs"], "Spinor_8M_L4_win0")
    s1_fl_w0 = _by_arm(s1["runs"], "FlatGDN_8M_DP2_win0")

    s2_sp = _by_arm(s2["runs"], "Spinor_24M_L4_win1_sink")
    s2_fl = _by_arm(s2["runs"], "FlatGDN_24M_DP2_win1_sink")

    sp_w0_90 = _mean([r["curve"]["90%"]["d4_pc_bpb"] for r in s1_sp_w0])
    fl_w0_90 = _mean([r["curve"]["90%"]["d4_pc_bpb"] for r in s1_fl_w0])
    sp_w1_90 = _mean([r["curve"]["90%"]["d4_pc_bpb"] for r in s1_sp_w1])
    fl_w1_90 = _mean([r["curve"]["90%"]["d4_pc_bpb"] for r in s1_fl_w1])
    sp_w0_fin = _mean([r["qat_swa_d4"] for r in s1_sp_w0])
    fl_w0_fin = _mean([r["qat_swa_d4"] for r in s1_fl_w0])
    sp_w1_fin = _mean([r["qat_swa_d4"] for r in s1_sp_w1])
    fl_w1_fin = _mean([r["qat_swa_d4"] for r in s1_fl_w1])

    s1_dom_gaps = {}
    for dm in ("wiki", "code", "math"):
        sp_m = _mean([r["qat_swa_by_dom"][dm] for r in s1_sp_w1])
        fl_m = _mean([r["qat_swa_by_dom"][dm] for r in s1_fl_w1])
        s1_dom_gaps[dm] = {"spinor": sp_m, "flat": fl_m, "spinor_minus_flat": round(sp_m - fl_m, 4)}

    s2_br_1250_sp = _mean([r["branches"]["1250"]["qat_swa_d4"] for r in s2_sp])
    s2_br_1250_fl = _mean([r["branches"]["1250"]["qat_swa_d4"] for r in s2_fl])
    s2_br_2500_sp = _mean([r["branches"]["2500"]["qat_swa_d4"] for r in s2_sp])
    s2_br_2500_fl = _mean([r["branches"]["2500"]["qat_swa_d4"] for r in s2_fl])
    s2_s43_sp_90 = s2_sp[1]["curve"]["90%"]["d4_pc_bpb"]
    s2_s43_fl_90 = s2_fl[1]["curve"]["90%"]["d4_pc_bpb"]
    s2_s43_sp_fin = s2_sp[1]["qat_swa_d4"]
    s2_s43_fl_fin = s2_fl[1]["qat_swa_d4"]

    decomp = {
        "8m_win0_90pct_d4": {"spinor": sp_w0_90, "flat": fl_w0_90, "delta": round(sp_w0_90 - fl_w0_90, 4)},
        "8m_win1_90pct_d4": {"spinor": sp_w1_90, "flat": fl_w1_90, "delta": round(sp_w1_90 - fl_w1_90, 4)},
        "8m_window_extraction_at_90pct": {
            "spinor_gain": round(sp_w1_90 - sp_w0_90, 4),
            "flat_gain": round(fl_w1_90 - fl_w0_90, 4),
            "excess_flat_gain": round((sp_w1_90 - sp_w0_90) - (fl_w1_90 - fl_w0_90), 4),
        },
        "8m_qat_swa_shift_90_to_100": {
            "spinor_w1_shift": round(sp_w1_fin - sp_w1_90, 4),
            "flat_w1_shift": round(fl_w1_fin - fl_w1_90, 4),
            "spinor_w0_shift": round(sp_w0_fin - sp_w0_90, 4),
            "flat_w0_shift": round(fl_w0_fin - fl_w0_90, 4),
        },
        "8m_final_win1_d4": {"spinor": sp_w1_fin, "flat": fl_w1_fin, "delta": round(sp_w1_fin - fl_w1_fin, 4)},
        "8m_final_win0_d4": {"spinor": sp_w0_fin, "flat": fl_w0_fin, "delta": round(sp_w0_fin - fl_w0_fin, 4)},
        "8m_matched_branch_1368_d4": {
            "spinor": s1["summary"]["Spinor_8M_L4_win1_sink"]["matched_branch_d4_mean"],
            "flat": s1["summary"]["FlatGDN_8M_DP2_win1_sink"]["matched_branch_d4_mean"],
            "delta": round(
                s1["summary"]["Spinor_8M_L4_win1_sink"]["matched_branch_d4_mean"]
                - s1["summary"]["FlatGDN_8M_DP2_win1_sink"]["matched_branch_d4_mean"],
                4,
            ),
        },
        "8m_domain_gaps_win1": s1_dom_gaps,
        "24m_branch_1250_d4_2seeds": {"spinor": s2_br_1250_sp, "flat": s2_br_1250_fl, "delta": round(s2_br_1250_sp - s2_br_1250_fl, 4)},
        "24m_branch_2500_d4_2seeds": {"spinor": s2_br_2500_sp, "flat": s2_br_2500_fl, "delta": round(s2_br_2500_sp - s2_br_2500_fl, 4)},
        "24m_s43_90pct_d4": {"spinor": s2_s43_sp_90, "flat": s2_s43_fl_90, "delta": round(s2_s43_sp_90 - s2_s43_fl_90, 4)},
        "24m_s43_final_d4": {"spinor": s2_s43_sp_fin, "flat": s2_s43_fl_fin, "delta": round(s2_s43_sp_fin - s2_s43_fl_fin, 4)},
        "24m_s43_qat_shift": {
            "spinor": round(s2_s43_sp_fin - s2_s43_sp_90, 4),
            "flat": round(s2_s43_fl_fin - s2_s43_fl_90, 4),
        },
        "24m_s42_flat_nan_window": "Diverged to NaN between step 1,875 (fork of 2,500 branch, finite 1.2757) and step 2,500 (50% eval).",
    }

    # --- 2. Cap-Active & Repeat Induction Diagnostics ---
    cap_rep = {
        "Spinor_8M_L4_win0": {"cap_pct": _mean([r["cap_active_pct"] for r in s1_sp_w0]), "rep_in": _mean([r["rep_within_dbpb"] for r in s1_sp_w0]), "rep_out": _mean([r["rep_beyond_dbpb"] for r in s1_sp_w0])},
        "Spinor_8M_L4_win1": {"cap_pct": _mean([r["cap_active_pct"] for r in s1_sp_w1]), "rep_in": _mean([r["rep_within_dbpb"] for r in s1_sp_w1]), "rep_out": _mean([r["rep_beyond_dbpb"] for r in s1_sp_w1])},
        "Spinor_8M_L8_win1": {"cap_pct": _mean([r["cap_active_pct"] for r in s1_sp_l8]), "rep_in": _mean([r["rep_within_dbpb"] for r in s1_sp_l8]), "rep_out": _mean([r["rep_beyond_dbpb"] for r in s1_sp_l8])},
        "FlatGDN_8M_win0": {"cap_pct": 0.0, "rep_in": _mean([r["rep_within_dbpb"] for r in s1_fl_w0]), "rep_out": _mean([r["rep_beyond_dbpb"] for r in s1_fl_w0])},
        "FlatGDN_8M_win1": {"cap_pct": 0.0, "rep_in": _mean([r["rep_within_dbpb"] for r in s1_fl_w1]), "rep_out": _mean([r["rep_beyond_dbpb"] for r in s1_fl_w1])},
        "Spinor_24M_L4_win1": {"cap_pct": _mean([r["cap_active_pct"] for r in s2_sp]), "rep_in": _mean([r["rep_within_dbpb"] for r in s2_sp]), "rep_out": _mean([r["rep_beyond_dbpb"] for r in s2_sp])},
        "FlatGDN_24M_win1_s43": {"cap_pct": 0.0, "rep_in": s2_fl[1]["rep_within_dbpb"], "rep_out": s2_fl[1]["rep_beyond_dbpb"]},
    }

    # --- 3. Suite 3 Coordinate Check & NaN Map ---
    ms = s3["multistep_dlogits"]
    sp_st1_tgt = [ms[k]["step_1"]["target_dlogit"] for k in ("Spinor_H64", "Spinor_H128", "Spinor_H240")]
    sp_st16_tgt = [ms[k]["step_16"]["target_dlogit"] for k in ("Spinor_H64", "Spinor_H128", "Spinor_H240")]
    sp_st1_dx0 = [ms[k]["step_1"]["input_dx0_rms"] for k in ("Spinor_H64", "Spinor_H128", "Spinor_H240")]
    fl_st1_tgt = [ms[k]["step_1"]["target_dlogit"] for k in ("Flat_d192", "Flat_d384", "Flat_d720")]
    fl_st16_tgt = [ms[k]["step_16"]["target_dlogit"] for k in ("Flat_d192", "Flat_d384", "Flat_d720")]
    fl_st1_dx0 = [ms[k]["step_1"]["input_dx0_rms"] for k in ("Flat_d192", "Flat_d384", "Flat_d720")]
    suite3_summary = {
        "spinor_step1_target_dlogit": sp_st1_tgt,
        "spinor_step16_target_dlogit": sp_st16_tgt,
        "spinor_step16_drift_pct": round(100.0 * (max(sp_st16_tgt) - min(sp_st16_tgt)) / min(sp_st16_tgt), 2),
        "spinor_step1_dx0_rms": sp_st1_dx0,
        "flat_step1_target_dlogit": fl_st1_tgt,
        "flat_step16_target_dlogit": fl_st16_tgt,
        "flat_step16_drift_pct": round(100.0 * (max(fl_st16_tgt) - min(fl_st16_tgt)) / min(fl_st16_tgt), 2),
        "flat_step1_dx0_rms": fl_st1_dx0,
        "dx0_step1_spinor_over_flat_ratio": round(float(np.mean(sp_st1_dx0) / np.mean(fl_st1_dx0)), 1),
        "sweep_nan_cells": {k: [lm for lm, v in sv["bpb_by_lr_mult"].items() if v is None] for k, sv in s3["sweeps"].items()},
    }

    # --- 4. Suite 4B 8-Seed S_3 Summary ---
    s4b_sum = {}
    for aid in ("Spinor_DP2_win1_sink", "Spinor_DP2_win0", "FlatGDN_DP2", "FlatGDN_DP1"):
        rs = [r for r in s4["s3_runs"] if r["arm_id"] == aid]
        s4b_sum[aid] = {}
        for L in ("L128", "L256", "L512", "L1024", "L2048"):
            vs = [float(r[L]) for r in rs]
            s4b_sum[aid][L] = {
                "mean": round(float(np.mean(vs)), 2),
                "median": round(float(np.median(vs)), 2),
                "min": round(float(min(vs)), 2),
                "max": round(float(max(vs)), 2),
                "ge90": sum(1 for v in vs if v >= 90.0),
            }

    # --- 5. Suite 5A Finite Lexer Summary ---
    s5a_sum = {}
    for aid in ("plain_bpe", "lex_p0.0", "lex_p0.3", "lex_p1.0"):
        rs = [r for r in s5["lexer_runs"] if r["arm_id"] == aid and r["py_bpb"] is not None]
        s5a_sum[aid] = {
            "n_finite": len(rs),
            "n_nan": sum(1 for r in s5["lexer_runs"] if r["arm_id"] == aid and r["py_bpb"] is None),
            "py_bpb": _mean([r["py_bpb"] for r in rs]),
            "math_bpb": _mean([r["math_bpb"] for r in rs]),
            "free_api_bpb": _mean([r["free_api_bpb"] for r in rs]),
            "free_api_acc_pct": _mean([r["free_api_acc_pct"] for r in rs]),
            "neural_rename_eq_pct": _mean([r["neural_rename_eq_pct"] for r in rs]),
        }

    # --- 6. NaN Ledger Across Entire 12.2 h Run ---
    nan_ledger = {
        "suite_1": 0,
        "suite_2": ["FlatGDN_24M_DP2_win1_sink s42 (lr_mult=1.4142, after step 1,875)"],
        "suite_3": suite3_summary["sweep_nan_cells"],
        "suite_4": 0,
        "suite_5a": ["lex_p0.3 s43 (Spinor 8M)"],
        "suite_5b": ["Spinor_NoRoleB s43", "Spinor_RoleB s43"],
    }

    audit_out = {
        "receipt_v2_valid": ok_rec,
        "wall_clock_s": rec["wall_clock_s"],
        "wall_clock_h": round(rec["wall_clock_s"] / 3600.0, 2),
        "run_config_hash": d["run_config_hash"],
        "verdict": s2["opus_q5_scaling_verdict"],
        "flat_lr_calibration": {
            "locked_lr_mult": d["flat_lr_calibration"]["locked_lr_mult"],
            "scores": d["flat_lr_calibration"]["bracket"]["scores_d4_by_lr_mult"],
            "interior_ok": d["flat_lr_calibration"]["bracket"]["flat_lr_interior_bracket"],
        },
        "decomposition": decomp,
        "cap_and_repeat_diagnostics": cap_rep,
        "suite3_mup_audit": suite3_summary,
        "suite4b_s3_summary": s4b_sum,
        "suite5a_lexer_finite_summary": s5a_sum,
        "nan_ledger": nan_ledger,
    }
    with open(_OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit_out, f, indent=2)

    # --- 6-Panel Forensic Figure ---
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.8), dpi=160)
    fig.suptitle(
        "Step 1.5c Crucible v2 Forensic Audit (NVIDIA L4, 12.2 h, 185.8M Zero-Dup Tokens) — VERDICT: RED_ALERT_FLAT_CAUGHT_UP",
        fontsize=12.5, fontweight="bold", y=0.985,
    )

    # Panel A: Long-Horizon Crossover (8M flat-LR trajectory + post-quench branches at 8M & 24M)
    ax = axes[0, 0]
    tp8 = [0.84, 2.52, 4.20, 6.29]
    sp8_c = [s1["summary"]["Spinor_8M_L4_win1_sink"]["curve_mean"][k] for k in ("10%", "30%", "50%", "75%")]
    fl8_c = [s1["summary"]["FlatGDN_8M_DP2_win1_sink"]["curve_mean"][k] for k in ("10%", "30%", "50%", "75%")]
    ax.plot(tp8, sp8_c, "-o", color="#1f77b4", lw=2.2, label="Spinor 8M L4 win1 (flat-LR)")
    ax.plot(tp8, fl8_c, "-s", color="#d62728", lw=2.2, label="FlatGDN 8M DP2 win1 (flat-LR)")
    # Post-quench QAT-SWA D4 points at 4.59 & 8.39 (8M) and 1.15, 2.29, 4.59 (24M)
    ax.plot([4.59, 8.39], [decomp["8m_matched_branch_1368_d4"]["spinor"], sp_w1_fin], "--^", color="#1f77b4", lw=1.6, alpha=0.85, label="Spinor 8M QAT-SWA D4")
    ax.plot([4.59, 8.39], [decomp["8m_matched_branch_1368_d4"]["flat"], fl_w1_fin], "--v", color="#d62728", lw=1.6, alpha=0.85, label="FlatGDN 8M QAT-SWA D4")
    ax.plot([1.15, 2.29, 4.59], [s2_br_1250_sp, s2_br_2500_sp, s2_s43_sp_fin], "-D", color="#2ca02c", lw=2.0, label="Spinor 24M QAT-SWA D4")
    ax.plot([1.15, 2.29, 4.59], [s2_br_1250_fl, s2_br_2500_fl, s2_s43_fl_fin], "-P", color="#ff7f0e", lw=2.0, label="FlatGDN 24M QAT-SWA D4 (s43 @ 4.6)")
    ax.axvline(3.5, color="gray", ls=":", lw=1.2)
    ax.text(2.15, 1.88, "8M Crossover\n(~3.5 tok/ne-p)", fontsize=8, color="#444", ha="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.set_title("A. Long-Horizon Crossover (8M & 24M)")
    ax.set_xlabel("Tokens / Non-Embed Param")
    ax.set_ylabel("3-Domain BPB (lower is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper right")

    # Panel B: 3-Way Decomposition of Spinor - Flat Gap (+ means Flat wins)
    ax = axes[0, 1]
    labels_b = [
        "8M win0\n90% Pre-QAT",
        "8M win1\n90% Pre-QAT",
        "8M win1\nQAT-SWA Final",
        "24M Br 2500\n(2.29 tok/p)",
        "24M s43\n90% Pre-QAT",
        "24M s43\nQAT-SWA Final",
    ]
    vals_b = [
        decomp["8m_win0_90pct_d4"]["delta"],
        decomp["8m_win1_90pct_d4"]["delta"],
        decomp["8m_final_win1_d4"]["delta"],
        decomp["24m_branch_2500_d4_2seeds"]["delta"],
        decomp["24m_s43_90pct_d4"]["delta"],
        decomp["24m_s43_final_d4"]["delta"],
    ]
    cols_b = ["#2ca02c" if v < 0 else "#d62728" for v in vals_b]
    xb = np.arange(len(labels_b))
    bars = ax.bar(xb, vals_b, color=cols_b, alpha=0.88, edgecolor="#222", lw=0.7)
    ax.axhline(0.0, color="#222", lw=1.0)
    for rect, v in zip(bars, vals_b):
        ax.text(rect.get_x() + rect.get_width() / 2, v + (0.008 if v >= 0 else -0.018), f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xb); ax.set_xticklabels(labels_b, fontsize=7.8)
    ax.set_ylim(-0.11, 0.30)
    ax.set_ylabel("Spinor − Flat Dual-D4 BPB (<0 Spinor, >0 Flat)")
    ax.set_title("B. 3-Way Gap Decomposition (Core vs Window vs QAT)")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel C: Rapidity Cap Saturation & Within-Window Repeat Induction
    ax = axes[0, 2]
    arms_c = ["S8 L4\nwin0", "S8 L4\nwin1", "S8 L8\nwin1", "F8\nwin0", "F8\nwin1", "S24 L4\nwin1", "F24 s43\nwin1"]
    keys_c = ["Spinor_8M_L4_win0", "Spinor_8M_L4_win1", "Spinor_8M_L8_win1", "FlatGDN_8M_win0", "FlatGDN_8M_win1", "Spinor_24M_L4_win1", "FlatGDN_24M_win1_s43"]
    rep_in_c = [-cap_rep[k]["rep_in"] for k in keys_c]  # positive = stronger induction drop
    cap_c = [cap_rep[k]["cap_pct"] for k in keys_c]
    xc = np.arange(len(arms_c))
    w = 0.38
    b1 = ax.bar(xc - w / 2, rep_in_c, width=w, color="#1f77b4", label="Repeat Induction Gain (−ΔBPB @ d=320)")
    ax2 = ax.twinx()
    b2 = ax2.bar(xc + w / 2, cap_c, width=w, color="#ff7f0e", alpha=0.82, label="Rapidity Cap Active (% ticks > 1.2)")
    ax.set_xticks(xc); ax.set_xticklabels(arms_c, fontsize=7.6)
    ax.set_ylabel("Within-Window Induction Gain (BPB)", color="#1f77b4")
    ax2.set_ylabel("Rapidity Cap Hit Rate (%)", color="#cc5500")
    ax.set_ylim(0, 0.78); ax2.set_ylim(0, 68)
    ax.set_title("C. Why Spinor Stalled: Cap Saturation & Weak Window")
    ax.grid(True, axis="y", alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.3, loc="upper left")

    # Panel D: Suite 3 Multi-Step muP Coordinate Check (Step 1..16)
    ax = axes[1, 0]
    st_x = [1, 2, 4, 8, 16]
    for k, col, ls in (
        ("Spinor_H64", "#1f77b4", "-"), ("Spinor_H128", "#4fa3e0", "--"), ("Spinor_H240", "#0b3c6d", ":"),
        ("Flat_d192", "#d62728", "-"), ("Flat_d384", "#f07c7c", "--"), ("Flat_d720", "#8b0000", ":"),
    ):
        ys = [ms[k][f"step_{t}"]["target_dlogit"] for t in st_x]
        ax.plot(st_x, ys, ls=ls, marker="o", ms=4.5, lw=1.8, color=col, label=f"{k} (dx0={ms[k]['step_1']['input_dx0_rms']:.4f})")
    ax.set_xscale("log", base=2); ax.set_xticks(st_x); ax.set_xticklabels([str(x) for x in st_x])
    ax.set_title("D. Suite 3 muP Coord Check (Flat <=4.2%, 54x dx0 Gap!)")
    ax.set_xlabel("Training Step (log2)")
    ax.set_ylabel("Mean |Δ target logit|")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.2, loc="upper left")

    # Panel E: Suite 4B 8-Seed 50%-Distractor S_3 Across Lengths (4x..64x OOD)
    ax = axes[1, 1]
    Ls = [128, 256, 512, 1024, 2048]
    for aid, col, mk in (
        ("Spinor_DP2_win1_sink", "#1f77b4", "o"),
        ("Spinor_DP2_win0", "#2ca02c", "s"),
        ("FlatGDN_DP2", "#d62728", "^"),
        ("FlatGDN_DP1", "#ff7f0e", "v"),
    ):
        ys = [s4b_sum[aid][f"L{L}"]["mean"] for L in Ls]
        ax.plot(Ls, ys, f"-{mk}", color=col, lw=2.0, label=f"{aid} (L2048={ys[-1]:.1f}%)")
    ax.axhline(16.67, color="gray", ls=":", lw=1.1, label="Random Chance (16.7%)")
    ax.axvline(512, color="#666", ls="--", lw=1.0)
    ax.text(550, 56, "W=512\nboundary", fontsize=7.8, color="#444",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_xscale("log", base=2); ax.set_xticks(Ls); ax.set_xticklabels([str(L) for L in Ls])
    ax.set_ylim(10, 100)
    ax.set_title("E. Suite 4B: 8-Seed 50%-Distractor S_3 (4x..64x OOD)")
    ax.set_xlabel("Evaluation Sequence Length L")
    ax.set_ylabel("8-Seed Mean Accuracy (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.4, loc="upper right")

    # Panel F: Suite 5A Byte-Matched Dual-Mode Lexer (Finite Seeds)
    ax = axes[1, 2]
    lex_arms = ["plain_bpe", "lex_p0.0", "lex_p0.3\n(s42)", "lex_p1.0"]
    lex_keys = ["plain_bpe", "lex_p0.0", "lex_p0.3", "lex_p1.0"]
    xf = np.arange(len(lex_arms))
    wf = 0.25
    ax.bar(xf - wf, [s5a_sum[k]["py_bpb"] for k in lex_keys], width=wf, color="#1f77b4", label="Lossless Py BPB")
    ax.bar(xf, [s5a_sum[k]["math_bpb"] for k in lex_keys], width=wf, color="#2ca02c", label="Lossless OOD-Var Math BPB")
    ax.bar(xf + wf, [s5a_sum[k]["free_api_bpb"] for k in lex_keys], width=wf, color="#7f7f7f", label="Free-API BPB")
    ax3 = ax.twinx()
    ax3.plot(xf, [s5a_sum[k]["neural_rename_eq_pct"] for k in lex_keys], "-D", color="#d62728", lw=2.0, ms=6, label="Neural Rename Equiv (%)")
    ax.set_xticks(xf); ax.set_xticklabels(lex_arms, fontsize=8.0)
    ax.set_ylim(0, 2.15); ax3.set_ylim(0, 105)
    ax.set_ylabel("Lossless Bits / UTF-8 Byte (lower better)")
    ax3.set_ylabel("Neural Rename Equivariance (%)", color="#d62728")
    ax.set_title("F. Suite 5A: Dual-Mode Lexer Halves OOD Math BPB")
    ax.grid(True, axis="y", alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.1, loc="upper left")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(_OUT_PNG, dpi=160)
    plt.close(fig)
    print(f"WROTE {_OUT_JSON} AND {_OUT_PNG}")
    print(json.dumps(audit_out, indent=2))


if __name__ == "__main__":
    main()
