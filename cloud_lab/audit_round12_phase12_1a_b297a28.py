"""
Round 12 Phase 12.1a — Independent Pure-PyTorch CPU Hostile Audit of Local PC Commit `b297a28`
AND Scale-Invariant Relative Torque Auto-Halting (`tau_k / tau_1 <= r_halt`) Cross-Scale Proof (`496K -> 48.0M`):

Independently verifies on pure Cloud CPU (`strict=True`, zero trust of GPU logs):
  1. Schema v2.0 validation on all 3 receipts in `results/gpu/round12_local/` + JSON consistency checks.
  2. Exact pure-CPU reproduction of Local PC's Gate 12A `48.0M v3 base_s42.pt` `K=8` Torque Auto-Halt rescue
     (`halt_eps = 0.36, rho_brake = 1.05, min_k = 1`) in BOTH `FP32` AND `Full-PT4 + DoubleHad32` (`WIKI_BLOCKS_R6`).
  3. Causal root-cause proof for Hostile Catch #1 (why live `/diag` reported `lyap = +0.4888/L` vs Cloud Phase 11.2's
     `+0.0262/L` on `agent_s42.pt`): compares exact `SO(3)` kick `lyap_per_layer` in `FP32` vs `Full-PT4 + DoubleHad32`
     at `eps = 0.05` and `eps = 0.25`!
  4. Solves Local PC's Scale-Up Theory question: tests **dimensionless relative halting** (`tau_k / tau_1 <= r_halt`
     for `k >= 2`, plus `rho_k > 1.05` brake) AND `q90(tau_2)` calibration simultaneously across a **`100x` parameter
     jump (`496K H=36` -> `48.0M H=352`)** to lock a zero-tuning universal halting law for Phase 12.1b!

Outputs:
  - `cloud_lab/results/round12_v31_proprioception/audit_phase12_1a_b297a28.json`
  - `cloud_lab/results/round12_v31_proprioception/audit_phase12_1a_b297a28.result_v2.json`
"""

from __future__ import annotations
import glob
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6, audit_kick_stability_v2  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import load_48m_v22_strict_cpu  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import VOCAB_SIZE, build_or_load_bpe1024_with_tags  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import (  # noqa: E402
    build_orthogonal_rotation,
    make_full_quant_with_rotated_readout,
)
from cloud_lab.exp25a_v31_surgical_fixes import TiedTrotterSpinorV31  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


@torch.no_grad()
def forward_autohalt_cpu(
    model: nn.Module,
    tokens: torch.Tensor,
    K_max: int = 8,
    halt_eps: Optional[float] = None,
    rel_halt_eps: Optional[float] = None,
    rho_brake: float = 1.05,
    min_k: int = 1,
) -> Dict[str, Any]:
    """Pure-CPU exact Per-Token Proprioceptive Auto-Halt supporting BOTH absolute (`tau_m <= halt_eps`)
    AND scale-invariant dimensionless relative halting (`k >= 2` and `tau_m / (tau_1 + 1e-6) <= rel_halt_eps`)!
    Works seamlessly on both `TiedTrotterSpinorV22` (48M) and `TiedTrotterSpinorV31` (496K)!
    """
    B, T = tokens.shape
    h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
    s0 = normalize_s2(h_emb.float())
    s = s0
    for idx in range(len(model.blocks) - 1):
        s, _ = model.blocks[idx].step_tick(s, s0 if idx == 0 else s)

    s_before_top = s
    top_blk = model.blocks[-1]
    tau_scale = model.tau_out.clamp(0.25, 10.0)

    use_halt = (halt_eps is not None) or (rel_halt_eps is not None)
    halted = torch.zeros((B, T), dtype=torch.bool)
    k_used = torch.full((B, T), int(K_max), dtype=torch.long)
    s_final = s.clone()
    prev_tau: Optional[torch.Tensor] = None
    tau_1: Optional[torch.Tensor] = None
    tau_hist: List[torch.Tensor] = []

    for k in range(1, int(K_max) + 1):
        s_next, _ = top_blk.step_tick(s, s_before_top)
        tau_m = (s_next.float() - s.float()).norm(dim=-1).mean(dim=-1)  # [B, T]
        tau_hist.append(tau_m)
        if k == 1:
            tau_1 = tau_m
        rho_k = torch.ones_like(tau_m) if prev_tau is None else (tau_m / (prev_tau + 1e-6))

        if use_halt:
            osc_brake = (k >= 2) & (k >= min_k) & (rho_k > float(rho_brake))
            conv_halt = torch.zeros_like(halted)
            if halt_eps is not None:
                conv_halt = conv_halt | ((k >= min_k) & (tau_m <= float(halt_eps)))
            if rel_halt_eps is not None and k >= 2 and tau_1 is not None:
                conv_halt = conv_halt | ((k >= min_k) & ((tau_m / (tau_1 + 1e-6)) <= float(rel_halt_eps)))

            newly_osc = osc_brake & (~halted)
            newly_conv = conv_halt & (~halted) & (~newly_osc)
            if newly_osc.any():
                s_final = torch.where(newly_osc[:, :, None, None], s, s_final)
                k_used = torch.where(newly_osc, torch.full_like(k_used, max(1, k - 1)), k_used)
            if newly_conv.any():
                s_final = torch.where(newly_conv[:, :, None, None], s_next, s_final)
                k_used = torch.where(newly_conv, torch.full_like(k_used, k), k_used)
            halted = halted | newly_osc | newly_conv
            if halted.all():
                s = s_next
                break
        else:
            s_final = s_next

        prev_tau = tau_m
        s = s_next

    if use_halt and (~halted).any():
        s_final = torch.where((~halted)[:, :, None, None], s, s_final)

    logits = model.readout(tau_scale * s_final.reshape(B, T, model.d_model)).float()
    return {"logits": logits, "k_used": k_used, "tau_hist": tau_hist}


@torch.no_grad()
def eval_bpb_ah(
    model: nn.Module,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    bpt: float,
    K_max: int = 8,
    halt_eps: Optional[float] = None,
    rel_halt_eps: Optional[float] = None,
    rho_brake: float = 1.05,
    min_k: int = 1,
    half_slice: bool = True,
) -> Dict[str, float]:
    out = forward_autohalt_cpu(
        model, x_eval, K_max=K_max, halt_eps=halt_eps, rel_halt_eps=rel_halt_eps, rho_brake=rho_brake, min_k=min_k
    )
    lg = out["logits"]
    st = (x_eval.size(1) // 2) if half_slice else 0
    nll = float(F.cross_entropy(lg[:, st:].reshape(-1, lg.size(-1)), y_eval[:, st:].reshape(-1)).item())
    bpb = nll / (bpt * math.log(2.0))
    avg_k = float(out["k_used"][:, st:].float().mean().item())
    t1 = float(out["tau_hist"][0][:, st:].mean().item())
    t2 = float(out["tau_hist"][1][:, st:].mean().item()) if len(out["tau_hist"]) >= 2 else 0.0
    q90_t2 = float(torch.quantile(out["tau_hist"][1][:, st:].reshape(-1), 0.90).item()) if len(out["tau_hist"]) >= 2 else 0.0
    r2_q90 = float(torch.quantile((out["tau_hist"][1][:, st:] / (out["tau_hist"][0][:, st:] + 1e-6)).reshape(-1), 0.90).item()) if len(out["tau_hist"]) >= 2 else 0.0
    return {
        "bpb": round(bpb, 4),
        "ppl": round(math.exp(nll), 2),
        "avg_k": round(avg_k, 3),
        "mean_tau1": round(t1, 4),
        "mean_tau2": round(t2, 4),
        "q90_tau2": round(q90_t2, 4),
        "q90_tau2_over_tau1": round(r2_q90, 4),
    }


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round12_v31_proprioception")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Validate all 3 Local PC b297a28 Schema v2.0 receipts
    rec_paths = sorted(glob.glob(os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "*.result_v2.json")))
    rec_audit = {}
    for p in rec_paths:
        ok, errs = validate_receipt_v2(p)
        rec_audit[os.path.basename(p)] = {"valid": ok, "errors": errs}
    all_recs_valid = all(v["valid"] for v in rec_audit.values()) and len(rec_audit) == 3

    # Load Local PC JSONs for exact delta comparisons
    loc_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local")
    loc_prop = json.load(open(os.path.join(loc_dir, "bench_round12_48m_proprioception.json")))
    loc_live = json.load(open(os.path.join(loc_dir, "live_spinor48m_carbonbrain_v51_e2e.json")))
    loc_feas = json.load(open(os.path.join(loc_dir, "bench_round12_v31_stage2_feasibility.json")))

    # 2. Pure-CPU Cross-Check on REAL 48.0M v3 base_s42.pt & agent_s42.pt
    sc_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/round11_48m_v3"
    tok = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    m_base, _ = load_48m_v22_strict_cpu(os.path.join(sc_dir, "trotter_4x1_v3_bpe_48m_base_s42.pt"))
    m_agent, _ = load_48m_v22_strict_cpu(os.path.join(sc_dir, "trotter_4x1_v3_bpe_48m_agent_s42.pt"))
    U_dh = build_orthogonal_rotation(m_base.d_model, "double_hadamard_32", seed=2301)

    seq_len = 160
    xs, ys = [], []
    tb, tt = 0, 0
    for txt in WIKI_BLOCKS_R6:
        ids = tok.encode_ids(txt)
        xs.append(ids[:seq_len])
        ys.append(ids[1 : seq_len + 1])
        tb += len(tok.decode_ids(ids[seq_len // 2 + 1 : seq_len + 1]).encode("utf-8"))
        tt += seq_len // 2
    x_wiki = torch.tensor(xs, dtype=torch.long)
    y_wiki = torch.tensor(ys, dtype=torch.long)
    bpt_wiki = tb / float(tt)

    # 2a. Exact CPU reproduction of Local PC's Gate 12A BF16 & Full-PT4+DH32 WikiR6 rescue!
    cpu_48m_fp32 = {
        "fixed_K1": eval_bpb_ah(m_base, x_wiki, y_wiki, bpt_wiki, K_max=1),
        "fixed_K2": eval_bpb_ah(m_base, x_wiki, y_wiki, bpt_wiki, K_max=2),
        "fixed_K8": eval_bpb_ah(m_base, x_wiki, y_wiki, bpt_wiki, K_max=8),
        "autohalt_eps036": eval_bpb_ah(m_base, x_wiki, y_wiki, bpt_wiki, K_max=8, halt_eps=0.36, rho_brake=1.05, min_k=1),
    }
    # Dimensionless relative halting sweep on 48M FP32!
    for r_e in (0.40, 0.48, 0.52, 0.56, 0.62):
        cpu_48m_fp32[f"rel_tau_{int(round(r_e*100)):02d}"] = eval_bpb_ah(
            m_base, x_wiki, y_wiki, bpt_wiki, K_max=8, rel_halt_eps=r_e, rho_brake=1.05, min_k=1
        )

    mq_base, hks_b = make_full_quant_with_rotated_readout(m_base, U_dh, quant_mode="pt_w4a4")
    try:
        cpu_48m_pt4 = {
            "fixed_K1": eval_bpb_ah(mq_base, x_wiki, y_wiki, bpt_wiki, K_max=1),
            "fixed_K8": eval_bpb_ah(mq_base, x_wiki, y_wiki, bpt_wiki, K_max=8),
            "autohalt_eps036": eval_bpb_ah(mq_base, x_wiki, y_wiki, bpt_wiki, K_max=8, halt_eps=0.36, rho_brake=1.05, min_k=1),
            "rel_tau_52": eval_bpb_ah(mq_base, x_wiki, y_wiki, bpt_wiki, K_max=8, rel_halt_eps=0.52, rho_brake=1.05, min_k=1),
            "rel_tau_56": eval_bpb_ah(mq_base, x_wiki, y_wiki, bpt_wiki, K_max=8, rel_halt_eps=0.56, rho_brake=1.05, min_k=1),
        }
    finally:
        for h in hks_b:
            h.remove()

    # 3. Causal Proof of Hostile Catch #1 (`lyap = +0.4888` in INT4 vs `+0.0262` in FP32 on agent_s42.pt!)
    x_s = x_wiki[:1, :128]
    lyap_fp32_e005 = audit_kick_stability_v2(m_agent, x_s[:, :64], eps=0.05)
    lyap_fp32_e025 = audit_kick_stability_v2(m_agent, x_s[:, :64], eps=0.25)
    mq_ag, hks_a = make_full_quant_with_rotated_readout(m_agent, U_dh, quant_mode="pt_w4a4")
    try:
        lyap_pt4_e005 = audit_kick_stability_v2(mq_ag, x_s[:, :64], eps=0.05)
        lyap_pt4_e025 = audit_kick_stability_v2(mq_ag, x_s[:, :64], eps=0.25)
    finally:
        for h in hks_a:
            h.remove()

    # 4. Cross-Scale Verification of Dimensionless Relative Halting on 496K Toy (`exp25a_arm0`)!
    tok_b = build_or_load_bpe1024_with_tags("/tmp/bpe1024_tags_cache_r10.npz")
    va_toks = tok_b["val_tokens"]
    va_bpt = tok_b["val_bytes_per_tok"]
    x_toy = torch.from_numpy(np.stack([va_toks[i * 64 : i * 64 + 64] for i in range(8)])).long()
    y_toy = torch.from_numpy(np.stack([va_toks[i * 64 + 1 : i * 64 + 65] for i in range(8)])).long()
    m_toy = TiedTrotterSpinorV31(
        vocab_size=VOCAB_SIZE, n_heads=36, d_ff=96,
        layer_splits=[(4, 32, 0), (4, 32, 0), (0, 32, 4), (4, 32, 0)],
        cluster_g_by_layer=(16, 16, 16, 16), lam_min=0.002, use_signed_mobius=False, use_dm_chiral=True,
    )
    ck_toy = torch.load(
        "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/round12/exp25a_arm0_v3_r11_recipe.pt",
        map_location="cpu", weights_only=True,
    )
    m_toy.load_state_dict(ck_toy["state_dict"], strict=True)
    m_toy.eval()

    cpu_496k = {
        "fixed_K1": eval_bpb_ah(m_toy, x_toy, y_toy, va_bpt, K_max=1, half_slice=False),
        "fixed_K2": eval_bpb_ah(m_toy, x_toy, y_toy, va_bpt, K_max=2, half_slice=False),
        "fixed_K8": eval_bpb_ah(m_toy, x_toy, y_toy, va_bpt, K_max=8, half_slice=False),
        "abs_eps014": eval_bpb_ah(m_toy, x_toy, y_toy, va_bpt, K_max=8, halt_eps=0.14, rho_brake=1.05, min_k=1, half_slice=False),
        "abs_eps036": eval_bpb_ah(m_toy, x_toy, y_toy, va_bpt, K_max=8, halt_eps=0.36, rho_brake=1.05, min_k=1, half_slice=False),
    }
    for r_e in (0.40, 0.48, 0.52, 0.56, 0.62):
        cpu_496k[f"rel_tau_{int(round(r_e*100)):02d}"] = eval_bpb_ah(
            m_toy, x_toy, y_toy, va_bpt, K_max=8, rel_halt_eps=r_e, rho_brake=1.05, min_k=1, half_slice=False
        )

    # Parity deltas vs Local PC BF16
    loc_bf16 = loc_prop["part1_base_48m_wiki_autohalt"]["bf16"]
    parity_deltas = {
        "fixed_K1_bpb_diff": round(abs(cpu_48m_fp32["fixed_K1"]["bpb"] - loc_bf16["fixed_K1"]["bpb"]), 4),
        "fixed_K8_bpb_diff": round(abs(cpu_48m_fp32["fixed_K8"]["bpb"] - loc_bf16["fixed_K8"]["bpb"]), 4),
        "autohalt_eps036_bpb_diff": round(abs(cpu_48m_fp32["autohalt_eps036"]["bpb"] - loc_bf16["autohalt_eps036_mk1"]["bpb"]), 4),
        "autohalt_eps036_avgK_diff": round(abs(cpu_48m_fp32["autohalt_eps036"]["avg_k"] - loc_bf16["autohalt_eps036_mk1"]["avg_k"]), 3),
        "mean_tau1_diff": round(abs(cpu_48m_fp32["fixed_K2"]["mean_tau1"] - loc_bf16["fixed_K2"]["mean_tau1"]), 4),
        "mean_tau2_diff": round(abs(cpu_48m_fp32["fixed_K2"]["mean_tau2"] - loc_bf16["fixed_K2"]["mean_tau2"]), 4),
    }

    report = {
        "audit": "round12_phase12_1a_b297a28_cpu_hostile_audit",
        "commit_audited": "b297a28",
        "receipts_validation": {"all_3_valid": all_recs_valid, "details": rec_audit},
        "gpu_vs_cpu_parity_48m_base": parity_deltas,
        "cpu_48m_fp32_autohalt_and_relative": cpu_48m_fp32,
        "cpu_48m_pt4_dh32_autohalt_and_relative": cpu_48m_pt4,
        "cpu_496k_toy_autohalt_and_relative": cpu_496k,
        "hostile_catch1_lyap_int4_vs_fp32_agent48m": {
            "local_pc_live_diag_pt4_eps005": loc_live["spinor_selfdiag"]["lyap_per_layer"],
            "cloud_cpu_fp32_eps005": lyap_fp32_e005["lyap_per_layer"],
            "cloud_cpu_fp32_eps025": lyap_fp32_e025["lyap_per_layer"],
            "cloud_cpu_full_pt4_dh32_eps005": lyap_pt4_e005["lyap_per_layer"],
            "cloud_cpu_full_pt4_dh32_eps025": lyap_pt4_e025["lyap_per_layer"],
            "kick_ratios_fp32_e005": lyap_fp32_e005["kick_ratios_by_layer"],
            "kick_ratios_pt4_e005": lyap_pt4_e005["kick_ratios_by_layer"],
        },
        "local_pc_gate12a_summary": loc_prop["gate12a_verdict"],
        "local_pc_feasibility_best": loc_feas["best_t512_wsp_config"],
        "wall_s": round(time.perf_counter() - t0, 1),
    }

    out_json = os.path.join(out_dir, "audit_phase12_1a_b297a28.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    rec = make_receipt_v2(
        sprint="round12_phase12_1a_audit",
        experiment="audit_phase12_1a_b297a28_cpu",
        env="cloud_cpu",
        model="trotter_4x1_v3_48m_rel_autohalt_audit",
        seed=42,
        params_neural=47996126,
        train_seq_len=160,
        K_train=1,
        steps=0,
        wall_clock_s=report["wall_s"],
        tokens_per_sec_train=0.0,
        metrics={
            "all_3_local_receipts_valid": 1.0 if all_recs_valid else 0.0,
            "cpu_48m_k8_fixed_bpb": cpu_48m_fp32["fixed_K8"]["bpb"],
            "cpu_48m_k8_eps036_bpb": cpu_48m_fp32["autohalt_eps036"]["bpb"],
            "cpu_48m_k8_rel52_bpb": cpu_48m_fp32["rel_tau_52"]["bpb"],
            "cpu_48m_k8_rel56_bpb": cpu_48m_fp32["rel_tau_56"]["bpb"],
            "cpu_496k_k8_rel56_bpb": cpu_496k["rel_tau_56"]["bpb"],
            "gpu_cpu_autohalt_bpb_diff": parity_deltas["autohalt_eps036_bpb_diff"],
        },
        physics_audit={"lyap_lambda": lyap_fp32_e005["lyap_per_layer"]},
        extra=report["hostile_catch1_lyap_int4_vs_fp32_agent48m"],
    )
    rec_p = os.path.join(out_dir, "audit_phase12_1a_b297a28.result_v2.json")
    save_receipt_v2(rec, rec_p)

    print(f"=== Phase 12.1a (`b297a28`) Pure-CPU Hostile Audit DONE in {report['wall_s']}s ===", flush=True)
    print("  Receipts 3/3 valid:", all_recs_valid, flush=True)
    print("  GPU<->CPU Parity:", parity_deltas, flush=True)
    print("  Catch #1 Lyap (agent_s42): FP32 e=0.05 =", lyap_fp32_e005["lyap_per_layer"],
          "| FP32 e=0.25 =", lyap_fp32_e025["lyap_per_layer"],
          "| PT4 e=0.05 =", lyap_pt4_e005["lyap_per_layer"],
          "| PT4 e=0.25 =", lyap_pt4_e025["lyap_per_layer"], flush=True)
    print("  48M FP32 Scale-Invariant Relative Halting:",
          {k: (v["bpb"], v["avg_k"]) for k, v in cpu_48m_fp32.items()}, flush=True)
    print("  48M PT4  Scale-Invariant Relative Halting:",
          {k: (v["bpb"], v["avg_k"]) for k, v in cpu_48m_pt4.items()}, flush=True)
    print("  496K Toy Scale-Invariant Relative Halting:",
          {k: (v["bpb"], v["avg_k"]) for k, v in cpu_496k.items()}, flush=True)


if __name__ == "__main__":
    main()
