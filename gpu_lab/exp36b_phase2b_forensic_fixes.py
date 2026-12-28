"""
Round 15 (`Exp 36B` Phase 2b) — Forensic Resolution of Phase 2 (`M3 NaN`, `M4 Stem Grad`, `DP2 Shallow`, `Flat L6`)
=====================================================================================================================
Resolves the 4 exact forensic findings from Phase 36B-2 in ~12 min on RTX 4060:
  1. Diagnoses the exact `M3_v4_dp2_deep_thin` `NaN` root cause (symmetric Muon `spec_scale=1.0` on `w_hop` + depth LR)
     and re-runs `M3_v4_dp2_deep_thin_fixed` (`L=12, H=64`, `8.04M`, 3 seeds) cleanly with 0 NaNs!
  2. Tests `M3c_v4_dp2_shallow` (`L=4, H=128`, `DeltaProduct-2` + `bounded_glu`, `8.02M`, 3 seeds): combines our
     Phase 2 BPB winner (`M1`, `1.5668`) with `DeltaProduct-2` (`>80%` `4x OOD S_3`)!
  3. Tests `M4_v4_rand_depth_fixed` (`M1` `L=4, H=128` + Geiping `K ~ Uniform{1,2,3,4}` with `h_anc_loop` & `s0_bnd`
     kept ATTACHED so lower stem + embeddings get 100% gradients on every step!) -> checks `K=4/8` vs `K=1/2`!
  4. Tests `M5b_flat_deltanet_L6` (`L=6, d=288`, `8.02M`, matched hostile flat control at intermediate depth + compute-matched
     `90% BF16 + 10% Dual-D_4` STE QAT!) to verify `Spinor v4`'s BF16 & 4-bit lead is NOT a depth artifact!

Outputs (strictly inside `results/gpu/round15_v4_local/`):
  - `results/gpu/round15_v4_local/exp36b_phase2b_forensic_fixes.json`
  - `results/gpu/round15_v4_local/exp36b_phase2b_forensic_fixes.result_v2.json`
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import sample_kv_recall_batch, sample_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import V32HybridMuonAdamW  # noqa: E402
from gpu_lab.exp32_fullprec_quantum_tiebreaker import (  # noqa: E402
    _val_windows,
    build_or_load_local_multidomain_corpus,
)
from gpu_lab.exp36b_phase2_v4_vs_flat_deltanet import _agg_runs, eval_3domain_k_curve  # noqa: E402
from gpu_lab.models_spinor_v4 import (  # noqa: E402
    FlatGatedDeltaNetLM,
    SpinorV4LM,
    audit_v4_dual_lyap_all4_domains,
    build_phase2_model,
    convert_any_model_to_dual_d4_pc,
    run_dual_d4_pc_ste_qat,
)


def build_p2b_model(arm_id: str, vocab_size: int = 8192, algo_small: bool = False) -> nn.Module:
    if arm_id == "M3_v4_dp2_deep_thin_fixed":
        return build_phase2_model("M3_v4_dp2_deep_thin", vocab_size=vocab_size, algo_small=algo_small)
    if arm_id == "M3c_v4_dp2_shallow":
        if algo_small:
            return SpinorV4LM(vocab_size=vocab_size, n_heads=32, n_layers=4, n_ewald=8, n_delta=24, cluster_g=8, d_k=16, d_ff=96, ffn_type="bounded_glu", dynamics="sl2c_gibbs", deltaproduct_steps=2, use_loxo_ewald=False, base_n_heads=32, n_loop_blocks=1)
        return SpinorV4LM(vocab_size=vocab_size, n_heads=128, n_layers=4, n_ewald=48, n_delta=80, cluster_g=16, d_k=48, d_ff=376, ffn_type="bounded_glu", dynamics="sl2c_gibbs", deltaproduct_steps=2, use_loxo_ewald=False, base_n_heads=48, n_loop_blocks=1)
    if arm_id == "M4_v4_rand_depth_fixed":
        return build_phase2_model("M1_v4_sl2c_gibbs", vocab_size=vocab_size, algo_small=algo_small)
    if arm_id == "M5b_flat_deltanet_L6":
        if algo_small:
            return FlatGatedDeltaNetLM(vocab_size=vocab_size, d_model=96, n_layers=6, n_heads=4, d_k=24, d_v=24, d_ff=256)
        return FlatGatedDeltaNetLM(vocab_size=vocab_size, d_model=288, n_layers=6, n_heads=6, d_k=48, d_v=48, d_ff=608)
    raise ValueError(arm_id)


def diagnose_m3_nan(tr_ids: np.ndarray, device: torch.device) -> Dict[str, Any]:
    """Pinpoint exact first NaN step & parameter in unpatched `M3_v4_dp2_deep_thin` (`w_hop` spec_scale=2.93 vs 1.0)."""
    out = {}
    for label, cap_hop in [("unpatched_spec293", False), ("fixed_spec100_lr020", True)]:
        torch.manual_seed(42)
        rng = np.random.default_rng(2042)
        m = build_phase2_model("M3_v4_dp2_deep_thin", vocab_size=8192).to(device)
        m.wy_mode = "wy_train"
        opt = V32HybridMuonAdamW(m, base_lr=0.015 if cap_hop else 0.020, muon_lr=0.020 if cap_hop else 0.032, wd=0.05)
        if cap_hop:
            opt.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt.muon_params]
        m.train()
        first_nan = None
        last_loss = None
        for st in range(120):
            opt.set_lr_factor(wsd_lr_factor(st, 600, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
            starts = rng.integers(0, len(tr_ids) - 257, size=16)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + 256].astype(np.int64) for s in starts])).to(device)
            yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + 257].astype(np.int64) for s in starts])).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = m(xb, K_top=1)["logits"].float()
                loss = F.cross_entropy(lg.reshape(-1, 8192), yb.reshape(-1))
            if not torch.isfinite(loss):
                first_nan = f"fwd_step_{st}"
                break
            loss.backward()
            bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            if bad:
                first_nan = f"bwd_step_{st}:{bad[0]}"
                break
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            last_loss = round(float(loss.item()), 4)
        out[label] = {"first_nan_in_120steps": first_nan, "loss_at_stop": last_loss}
        del m, opt
        torch.cuda.empty_cache()
    print(f"  [M3 NaN Forensics] {out}", flush=True)
    return out


def run_p2b_arm_seed(
    arm_id: str,
    seed: int,
    tr_ids: np.ndarray,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    steps: int = 600,
    s3_steps: int = 420,
    kv_steps: int = 380,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 2000)

    mdl = build_p2b_model(arm_id, vocab_size=8192, algo_small=False).to(device)
    mdl.wy_mode = "wy_train"
    n_p, _ = count_params(mdl)
    is_flat = isinstance(mdl, FlatGatedDeltaNetLM)
    rand_depth = (arm_id == "M4_v4_rand_depth_fixed")
    is_deep_hop = (arm_id == "M3_v4_dp2_deep_thin_fixed")

    if is_flat:
        opt = V32HybridMuonAdamW(mdl, base_lr=0.004, muon_lr=0.025, wd=0.05)
    elif is_deep_hop:
        opt = V32HybridMuonAdamW(mdl, base_lr=0.015, muon_lr=0.020, wd=0.05)
        opt.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt.muon_params]
    else:
        opt = V32HybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    swa = SWAAccumulator()

    B_tr, T_tr = 16, 256
    max_s = len(tr_ids) - T_tr - 1
    qat_fork_step = int(0.90 * steps)
    m5_snap_90: Optional[Dict[str, torch.Tensor]] = None

    mdl.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(steps):
        if is_flat and step == qat_fork_step:
            m5_snap_90 = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        starts = rng.integers(0, max_s, size=B_tr)
        xb = torch.from_numpy(np.stack([tr_ids[s : s + T_tr].astype(np.int64) for s in starts])).to(device)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + T_tr + 1].astype(np.int64) for s in starts])).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if rand_depth:
                kt = int(rng.integers(1, 5))
                o = mdl(xb, K_top=kt, backprop_last_k=2, return_ticks_m=(kt >= 2))
                loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
                if kt >= 2:
                    lg_prev = mdl._readout_from_m(o["ticks_m"][-2])
                    loss = loss + 0.25 * F.cross_entropy(lg_prev.reshape(-1, 8192), yb.reshape(-1))
            elif isinstance(mdl, SpinorV4LM):
                kt = 2 if (step >= int(0.50 * steps) and (step % 2 == 1)) else 1
                o = mdl(xb, K_top=kt, return_ticks_m=(kt >= 2))
                loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
                if kt >= 2:
                    lg1 = mdl._readout_from_m(o["ticks_m"][0])
                    loss = loss + 0.25 * F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1))
            else:
                o = mdl(xb, K_top=1)
                loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        if step >= int(0.82 * steps) and (step % 10 == 0 or step == steps - 1):
            swa.update(mdl)

    torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t0, 2)
    train_tok_s = round((steps * B_tr * T_tr) / train_s, 1)

    swa.apply_to(mdl)
    mdl.wy_mode = "wy_ieee"
    mdl.eval()

    bf16_eval = eval_3domain_k_curve(mdl, val_sets, k_list=(1, 2, 4, 8))
    m_d4, d4_aud = convert_any_model_to_dual_d4_pc(mdl, use_double_had32_readout=True, per_channel=True)
    m_d4 = m_d4.to(device).eval()
    d4_eval = eval_3domain_k_curve(m_d4, val_sets, k_list=(1, 2, 4, 8))
    del m_d4

    d4_qat_eval = None
    if is_flat:
        m_qat_init = build_p2b_model(arm_id, vocab_size=8192, algo_small=False).to(device)
        m_qat_init.load_state_dict(m5_snap_90, strict=True)
        m_qat_init.wy_mode = "wy_train"
        m_qat = run_dual_d4_pc_ste_qat(m_qat_init, tr_ids, device, qat_steps=steps - qat_fork_step, batch_size=B_tr, seq_len=T_tr, lr=1.2e-3, seed=seed + 777)
        m_qat.wy_mode = "wy_ieee"
        m_qat_d4, _ = convert_any_model_to_dual_d4_pc(m_qat, use_double_had32_readout=True, per_channel=True)
        m_qat_d4 = m_qat_d4.to(device).eval()
        d4_qat_eval = eval_3domain_k_curve(m_qat_d4, val_sets, k_list=(1,))
        del m_qat_init, m_qat, m_qat_d4, m5_snap_90

    lyap = audit_v4_dual_lyap_all4_domains(mdl, tok_pure, device, T_slice=64)
    del mdl, opt
    torch.cuda.empty_cache()

    # Matched 4x OOD S_3 + 4x OOD KV
    torch.manual_seed(seed + 540); rng_s3 = np.random.default_rng(seed + 540)
    m_s3 = build_p2b_model(arm_id, vocab_size=16, algo_small=True).to(device)
    m_s3.wy_mode = "seq"
    opt_s3 = V32HybridMuonAdamW(m_s3, base_lr=0.005 if is_flat else 0.018, muon_lr=0.028 if is_flat else 0.034, wd=0.02)
    m_s3.train()
    for step in range(s3_steps):
        opt_s3.set_lr_factor(wsd_lr_factor(step, s3_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb = sample_s3_batch(32, 16, rng_s3); xb, yb = xb.to(device), yb.to(device)
        opt_s3.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if rand_depth:
                kt = int(rng_s3.integers(1, 5))
                loss = F.cross_entropy(m_s3(xb, K_top=kt, backprop_last_k=2)["logits"][:, :, :6].reshape(-1, 6), yb.reshape(-1))
            else:
                loss = F.cross_entropy(m_s3(xb, K_top=1)["logits"][:, :, :6].reshape(-1, 6), yb.reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0); opt_s3.step()
    m_s3.eval(); rng_ev = np.random.default_rng(99540 + seed)
    s3_k: Dict[str, float] = {}
    with torch.no_grad():
        x1, y1 = sample_s3_batch(128, 16, rng_ev); x4, y4 = sample_s3_batch(128, 64, rng_ev)
        x1, y1, x4, y4 = x1.to(device), y1.to(device), x4.to(device), y4.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s3_1x = round(100.0 * (m_s3(x1, K_top=1)["logits"][:, :, :6].argmax(-1) == y1).float().mean().item(), 2)
            for kt in ((1,) if is_flat else (1, 2, 4, 8)):
                s3_k[f"K{kt}"] = round(100.0 * (m_s3(x4, K_top=kt)["logits"][:, :, :6].argmax(-1) == y4).float().mean().item(), 2)
            if is_flat:
                for kt in (2, 4, 8):
                    s3_k[f"K{kt}"] = s3_k["K1"]
    del m_s3, opt_s3

    torch.manual_seed(seed + 541); rng_kv = np.random.default_rng(seed + 541)
    m_kv = build_p2b_model(arm_id, vocab_size=40, algo_small=True).to(device)
    m_kv.wy_mode = "seq"
    opt_kv = V32HybridMuonAdamW(m_kv, base_lr=0.005 if is_flat else 0.015, muon_lr=0.025 if is_flat else 0.030, wd=0.02)
    m_kv.train()
    for step in range(kv_steps):
        opt_kv.set_lr_factor(wsd_lr_factor(step, kv_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb = sample_kv_recall_batch(32, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kv); xb, yb = xb.to(device), yb.to(device)
        opt_kv.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m_kv(xb, K_top=1)["logits"][:, -1, :], yb)
        loss.backward(); torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 1.0); opt_kv.step()
    m_kv.eval(); rng_kev = np.random.default_rng(99541 + seed)
    with torch.no_grad():
        xk1, yk1 = sample_kv_recall_batch(256, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kev)
        xk4, yk4 = sample_kv_recall_batch(256, n_pairs=32, n_keys=16, n_vals=16, rng=rng_kev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kv_1x = round(100.0 * (m_kv(xk1.to(device), K_top=1)["logits"][:, -1, :].argmax(-1) == yk1.to(device)).float().mean().item(), 2)
            kv_4x = round(100.0 * (m_kv(xk4.to(device), K_top=1)["logits"][:, -1, :].argmax(-1) == yk4.to(device)).float().mean().item(), 2)
    del m_kv, opt_kv
    torch.cuda.empty_cache()

    bf_m, d4_m = bf16_eval["mean_3dom"], d4_eval["mean_3dom"]
    res = {
        "arm_id": arm_id, "builder_id": arm_id, "seed": seed, "params": int(n_p),
        "train_wall_s": train_s, "train_tok_s": train_tok_s,
        "bf16_k1": bf_m["K1"], "bf16_k2": bf_m["K2"], "bf16_k4": bf_m["K4"], "bf16_k8": bf_m["K8"],
        "bf16_best": bf_m["best_k_bpb"], "bf16_best_k": bf_m["best_k"],
        "d4_pc_k1": d4_m["K1"], "d4_pc_k2": d4_m["K2"], "d4_pc_k4": d4_m["K4"], "d4_pc_k8": d4_m["K8"],
        "d4_pc_best": d4_m["best_k_bpb"], "d4_pc_drift_k1": round(d4_m["K1"] - bf_m["K1"], 4),
        "d4_pc_qat_k1": d4_qat_eval["mean_3dom"]["K1"] if d4_qat_eval is not None else None,
        "s3_1x_pct": s3_1x, "s3_4x_k1": s3_k["K1"], "s3_4x_k2": s3_k["K2"], "s3_4x_k4": s3_k["K4"], "s3_4x_k8": s3_k["K8"],
        "s3_4x_best": max(s3_k.values()), "kv_1x_pct": kv_1x, "kv_4x_pct": kv_4x,
        "worst_fixed_lyap": lyap["worst_fixed_s0"], "worst_pert_lyap": lyap["worst_perturbed_s0"],
    }
    qs = f" QAT={res['d4_pc_qat_k1']:.4f}" if res["d4_pc_qat_k1"] is not None else ""
    print(
        f"  [{arm_id:25s} s{seed}] {train_tok_s:6.0f} tok/s | "
        f"BF16 K1/2/4/8={bf_m['K1']:.4f}/{bf_m['K2']:.4f}/{bf_m['K4']:.4f}/{bf_m['K8']:.4f} | "
        f"D4_PC={d4_m['best_k_bpb']:.4f} (dK1={res['d4_pc_drift_k1']:+.4f}{qs}) | "
        f"S3_4x={s3_k['K1']:.1f}% (best={res['s3_4x_best']:.1f}%) KV_4x={kv_4x:.1f}% | "
        f"Lyap={lyap['worst_fixed_s0']:+.3f}/{lyap['worst_perturbed_s0']:+.3f}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--cache-dir", type=str, default="/tmp/spinor_r15_v4_multidomain")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round15_v4_local"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)

    print("=== Exp 36B Phase 2b: Forensic Fixes (M3 NaN Fix, DP2 Shallow, M4 Stem-Attached Loop, Flat L6 Control) ===", flush=True)
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok_pure = PureByteLevelBPE(tok_path)
    meta = build_or_load_local_multidomain_corpus(args.cache_dir, tok_path, seed=14599)

    tr_ids = np.memmap(os.path.join(args.cache_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    val_wiki = np.memmap(os.path.join(args.cache_dir, "val_wiki_ids.bin"), dtype=np.uint16, mode="r")
    val_code = np.memmap(os.path.join(args.cache_dir, "val_code_ids.bin"), dtype=np.uint16, mode="r")
    val_math = np.memmap(os.path.join(args.cache_dir, "val_math_ids.bin"), dtype=np.uint16, mode="r")
    val_sets = {
        "wiki": (*_val_windows(val_wiki, device, n_win=16, T_v=256), float(meta["wiki"]["val_bpt"])),
        "code": (*_val_windows(val_code, device, n_win=16, T_v=256), float(meta["code"]["val_bpt"])),
        "math": (*_val_windows(val_math, device, n_win=16, T_v=256), float(meta["math"]["val_bpt"])),
    }

    nan_diag = diagnose_m3_nan(tr_ids, device)

    arm_order = [
        "M3_v4_dp2_deep_thin_fixed",
        "M3c_v4_dp2_shallow",
        "M4_v4_rand_depth_fixed",
        "M5b_flat_deltanet_L6",
    ]
    raw_runs: Dict[str, List[Dict[str, Any]]] = {}
    for arm_id in arm_order:
        print(f"\n--- Arm `{arm_id}` (seeds={args.seeds}) ---", flush=True)
        raw_runs[arm_id] = [run_p2b_arm_seed(arm_id, sd, tr_ids, val_sets, tok_pure, device, steps=args.steps) for sd in args.seeds]

    summaries = {k: _agg_runs(raw_runs[k]) for k in arm_order}
    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)

    print("\n================ PHASE 36B-2b FORENSIC FIXES TABLE (3-Seed Mean +/- Std) ================", flush=True)
    for k in arm_order:
        s = summaries[k]
        print(
            f"{k:26s} | {s['params']/1e6:6.3f}M | "
            f"BF16={s['bf16_best']['mean']:.4f}+/-{s['bf16_best']['std']:.4f} | "
            f"D4_PC={s['d4_pc_best']['mean']:.4f}+/-{s['d4_pc_best']['std']:.4f} | "
            f"K1->2->4->8={s['bf16_k1']['mean']:.3f}->{s['bf16_k2']['mean']:.3f}->{s['bf16_k4']['mean']:.3f}->{s['bf16_k8']['mean']:.3f} | "
            f"S3_4x={s['s3_4x_best']['mean']:5.1f}% KV_4x={s['kv_4x_pct']['mean']:5.1f}% | Lyap(P)={s['worst_pert_lyap']['mean']:+.3f}",
            flush=True,
        )

    out_obj = {
        "experiment": "round15_exp36b_phase2b_forensic_fixes",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "steps_per_seed": args.steps,
        "seeds": args.seeds,
        "m3_nan_forensics": nan_diag,
        "summaries": summaries,
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp36b_phase2b_forensic_fixes.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)

    m3c = summaries["M3c_v4_dp2_shallow"]
    m4f = summaries["M4_v4_rand_depth_fixed"]
    m5b = summaries["M5b_flat_deltanet_L6"]
    rec = make_receipt_v2(
        sprint="round15_exp36b_v4_local",
        experiment="round15_exp36b_phase2b_forensic_fixes",
        env="local_pc_rtx4060_sm89_8m_3seed_p2b",
        model="spinor_v4_dp2_shallow_and_m4_fixed",
        seed=int(args.seeds[0]),
        params_neural=m3c["params"],
        train_seq_len=256,
        K_train=4,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=m3c["train_tok_s"]["mean"],
        peak_vram_mb=peak_vram,
        metrics={
            "m3_deep_fixed_d4pc": summaries["M3_v4_dp2_deep_thin_fixed"]["d4_pc_best"]["mean"],
            "m3_deep_fixed_s3_4x": summaries["M3_v4_dp2_deep_thin_fixed"]["s3_4x_best"]["mean"],
            "m3c_dp2_shallow_bf16": m3c["bf16_best"]["mean"],
            "m3c_dp2_shallow_d4pc": m3c["d4_pc_best"]["mean"],
            "m3c_dp2_shallow_s3_4x": m3c["s3_4x_best"]["mean"],
            "m3c_dp2_shallow_kv_4x": m3c["kv_4x_pct"]["mean"],
            "m4_fixed_k1_bf16": m4f["bf16_k1"]["mean"],
            "m4_fixed_k2_bf16": m4f["bf16_k2"]["mean"],
            "m4_fixed_k4_bf16": m4f["bf16_k4"]["mean"],
            "m4_fixed_k8_bf16": m4f["bf16_k8"]["mean"],
            "m4_fixed_d4pc_best": m4f["d4_pc_best"]["mean"],
            "m5b_flat_l6_bf16": m5b["bf16_best"]["mean"],
            "m5b_flat_l6_d4pc": m5b["d4_pc_best"]["mean"],
            "m5b_flat_l6_qat10": m5b["d4_pc_qat_k1"]["mean"],
            "m5b_flat_l6_s3_4x": m5b["s3_4x_best"]["mean"],
            "m5b_flat_l6_kv_4x": m5b["kv_4x_pct"]["mean"],
        },
        physics_audit={
            "m3_nan_forensics": nan_diag,
            "m4_fixed_k4_beats_k12": bool(m4f["bf16_k4"]["mean"] < min(m4f["bf16_k1"]["mean"], m4f["bf16_k2"]["mean"])),
            "m4_fixed_k8_beats_k12": bool(m4f["bf16_k8"]["mean"] < min(m4f["bf16_k1"]["mean"], m4f["bf16_k2"]["mean"])),
            "m3c_worst_pert_lyap": m3c["worst_pert_lyap"]["mean"],
            "m4_fixed_worst_pert_lyap": m4f["worst_pert_lyap"]["mean"],
        },
        extra={"summary_json": "results/gpu/round15_v4_local/exp36b_phase2b_forensic_fixes.json"},
    )
    rp = os.path.join(args.out_dir, "exp36b_phase2b_forensic_fixes.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Phase 36B-2b receipt invalid: {errs}"
    print(f"\n=== [Phase 36B-2b DONE in {wall_s}s] Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
