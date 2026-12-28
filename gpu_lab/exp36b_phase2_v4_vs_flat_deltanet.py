"""
Round 15 (`Exp 36B` Phase 2) — `Spinor v4` Unified Core & Shape Bake-Off vs. Hostile `Flat Gated DeltaNet`
===========================================================================================================
Strictly parameter-matched (`~8.01M` params, `V = 8,192` tied embed/readout) 3-seed (`42, 43, 44`) bake-off
on the 3-domain (`Wiki + Python 3.12 + SymPy Math`) corpus + `4x OOD S_3` + `4x OOD KV` + `K=1,2,4,8` thinking
stability + 4-domain Dual-Lyapunov + Per-Channel `Dual-Shell D_4` (including `10%`-tail `Dual-D_4` STE QAT
on the hostile flat baseline!):

  - `M0_v32_locked`         : Locked `Spinor v3.2` (`H=128, L=4`, `8.020M`, WITH `--hinge-weight 1.50`)
  - `M1_v4_sl2c_gibbs`      : Frame-free 3D `SL(2, C)` + Gibbs purity + `beta in (0, 2)` (`H=128, L=4`, `8.004M`, ZERO hinge!)
  - `M1b_v4_exact_rho`      : 1-seed (`s42`) sub-arm: exact real-3D `2x2` Bloch density-matrix `SL(2, C)` (`8.004M`)
  - `M2_v4_tied_hopfield`   : `M1` + Tied-Transpose Hopfield FFN (`d_hop=1440`, `8.010M`, ZERO hinge! Check K=1->2->4->8!)
  - `M3_v4_dp2_deep_thin`   : Deep-and-Thin (`L=12, H=64, d=192`) + `SL(2, C)` + `DeltaProduct-2` (`beta_1,beta_2 in (0,2)`)
                              + Tied-Hopfield (`d_hop=1648`, `8.043M`, ZERO hinge!)
  - `M3b_v4_dp2_swiglu`     : 1-seed (`s42`) FFN control on `M3` (`SwiGLU d_ff=552 = 2.875x`, `8.042M`)
  - `M4_v4_rand_depth_loop` : Best of `M2 / M3` trained with Geiping random-depth looping (`K ~ Uniform{1,2,3,4}`,
                              backprop last 2 ticks, Zeeman `s0` re-injection -> check if `K=4 & K=8` beat `K=1 & K=2`!)
  - `M5_flat_gated_deltanet`: Hostile Flat Control (`L=12, d=192`, Pre-RMSNorm + `qkv_conv` + `beta in (0,2)` + `SwiGLU 2.83x`,
                              `8.059M`, calibrated Muon+AdamW + BOTH zero-QAT AND `10%`-tail `Dual-D_4` STE QAT!)

Outputs (strictly inside `results/gpu/round15_v4_local/`):
  - `results/gpu/round15_v4_local/exp36b_phase2_v4_vs_flat_deltanet.json`
  - `results/gpu/round15_v4_local/exp36b_phase2_v4_vs_flat_deltanet.result_v2.json`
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
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import sample_kv_recall_batch, sample_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import (  # noqa: E402
    V32HybridMuonAdamW,
    compute_diff_perturbed_s0_lyap,
)
from gpu_lab.exp32_fullprec_quantum_tiebreaker import (  # noqa: E402
    _val_windows,
    build_or_load_local_multidomain_corpus,
)
from gpu_lab.models_c3a_v32 import SpinorC3aV32GPU  # noqa: E402
from gpu_lab.models_spinor_v4 import (  # noqa: E402
    FlatGatedDeltaNetLM,
    SpinorV4LM,
    audit_v4_dual_lyap_all4_domains,
    build_phase2_model,
    convert_any_model_to_dual_d4_pc,
    run_dual_d4_pc_ste_qat,
)


@torch.no_grad()
def eval_3domain_k_curve(
    mdl: nn.Module,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    k_list: Tuple[int, ...] = (1, 2, 4, 8),
) -> Dict[str, Any]:
    """Evaluate 3-domain (`wiki, code, math`) BPB across `K in k_list` (for Flat models, `K=1` only)."""
    mdl.eval()
    is_flat = isinstance(mdl, FlatGatedDeltaNetLM)
    ks = (1,) if is_flat else k_list
    per_dom: Dict[str, Dict[str, float]] = {}
    for dom, (xv, yv, bpt) in val_sets.items():
        r = {}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for kt in ks:
                lg = mdl(xv, K_top=kt)["logits"].float()
                ce = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item())
                r[f"K{kt}"] = round(ce / (math.log(2.0) * bpt), 4)
        if is_flat:
            for kt in k_list:
                r[f"K{kt}"] = r["K1"]
        per_dom[dom] = r

    agg = {
        f"K{kt}": round(sum(per_dom[d][f"K{kt}"] for d in val_sets) / len(val_sets), 4)
        for kt in k_list
    }
    agg["best_k_bpb"] = min(agg[f"K{kt}"] for kt in k_list)
    agg["best_k"] = min(k_list, key=lambda kt: agg[f"K{kt}"])
    return {"per_domain": per_dom, "mean_3dom": agg}


def _train_and_eval_one(
    arm_id: str,
    builder_id: str,
    seed: int,
    tr_ids: np.ndarray,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    lyap_pool: List[torch.Tensor],
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    steps: int = 750,
    s3_steps: int = 420,
    kv_steps: int = 380,
    rand_depth_loop: bool = False,
    run_flat_qat: bool = False,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 2000)

    mdl = build_phase2_model(builder_id, vocab_size=8192, algo_small=False).to(device)
    if isinstance(mdl, SpinorC3aV32GPU):
        mdl.set_c3a_exec_mode("wy_train", use_fused_c3a=True)
    else:
        mdl.wy_mode = "wy_train"
    n_p, _ = count_params(mdl)

    is_v32 = isinstance(mdl, SpinorC3aV32GPU)
    is_flat = isinstance(mdl, FlatGatedDeltaNetLM)
    # Calibrated Muon+AdamW: Spinor uses Spinor-muP (base_lr=0.020, muon_lr=0.032),
    # Flat Pre-RMSNorm DeltaNet uses modern flat Muon+AdamW sweet spot (base_lr=0.004, muon_lr=0.025)!
    if is_flat:
        opt = V32HybridMuonAdamW(mdl, base_lr=0.004, muon_lr=0.025, wd=0.05)
    else:
        opt = V32HybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    swa = SWAAccumulator()

    B_tr, T_tr = 16, 256  # 4,096 tok/step
    max_s = len(tr_ids) - T_tr - 1
    qat_fork_step = int(0.90 * steps)
    m5_snap_90: Optional[Dict[str, torch.Tensor]] = None

    mdl.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(steps):
        if run_flat_qat and step == qat_fork_step:
            m5_snap_90 = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        starts = rng.integers(0, max_s, size=B_tr)
        xb = torch.from_numpy(np.stack([tr_ids[s : s + T_tr].astype(np.int64) for s in starts], axis=0)).to(device)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + T_tr + 1].astype(np.int64) for s in starts], axis=0)).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if rand_depth_loop and isinstance(mdl, SpinorV4LM):
                # Geiping Random-Depth Looping: K ~ Uniform{1,2,3,4}, backprop last 2 ticks, Zeeman s0 every tick!
                kt = int(rng.integers(1, 5))
                o = mdl(xb, K_top=kt, backprop_last_k=2, return_ticks_m=(kt >= 2))
                loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
                if kt >= 2:
                    lg_prev = mdl._readout_from_m(o["ticks_m"][-2])
                    loss = loss + 0.25 * F.cross_entropy(lg_prev.reshape(-1, 8192), yb.reshape(-1))
            elif is_v32:
                kt = 2 if (step >= int(0.50 * steps) and (step % 2 == 1)) else 1
                o = mdl(xb, K_top=kt)
                loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
                if kt >= 2 and getattr(mdl, "_last_ticks_m", None):
                    scale_ro = mdl.tau_out.clamp_min(0.25) / float(mdl.width_mult)
                    lg1 = mdl.readout((scale_ro * mdl._last_ticks_m[0].reshape(B_tr, T_tr, mdl.d_model)).to(mdl.readout.weight.dtype))
                    loss = loss + 0.25 * F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1)) + 0.05 * (mdl._last_ticks_s[1].float() - mdl._last_ticks_s[0].float().detach()).pow(2).mean()
            elif isinstance(mdl, SpinorV4LM):
                # Standard Spinor v4 arms (M1/M1b/M2/M3/M3b): mild K in {1, 2} in second half, ZERO hinge!
                kt = 2 if (step >= int(0.50 * steps) and (step % 2 == 1)) else 1
                o = mdl(xb, K_top=kt, return_ticks_m=(kt >= 2))
                loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
                if kt >= 2:
                    lg1 = mdl._readout_from_m(o["ticks_m"][0])
                    loss = loss + 0.25 * F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1))
            else:
                # Hostile Flat Gated DeltaNet (M5)
                o = mdl(xb, K_top=1)
                loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
        loss.backward()

        # ONLY locked v3.2 (M0) uses the explicit Lyapunov hinge; ALL v4 arms run ZERO hinge!
        if is_v32 and step >= 40 and (step % 10 == 0):
            xh = lyap_pool[(step // 10) % len(lyap_pool)]
            ly_p = compute_diff_perturbed_s0_lyap(mdl, xh, eps=0.05)
            h_loss = 1.50 * F.relu(ly_p - (-0.055)).pow(2)
            if h_loss.requires_grad and float(h_loss.item()) > 0.0:
                h_loss.backward()

        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        if is_v32:
            apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        if step >= int(0.82 * steps) and (step % 10 == 0 or step == steps - 1):
            swa.update(mdl)

    torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t0, 2)
    train_tok_s = round((steps * B_tr * T_tr) / train_s, 1)

    swa.apply_to(mdl)
    if is_v32:
        apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        mdl.set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)
    else:
        mdl.wy_mode = "wy_ieee"
    mdl.eval()

    # 1. BF16 & Zero-QAT Per-Channel Dual-D_4 K-curve (K=1, 2, 4, 8)
    bf16_eval = eval_3domain_k_curve(mdl, val_sets, k_list=(1, 2, 4, 8))
    m_d4, d4_aud = convert_any_model_to_dual_d4_pc(mdl, use_double_had32_readout=True, per_channel=True)
    m_d4 = m_d4.to(device).eval()
    d4_eval = eval_3domain_k_curve(m_d4, val_sets, k_list=(1, 2, 4, 8))
    del m_d4

    # Compute-matched 10%-tail Dual-D_4 STE QAT for Hostile Flat Control (M5):
    # Starts from exact 90% checkpoint so total steps == `steps` (ZERO extra training tokens!)
    d4_qat_eval = None
    if run_flat_qat:
        qat_steps = max(1, steps - qat_fork_step)
        m_qat_init = build_phase2_model(builder_id, vocab_size=8192, algo_small=False).to(device)
        if m5_snap_90 is not None:
            m_qat_init.load_state_dict(m5_snap_90, strict=True)
        else:
            m_qat_init.load_state_dict(mdl.state_dict(), strict=True)
        m_qat_init.wy_mode = "wy_train"
        m_qat = run_dual_d4_pc_ste_qat(m_qat_init, tr_ids, device, qat_steps=qat_steps, batch_size=B_tr, seq_len=T_tr, lr=1.2e-3, seed=seed + 777)
        m_qat.wy_mode = "wy_ieee"
        m_qat_d4, _ = convert_any_model_to_dual_d4_pc(m_qat, use_double_had32_readout=True, per_channel=True)
        m_qat_d4 = m_qat_d4.to(device).eval()
        d4_qat_eval = eval_3domain_k_curve(m_qat_d4, val_sets, k_list=(1,))
        del m_qat_init, m_qat, m_qat_d4, m5_snap_90

    # 2. 4-Domain Dual-Lyapunov
    lyap = audit_v4_dual_lyap_all4_domains(mdl, tok_pure, device, T_slice=64)
    del mdl, opt
    torch.cuda.empty_cache()

    # 3. Matched 4x OOD Non-Abelian S_3 (T=16 -> 64) + K=1,2,4,8 check for M4!
    torch.manual_seed(seed + 540); rng_s3 = np.random.default_rng(seed + 540)
    m_s3 = build_phase2_model(builder_id, vocab_size=16, algo_small=True).to(device)
    if isinstance(m_s3, SpinorC3aV32GPU):
        m_s3.set_c3a_exec_mode("seq", use_fused_c3a=True)
    else:
        m_s3.wy_mode = "seq"
    opt_s3 = V32HybridMuonAdamW(m_s3, base_lr=0.005 if is_flat else 0.018, muon_lr=0.028 if is_flat else 0.034, wd=0.02)
    m_s3.train()
    for step in range(s3_steps):
        opt_s3.set_lr_factor(wsd_lr_factor(step, s3_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb = sample_s3_batch(32, 16, rng_s3); xb, yb = xb.to(device), yb.to(device)
        opt_s3.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if rand_depth_loop and isinstance(m_s3, SpinorV4LM):
                kt = int(rng_s3.integers(1, 5))
                loss = F.cross_entropy(m_s3(xb, K_top=kt, backprop_last_k=2)["logits"][:, :, :6].reshape(-1, 6), yb.reshape(-1))
            else:
                loss = F.cross_entropy(m_s3(xb, K_top=1)["logits"][:, :, :6].reshape(-1, 6), yb.reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0); opt_s3.step()
    m_s3.eval(); rng_ev = np.random.default_rng(99540 + seed)
    s3_k_curve: Dict[str, float] = {}
    with torch.no_grad():
        x1, y1 = sample_s3_batch(128, 16, rng_ev); x4, y4 = sample_s3_batch(128, 64, rng_ev)
        x1, y1, x4, y4 = x1.to(device), y1.to(device), x4.to(device), y4.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s3_1x = round(100.0 * (m_s3(x1, K_top=1)["logits"][:, :, :6].argmax(-1) == y1).float().mean().item(), 2)
            for kt in ((1,) if is_flat else (1, 2, 4, 8)):
                s3_k_curve[f"K{kt}"] = round(100.0 * (m_s3(x4, K_top=kt)["logits"][:, :, :6].argmax(-1) == y4).float().mean().item(), 2)
            if is_flat:
                for kt in (2, 4, 8):
                    s3_k_curve[f"K{kt}"] = s3_k_curve["K1"]
    s3_4x_best = max(s3_k_curve.values())
    del m_s3, opt_s3

    # 4. Matched 4x OOD KV Overwrite (8 -> 32 pairs)
    torch.manual_seed(seed + 541); rng_kv = np.random.default_rng(seed + 541)
    m_kv = build_phase2_model(builder_id, vocab_size=40, algo_small=True).to(device)
    if isinstance(m_kv, SpinorC3aV32GPU):
        m_kv.set_c3a_exec_mode("seq", use_fused_c3a=True)
    else:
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

    bf_m = bf16_eval["mean_3dom"]
    d4_m = d4_eval["mean_3dom"]
    res = {
        "arm_id": arm_id,
        "builder_id": builder_id,
        "seed": seed,
        "params": int(n_p),
        "train_wall_s": train_s,
        "train_tok_s": train_tok_s,
        "bf16_k1": bf_m["K1"],
        "bf16_k2": bf_m["K2"],
        "bf16_k4": bf_m["K4"],
        "bf16_k8": bf_m["K8"],
        "bf16_best": bf_m["best_k_bpb"],
        "bf16_best_k": bf_m["best_k"],
        "bf16_per_domain": bf16_eval["per_domain"],
        "d4_pc_k1": d4_m["K1"],
        "d4_pc_k2": d4_m["K2"],
        "d4_pc_k4": d4_m["K4"],
        "d4_pc_k8": d4_m["K8"],
        "d4_pc_best": d4_m["best_k_bpb"],
        "d4_pc_drift_k1": round(d4_m["K1"] - bf_m["K1"], 4),
        "d4_pc_qat_k1": d4_qat_eval["mean_3dom"]["K1"] if d4_qat_eval is not None else None,
        "d4_pc_packed_mb": d4_aud["packed_mb"],
        "s3_1x_pct": s3_1x,
        "s3_4x_k1": s3_k_curve["K1"],
        "s3_4x_k2": s3_k_curve["K2"],
        "s3_4x_k4": s3_k_curve["K4"],
        "s3_4x_k8": s3_k_curve["K8"],
        "s3_4x_best": s3_4x_best,
        "kv_1x_pct": kv_1x,
        "kv_4x_pct": kv_4x,
        "worst_fixed_lyap": lyap["worst_fixed_s0"],
        "worst_pert_lyap": lyap["worst_perturbed_s0"],
        "lyap_by_domain": lyap["by_domain"],
    }
    qat_str = f" QAT={res['d4_pc_qat_k1']:.4f}" if res["d4_pc_qat_k1"] is not None else ""
    print(
        f"  [{arm_id:22s} s{seed}] {train_tok_s:6.0f} tok/s | "
        f"BF16 K1/2/4/8={bf_m['K1']:.4f}/{bf_m['K2']:.4f}/{bf_m['K4']:.4f}/{bf_m['K8']:.4f} | "
        f"D4_PC={d4_m['best_k_bpb']:.4f} (dK1={res['d4_pc_drift_k1']:+.4f}{qat_str}) | "
        f"S3_4x={s3_k_curve['K1']:.1f}% (best={s3_4x_best:.1f}%) KV_4x={kv_4x:.1f}% | "
        f"Lyap={lyap['worst_fixed_s0']:+.3f}/{lyap['worst_perturbed_s0']:+.3f}",
        flush=True,
    )
    return res


def _agg_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    keys = [
        "bf16_k1", "bf16_k2", "bf16_k4", "bf16_k8", "bf16_best",
        "d4_pc_k1", "d4_pc_k2", "d4_pc_k4", "d4_pc_k8", "d4_pc_best", "d4_pc_drift_k1",
        "s3_4x_k1", "s3_4x_k4", "s3_4x_k8", "s3_4x_best", "kv_4x_pct",
        "worst_fixed_lyap", "worst_pert_lyap", "train_tok_s",
    ]
    out: Dict[str, Any] = {
        "arm_id": runs[0]["arm_id"],
        "builder_id": runs[0]["builder_id"],
        "params": runs[0]["params"],
        "n_seeds": len(runs),
    }
    for k in keys:
        vals = np.array([float(r[k]) for r in runs], dtype=np.float64)
        out[k] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)}
    if runs[0]["d4_pc_qat_k1"] is not None:
        qv = np.array([float(r["d4_pc_qat_k1"]) for r in runs], dtype=np.float64)
        out["d4_pc_qat_k1"] = {"mean": round(float(qv.mean()), 4), "std": round(float(qv.std(ddof=1)) if len(qv) > 1 else 0.0, 4)}
    out["seed_runs"] = runs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=750)
    ap.add_argument("--s3-steps", type=int, default=420)
    ap.add_argument("--kv-steps", type=int, default=380)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--cache-dir", type=str, default="/tmp/spinor_r15_v4_multidomain")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round15_v4_local"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    jp = os.path.join(args.out_dir, "exp36b_phase2_v4_vs_flat_deltanet.json")

    print(f"=== Exp 36B Phase 2: 8.0M Spinor v4 Unified Core & Shape Bake-Off vs Flat Gated DeltaNet ({args.steps} steps/seed) ===", flush=True)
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
    lyap_pool = [
        torch.tensor(tr_ids[i * 1024 : i * 1024 + 48].astype(np.int64), dtype=torch.long, device=device).unsqueeze(0)
        for i in range(12)
    ]

    # Run M0, M1, M1b (1-seed), M2, M3, M3b (1-seed) first so M4 picks the empirical winner of M2 vs M3/M3b!
    raw_runs: Dict[str, List[Dict[str, Any]]] = {}

    def _run_group(arm_id: str, builder_id: str, seeds: List[int], rand_depth: bool = False, flat_qat: bool = False):
        print(f"\n--- Arm `{arm_id}` (builder=`{builder_id}`, seeds={seeds}, rand_depth={rand_depth}) ---", flush=True)
        arr = []
        for sd in seeds:
            arr.append(_train_and_eval_one(
                arm_id, builder_id, sd, tr_ids, val_sets, lyap_pool, tok_pure, device,
                steps=args.steps, s3_steps=args.s3_steps, kv_steps=args.kv_steps,
                rand_depth_loop=rand_depth, run_flat_qat=flat_qat,
            ))
        raw_runs[arm_id] = arr
        with open(jp, "w", encoding="utf-8") as f:
            json.dump({"status": "running", "completed": list(raw_runs.keys()), "raw_runs": raw_runs}, f, indent=2)

    _run_group("M0_v32_locked", "M0_v32_locked", args.seeds)
    _run_group("M1_v4_sl2c_gibbs", "M1_v4_sl2c_gibbs", args.seeds)
    _run_group("M1b_v4_exact_rho", "M1b_v4_exact_rho", [args.seeds[0]])
    _run_group("M2_v4_tied_hopfield", "M2_v4_tied_hopfield", args.seeds)
    _run_group("M3_v4_dp2_deep_thin", "M3_v4_dp2_deep_thin", args.seeds)
    _run_group("M3b_v4_dp2_swiglu", "M3b_v4_dp2_swiglu", [args.seeds[0]])

    # Choose best Spinor v4 architecture among M2, M3, M3b (on Dual-D4 PC best BPB) for M4 Geiping random-depth loop!
    cand_scores = {
        "M2_v4_tied_hopfield": float(np.mean([r["d4_pc_best"] for r in raw_runs["M2_v4_tied_hopfield"]])),
        "M3_v4_dp2_deep_thin": float(np.mean([r["d4_pc_best"] for r in raw_runs["M3_v4_dp2_deep_thin"]])),
        "M3b_v4_dp2_swiglu": float(np.mean([r["d4_pc_best"] for r in raw_runs["M3b_v4_dp2_swiglu"]])),
    }
    m4_base = min(cand_scores, key=cand_scores.get)
    print(f"\n[Phase 2 Selection] M4 Geiping Random-Depth Loop backbone selected = `{m4_base}` (Dual-D4 scores: {cand_scores})", flush=True)
    _run_group("M4_v4_rand_depth_loop", m4_base, args.seeds, rand_depth=True)

    # Hostile Flat Gated DeltaNet Control (3 seeds + 10%-tail Dual-D4 PC STE QAT!)
    _run_group("M5_flat_gated_deltanet", "M5_flat_gated_deltanet", args.seeds, flat_qat=True)

    arm_order = [
        "M0_v32_locked", "M1_v4_sl2c_gibbs", "M1b_v4_exact_rho",
        "M2_v4_tied_hopfield", "M3_v4_dp2_deep_thin", "M3b_v4_dp2_swiglu",
        "M4_v4_rand_depth_loop", "M5_flat_gated_deltanet",
    ]
    summaries = {k: _agg_runs(raw_runs[k]) for k in arm_order}

    # Headline gaps vs Hostile Flat Gated DeltaNet (M5)
    v4_3seed_arms = ["M1_v4_sl2c_gibbs", "M2_v4_tied_hopfield", "M3_v4_dp2_deep_thin", "M4_v4_rand_depth_loop"]
    best_v4 = min(v4_3seed_arms, key=lambda k: summaries[k]["d4_pc_best"]["mean"])
    m5 = summaries["M5_flat_gated_deltanet"]
    bv4 = summaries[best_v4]

    gap_bf16_vs_flat = round(bv4["bf16_best"]["mean"] - m5["bf16_best"]["mean"], 4)
    gap_d4pc_vs_flat_zeroqat = round(bv4["d4_pc_best"]["mean"] - m5["d4_pc_best"]["mean"], 4)
    gap_d4pc_vs_flat_qat = round(bv4["d4_pc_best"]["mean"] - m5["d4_pc_qat_k1"]["mean"], 4)
    m4s = summaries["M4_v4_rand_depth_loop"]
    m4_k4_beats_k12 = bool(m4s["bf16_k4"]["mean"] < min(m4s["bf16_k1"]["mean"], m4s["bf16_k2"]["mean"]))
    m4_k8_beats_k12 = bool(m4s["bf16_k8"]["mean"] < min(m4s["bf16_k1"]["mean"], m4s["bf16_k2"]["mean"]))

    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)

    print("\n================ PHASE 36B-2 8.0M BAKE-OFF TABLE (3-Seed Mean +/- Std) ================", flush=True)
    print(f"{'Arm':23s} | {'Params':8s} | {'BF16 Best':15s} | {'D4_PC Best':15s} | {'K1->K4->K8 BF16':21s} | {'S3_4x':11s} | {'KV_4x':11s} | {'Lyap(P)':8s}", flush=True)
    for k in arm_order:
        s = summaries[k]
        print(
            f"{k:23s} | {s['params']/1e6:7.3f}M | "
            f"{s['bf16_best']['mean']:.4f}+/-{s['bf16_best']['std']:.4f} | "
            f"{s['d4_pc_best']['mean']:.4f}+/-{s['d4_pc_best']['std']:.4f} | "
            f"{s['bf16_k1']['mean']:.3f}->{s['bf16_k4']['mean']:.3f}->{s['bf16_k8']['mean']:.3f} | "
            f"{s['s3_4x_best']['mean']:5.1f}+/-{s['s3_4x_best']['std']:3.1f}% | "
            f"{s['kv_4x_pct']['mean']:5.1f}+/-{s['kv_4x_pct']['std']:3.1f}% | "
            f"{s['worst_pert_lyap']['mean']:+.3f}",
            flush=True,
        )
    print(
        f"Best v4 = `{best_v4}` (builder=`{bv4['builder_id']}`) | "
        f"Gap vs Flat M5: BF16={gap_bf16_vs_flat:+.4f}, D4_PC(0-QAT)={gap_d4pc_vs_flat_zeroqat:+.4f}, D4_PC(10%-QAT)={gap_d4pc_vs_flat_qat:+.4f}",
        flush=True,
    )

    summary = {
        "experiment": "round15_exp36b_phase2_v4_vs_flat_deltanet",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "seeds": args.seeds,
        "steps_per_seed": args.steps,
        "tokens_per_seed": int(args.steps * 16 * 256),
        "m4_selected_backbone": m4_base,
        "best_v4_arm": best_v4,
        "best_v4_builder": bv4["builder_id"],
        "headline_gaps_vs_flat_m5": {
            "bf16_bpb_gap_v4_minus_flat": gap_bf16_vs_flat,
            "d4_pc_zeroqat_gap_v4_minus_flat": gap_d4pc_vs_flat_zeroqat,
            "d4_pc_10pct_qat_gap_v4_minus_flat": gap_d4pc_vs_flat_qat,
            "within_0p02_bpb_target_d4pc": bool(gap_d4pc_vs_flat_zeroqat <= 0.02),
            "within_0p02_bpb_target_bf16": bool(gap_bf16_vs_flat <= 0.02),
        },
        "m4_geiping_loop_check": {
            "k1_bpb": m4s["bf16_k1"]["mean"],
            "k2_bpb": m4s["bf16_k2"]["mean"],
            "k4_bpb": m4s["bf16_k4"]["mean"],
            "k8_bpb": m4s["bf16_k8"]["mean"],
            "k4_strictly_beats_k1_and_k2": m4_k4_beats_k12,
            "k8_strictly_beats_k1_and_k2": m4_k8_beats_k12,
            "s3_4x_k1_to_k8": [m4s["s3_4x_k1"]["mean"], m4s["s3_4x_k4"]["mean"], m4s["s3_4x_k8"]["mean"]],
        },
        "summaries": summaries,
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_exp36b_v4_local",
        experiment="round15_exp36b_phase2_v4_vs_flat_deltanet",
        env="local_pc_rtx4060_sm89_8m_3seed_bakeoff",
        model=f"{best_v4}_vs_flat_deltanet",
        seed=int(args.seeds[0]),
        params_neural=bv4["params"],
        train_seq_len=256,
        K_train=4 if best_v4 == "M4_v4_rand_depth_loop" else 2,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=bv4["train_tok_s"]["mean"],
        peak_vram_mb=peak_vram,
        metrics={
            "m0_v32_bf16_best": summaries["M0_v32_locked"]["bf16_best"]["mean"],
            "m0_v32_d4pc_best": summaries["M0_v32_locked"]["d4_pc_best"]["mean"],
            "m1_v4_d4pc_best": summaries["M1_v4_sl2c_gibbs"]["d4_pc_best"]["mean"],
            "m2_hop_d4pc_best": summaries["M2_v4_tied_hopfield"]["d4_pc_best"]["mean"],
            "m3_dp2_d4pc_best": summaries["M3_v4_dp2_deep_thin"]["d4_pc_best"]["mean"],
            "m4_loop_d4pc_best": summaries["M4_v4_rand_depth_loop"]["d4_pc_best"]["mean"],
            "m5_flat_bf16": m5["bf16_best"]["mean"],
            "m5_flat_d4pc_zeroqat": m5["d4_pc_best"]["mean"],
            "m5_flat_d4pc_qat10": m5["d4_pc_qat_k1"]["mean"],
            "best_v4_bf16": bv4["bf16_best"]["mean"],
            "best_v4_d4pc": bv4["d4_pc_best"]["mean"],
            "gap_bf16_v4_minus_flat": gap_bf16_vs_flat,
            "gap_d4pc_zeroqat_v4_minus_flat": gap_d4pc_vs_flat_zeroqat,
            "gap_d4pc_qat10_v4_minus_flat": gap_d4pc_vs_flat_qat,
            "m0_s3_4x_pct": summaries["M0_v32_locked"]["s3_4x_best"]["mean"],
            "m3_dp2_s3_4x_pct": summaries["M3_v4_dp2_deep_thin"]["s3_4x_best"]["mean"],
            "m4_loop_s3_4x_pct": summaries["M4_v4_rand_depth_loop"]["s3_4x_best"]["mean"],
            "m5_flat_s3_4x_pct": m5["s3_4x_best"]["mean"],
            "m3_dp2_kv_4x_pct": summaries["M3_v4_dp2_deep_thin"]["kv_4x_pct"]["mean"],
            "m5_flat_kv_4x_pct": m5["kv_4x_pct"]["mean"],
        },
        physics_audit={
            "best_v4_arm": best_v4,
            "m2_hop_k1_to_k8_bf16": [summaries["M2_v4_tied_hopfield"][f"bf16_k{k}"]["mean"] for k in (1, 2, 4, 8)],
            "m4_k4_beats_k12": m4_k4_beats_k12,
            "m4_k8_beats_k12": m4_k8_beats_k12,
            "best_v4_worst_pert_lyap": bv4["worst_pert_lyap"]["mean"],
            "m5_flat_worst_pert_lyap": m5["worst_pert_lyap"]["mean"],
        },
        extra={
            "summary_json": "results/gpu/round15_v4_local/exp36b_phase2_v4_vs_flat_deltanet.json",
            "best_v4_builder": bv4["builder_id"],
            "m4_selected_backbone": m4_base,
        },
    )
    rp = os.path.join(args.out_dir, "exp36b_phase2_v4_vs_flat_deltanet.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Phase 36B-2 receipt invalid: {errs}"
    print(f"\n=== [Phase 36B-2 DONE in {wall_s}s] Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
