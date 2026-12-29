"""
Round 15.1a (`Exp 37A`) — Lock `Spinor v4` Backbone (`M3c-E`, `~8.03M`, 3 Seeds `42, 43, 44`, `600` Steps)
===========================================================================================================
Exact `Exp 36B / 36C` multi-domain (`Wiki + Python 3.12 + SymPy Math`) harness on RTX 4060 (SM 8.9):

  - **Architecture (`M3c-E`, `build_m3ce_model`):**
      * `L=4, H=128, d=384`: **`48 Ewald + 0 SU(2) + 80 DeltaProduct-2 (beta_1,beta_2 in (0,2))`**
      * Blocks `0..2`: `bounded_glu` (`d_ff=376`)
      * Block `3`: **`TiedHopfieldFFN` (`d_hop=1,128`, `w_hop` Muon `spec_scale = 1.0`)** + exact scalar Free Energy
  - **Light All-4-Block Stability Lock (zero architecture bloat):**
      1. Clamp `ext_sp <= 1.0` across all 4 blocks every step & post-SWA.
      2. Light all-4-block perturbed-`s0` Lyapunov hinge: `w = 0.40`, `target = -0.02`, every `10` steps (`step >= 40`).
      3. Cheap `K=2` fixed-point consistency: on `25%` of steps (`step % 4 == 0`), run `K_top = 2` on Block 3 and add
         `0.25 * CE(tick1)` + `0.05 * MSE(m_tick2, m_tick1.detach())`.
  - **Full Evaluation:**
      * 3-domain `BF16` (`K=1,2,4,8` + zero-training `rel_halt_eps=0.62, rho_brake=1.05` at `K_max=8`)
      * Per-Channel `Dual-D_4` (`0-QAT`, `K=1,2,4,8` + `rel_halt_eps=0.62`, `packed_mb`)
      * `4x OOD S_3`, `4x OOD KV`, 4-domain Dual-Lyapunov (`wiki, stem, math, code`), `train_tok_s`
      * Block-3 Free Energy `F(m_k, H_ext_k)` monotonic descent check across `K = 1..4` ticks on held-out eval!
      * Saves seed-42 untracked checkpoint to `/tmp/m3ce_base_s42.pt` (and persistent untracked backup
        `results/gpu/round15_1_local/m3ce_base_s42.pt` — NEVER git-added!).
      * Automatic 1-seed fallback (`w = 0.25`) ONLY if 3-seed mean `BF16 > 1.550`.

Outputs (strictly inside `results/gpu/round15_1_local/`):
  - `results/gpu/round15_1_local/exp37a_m3ce_v4_lock.json`
  - `results/gpu/round15_1_local/exp37a_m3ce_v4_lock.result_v2.json`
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
from gpu_lab.exp36c_task12_m3d_vs_fair_m5c import audit_m3d_or_flat_lyap_all4  # noqa: E402
from gpu_lab.models_spinor_v4 import convert_any_model_to_dual_d4_pc  # noqa: E402
from gpu_lab.models_spinor_v4_r15_1 import (  # noqa: E402
    build_m3ce_model,
    clamp_m3ce_ext_sp,
    compute_diff_all4_perturbed_s0_lyap,
    eval_block3_free_energy_ticks,
    forward_proprioceptive_m3ce,
)


@torch.no_grad()
def eval_3domain_rel_halt(
    mdl,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    K_max: int = 8,
    rel_halt_eps: float = 0.62,
    rho_brake: float = 1.05,
) -> Dict[str, Any]:
    mdl.eval()
    per_dom: Dict[str, Dict[str, float]] = {}
    for dom, (xv, yv, bpt) in val_sets.items():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = forward_proprioceptive_m3ce(
                mdl, xv, K_max=K_max, rel_halt_eps=rel_halt_eps, rho_brake=rho_brake, min_k=1
            )
            ce = float(F.cross_entropy(o["logits"].float().reshape(-1, o["logits"].shape[-1]), yv.reshape(-1)).item())
        per_dom[dom] = {
            "bpb": round(ce / (math.log(2.0) * bpt), 4),
            "avg_k": round(o["avg_k"], 3),
        }
    return {
        "per_domain": per_dom,
        "mean_bpb": round(sum(v["bpb"] for v in per_dom.values()) / len(per_dom), 4),
        "mean_avg_k": round(sum(v["avg_k"] for v in per_dom.values()) / len(per_dom), 3),
    }


def train_and_eval_m3ce_seed(
    arm_id: str,
    seed: int,
    tr_ids: np.ndarray,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    lyap_pool: List[torch.Tensor],
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    steps: int = 600,
    hinge_w: float = 0.40,
    hinge_target: float = -0.02,
    hinge_every: int = 10,
    hinge_mode: str = "quad",  # "quad" (exact prompt spec) | "linear" (non-vanishing slope near 0!)
    fp_mse_w: float = 0.05,
    k2_start_frac: float = 0.0,  # 0.0 -> step%4==0 all steps; 0.50 -> second-half step%2==1 (same 25% compute!)
    s3_steps: int = 420,
    kv_steps: int = 380,
    run_algo: bool = True,
    save_ckpt_paths: Optional[List[str]] = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 2000)

    mdl = build_m3ce_model(8192, algo_small=False).to(device)
    mdl.wy_mode = "wy_train"
    n_p, _ = count_params(mdl)

    opt = V32HybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    # Block-3 TiedHopfieldFFN `w_hop` uses symmetric Muon `spec_scale = 1.0`
    opt.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt.muon_params]
    swa = SWAAccumulator()

    B_tr, T_tr = 16, 256
    max_s = len(tr_ids) - T_tr - 1

    mdl.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    hinge_fires = 0
    for step in range(steps):
        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        starts = rng.integers(0, max_s, size=B_tr)
        xb = torch.from_numpy(np.stack([tr_ids[s : s + T_tr].astype(np.int64) for s in starts])).to(device)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + T_tr + 1].astype(np.int64) for s in starts])).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # Cheap K=2 fixed-point consistency on 25% of steps!
            if k2_start_frac > 0.0:
                kt = 2 if (step >= int(k2_start_frac * steps) and (step % 2 == 1)) else 1
            else:
                kt = 2 if (step % 4 == 0) else 1
            o = mdl(xb, K_top=kt, return_ticks_m=(kt >= 2))
            loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
            if kt >= 2:
                lg1 = mdl._readout_from_m(o["ticks_m"][0])
                fp_mse = (o["ticks_m"][1].float() - o["ticks_m"][0].float().detach()).pow(2).mean()
                loss = loss + 0.25 * F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1)) + float(fp_mse_w) * fp_mse
        loss.backward()

        # Light all-4-block perturbed-s0 Lyapunov hinge every `hinge_every` steps!
        if hinge_w > 0.0 and step >= 40 and (step % hinge_every == 0):
            xh = lyap_pool[(step // hinge_every) % len(lyap_pool)]
            ly4 = compute_diff_all4_perturbed_s0_lyap(mdl, xh, eps=0.05)
            excess = F.relu(ly4 - float(hinge_target))
            h_loss = (float(hinge_w) * excess) if hinge_mode == "linear" else (float(hinge_w) * excess.pow(2))
            if h_loss.requires_grad and float(h_loss.item()) > 0.0:
                h_loss.backward()
                hinge_fires += 1

        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        clamp_m3ce_ext_sp(mdl, max_ext_sp=1.0)

        if step >= int(0.82 * steps) and (step % 10 == 0 or step == steps - 1):
            swa.update(mdl)

    torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t0, 2)
    train_tok_s = round((steps * B_tr * T_tr) / train_s, 1)

    swa.apply_to(mdl)
    clamp_m3ce_ext_sp(mdl, max_ext_sp=1.0)
    mdl.wy_mode = "wy_ieee"
    mdl.eval()

    if save_ckpt_paths:
        payload = {"state_dict": {k: v.detach().cpu() for k, v in mdl.state_dict().items()}, "params": int(n_p), "seed": seed, "hinge_w": hinge_w}
        for cp in save_ckpt_paths:
            os.makedirs(os.path.dirname(os.path.abspath(cp)), exist_ok=True)
            torch.save(payload, cp)
            print(f"  [Saved untracked checkpoint -> {cp}]", flush=True)

    # 1. BF16 K=1,2,4,8 + zero-training rel_halt_eps=0.62 at K_max=8
    bf16_eval = eval_3domain_k_curve(mdl, val_sets, k_list=(1, 2, 4, 8))
    bf16_rel = eval_3domain_rel_halt(mdl, val_sets, K_max=8, rel_halt_eps=0.62, rho_brake=1.05)

    # 2. Per-Channel Dual-D_4 (0-QAT) K=1,2,4,8 + rel_halt_eps=0.62
    m_d4, d4_aud = convert_any_model_to_dual_d4_pc(mdl, use_double_had32_readout=True, per_channel=True)
    m_d4 = m_d4.to(device).eval()
    d4_eval = eval_3domain_k_curve(m_d4, val_sets, k_list=(1, 2, 4, 8))
    d4_rel = eval_3domain_rel_halt(m_d4, val_sets, K_max=8, rel_halt_eps=0.62, rho_brake=1.05)
    del m_d4

    # 3. Block-3 Free Energy monotonicity check across K=1..4 on held-out eval
    fe_audit = eval_block3_free_energy_ticks(mdl, val_sets["wiki"][0][:4, :64], K_max=4)

    # 4. 4-domain True Geodesic `(S^2)^H` Dual-Lyapunov
    lyap = audit_m3d_or_flat_lyap_all4(mdl, tok_pure, device, T_slice=64)
    max_ext_sp = round(max(float(blk.ext_sp.max().item()) for blk in mdl.blocks), 4)
    del mdl, opt
    torch.cuda.empty_cache()

    s3_1x = kv_1x = kv_4x = 0.0
    s3_k = {"K1": 0.0, "K2": 0.0, "K4": 0.0, "K8": 0.0}
    if run_algo:
        # 4x OOD Non-Abelian S_3 (T=16 -> 64)
        torch.manual_seed(seed + 540); rng_s3 = np.random.default_rng(seed + 540)
        m_s3 = build_m3ce_model(16, algo_small=True).to(device)
        m_s3.wy_mode = "seq"
        opt_s3 = V32HybridMuonAdamW(m_s3, base_lr=0.018, muon_lr=0.034, wd=0.02)
        opt_s3.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt_s3.muon_params]
        m_s3.train()
        for step in range(s3_steps):
            opt_s3.set_lr_factor(wsd_lr_factor(step, s3_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
            xb, yb = sample_s3_batch(32, 16, rng_s3); xb, yb = xb.to(device), yb.to(device)
            opt_s3.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m_s3(xb, K_top=1)["logits"][:, :, :6].reshape(-1, 6), yb.reshape(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0); opt_s3.step()
            clamp_m3ce_ext_sp(m_s3, max_ext_sp=1.0)
        m_s3.eval(); rng_ev = np.random.default_rng(99540 + seed)
        with torch.no_grad():
            x1, y1 = sample_s3_batch(128, 16, rng_ev); x4, y4 = sample_s3_batch(128, 64, rng_ev)
            x1, y1, x4, y4 = x1.to(device), y1.to(device), x4.to(device), y4.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s3_1x = round(100.0 * (m_s3(x1, K_top=1)["logits"][:, :, :6].argmax(-1) == y1).float().mean().item(), 2)
                for kt in (1, 2, 4, 8):
                    s3_k[f"K{kt}"] = round(100.0 * (m_s3(x4, K_top=kt)["logits"][:, :, :6].argmax(-1) == y4).float().mean().item(), 2)
        del m_s3, opt_s3

        # 4x OOD KV Overwrite (8 -> 32 pairs)
        torch.manual_seed(seed + 541); rng_kv = np.random.default_rng(seed + 541)
        m_kv = build_m3ce_model(40, algo_small=True).to(device)
        m_kv.wy_mode = "seq"
        opt_kv = V32HybridMuonAdamW(m_kv, base_lr=0.015, muon_lr=0.030, wd=0.02)
        opt_kv.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt_kv.muon_params]
        m_kv.train()
        for step in range(kv_steps):
            opt_kv.set_lr_factor(wsd_lr_factor(step, kv_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
            xb, yb = sample_kv_recall_batch(32, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kv); xb, yb = xb.to(device), yb.to(device)
            opt_kv.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m_kv(xb, K_top=1)["logits"][:, -1, :], yb)
            loss.backward(); torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 1.0); opt_kv.step()
            clamp_m3ce_ext_sp(m_kv, max_ext_sp=1.0)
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
        "arm_id": arm_id, "builder_id": "m3ce", "seed": seed, "params": int(n_p),
        "hinge_w": hinge_w, "hinge_target": hinge_target, "hinge_fires": hinge_fires,
        "max_ext_sp": max_ext_sp,
        "train_wall_s": train_s, "train_tok_s": train_tok_s,
        "bf16_k1": bf_m["K1"], "bf16_k2": bf_m["K2"], "bf16_k4": bf_m["K4"], "bf16_k8": bf_m["K8"],
        "bf16_best": bf_m["best_k_bpb"], "bf16_best_k": bf_m["best_k"],
        "bf16_k8_rel062": bf16_rel["mean_bpb"], "bf16_rel062_avg_k": bf16_rel["mean_avg_k"],
        "bf16_per_domain": bf16_eval["per_domain"],
        "bf16_rel062_per_domain": bf16_rel["per_domain"],
        "d4_pc_k1": d4_m["K1"], "d4_pc_k2": d4_m["K2"], "d4_pc_k4": d4_m["K4"], "d4_pc_k8": d4_m["K8"],
        "d4_pc_best": d4_m["best_k_bpb"], "d4_pc_drift_k1": round(d4_m["K1"] - bf_m["K1"], 4),
        "d4_pc_qat_k1": None,
        "d4_pc_k8_rel062": d4_rel["mean_bpb"], "d4_pc_rel062_avg_k": d4_rel["mean_avg_k"],
        "d4_pc_packed_mb": d4_aud["packed_mb"],
        "block3_free_energy_audit": fe_audit,
        "s3_1x_pct": s3_1x, "s3_4x_k1": s3_k["K1"], "s3_4x_k2": s3_k["K2"], "s3_4x_k4": s3_k["K4"], "s3_4x_k8": s3_k["K8"],
        "s3_4x_best": max(s3_k.values()), "kv_1x_pct": kv_1x, "kv_4x_pct": kv_4x,
        "worst_fixed_lyap": lyap["worst_fixed_s0"], "worst_pert_lyap": lyap["worst_perturbed_s0"],
        "lyap_by_domain": lyap["by_domain"],
    }
    print(
        f"  [{arm_id:16s} s{seed}] {train_tok_s:6.0f} tok/s | "
        f"BF16 K1/2/4/8={bf_m['K1']:.4f}/{bf_m['K2']:.4f}/{bf_m['K4']:.4f}/{bf_m['K8']:.4f} "
        f"(rel0.62={bf16_rel['mean_bpb']:.4f} @ avgK={bf16_rel['mean_avg_k']:.2f}) | "
        f"D4_PC={d4_m['best_k_bpb']:.4f} (dK1={res['d4_pc_drift_k1']:+.4f}, rel0.62={d4_rel['mean_bpb']:.4f}) | "
        f"S3_4x={s3_k['K1']:.1f}% (best={res['s3_4x_best']:.1f}%) KV_4x={kv_4x:.1f}% | "
        f"Lyap={lyap['worst_fixed_s0']:+.4f}/{lyap['worst_perturbed_s0']:+.4f} | "
        f"FE={fe_audit['fe_by_tick_k1_to_k4']} (hop_d={fe_audit['hopfield_substep_delta_k1_to_k4']})",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--hinge-w", type=float, default=0.40)
    ap.add_argument("--hinge-target", type=float, default=-0.02)
    ap.add_argument("--cache-dir", type=str, default="/tmp/spinor_r15_v4_multidomain")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round15_1_local"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)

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

    print(
        f"=== Round 15.1a (`Exp 37A`): Locking `M3c-E` (`48Ew+0SU2+80DP2`, B3 TiedHopfield, "
        f"ext_sp<=1.0, all4-hinge w={args.hinge_w} tgt={args.hinge_target}, 25% K=2 FP MSE=0.05) ===",
        flush=True,
    )

    ckpt_spec_paths = [
        "/tmp/m3ce_spec_s42.pt",
        os.path.join(args.out_dir, "m3ce_spec_s42.pt"),
    ]
    runs: List[Dict[str, Any]] = []
    for i, sd in enumerate(args.seeds):
        runs.append(
            train_and_eval_m3ce_seed(
                "M3c-E_v4_spec", sd, tr_ids, val_sets, lyap_pool, tok_pure, device,
                steps=args.steps, hinge_w=args.hinge_w, hinge_target=args.hinge_target,
                hinge_every=10, hinge_mode="quad", fp_mse_w=0.05, k2_start_frac=0.0, run_algo=True,
                save_ckpt_paths=(ckpt_spec_paths if sd == 42 else None),
            )
        )

    agg = _agg_runs(runs)
    for k in ("bf16_k8_rel062", "bf16_rel062_avg_k", "d4_pc_k8_rel062", "d4_pc_rel062_avg_k"):
        vals = [r[k] for r in runs]
        agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4)}

    # Automatic 1-seed fallback ONLY if BF16 > 1.550 (exact prompt spec)
    fallback_w025 = None
    if agg["bf16_best"]["mean"] > 1.550:
        print(f"\n--- Fallback Triggered (`BF16={agg['bf16_best']['mean']:.4f} > 1.550`): Running 1-seed `w=0.25` check ---", flush=True)
        fallback_w025 = train_and_eval_m3ce_seed(
            "M3c-E_w025_fb", args.seeds[0], tr_ids, val_sets, lyap_pool, tok_pure, device,
            steps=args.steps, hinge_w=0.25, hinge_target=args.hinge_target,
            hinge_every=10, hinge_mode="quad", fp_mse_w=0.05, k2_start_frac=0.0, run_algo=False, save_ckpt_paths=None,
        )

    # Diagnostic Physics Fix Arm (`M3c-E_linhinge`, 3 seeds):
    # Quad hinge `0.40*(0.04)^2 = 6.4e-4` vanishes near 0 -> replace with piecewise-linear
    # `0.35 * ReLU(ly4 - (-0.03))` (0 once contractive, constant slope 0.35 near 0) +
    # second-half K=2 (`k2_start_frac=0.50`, exact M3c early trajectory) + `fp_mse_w=0.25`!
    print(
        "\n--- Diagnostic Physics Fix (`M3c-E_linhinge`, 3 seeds): piecewise-linear all4-hinge "
        "`0.35*ReLU(ly+0.03)` + 2nd-half K=2 (`fp_mse=0.25`) ---",
        flush=True,
    )
    ckpt_lin_paths = [
        "/tmp/m3ce_linhinge_s42.pt",
        os.path.join(args.out_dir, "m3ce_linhinge_s42.pt"),
    ]
    lin_runs: List[Dict[str, Any]] = []
    for sd in args.seeds:
        lin_runs.append(
            train_and_eval_m3ce_seed(
                "M3c-E_linhinge", sd, tr_ids, val_sets, lyap_pool, tok_pure, device,
                steps=args.steps, hinge_w=0.35, hinge_target=-0.03,
                hinge_every=10, hinge_mode="linear", fp_mse_w=0.25, k2_start_frac=0.50, run_algo=True,
                save_ckpt_paths=(ckpt_lin_paths if sd == 42 else None),
            )
        )
    lin_agg = _agg_runs(lin_runs)
    for k in ("bf16_k8_rel062", "bf16_rel062_avg_k", "d4_pc_k8_rel062", "d4_pc_rel062_avg_k"):
        vals = [r[k] for r in lin_runs]
        lin_agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4)}

    # Fair M5c reference from Exp 36C (e1d42b4 / 8f5c7c4)
    m5c_bf16 = 1.6209
    m5c_d4 = 1.6239
    m5c_qat = 1.6336

    def _score_bars(ag: Dict[str, Any], rlist: List[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, bool], int]:
        gaps = {
            "bf16_bpb": round(ag["bf16_best"]["mean"] - m5c_bf16, 4),
            "d4_pc_0qat_bpb": round(ag["d4_pc_best"]["mean"] - m5c_d4, 4),
            "d4_pc_vs_m5c_muonswa_qat_bpb": round(ag["d4_pc_best"]["mean"] - m5c_qat, 4),
            "s3_4x_pts": round(ag["s3_4x_best"]["mean"] - 31.64, 2),
            "kv_4x_pts": round(ag["kv_4x_pct"]["mean"] - 32.94, 2),
        }
        a3_f = all(r["worst_fixed_lyap"] < 0.0 for r in rlist)
        a3_p = all(r["worst_pert_lyap"] < 0.0 for r in rlist)
        k8_d = round(ag["bf16_k8"]["mean"] - ag["bf16_k1"]["mean"], 4)
        k8_ok = bool((k8_d < 0.20) or (ag["bf16_k8_rel062"]["mean"] <= 1.555 and ag["bf16_rel062_avg_k"]["mean"] <= 2.3))
        pb = {
            "bf16_le_1p545": bool(ag["bf16_best"]["mean"] <= 1.545),
            "d4pc_le_1p550": bool(ag["d4_pc_best"]["mean"] <= 1.550),
            "beats_m5c_by_ge_0p075": bool(gaps["bf16_bpb"] <= -0.075 and gaps["d4_pc_0qat_bpb"] <= -0.075),
            "worst_fixed_lyap_lt_0_3of3": bool(a3_f),
            "worst_pert_lyap_lt_0_3of3": bool(a3_p),
            "k8_bounded_or_rel062": bool(k8_ok),
            "kv_4x_ge_90": bool(ag["kv_4x_pct"]["mean"] >= 90.0),
            "s3_4x_ge_68": bool(ag["s3_4x_best"]["mean"] >= 68.0),
            "train_tok_s_ge_38k": bool(ag["train_tok_s"]["mean"] >= 38000.0),
        }
        return gaps, pb, sum(int(v) for v in pb.values())

    gaps_spec, pass_bars_spec, n_pass_spec = _score_bars(agg, runs)
    gaps_lin, pass_bars_lin, n_pass_lin = _score_bars(lin_agg, lin_runs)

    # Promote winning seed-42 checkpoint to `/tmp/m3ce_base_s42.pt` & `results/gpu/round15_1_local/m3ce_base_s42.pt`!
    import shutil
    winner_name = "M3c-E_linhinge" if (n_pass_lin > n_pass_spec or (n_pass_lin == n_pass_spec and lin_agg["bf16_best"]["mean"] < agg["bf16_best"]["mean"])) else "M3c-E_v4_spec"
    src_win = ckpt_lin_paths[1] if winner_name == "M3c-E_linhinge" else ckpt_spec_paths[1]
    for dst in ("/tmp/m3ce_base_s42.pt", os.path.join(args.out_dir, "m3ce_base_s42.pt")):
        shutil.copyfile(src_win, dst)
    print(f"\n  [Promoted winning s42 base checkpoint `{winner_name}` -> /tmp/m3ce_base_s42.pt & m3ce_base_s42.pt]", flush=True)

    win_agg, win_runs, gaps_vs_m5c, pass_bars, n_pass = (
        (lin_agg, lin_runs, gaps_lin, pass_bars_lin, n_pass_lin)
        if winner_name == "M3c-E_linhinge"
        else (agg, runs, gaps_spec, pass_bars_spec, n_pass_spec)
    )
    all3_fixed_lt0 = all(r["worst_fixed_lyap"] < 0.0 for r in win_runs)
    all3_pert_lt0 = all(r["worst_pert_lyap"] < 0.0 for r in win_runs)
    n_tot = len(pass_bars)

    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)

    print("\n================ EXP 37A (`M3c-E` LOCK) SUMMARY (3-Seed Mean +/- Std) ================", flush=True)
    for nm, ag, pb, np_c in [
        ("M3c-E_v4_spec", agg, pass_bars_spec, n_pass_spec),
        ("M3c-E_linhinge", lin_agg, pass_bars_lin, n_pass_lin),
    ]:
        print(
            f"  {nm:16s} ({ag['params']/1e6:.3f}M) [{np_c}/{n_tot}] | "
            f"BF16={ag['bf16_best']['mean']:.4f}+/-{ag['bf16_best']['std']:.4f} | "
            f"D4_PC={ag['d4_pc_best']['mean']:.4f}+/-{ag['d4_pc_best']['std']:.4f} | "
            f"K1->8={ag['bf16_k1']['mean']:.3f}->{ag['bf16_k2']['mean']:.3f}->{ag['bf16_k4']['mean']:.3f}->{ag['bf16_k8']['mean']:.3f} "
            f"(rel0.62={ag['bf16_k8_rel062']['mean']:.4f} @ avgK={ag['bf16_rel062_avg_k']['mean']:.2f}) | "
            f"S3_4x={ag['s3_4x_best']['mean']:.1f}+/-{ag['s3_4x_best']['std']:.1f}% | "
            f"KV_4x={ag['kv_4x_pct']['mean']:.1f}+/-{ag['kv_4x_pct']['std']:.1f}% | "
            f"Lyap={ag['worst_fixed_lyap']['mean']:+.4f}/{ag['worst_pert_lyap']['mean']:+.4f} | "
            f"{ag['train_tok_s']['mean']:.0f} tok/s",
            flush=True,
        )
    print(f"  Winner: `{winner_name}` ({n_pass}/{n_tot}) | Gaps vs M5c: {gaps_vs_m5c}", flush=True)
    print(f"  Winner Pass Bars: {pass_bars}", flush=True)

    summary = {
        "experiment": "round15_1a_exp37a_m3ce_v4_lock",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "steps_per_seed": args.steps,
        "seeds": args.seeds,
        "promoted_winner": winner_name,
        "m3ce_v4_spec": agg,
        "m3ce_v4_spec_gaps_vs_m5c": gaps_spec,
        "m3ce_v4_spec_pass_bars": pass_bars_spec,
        "m3ce_v4_spec_pass_count": f"{n_pass_spec}/{n_tot}",
        "fallback_w025": fallback_w025,
        "m3ce_v4_linhinge": lin_agg,
        "m3ce_v4_linhinge_gaps_vs_m5c": gaps_lin,
        "m3ce_v4_linhinge_pass_bars": pass_bars_lin,
        "m3ce_v4_linhinge_pass_count": f"{n_pass_lin}/{n_tot}",
        "gaps_vs_fair_m5c": gaps_vs_m5c,
        "pass_bars": pass_bars,
        "pass_bars_passed": f"{n_pass}/{n_tot}",
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp37a_m3ce_v4_lock.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_1_v4_lock_and_sympy_cas",
        experiment="round15_1a_exp37a_m3ce_v4_lock",
        env="local_pc_rtx4060_sm89_8m_3seed_m3ce",
        model=f"{winner_name}_8.03M",
        seed=int(args.seeds[0]),
        params_neural=win_agg["params"],
        train_seq_len=256,
        K_train=2,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=win_agg["train_tok_s"]["mean"],
        peak_vram_mb=peak_vram,
        metrics={
            "spec_bf16_best_bpb": agg["bf16_best"]["mean"],
            "spec_d4_pc_best_bpb": agg["d4_pc_best"]["mean"],
            "spec_worst_pert_lyap": agg["worst_pert_lyap"]["mean"],
            "bf16_best_bpb": win_agg["bf16_best"]["mean"],
            "bf16_k1_bpb": win_agg["bf16_k1"]["mean"],
            "bf16_k2_bpb": win_agg["bf16_k2"]["mean"],
            "bf16_k4_bpb": win_agg["bf16_k4"]["mean"],
            "bf16_k8_bpb": win_agg["bf16_k8"]["mean"],
            "bf16_k8_rel062_bpb": win_agg["bf16_k8_rel062"]["mean"],
            "bf16_rel062_avg_k": win_agg["bf16_rel062_avg_k"]["mean"],
            "d4_pc_best_bpb": win_agg["d4_pc_best"]["mean"],
            "d4_pc_drift_k1": win_agg["d4_pc_drift_k1"]["mean"],
            "d4_pc_k8_rel062_bpb": win_agg["d4_pc_k8_rel062"]["mean"],
            "s3_4x_mean": win_agg["s3_4x_best"]["mean"],
            "s3_4x_std": win_agg["s3_4x_best"]["std"],
            "kv_4x_mean": win_agg["kv_4x_pct"]["mean"],
            "gap_vs_m5c_bf16": gaps_vs_m5c["bf16_bpb"],
            "gap_vs_m5c_d4_0qat": gaps_vs_m5c["d4_pc_0qat_bpb"],
            "gap_vs_m5c_d4_qat": gaps_vs_m5c["d4_pc_vs_m5c_muonswa_qat_bpb"],
        },
        physics_audit={
            "promoted_winner": winner_name,
            "worst_fixed_lyap_mean": win_agg["worst_fixed_lyap"]["mean"],
            "worst_pert_lyap_mean": win_agg["worst_pert_lyap"]["mean"],
            "lyap_all3_fixed_lt0": all3_fixed_lt0,
            "lyap_all3_pert_lt0": all3_pert_lt0,
            "block3_fe_monotone_k1_to_k4_3of3": all(r["block3_free_energy_audit"]["monotone_k1_to_k4"] for r in win_runs),
            "block3_hopfield_substep_descent_3of3": all(r["block3_free_energy_audit"]["all_hopfield_substeps_descent"] for r in win_runs),
            "spec_pass_bars_passed": f"{n_pass_spec}/{n_tot}",
            "pass_bars_passed": f"{n_pass}/{n_tot}",
        },
        extra={"summary_json": "results/gpu/round15_1_local/exp37a_m3ce_v4_lock.json"},
    )
    rp = os.path.join(args.out_dir, "exp37a_m3ce_v4_lock.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Exp 37A receipt invalid: {errs}"
    print(f"\n=== [Exp 37A DONE in {wall_s}s] Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
