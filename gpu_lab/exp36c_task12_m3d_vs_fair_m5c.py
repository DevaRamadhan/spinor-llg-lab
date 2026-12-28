"""
Round 15 (`Exp 36C` Tasks 1 & 2) — Final `M3d_v4_final` vs. Bulletproof Fair `M5c_flat_deltanet_L4`
====================================================================================================
Closes Cloud Gemini's `3140b64` Audit Catches #1, #2, and #3 in one clean ~14-min RTX 4060 gate:

  - **Task 36C-1 (`M3d_v4_final`, `~8.03M`, `L=4, H=128`, `3` seeds `42, 43, 44`, `600` steps):**
      * Glial head split: `32 Ewald + 16 Unitary SU(2) Assoc Scan + 80 DeltaProduct-2 (beta_1,beta_2 in (0,2))`
      * Blocks `0..2`: `bounded_glu` (`d_ff = 376`)
      * Looped Block `3`: `TiedHopfieldFFN` (`d_hop = 1,128`, `w_hop` Muon `spec_scale = 1.0`) + `block3_free_energy`
      * ZERO `v3.2` bolt-ons, ZERO hinge!
      * Automatic Fallback Sub-Arm (`M3d_top_hinge`, 1 seed `s42`): runs ONLY if `M3d` `worst_pert_lyap >= 0`,
        applying light `0.40` Lyapunov hinge STRICTLY on Block 3 (Blocks `0..2` detached / untouched!).
  - **Task 36C-2 (`M5c_flat_deltanet_L4`, `~8.059M`, EXACT Shallow-Wide `L=4, d=384, n_heads=8, d_k=48, d_v=48, SwiGLU`):**
      * Quick 1-seed (`s42`) LR sweep over `base_lr in {0.004, 0.012, 0.020}` (`muon_lr = 0.028`) so Flat DeltaNet
        gets its true optimal LR!
      * Full `3`-seed run (`42, 43, 44`) at the winning LR!
      * Fixed `10%`-tail `Dual-D_4 PC` STE QAT using `V32HybridMuonAdamW + SWA` from exact 90% snapshot!

Outputs (strictly inside `results/gpu/round15_v4_local/`):
  - `results/gpu/round15_v4_local/exp36c_task12_m3d_vs_fair_m5c.json`
  - `results/gpu/round15_v4_local/exp36c_task12_m3d_vs_fair_m5c.result_v2.json`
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

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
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
    compute_v4_or_flat_lyap,
    convert_any_model_to_dual_d4_pc,
)
from gpu_lab.models_spinor_v4_r15c import (  # noqa: E402
    SpinorV4FinalM3d,
    build_m3d_model,
    build_m5c_flat_l4_model,
    run_dual_d4_pc_muon_swa_qat,
    verify_su2_assoc_scan_vs_complex2x2,
)


@torch.no_grad()
def audit_m3d_or_flat_lyap_all4(
    model: nn.Module, tok_pure: PureByteLevelBPE, device: torch.device, T_slice: int = 64
) -> Dict[str, Any]:
    """Exact 4-domain True Geodesic `(S^2)^H` Dual-Lyapunov for `SpinorV4FinalM3d` (and normalized flat for `M5c`)."""
    def _enc(txts: List[str]) -> torch.Tensor:
        return torch.tensor([tok_pure.encode_ids(t)[:T_slice] for t in txts if len(tok_pure.encode_ids(t)) >= T_slice], dtype=torch.long, device=device)

    domains = {
        "wiki_4blk": _enc(WIKI_BLOCKS_R6[:4]),
        "stem": _enc(ENGLISH_STEM_BLOCKS),
        "math": _enc(MATH_BLOCKS),
        "python_code": _enc(PYTHON_CODE_BLOCKS),
    }
    by_dom: Dict[str, Dict[str, float]] = {}
    for dname, xb in domains.items():
        if isinstance(model, SpinorV4FinalM3d):
            model.eval()
            B, T = xb.shape
            L = len(model.blocks)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_emb = model.embed(xb).reshape(B, T, model.n_heads, 3)
                with torch.amp.autocast("cuda", enabled=False):
                    s0 = normalize_s2(h_emb.float())
                    gen = torch.Generator(device="cpu").manual_seed(2026)
                    noise = torch.randn(s0.shape, generator=gen, dtype=torch.float32).to(s0.device)
                    s0_k = normalize_s2(s0 + noise * 0.05)
                    d0 = float((s0_k - s0).norm(dim=-1).mean().item())
                s_clean, _, _, _ = model.rollout_states(s0, s0, K_top=1)
                s_fix, _, _, _ = model.rollout_states(s0_k, s0, K_top=1)
                s_pert, _, _, _ = model.rollout_states(s0_k, s0_k, K_top=1)
            d_fix = float((normalize_s2(s_fix.float()) - normalize_s2(s_clean.float())).norm(dim=-1).mean().item())
            d_pert = float((normalize_s2(s_pert.float()) - normalize_s2(s_clean.float())).norm(dim=-1).mean().item())
            by_dom[dname] = {
                "fixed_s0": round(math.log(max(d_fix, 1e-12) / max(d0, 1e-12)) / float(L), 4),
                "perturbed_s0": round(math.log(max(d_pert, 1e-12) / max(d0, 1e-12)) / float(L), 4),
            }
        else:
            by_dom[dname] = compute_v4_or_flat_lyap(model, xb, eps=0.05, seed=2026)

    return {
        "worst_fixed_s0": max(v["fixed_s0"] for v in by_dom.values()),
        "worst_perturbed_s0": max(v["perturbed_s0"] for v in by_dom.values()),
        "by_domain": by_dom,
    }


def compute_diff_block3_only_lyap(mdl: SpinorV4FinalM3d, xh: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    """Differentiable perturbed-s0 Lyapunov strictly through Block 3 (Blocks 0..2 detached / untouched!)."""
    B, T = xh.shape
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s0 = normalize_s2(mdl.embed(xh).reshape(B, T, mdl.n_heads, 3).float())
            noise = torch.randn_like(s0)
            s0_k = normalize_s2(s0 + noise * float(eps))
            d0 = (s0_k - s0).norm(dim=-1).mean().clamp_min(1e-6)
            sc, pc, mc = s0, torch.ones((B, T, mdl.n_heads, 1), device=s0.device), s0
            sk, pk, mk = s0_k, torch.ones((B, T, mdl.n_heads, 1), device=s0.device), s0_k
            for idx in range(mdl.n_layers - 1):
                sc, pc, mc = mdl.blocks[idx](sc, pc, mc, (s0 if idx == 0 else sc), s0, wy_mode=mdl.wy_mode)
                sk, pk, mk = mdl.blocks[idx](sk, pk, mk, (s0_k if idx == 0 else sk), s0_k, wy_mode=mdl.wy_mode)
    # Only Block 3 runs with autograd enabled!
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        sc_o, _, _ = mdl.blocks[-1](sc.detach(), pc.detach(), mc.detach(), sc.detach(), s0.detach(), wy_mode=mdl.wy_mode)
        sk_o, _, _ = mdl.blocks[-1](sk.detach(), pk.detach(), mk.detach(), sk.detach(), s0_k.detach(), wy_mode=mdl.wy_mode)
    d_out = (normalize_s2(sk_o.float()) - normalize_s2(sc_o.float())).norm(dim=-1).mean().clamp_min(1e-8)
    return torch.log(d_out / d0) / float(mdl.n_layers)


def train_and_eval_arm(
    arm_id: str,
    kind: str,  # "m3d" | "m5c"
    seed: int,
    tr_ids: np.ndarray,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    lyap_pool: List[torch.Tensor],
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    steps: int = 600,
    s3_steps: int = 420,
    kv_steps: int = 380,
    base_lr: float = 0.020,
    muon_lr: float = 0.032,
    top_hinge_w: float = 0.0,
    run_algo: bool = True,
    run_qat: bool = False,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 2000)

    mdl = build_m3d_model(8192, algo_small=False).to(device) if kind == "m3d" else build_m5c_flat_l4_model(8192, algo_small=False).to(device)
    mdl.wy_mode = "wy_train"
    n_p, _ = count_params(mdl)
    is_m3d = isinstance(mdl, SpinorV4FinalM3d)

    opt = V32HybridMuonAdamW(mdl, base_lr=base_lr, muon_lr=muon_lr, wd=0.05)
    if is_m3d:
        # Cloud Exp 36C lock: TiedHopfieldFFN `w_hop` uses symmetric Muon `spec_scale = 1.0`!
        opt.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt.muon_params]
    swa = SWAAccumulator()

    B_tr, T_tr = 16, 256
    max_s = len(tr_ids) - T_tr - 1
    qat_fork_step = int(0.90 * steps)
    snap_90: Optional[Dict[str, torch.Tensor]] = None

    mdl.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(steps):
        if run_qat and step == qat_fork_step:
            snap_90 = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        starts = rng.integers(0, max_s, size=B_tr)
        xb = torch.from_numpy(np.stack([tr_ids[s : s + T_tr].astype(np.int64) for s in starts])).to(device)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + T_tr + 1].astype(np.int64) for s in starts])).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_m3d:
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

        # Optional fallback: light `0.40` Lyapunov hinge STRICTLY on Block 3 (never Blocks 0..2!)
        if is_m3d and top_hinge_w > 0.0 and step >= 40 and (step % 10 == 0):
            xh = lyap_pool[(step // 10) % len(lyap_pool)]
            ly3 = compute_diff_block3_only_lyap(mdl, xh, eps=0.05)
            h_loss = top_hinge_w * F.relu(ly3 - (-0.05)).pow(2)
            if h_loss.requires_grad and float(h_loss.item()) > 0.0:
                h_loss.backward()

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

    # Fair Muon+SWA 10%-tail Dual-D_4 STE QAT for M5c!
    d4_qat_eval = None
    if run_qat and snap_90 is not None:
        m_qat = run_dual_d4_pc_muon_swa_qat(
            mdl, snap_90, tr_ids, device,
            total_steps=steps, fork_step=qat_fork_step,
            batch_size=B_tr, seq_len=T_tr,
            base_lr=base_lr, muon_lr=muon_lr, wd=0.05, seed=seed + 777,
        )
        m_qat_d4, _ = convert_any_model_to_dual_d4_pc(m_qat, use_double_had32_readout=True, per_channel=True)
        m_qat_d4 = m_qat_d4.to(device).eval()
        d4_qat_eval = eval_3domain_k_curve(m_qat_d4, val_sets, k_list=(1,))
        del m_qat, m_qat_d4, snap_90

    # Block-3 Free Energy check on Wiki val slice
    fe_mean = None
    if is_m3d:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_fe = mdl(val_sets["wiki"][0][:4, :64], K_top=2, return_energy=True)
            fe_mean = round(float(o_fe["free_energy_block3"].mean().item()), 3)

    lyap = audit_m3d_or_flat_lyap_all4(mdl, tok_pure, device, T_slice=64)
    del mdl, opt
    torch.cuda.empty_cache()

    s3_1x = kv_1x = kv_4x = 0.0
    s3_k = {"K1": 0.0, "K2": 0.0, "K4": 0.0, "K8": 0.0}
    if run_algo:
        # 4x OOD Non-Abelian S_3 (T=16 -> 64)
        torch.manual_seed(seed + 540); rng_s3 = np.random.default_rng(seed + 540)
        m_s3 = build_m3d_model(16, algo_small=True).to(device) if kind == "m3d" else build_m5c_flat_l4_model(16, algo_small=True).to(device)
        m_s3.wy_mode = "seq"
        opt_s3 = V32HybridMuonAdamW(m_s3, base_lr=base_lr if kind == "m5c" else 0.018, muon_lr=0.028 if kind == "m5c" else 0.034, wd=0.02)
        if kind == "m3d":
            opt_s3.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt_s3.muon_params]
        m_s3.train()
        for step in range(s3_steps):
            opt_s3.set_lr_factor(wsd_lr_factor(step, s3_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
            xb, yb = sample_s3_batch(32, 16, rng_s3); xb, yb = xb.to(device), yb.to(device)
            opt_s3.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m_s3(xb, K_top=1)["logits"][:, :, :6].reshape(-1, 6), yb.reshape(-1))
            loss.backward(); torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0); opt_s3.step()
        m_s3.eval(); rng_ev = np.random.default_rng(99540 + seed)
        with torch.no_grad():
            x1, y1 = sample_s3_batch(128, 16, rng_ev); x4, y4 = sample_s3_batch(128, 64, rng_ev)
            x1, y1, x4, y4 = x1.to(device), y1.to(device), x4.to(device), y4.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s3_1x = round(100.0 * (m_s3(x1, K_top=1)["logits"][:, :, :6].argmax(-1) == y1).float().mean().item(), 2)
                for kt in ((1,) if kind == "m5c" else (1, 2, 4, 8)):
                    s3_k[f"K{kt}"] = round(100.0 * (m_s3(x4, K_top=kt)["logits"][:, :, :6].argmax(-1) == y4).float().mean().item(), 2)
                if kind == "m5c":
                    for kt in (2, 4, 8):
                        s3_k[f"K{kt}"] = s3_k["K1"]
        del m_s3, opt_s3

        # 4x OOD KV Overwrite (8 -> 32 pairs)
        torch.manual_seed(seed + 541); rng_kv = np.random.default_rng(seed + 541)
        m_kv = build_m3d_model(40, algo_small=True).to(device) if kind == "m3d" else build_m5c_flat_l4_model(40, algo_small=True).to(device)
        m_kv.wy_mode = "seq"
        opt_kv = V32HybridMuonAdamW(m_kv, base_lr=base_lr if kind == "m5c" else 0.015, muon_lr=0.025 if kind == "m5c" else 0.030, wd=0.02)
        if kind == "m3d":
            opt_kv.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt_kv.muon_params]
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
        "arm_id": arm_id, "builder_id": kind, "seed": seed, "params": int(n_p),
        "base_lr": base_lr, "muon_lr": muon_lr, "top_hinge_w": top_hinge_w,
        "train_wall_s": train_s, "train_tok_s": train_tok_s,
        "bf16_k1": bf_m["K1"], "bf16_k2": bf_m["K2"], "bf16_k4": bf_m["K4"], "bf16_k8": bf_m["K8"],
        "bf16_best": bf_m["best_k_bpb"], "bf16_best_k": bf_m["best_k"],
        "bf16_per_domain": bf16_eval["per_domain"],
        "d4_pc_k1": d4_m["K1"], "d4_pc_k2": d4_m["K2"], "d4_pc_k4": d4_m["K4"], "d4_pc_k8": d4_m["K8"],
        "d4_pc_best": d4_m["best_k_bpb"], "d4_pc_drift_k1": round(d4_m["K1"] - bf_m["K1"], 4),
        "d4_pc_qat_k1": d4_qat_eval["mean_3dom"]["K1"] if d4_qat_eval is not None else None,
        "d4_pc_packed_mb": d4_aud["packed_mb"],
        "block3_free_energy_mean": fe_mean,
        "s3_1x_pct": s3_1x, "s3_4x_k1": s3_k["K1"], "s3_4x_k2": s3_k["K2"], "s3_4x_k4": s3_k["K4"], "s3_4x_k8": s3_k["K8"],
        "s3_4x_best": max(s3_k.values()), "kv_1x_pct": kv_1x, "kv_4x_pct": kv_4x,
        "worst_fixed_lyap": lyap["worst_fixed_s0"], "worst_pert_lyap": lyap["worst_perturbed_s0"],
        "lyap_by_domain": lyap["by_domain"],
    }
    qs = f" QAT_MuonSWA={res['d4_pc_qat_k1']:.4f}" if res["d4_pc_qat_k1"] is not None else ""
    print(
        f"  [{arm_id:24s} s{seed}] {train_tok_s:6.0f} tok/s | "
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

    print("=== Exp 36C Tasks 1 & 2: M3d_v4_final (SU(2) Scan + Block-3 Hopfield) vs. Fair M5c_flat_deltanet_L4 ===", flush=True)
    su2_check = verify_su2_assoc_scan_vs_complex2x2(device)
    assert su2_check["pass"], f"SU(2) scan check failed: {su2_check}"
    print(f"  [SU(2) Scan Parity] {su2_check}", flush=True)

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

    # --- TASK 36C-1: M3d_v4_final (3 seeds) ---
    print(f"\n--- Task 36C-1: `M3d_v4_final` (32 Ewald + 16 SU(2) + 80 DP2, Block 3 TiedHopfield, seeds={args.seeds}) ---", flush=True)
    m3d_runs = [
        train_and_eval_arm("M3d_v4_final", "m3d", sd, tr_ids, val_sets, lyap_pool, tok_pure, device,
                           steps=args.steps, base_lr=0.020, muon_lr=0.032, top_hinge_w=0.0, run_algo=True, run_qat=False)
        for sd in args.seeds
    ]
    m3d_agg = _agg_runs(m3d_runs)

    # Conditional Fallback: ONLY if M3d worst_pert_lyap >= 0, run 1-seed M3d_top_hinge (Block 3 only!)
    m3d_top_hinge_run = None
    if m3d_agg["worst_pert_lyap"]["mean"] >= 0.0:
        print(f"\n--- Fallback Triggered (`M3d` pert_lyap={m3d_agg['worst_pert_lyap']['mean']:+.4f} >= 0): Running 1-seed `M3d_top_hinge` (w=0.40 strictly on Block 3!) ---", flush=True)
        m3d_top_hinge_run = train_and_eval_arm(
            "M3d_top_hinge", "m3d", args.seeds[0], tr_ids, val_sets, lyap_pool, tok_pure, device,
            steps=args.steps, base_lr=0.020, muon_lr=0.032, top_hinge_w=0.40, run_algo=False, run_qat=False,
        )

    # --- TASK 36C-2: Bulletproof Fair M5c_flat_deltanet_L4 (1-seed LR sweep + 3-seed winner + Muon+SWA 10%-QAT) ---
    print("\n--- Task 36C-2: `M5c_flat_deltanet_L4` 1-seed LR sweep (`base_lr in {0.004, 0.012, 0.020}`, `muon_lr=0.028`) ---", flush=True)
    sweep_lrs = [0.004, 0.012, 0.020]
    sweep_runs: Dict[str, Dict[str, Any]] = {}
    for blr in sweep_lrs:
        r = train_and_eval_arm(
            f"M5c_sweep_lr{blr:.3f}", "m5c", args.seeds[0], tr_ids, val_sets, lyap_pool, tok_pure, device,
            steps=args.steps, base_lr=blr, muon_lr=0.028, run_algo=True, run_qat=True,
        )
        sweep_runs[f"{blr:.3f}"] = r

    best_lr_str = min(sweep_runs, key=lambda k: sweep_runs[k]["bf16_best"])
    best_blr = float(best_lr_str)
    print(f"\n--- `M5c_flat_deltanet_L4` winning LR = `base_lr={best_blr:.3f}` (BF16={sweep_runs[best_lr_str]['bf16_best']:.4f}); running remaining seeds {args.seeds[1:]} ---", flush=True)
    m5c_runs = [sweep_runs[best_lr_str]]
    m5c_runs[0]["arm_id"] = "M5c_flat_deltanet_L4"
    for sd in args.seeds[1:]:
        m5c_runs.append(train_and_eval_arm(
            "M5c_flat_deltanet_L4", "m5c", sd, tr_ids, val_sets, lyap_pool, tok_pure, device,
            steps=args.steps, base_lr=best_blr, muon_lr=0.028, run_algo=True, run_qat=True,
        ))
    m5c_agg = _agg_runs(m5c_runs)

    # Pass bars & honest gaps
    gap_bf16 = round(m3d_agg["bf16_best"]["mean"] - m5c_agg["bf16_best"]["mean"], 4)
    gap_d4_zeroqat = round(m3d_agg["d4_pc_best"]["mean"] - m5c_agg["d4_pc_best"]["mean"], 4)
    gap_d4_qat = round(m3d_agg["d4_pc_best"]["mean"] - m5c_agg["d4_pc_qat_k1"]["mean"], 4)
    m3d_pass_bars = {
        "bf16_le_1p545": bool(m3d_agg["bf16_best"]["mean"] <= 1.545),
        "d4pc_le_1p550": bool(m3d_agg["d4_pc_best"]["mean"] <= 1.550),
        "worst_fixed_lyap_lt_0": bool(m3d_agg["worst_fixed_lyap"]["mean"] < 0.0),
        "worst_pert_lyap_lt_0": bool(m3d_agg["worst_pert_lyap"]["mean"] < 0.0),
        "s3_4x_mean_ge_85": bool(m3d_agg["s3_4x_best"]["mean"] >= 85.0),
        "s3_4x_std_lt_10": bool(m3d_agg["s3_4x_best"]["std"] < 10.0),
        "kv_4x_ge_90": bool(m3d_agg["kv_4x_pct"]["mean"] >= 90.0),
        "k8_drift_lt_0p25": bool((m3d_agg["bf16_k8"]["mean"] - m3d_agg["bf16_k1"]["mean"]) < 0.25),
    }

    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)

    print("\n================ EXP 36C TASKS 1 & 2 SUMMARY (3-Seed Mean +/- Std) ================", flush=True)
    for lbl, ag in [("M3d_v4_final", m3d_agg), ("M5c_flat_deltanet_L4", m5c_agg)]:
        qs = f" | QAT={ag['d4_pc_qat_k1']['mean']:.4f}+/-{ag['d4_pc_qat_k1']['std']:.4f}" if "d4_pc_qat_k1" in ag else ""
        print(
            f"{lbl:22s} ({ag['params']/1e6:.3f}M) | "
            f"BF16={ag['bf16_best']['mean']:.4f}+/-{ag['bf16_best']['std']:.4f} | "
            f"D4_PC={ag['d4_pc_best']['mean']:.4f}+/-{ag['d4_pc_best']['std']:.4f}{qs} | "
            f"K1->8={ag['bf16_k1']['mean']:.3f}->{ag['bf16_k2']['mean']:.3f}->{ag['bf16_k4']['mean']:.3f}->{ag['bf16_k8']['mean']:.3f} | "
            f"S3_4x={ag['s3_4x_best']['mean']:.1f}+/-{ag['s3_4x_best']['std']:.1f}% | "
            f"KV_4x={ag['kv_4x_pct']['mean']:.1f}+/-{ag['kv_4x_pct']['std']:.1f}% | "
            f"Lyap={ag['worst_fixed_lyap']['mean']:+.3f}/{ag['worst_pert_lyap']['mean']:+.3f}",
            flush=True,
        )
    print(f"Gaps (M3d - M5c): BF16={gap_bf16:+.4f}, D4_PC(0-QAT)={gap_d4_zeroqat:+.4f}, D4_PC(MuonSWA-QAT)={gap_d4_qat:+.4f}", flush=True)
    print(f"M3d Pass Bars: {m3d_pass_bars}", flush=True)

    summary = {
        "experiment": "round15_exp36c_task12_m3d_vs_fair_m5c",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "steps_per_seed": args.steps,
        "seeds": args.seeds,
        "su2_assoc_scan_check": su2_check,
        "m3d_v4_final": m3d_agg,
        "m3d_top_hinge_fallback": m3d_top_hinge_run,
        "m5c_lr_sweep_s42": {k: {"bf16_best": v["bf16_best"], "d4_pc_best": v["d4_pc_best"], "d4_pc_qat_k1": v["d4_pc_qat_k1"], "s3_4x_best": v["s3_4x_best"], "kv_4x_pct": v["kv_4x_pct"]} for k, v in sweep_runs.items()},
        "m5c_winning_base_lr": best_blr,
        "m5c_flat_deltanet_L4": m5c_agg,
        "gaps_m3d_minus_m5c": {
            "bf16_bpb": gap_bf16,
            "d4_pc_zeroqat_bpb": gap_d4_zeroqat,
            "d4_pc_muonswa_qat_bpb": gap_d4_qat,
            "s3_4x_pts": round(m3d_agg["s3_4x_best"]["mean"] - m5c_agg["s3_4x_best"]["mean"], 2),
            "kv_4x_pts": round(m3d_agg["kv_4x_pct"]["mean"] - m5c_agg["kv_4x_pct"]["mean"], 2),
        },
        "m3d_pass_bars": m3d_pass_bars,
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp36c_task12_m3d_vs_fair_m5c.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_exp36c_v4_lock",
        experiment="round15_exp36c_task12_m3d_vs_fair_m5c",
        env="local_pc_rtx4060_sm89_8m_3seed_m3d_vs_m5c",
        model="M3d_v4_final_vs_M5c_flat_L4",
        seed=int(args.seeds[0]),
        params_neural=m3d_agg["params"],
        train_seq_len=256,
        K_train=2,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=m3d_agg["train_tok_s"]["mean"],
        peak_vram_mb=peak_vram,
        metrics={
            "m3d_bf16_best": m3d_agg["bf16_best"]["mean"],
            "m3d_d4pc_best": m3d_agg["d4_pc_best"]["mean"],
            "m3d_bf16_k8": m3d_agg["bf16_k8"]["mean"],
            "m3d_s3_4x_mean": m3d_agg["s3_4x_best"]["mean"],
            "m3d_s3_4x_std": m3d_agg["s3_4x_best"]["std"],
            "m3d_kv_4x_mean": m3d_agg["kv_4x_pct"]["mean"],
            "m5c_winning_base_lr": best_blr,
            "m5c_bf16_best": m5c_agg["bf16_best"]["mean"],
            "m5c_d4pc_zeroqat": m5c_agg["d4_pc_best"]["mean"],
            "m5c_d4pc_muonswa_qat": m5c_agg["d4_pc_qat_k1"]["mean"],
            "m5c_s3_4x_mean": m5c_agg["s3_4x_best"]["mean"],
            "m5c_kv_4x_mean": m5c_agg["kv_4x_pct"]["mean"],
            "gap_bf16_m3d_minus_m5c": gap_bf16,
            "gap_d4pc_zeroqat_m3d_minus_m5c": gap_d4_zeroqat,
            "gap_d4pc_muonswa_qat_m3d_minus_m5c": gap_d4_qat,
        },
        physics_audit={
            "m3d_worst_fixed_lyap": m3d_agg["worst_fixed_lyap"]["mean"],
            "m3d_worst_pert_lyap": m3d_agg["worst_pert_lyap"]["mean"],
            "m3d_top_hinge_pert_lyap": m3d_top_hinge_run["worst_pert_lyap"] if m3d_top_hinge_run is not None else None,
            "m3d_pass_bars_count": f"{sum(m3d_pass_bars.values())}/{len(m3d_pass_bars)}",
            "su2_assoc_scan_err": su2_check["su2_assoc_vs_2x2_max_err"],
        },
        extra={"summary_json": "results/gpu/round15_v4_local/exp36c_task12_m3d_vs_fair_m5c.json"},
    )
    rp = os.path.join(args.out_dir, "exp36c_task12_m3d_vs_fair_m5c.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Task 36C-1/2 receipt invalid: {errs}"
    print(f"\n=== [Tasks 36C-1 & 2 DONE in {wall_s}s] Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
