"""
Round 7 Phase 7.0 (Exp 19C — Track 7A / Gate 7A Converged Finalist Shootout):
4-Finalist Converged `V=1,024` BPE Prose + Regime A Zero-Shot OOV Copy Shootout (1 Parallel 4-Core Wave!).

In Exp 19 (`260` fine-tuning steps across `569` words), `trotter_g16_v2_copy` (`g=16, 64x48` + `tau_out` +
Per-Head Geodesic Tether + Geodesic Identity-Transport Skip) surged to `65.6%` Regime B / `96.9%` num copy /
`21.9%` OOV while ALL 7 other models (including `ALiBi-GPT` and `Flat-DeltaNet`) were still at `0%-3%`!

Exp 19C runs a single 4-core parallel wave with **converged `600`-step tool-agent fine-tuning** (`220` prose +
`600` tool steps = `820` total steps, ~`10x` sightings per `train_word`) across the 4 decisive `260K` finalists:
  1. `trotter_g4_base`     : Exact Round 6 baseline (`g=4, 16x12`, no `tau_out`, global scalar `ext_sp/loc`)
  2. `trotter_g16_v2_copy` : Round 7 Winner (`g=16, 64x48`, `tau_out`, Per-Head Tether, Geodesic Identity Skip)
  3. `flat_deltanet_4x1`   : Exact param/FLOP-matched `4L` Tied `Flat-Gated-DeltaNet` (`d=80, H=2, d_k=40, d_v=40`)
  4. `alibi_gpt_4x1`       : Exact param/FLOP-matched `4L` Tied `ALiBi-GPT` (`d=80, H=4, d_k=20`, full `O(T)` KV)

Also uses clean `self.readout(self.tau_out.clamp(0.25, 10.0) * s_flat)` so FLOP profiling (`513kF = 0.99x`),
activation geometry, and `SM89IntLinear` conversion are 100% transparent with zero special-casing!

Outputs:
  `cloud_lab/results/round7/exp19c_*_s42.json` (Schema v2.0) + `exp19c_summary.json`
"""

from __future__ import annotations
import concurrent.futures
import json
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Dict, Tuple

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

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import profile_flops_per_token  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import (  # noqa: E402
    PAD_ID,
    VOCAB_SIZE,
    TiedTrotterSpinorV2,
    audit_kick_toy,
    build_exp19_model,
    build_or_load_bpe1024_with_tags,
    eval_bpe_prose,
    eval_live_oov_agent,
    make_optimizer,
    sample_oov_tool_episode,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402


def _patch_transparent_tau_readout(model: nn.Module) -> None:
    """Use `self.readout(tau * s_flat)` so FLOP profiler & SM89IntLinear see exact 100% readout GEMM parity!"""
    if isinstance(model, TiedTrotterSpinorV2) and model.tau_out is not None:
        def _fwd(tokens: torch.Tensor, K=None, return_state: bool = False):
            B, T = tokens.shape
            kt = model.K_per_layer if K is None else int(K)
            h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
            s = normalize_s2(h_emb)
            h_last = h_emb
            for idx, blk in enumerate(model.blocks):
                h_anc = normalize_s2(h_emb) if idx == 0 else s
                for _ in range(kt):
                    s, h_last = blk.step_tick(s, h_anc)
            s_flat = s.reshape(B, T, model.d_model)
            logits = model.readout(model.tau_out.clamp(0.25, 10.0) * s_flat)
            out = {"logits": logits}
            if return_state:
                out["state"] = s
                out["h_last"] = h_last
            return out
        model.forward = _fwd  # type: ignore[method-assign]


def _run_converged_worker(args: Tuple[str, str, int, int, int]) -> Dict[str, Any]:
    mname, cache_path, seed, steps_19a, steps_19b = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 1990)

    data = build_or_load_bpe1024_with_tags(cache_path)
    tr_toks = data["train_tokens"]
    va_toks = data["val_tokens"]
    va_bpt = data["val_bytes_per_tok"]
    train_words = data["train_words"]
    test_words = data["test_words"]
    val_pool = data["val_pool"]

    model = build_exp19_model(mname, target_params=260_000)
    _patch_transparent_tau_readout(model)
    is_trotter = mname.startswith("trotter_")
    n_params, _ = count_params(model)

    x_prof = torch.from_numpy(va_toks[:48].copy()).unsqueeze(0)
    fl = profile_flops_per_token(model, x_prof, K=1 if is_trotter else None)

    # ---- Stage 1: V=1,024 Tied BPE Prose Pretraining ----
    t0 = time.perf_counter()
    model.train()
    opt = make_optimizer(model, lr=3.5e-3)
    B, T = 12, 48
    max_s = len(tr_toks) - T - 1
    for step in range(steps_19a):
        frac = step / max(1, steps_19a - 1)
        lr = 3.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        starts = rng.integers(0, max_s, size=B)
        xb = torch.from_numpy(np.stack([tr_toks[s : s + T] for s in starts], axis=0))
        yb = torch.from_numpy(np.stack([tr_toks[s + 1 : s + T + 1] for s in starts], axis=0))
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb)["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    wall_19a = round(time.perf_counter() - t0, 1)

    model.eval()
    p_fp32 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="fp32")
    p_pt4 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pt_w4a4", skip_readout=True)
    p_pc4 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pc_ptk_w4a4", skip_readout=True)
    p_fpt4 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pt_w4a4", skip_readout=False)

    # ---- Stage 2: Converged 600-Step Tool-Agent Fine-Tuning (train_words ONLY!) ----
    t1 = time.perf_counter()
    model.train()
    opt_ft = make_optimizer(model, lr=3.5e-3)
    B_ft, T_ft = 12, 48
    n_prose_ft = 2  # 17% prose retention + 83% tool traces (10 eps/step x 600 = 6,000 tool episodes!)
    max_s_ft = len(tr_toks) - T_ft - 1
    for step in range(steps_19b):
        frac = step / max(1, steps_19b - 1)
        lr = 3.5e-3 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt_ft.param_groups:
            pg["lr"] = lr

        x_np = np.full((B_ft, T_ft), PAD_ID, dtype=np.int64)
        y_np = np.full((B_ft, T_ft), -100, dtype=np.int64)
        p_starts = rng.integers(0, max_s_ft, size=n_prose_ft)
        for bi, s in enumerate(p_starts):
            x_np[bi] = tr_toks[s : s + T_ft]
            y_np[bi] = tr_toks[s + 1 : s + T_ft + 1]
        for bi in range(n_prose_ft, B_ft):
            ep = sample_oov_tool_episode(train_words, val_pool, tr_toks, rng, noise_lo=2, noise_hi=3)
            tids, am = ep["tokens"], ep["agent_mask"]
            L = min(T_ft, len(tids) - 1)
            x_np[bi, :L] = tids[:L]
            for ti in range(L):
                if am[ti + 1]:
                    y_np[bi, ti] = tids[ti + 1]

        opt_ft.zero_grad(set_to_none=True)
        logits = model(torch.from_numpy(x_np))["logits"]
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), torch.from_numpy(y_np).reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_ft.step()
    wall_19b = round(time.perf_counter() - t1, 1)

    model.eval()
    # Full 48-episode closed-loop evaluation on Regime B & Regime A (Zero-Shot OOV!)
    regB_1x = eval_live_oov_agent(model, train_words, val_pool, va_toks, "fp32", True, n_eps=48, noise_lo=2, noise_hi=3, seed=7901)
    regB_2x = eval_live_oov_agent(model, train_words, val_pool, va_toks, "fp32", True, n_eps=48, noise_lo=5, noise_hi=8, seed=7902)
    regB_pt4 = eval_live_oov_agent(model, train_words, val_pool, va_toks, "pt_w4a4", True, n_eps=48, noise_lo=2, noise_hi=3, seed=7901)

    regA_1x = eval_live_oov_agent(model, test_words, val_pool, va_toks, "fp32", True, n_eps=48, noise_lo=2, noise_hi=3, seed=7911)
    regA_2x = eval_live_oov_agent(model, test_words, val_pool, va_toks, "fp32", True, n_eps=48, noise_lo=5, noise_hi=8, seed=7912)
    regA_pt4 = eval_live_oov_agent(model, test_words, val_pool, va_toks, "pt_w4a4", True, n_eps=48, noise_lo=2, noise_hi=3, seed=7911)
    regA_pc4 = eval_live_oov_agent(model, test_words, val_pool, va_toks, "pc_ptk_w4a4", True, n_eps=48, noise_lo=2, noise_hi=3, seed=7911)
    regA_fpt4 = eval_live_oov_agent(model, test_words, val_pool, va_toks, "pt_w4a4", False, n_eps=48, noise_lo=2, noise_hi=3, seed=7911)

    x_g = torch.from_numpy(np.stack([va_toks[i * 48 : (i + 1) * 48] for i in range(4)], axis=0))
    geom = analyze_activation_geometry(model, x_g, K=1)
    kick = audit_kick_toy(model, x_g[:2], eps=0.05) if is_trotter else None
    prose_ret = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="fp32")
    tau_val = round(float(model.tau_out.item()), 4) if (is_trotter and model.tau_out is not None) else 1.0

    row = {
        "model": mname,
        "params": int(n_params),
        "flops_per_tok_k": round(fl["flops_per_tok_k"], 2),
        "effective_reuse": round(fl["effective_reuse"], 2),
        "wall_19a_s": wall_19a,
        "wall_19b_s": wall_19b,
        "tau_out": tau_val,
        "prose_pre_fp32_bpb": p_fp32["bpb"],
        "prose_pre_t5e_pt_w4_bpb": p_pt4["bpb"],
        "prose_pre_t5e_pc_w4_bpb": p_pc4["bpb"],
        "prose_pre_full_pt_w4_bpb": p_fpt4["bpb"],
        "prose_retention_bpb": prose_ret["bpb"],
        "regime_b_1x_fp32": regB_1x,
        "regime_b_2x_fp32": regB_2x,
        "regime_b_1x_t5e_pt_w4": regB_pt4,
        "regime_a_oov_1x_fp32": regA_1x,
        "regime_a_oov_2x_fp32": regA_2x,
        "regime_a_oov_1x_t5e_pt_w4": regA_pt4,
        "regime_a_oov_1x_t5e_pc_w4": regA_pc4,
        "regime_a_oov_1x_full_pt_w4": regA_fpt4,
        "peak_s_act": round(float(geom["peak_s_act"]["s_act"]), 2),
        "peak_s_resid": round(float(geom["peak_s_resid_lower_bound"]["s_resid_sq_lower_bound"]), 2),
        "peak_kappa4": round(float(geom["peak_excess_kurtosis"]["excess_kurtosis"]), 2),
        "so3_kick": kick,
    }
    print(
        f"[CONVERGED | {mname:20s} | {n_params:,}p | {fl['flops_per_tok_k']:5.0f}kF ({fl['effective_reuse']:.2f}x) | tau={tau_val:.2f}] "
        f"Prose={p_fp32['bpb']:.4f} (PT4={p_pt4['bpb']:.4f})\n"
        f"    RegB(1x/2x/PT4)={100*regB_1x['all_acc']:5.1f}%/{100*regB_2x['all_acc']:5.1f}%/{100*regB_pt4['all_acc']:5.1f}% "
        f"| RegA-OOV(1x/2x/PT4/PC4/FullPT4)={100*regA_1x['all_acc']:5.1f}%/{100*regA_2x['all_acc']:5.1f}%/"
        f"{100*regA_pt4['all_acc']:5.1f}%/{100*regA_pc4['all_acc']:5.1f}%/{100*regA_fpt4['all_acc']:5.1f}% "
        f"| OOV_w1={100*regA_1x['word1_copy_acc']:5.1f}% num1={100*regA_1x['num1_copy_acc']:5.1f}% "
        f"| S_act={row['peak_s_act']:.1f} k4={row['peak_kappa4']:+.1f} ({wall_19a+wall_19b:.0f}s)",
        flush=True,
    )
    return row


def main():
    t0 = time.perf_counter()
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round7")
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, "bpe1024_tags_cache.npz")
    data = build_or_load_bpe1024_with_tags(cache_path)

    finalists = ["trotter_g4_base", "trotter_g16_v2_copy", "flat_deltanet_4x1", "alibi_gpt_4x1"]
    s19a, s19b = 220, 600
    results: Dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        futs = [ex.submit(_run_converged_worker, (m, cache_path, 42, s19a, s19b)) for m in finalists]
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            results[row["model"]] = row

    ordered = {k: results[k] for k in finalists}
    for mname, row in ordered.items():
        rec = make_receipt_v2(
            sprint="round7_phase70_track7a_converged",
            experiment="exp19c_converged_oov_finalists",
            env="cloud_cpu_4core",
            model=mname,
            seed=42,
            params_neural=row["params"],
            train_seq_len=48,
            K_train=1 if mname.startswith("trotter_") else 4,
            steps=s19a + s19b,
            wall_clock_s=round(row["wall_19a_s"] + row["wall_19b_s"], 1),
            tokens_per_sec_train=round((s19b * 12 * 48) / max(1.0, row["wall_19b_s"]), 1),
            metrics={
                "val_metric_name": "regime_a_oov_converged_live_acc",
                "val_1x": row["regime_a_oov_1x_fp32"]["all_acc"],
                "val_2x": row["regime_a_oov_2x_fp32"]["all_acc"],
                "val_4x": None,
                "val_8x": None,
                "ood_drop_4x": None,
                "q15_metric": None,
                "w8a8_metric": None,
                "w4a4_metric": row["regime_a_oov_1x_t5e_pt_w4"]["all_acc"],
                "oov_pc_w4a4": row["regime_a_oov_1x_t5e_pc_w4"]["all_acc"],
                "oov_full_pt_w4a4": row["regime_a_oov_1x_full_pt_w4"]["all_acc"],
                "oov_word1_fp32": row["regime_a_oov_1x_fp32"]["word1_copy_acc"],
                "regime_b_1x_fp32": row["regime_b_1x_fp32"]["all_acc"],
                "regime_b_1x_pt_w4": row["regime_b_1x_t5e_pt_w4"]["all_acc"],
                "prose_pre_fp32_bpb": row["prose_pre_fp32_bpb"],
                "prose_pre_t5e_pt_w4_bpb": row["prose_pre_t5e_pt_w4_bpb"],
            },
            physics_audit={
                "flops_per_tok_k": row["flops_per_tok_k"],
                "effective_reuse": row["effective_reuse"],
                "peak_s_act": row["peak_s_act"],
                "peak_s_resid": row["peak_s_resid"],
                "peak_kappa4": row["peak_kappa4"],
                "tau_out": row["tau_out"],
                "so3_kick": row["so3_kick"],
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp19c_{mname}_s42.json"))

    summary = {
        "experiment": "exp19c_converged_oov_finalists",
        "steps_prose": s19a,
        "steps_agent": s19b,
        "n_train_words": len(data["train_words"]),
        "n_test_oov_words": len(data["test_words"]),
        "total_wall_s": round(time.perf_counter() - t0, 1),
        "models": ordered,
    }
    sp = os.path.join(out_dir, "exp19c_summary.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Exp 19C converged summary -> {sp} in {summary['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
