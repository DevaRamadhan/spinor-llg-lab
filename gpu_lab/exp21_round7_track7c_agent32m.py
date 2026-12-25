"""
Round 7 Phase 7.1 (Track 7C-2) — `32.00M` `trotter_4x1_v2_bpe_32m` Live Multi-Step Tool-Calling
Showdown across BOTH Regime A (Zero-Shot OOV `575` Unseen Test Words) & Regime B (`2.06M` Entities)!

Loads `results/gpu/round7/track7c/trotter_4x1_v2_bpe_32m_s42.pt`, fine-tunes under the EXACT
Track 6B protocol (`1,200` steps x `16 x 512`, `0.90 ce_tool + 0.10 ce_wiki`, `n_wiki=2`, `14` tool
eps/step on `2,296` train words + `100..999` digits, `lr=1e-3`, zero-WD AdamW group, seed 42), and
evaluates TRUE live closed-loop rollouts wired into our live `1,000,000`-entry Numba DDR5 search engine:
  - Regime A (Zero-Shot Disjoint `575` Unseen Test Words, exact Track 6B seed `6777`, `128` eps):
      `BF16`, `SM89 T5E-PT-W4A4`, `SM89 T5E-PC/PTk-W4A4`, `SM89 Full-PT-W4A4` across `1x / 2x / 4x` OOD!
      (Gate 7C Target: `7.0% -> >= 60%` BF16 & `>= 55%` 1-scalar `PT-W4`!)
  - Regime B (`2.06M`-Entity In-Vocab Random DB, exact Track 6B seed `7777`, `128` eps):
      `BF16`, `SM89 T5E-PT-W4A4`, `SM89 T5E-PC/PTk-W4A4`, `SM89 Full-PT-W4A4` across `1x / 2x / 4x` OOD!
      (Gate 7C Target: `4x` OOD `68.0% -> >= 85%`!)
  - Plus WikiText-103 prose retention BPB (`BF16`, `T5E-PT-W4`, `T5E-PC-W4`) & post-agent physics audit!

Emits FP16 agent checkpoint + 2 Schema v2.0 receipts + summary JSON to `results/gpu/round7/track7c/`.
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402
from gpu_lab.bpe_models_r6 import BPE_VOCAB_SIZE, convert_bpe_to_sm89  # noqa: E402
from gpu_lab.bpe_models_r7 import build_bpe_32m_v2_model, make_optimizer_v2  # noqa: E402
from gpu_lab.exp18_round6_track6a_bpe32m import eval_bpe_nll  # noqa: E402
from gpu_lab.exp19_round6_track6b_tool_agent_32m import (  # noqa: E402
    Live1MCarbonBrainV4SearchTool,
    build_disjoint_entity_pools,
    evaluate_live_agent_silicon,
    load_wikitext_prose_pool,
    sample_mixed_train_batch,
    sample_tool_episode,
)
from gpu_lab.exp20_round7_track7c_bpe32m import run_bpe_v2_physics_audit  # noqa: E402


def eval_regime_all_precisions(
    model: nn.Module,
    tok: Tokenizer,
    search_tool: Live1MCarbonBrainV4SearchTool,
    eval_eps: List[Dict[str, Any]],
    eval_prose_pool: List[str],
    device: torch.device,
    seed_base: int,
) -> Dict[str, Any]:
    """Evaluate BF16, T5E-PT-W4A4, T5E-PC/PTk-W4A4, and Full-PT-W4A4 across 1x / 2x / 4x OOD!"""
    out: Dict[str, Any] = {}

    # 1. BF16 (1x / 2x / 4x)
    out["live_bf16_1x"] = evaluate_live_agent_silicon(model, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=seed_base + 1, batch_size=16)
    out["live_bf16_2x_ood"] = evaluate_live_agent_silicon(model, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=seed_base + 2, batch_size=16)
    out["live_bf16_4x_ood"] = evaluate_live_agent_silicon(model, tok, search_tool, eval_eps, eval_prose_pool, 5, 7, device, seed=seed_base + 3, batch_size=8)

    # 2. SM89 T5E-PT-W4A4 (1x / 2x / 4x)
    qm = convert_bpe_to_sm89(model, bulk_mode="int4_pt", boundary_mode="bf16").to(device).eval()
    out["live_sm89_t5e_pt_w4a4_1x"] = evaluate_live_agent_silicon(qm, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=seed_base + 1, batch_size=16)
    out["live_sm89_t5e_pt_w4a4_2x"] = evaluate_live_agent_silicon(qm, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=seed_base + 2, batch_size=16)
    out["live_sm89_t5e_pt_w4a4_4x"] = evaluate_live_agent_silicon(qm, tok, search_tool, eval_eps, eval_prose_pool, 5, 7, device, seed=seed_base + 3, batch_size=8)
    del qm
    torch.cuda.empty_cache()

    # 3. SM89 T5E-PC/PTk-W4A4 (1x / 2x / 4x)
    qm = convert_bpe_to_sm89(model, bulk_mode="int4_pc_ptk", boundary_mode="bf16").to(device).eval()
    out["live_sm89_t5e_pc_ptk_w4a4_1x"] = evaluate_live_agent_silicon(qm, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=seed_base + 1, batch_size=16)
    out["live_sm89_t5e_pc_ptk_w4a4_2x"] = evaluate_live_agent_silicon(qm, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=seed_base + 2, batch_size=16)
    out["live_sm89_t5e_pc_ptk_w4a4_4x"] = evaluate_live_agent_silicon(qm, tok, search_tool, eval_eps, eval_prose_pool, 5, 7, device, seed=seed_base + 3, batch_size=8)
    del qm
    torch.cuda.empty_cache()

    # 4. SM89 Full-PT-W4A4 (1x / 2x / 4x)
    qm = convert_bpe_to_sm89(model, bulk_mode="int4_pt", boundary_mode="same").to(device).eval()
    out["live_sm89_full_pt_w4a4_1x"] = evaluate_live_agent_silicon(qm, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=seed_base + 1, batch_size=16)
    out["live_sm89_full_pt_w4a4_2x"] = evaluate_live_agent_silicon(qm, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=seed_base + 2, batch_size=16)
    out["live_sm89_full_pt_w4a4_4x"] = evaluate_live_agent_silicon(qm, tok, search_tool, eval_eps, eval_prose_pool, 5, 7, device, seed=seed_base + 3, batch_size=8)
    del qm
    torch.cuda.empty_cache()

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bg-ddr5", type=int, default=1_000_000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bpe_dir = os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192")
    tok = Tokenizer.from_file(os.path.join(bpe_dir, "tokenizer.json"))
    meta = json.load(open(os.path.join(bpe_dir, "meta.json")))
    val_bpt = float(meta["val_bytes_per_tok"])
    train_ids = np.memmap(os.path.join(bpe_dir, "train_full_ids.bin"), dtype=np.uint16, mode="r")
    val_ids = np.fromfile(os.path.join(bpe_dir, "val_ids.bin"), dtype=np.uint16)

    val_bin_path = os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin")
    train_prose_pool, eval_prose_pool = load_wikitext_prose_pool(val_bin_path)
    train_prefixes, test_prefixes = build_disjoint_entity_pools(tok)
    print(f"[Open-Vocab Disjoint Entities] train_words={len(train_prefixes)} | unseen_test_words={len(test_prefixes)}", flush=True)
    bg_corpus = open(val_bin_path, "rb").read(100_000)

    search_tool = Live1MCarbonBrainV4SearchTool(bg_corpus=bg_corpus, n_background=args.n_bg_ddr5, d_shingle=384, seed=6042)

    # Exact Track 6B Regime A (`6777`, 575 unseen test words) & Regime B (`7777`, 2,296 train words) episode sets!
    erng_a = np.random.default_rng(6777)
    eval_eps_a = (
        [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, erng_a, 1, 1, "lookup_1tool") for _ in range(24)]
        + [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, erng_a, 1, 1, "chain_2tool") for _ in range(32)]
        + [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, erng_a, 1, 1, "math_3tool") for _ in range(40)]
        + [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, erng_a, 1, 1, "retry_4tool") for _ in range(32)]
    )
    erng_b = np.random.default_rng(7777)
    eval_eps_b = (
        [sample_tool_episode(tok, train_prefixes, 100, 999, eval_prose_pool, erng_b, 1, 1, "lookup_1tool") for _ in range(24)]
        + [sample_tool_episode(tok, train_prefixes, 100, 999, eval_prose_pool, erng_b, 1, 1, "chain_2tool") for _ in range(32)]
        + [sample_tool_episode(tok, train_prefixes, 100, 999, eval_prose_pool, erng_b, 1, 1, "math_3tool") for _ in range(40)]
        + [sample_tool_episode(tok, train_prefixes, 100, 999, eval_prose_pool, erng_b, 1, 1, "retry_4tool") for _ in range(32)]
    )

    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round7", "track7c")
    os.makedirs(out_dir, exist_ok=True)
    mname = "trotter_4x1_v2_bpe_32m"
    base_ckpt = os.path.join(out_dir, f"{mname}_s{args.seed}.pt")
    assert os.path.exists(base_ckpt), f"Missing Track 7C-1 pretrained checkpoint: {base_ckpt}"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + 100)

    model = build_bpe_32m_v2_model(mname, vocab_size=BPE_VOCAB_SIZE, target_params=32_000_000, use_triton=True).to(device)
    sd = torch.load(base_ckpt, map_location=device, weights_only=True)["state_dict"]
    model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    model.readout.weight = model.embed.weight
    n_params, _ = count_params(model)

    opt = make_optimizer_v2(model, lr=args.lr, weight_decay=0.01)
    warmup = max(40, min(80, args.steps // 15))
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    print(
        f"\n>>> [Track 7C-2 Live Agent | {mname}] loaded Track 7C-1 ({n_params:,}p, tau={model.tau_out.item():.3f}), "
        f"fine-tuning {args.steps} steps (EXACT Track 6B parity: 0.90 Tool + 0.10 Wiki, 14 tool eps/step)...",
        flush=True,
    )
    model.train()
    for step in range(1, args.steps + 1):
        lr_s = (
            step / float(warmup)
            if step < warmup
            else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
        )
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_s

        xb, yb, nw = sample_mixed_train_batch(
            tok, train_ids, train_prose_pool, train_prefixes, args.batch_size, args.seq_len, rng, n_wiki=2
        )
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(xb)
            lg = out["logits"]
            ce_w = F.cross_entropy(lg[:nw].reshape(-1, BPE_VOCAB_SIZE), yb[:nw].reshape(-1))
            ce_t = F.cross_entropy(lg[nw:].reshape(-1, BPE_VOCAB_SIZE), yb[nw:].reshape(-1), ignore_index=-100)
            loss = 0.90 * ce_t + 0.10 * ce_w + 0.02 * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (1, 150, 300, 600, 900, args.steps):
            torch.cuda.synchronize()
            print(
                f"  step {step:4d}/{args.steps} | ce_tool={float(ce_t.detach().item()):.4f} | "
                f"ce_wiki={float(ce_w.detach().item()):.4f} | tau={model.tau_out.item():.3f} | "
                f"lr={args.lr*lr_s:.2e} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    torch.cuda.synchronize()
    ft_wall_s = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
    model.eval()

    ckpt_path = os.path.join(out_dir, f"{mname}_agent_s{args.seed}.pt")
    torch.save(
        {
            "model_name": mname,
            "vocab_size": BPE_VOCAB_SIZE,
            "n_heads": model.n_heads,
            "d_ff": model.d_ff,
            "layer_splits": model.layer_splits,
            "cluster_g": model.cluster_g,
            "d_k": model.d_k,
            "use_tau_out": model.use_tau_out,
            "v2_copy": model.v2_copy,
            "seed": args.seed,
            "params": n_params,
            "state_dict": {k: v.detach().half().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    print("\n--- Evaluating REGIME A (Zero-Shot Disjoint 575 Unseen Test Words, 128 eps x 1x/2x/4x) ---", flush=True)
    reg_a = eval_regime_all_precisions(model, tok, search_tool, eval_eps_a, eval_prose_pool, device, seed_base=6900)

    print("\n--- Evaluating REGIME B (2.06M-Entity In-Vocab Random DB, 128 eps x 1x/2x/4x) ---", flush=True)
    reg_b = eval_regime_all_precisions(model, tok, search_tool, eval_eps_b, eval_prose_pool, device, seed_base=7900)

    # WikiText-103 prose retention (BF16, T5E-PT-W4, T5E-PC-W4)
    wiki_bf16 = eval_bpe_nll(model, val_ids, val_bpt, 1024, 16, device, batch_size=2, use_bf16_amp=True)
    qm_pt = convert_bpe_to_sm89(model, bulk_mode="int4_pt", boundary_mode="bf16").to(device).eval()
    wiki_t5e_pt = eval_bpe_nll(qm_pt, val_ids, val_bpt, 1024, 16, device, batch_size=2, use_bf16_amp=True)
    del qm_pt
    qm_pc = convert_bpe_to_sm89(model, bulk_mode="int4_pc_ptk", boundary_mode="bf16").to(device).eval()
    wiki_t5e_pc = eval_bpe_nll(qm_pc, val_ids, val_bpt, 1024, 16, device, batch_size=2, use_bf16_amp=True)
    del qm_pc
    torch.cuda.empty_cache()

    xb_g, _, _ = sample_mixed_train_batch(tok, train_ids, train_prose_pool, train_prefixes, 4, 256, np.random.default_rng(6099), n_wiki=2)
    phys = run_bpe_v2_physics_audit(model, xb_g.to(device))

    summary = {
        "model": mname,
        "params": n_params,
        "d_ff": model.d_ff,
        "ft_steps": args.steps,
        "ft_wall_s": ft_wall_s,
        "peak_vram_mb": peak_vram_mb,
        "ddr5_1m_tool": {
            "n_entries": search_tool.n_bg,
            "simhash_mb": search_tool.simhash_mb,
            "total_ddr5_mb": search_tool.total_ddr5_mb,
            "cos_thresh_p995": round(search_tool.cos_thresh_p995, 4),
        },
        "regime_a_zero_shot_oov": reg_a,
        "regime_b_2m_entity": reg_b,
        "wiki_retention_bf16_bpb": wiki_bf16["bpb"],
        "wiki_retention_t5e_pt_w4_bpb": wiki_t5e_pt["bpb"],
        "wiki_retention_t5e_pc_w4_bpb": wiki_t5e_pc["bpb"],
        "physics_audit": phys,
        "ckpt_path": os.path.relpath(ckpt_path, _REPO_ROOT).replace("\\", "/"),
    }
    summary_path = os.path.join(out_dir, "track7c_agent32m_v2_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Emit 2 Schema v2.0 receipts (Regime A + Regime B!)
    for tag, reg_d, exp_id, metric_name in [
        ("regime_a", reg_a, "exp21_track7c_agent32m_v2_regime_a_oov", "live_closed_loop_tool_acc_regime_a_oov"),
        ("regime_b", reg_b, "exp21_track7c_agent32m_v2_regime_b_2m", "live_closed_loop_tool_acc_regime_b_2m"),
    ]:
        rec = make_receipt_v2(
            sprint=f"round7_phase71_track7c_{tag}",
            experiment=exp_id,
            env="rtx4060_wsl2_sm89",
            model=mname,
            seed=args.seed,
            params_neural=n_params,
            train_seq_len=args.seq_len,
            K_train=1,
            steps=args.steps,
            wall_clock_s=ft_wall_s,
            tokens_per_sec_train=round((args.steps * args.batch_size * args.seq_len) / max(0.1, ft_wall_s), 1),
            metrics={
                "val_metric_name": metric_name,
                "val_1x": reg_d["live_bf16_1x"]["all_acc"],
                "val_2x": reg_d["live_bf16_2x_ood"]["all_acc"],
                "val_4x": reg_d["live_bf16_4x_ood"]["all_acc"],
                "val_8x": None,
                "ood_drop_4x": round(reg_d["live_bf16_4x_ood"]["all_acc"] - reg_d["live_bf16_1x"]["all_acc"], 4),
                "q15_metric": None,
                "w8a8_metric": None,
                "w4a4_metric": reg_d["live_sm89_t5e_pt_w4a4_1x"]["all_acc"],
                "t5e_pt_w4a4_2x": reg_d["live_sm89_t5e_pt_w4a4_2x"]["all_acc"],
                "t5e_pt_w4a4_4x": reg_d["live_sm89_t5e_pt_w4a4_4x"]["all_acc"],
                "t5e_pc_ptk_w4a4_1x": reg_d["live_sm89_t5e_pc_ptk_w4a4_1x"]["all_acc"],
                "t5e_pc_ptk_w4a4_2x": reg_d["live_sm89_t5e_pc_ptk_w4a4_2x"]["all_acc"],
                "t5e_pc_ptk_w4a4_4x": reg_d["live_sm89_t5e_pc_ptk_w4a4_4x"]["all_acc"],
                "full_pt_w4a4_1x": reg_d["live_sm89_full_pt_w4a4_1x"]["all_acc"],
                "full_pt_w4a4_2x": reg_d["live_sm89_full_pt_w4a4_2x"]["all_acc"],
                "full_pt_w4a4_4x": reg_d["live_sm89_full_pt_w4a4_4x"]["all_acc"],
                "retry_4tool_bf16_4x": reg_d["live_bf16_4x_ood"]["retry_4tool_acc"],
                "retry_4tool_t5e_pt_w4_4x": reg_d["live_sm89_t5e_pt_w4a4_4x"]["retry_4tool_acc"],
                "wiki_retention_bf16_bpb": wiki_bf16["bpb"],
                "wiki_retention_t5e_pt_w4_bpb": wiki_t5e_pt["bpb"],
                "wiki_retention_t5e_pc_w4_bpb": wiki_t5e_pc["bpb"],
                "ms_per_episode_t5e_pc_w4_1x": reg_d["live_sm89_t5e_pc_ptk_w4a4_1x"]["ms_per_episode"],
                "ddr5_1m_search_median_ms": reg_d["live_sm89_t5e_pc_ptk_w4a4_1x"]["ddr5_1m_search_median_ms"],
            },
            physics_audit={
                "s_act": phys["peak_linear_s_act"],
                "peak_bulk_s_act": phys["peak_bulk_s_act"],
                "s_resid_lower_bound": phys["peak_s_resid"],
                "peak_excess_kurtosis": phys["peak_kappa4"],
                "lyapunov_per_layer": phys["lyap_per_layer"],
                "sphere_norm_drift": phys["sphere_norm_drift"],
                "tau_out": phys["tau_out"],
                "peak_vram_mb": peak_vram_mb,
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"{mname}_agent_{tag}_s{args.seed}.result_v2.json"))

    for label, d in [("REGIME A (Zero-Shot OOV)", reg_a), ("REGIME B (2.06M Entities)", reg_b)]:
        print(
            f"\n[{label} | {mname}]\n"
            f"  BF16       (1x/2x/4x) = {100*d['live_bf16_1x']['all_acc']:5.1f}% / {100*d['live_bf16_2x_ood']['all_acc']:5.1f}% / {100*d['live_bf16_4x_ood']['all_acc']:5.1f}% "
            f"(4t@4x={100*d['live_bf16_4x_ood']['retry_4tool_acc']:5.1f}%, len={d['live_bf16_4x_ood']['mean_episode_tokens']:.0f} tok)\n"
            f"  T5E-PT-W4  (1x/2x/4x) = {100*d['live_sm89_t5e_pt_w4a4_1x']['all_acc']:5.1f}% / {100*d['live_sm89_t5e_pt_w4a4_2x']['all_acc']:5.1f}% / {100*d['live_sm89_t5e_pt_w4a4_4x']['all_acc']:5.1f}%\n"
            f"  T5E-PC-W4  (1x/2x/4x) = {100*d['live_sm89_t5e_pc_ptk_w4a4_1x']['all_acc']:5.1f}% / {100*d['live_sm89_t5e_pc_ptk_w4a4_2x']['all_acc']:5.1f}% / {100*d['live_sm89_t5e_pc_ptk_w4a4_4x']['all_acc']:5.1f}%\n"
            f"  Full-PT-W4 (1x/2x/4x) = {100*d['live_sm89_full_pt_w4a4_1x']['all_acc']:5.1f}% / {100*d['live_sm89_full_pt_w4a4_2x']['all_acc']:5.1f}% / {100*d['live_sm89_full_pt_w4a4_4x']['all_acc']:5.1f}%",
            flush=True,
        )
    print(
        f"\n[POST-AGENT PHYSICS] WikiBPB (BF16/T5E-PT/T5E-PC)={wiki_bf16['bpb']:.4f}/{wiki_t5e_pt['bpb']:.4f}/{wiki_t5e_pc['bpb']:.4f} | "
        f"tau={phys['tau_out']:.4f} | S_act={phys['peak_linear_s_act']:.2f} | k4={phys['peak_kappa4']:+.2f} | "
        f"lyap={phys['lyap_per_layer']}/L | norm_drift={phys['sphere_norm_drift']:.2e}",
        flush=True,
    )
    print(f"Saved Track 7C-2 summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
