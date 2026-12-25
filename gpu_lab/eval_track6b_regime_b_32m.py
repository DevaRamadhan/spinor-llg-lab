"""
Round 6 Track 6B — Regime B Unified GPU Evaluator (`2.06M`-Entity Zero-Memorization Random-DB
Live Tool-Calling + 1,000,000-Entry Numba DDR5 `CarbonBrain v4` (`p99.5`) Agent).

Complements Track 6B's Regime A (zero-shot OOV target words never seen inside `<CALL_SEARCH>`) by
evaluating ALL FOUR identically trained `32.00M` Track 6B checkpoints on exact Exp-17B-parity
zero-memorization live rollouts:
  - Entity space: `2,296` BPE words x `900` random IDs (`2,066,400` distinct entities)
  - Brand-new unseen random DB values (`100..999`), pointer links, and unseen `eval_prose_pool`
    WikiText-103 distractor sentences every single episode (0% static memorization possible!)
  - Live `1,000,000`-entry Numba DDR5 256-bit Binary Spherical SimHash (`p99.5` gate) `<CALL_SEARCH>`,
    `<ERR_EMPTY>` failure recovery, and live Python `<CALL_CALC>`
  - Evaluated across `1x`, `2x` OOD, and `4x` OOD real WikiText-103 distractor prose in:
      * `BF16`
      * Real SM 8.9 Track 5E Boundary-BF16 + 100% Bulk 1-Scalar `PT-W4A4` (`1x / 2x / 4x`)
      * Real SM 8.9 Track 5E Boundary-BF16 + 100% Bulk `PC/PTk-W4A4` (`1x / 2x / 4x`)
      * Real SM 8.9 Full-Model 1-Scalar `PT-W4A4` (`1x / 2x`)

Emits Schema v2.0 receipts + summary JSON to `results/gpu/round6/track6b/`.
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time
from typing import Any, Dict
import numpy as np
import torch
from tokenizers import Tokenizer

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402
from gpu_lab.bpe_models_r6 import (  # noqa: E402
    BPE_VOCAB_SIZE,
    build_bpe_32m_model,
    convert_bpe_to_sm89,
)
from gpu_lab.exp19_round6_track6b_tool_agent_32m import (  # noqa: E402
    Live1MCarbonBrainV4SearchTool,
    build_disjoint_entity_pools,
    evaluate_live_agent_silicon,
    load_wikitext_prose_pool,
    sample_tool_episode,
)

MODELS_ORDER = ["trotter_4x1_bpe_32m", "trotter_6x1_bpe_32m", "flat_deltanet_bpe_32m", "alibi_gpt_bpe_32m"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bg-ddr5", type=int, default=1_000_000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bpe_dir = os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192")
    tok = Tokenizer.from_file(os.path.join(bpe_dir, "tokenizer.json"))
    val_bin = os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin")
    _, eval_prose_pool = load_wikitext_prose_pool(val_bin)
    train_prefixes, _ = build_disjoint_entity_pools(tok)
    bg_corpus = open(val_bin, "rb").read(100_000)

    search_tool = Live1MCarbonBrainV4SearchTool(bg_corpus=bg_corpus, n_background=args.n_bg_ddr5, d_shingle=384, seed=6042)

    # 128 unseen brand-new random-DB episodes (2.06M entity space + unseen WikiText eval_prose_pool!)
    erng = np.random.default_rng(7777)
    eval_eps = (
        [sample_tool_episode(tok, train_prefixes, 100, 999, eval_prose_pool, erng, 1, 1, "lookup_1tool") for _ in range(24)]
        + [sample_tool_episode(tok, train_prefixes, 100, 999, eval_prose_pool, erng, 1, 1, "chain_2tool") for _ in range(32)]
        + [sample_tool_episode(tok, train_prefixes, 100, 999, eval_prose_pool, erng, 1, 1, "math_3tool") for _ in range(40)]
        + [sample_tool_episode(tok, train_prefixes, 100, 999, eval_prose_pool, erng, 1, 1, "retry_4tool") for _ in range(32)]
    )

    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "track6b")
    summary: Dict[str, Any] = {
        "regime": "Regime B (2.06M-entity in-vocab, brand-new random DB + unseen WikiText distractors, 1M-entry DDR5)",
        "n_episodes": len(eval_eps),
        "models": {},
    }

    for mname in MODELS_ORDER:
        ckpt_path = os.path.join(out_dir, f"{mname}_agent_s{args.seed}.pt")
        assert os.path.exists(ckpt_path), f"Missing agent checkpoint: {ckpt_path}"
        is_spinor = mname.startswith("trotter_")

        t0 = time.perf_counter()
        model = build_bpe_32m_model(mname, vocab_size=BPE_VOCAB_SIZE, target_params=32_000_000, use_triton=True).to(device)
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)["state_dict"]
        model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        model.readout.weight = model.embed.weight
        model.eval()
        n_params, _ = count_params(model)

        # 1. BF16 across 1x, 2x OOD, 4x OOD real WikiText-103 distractor prose!
        ev_bf16_1x = evaluate_live_agent_silicon(model, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=7901, batch_size=16)
        ev_bf16_2x = evaluate_live_agent_silicon(model, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=7902, batch_size=16)
        ev_bf16_4x = evaluate_live_agent_silicon(model, tok, search_tool, eval_eps, eval_prose_pool, 5, 7, device, seed=7903, batch_size=8)

        # 2. Real SM 8.9 Track 5E Boundary-BF16 + 100% Bulk 1-Scalar PT-W4A4 (1x / 2x / 4x!)
        qm_t5e_pt = convert_bpe_to_sm89(model, bulk_mode="int4_pt", boundary_mode="bf16").to(device).eval()
        ev_t5e_pt_1x = evaluate_live_agent_silicon(qm_t5e_pt, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=7901, batch_size=16)
        ev_t5e_pt_2x = evaluate_live_agent_silicon(qm_t5e_pt, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=7902, batch_size=16)
        ev_t5e_pt_4x = evaluate_live_agent_silicon(qm_t5e_pt, tok, search_tool, eval_eps, eval_prose_pool, 5, 7, device, seed=7903, batch_size=8)
        del qm_t5e_pt
        torch.cuda.empty_cache()

        # 3. Real SM 8.9 Track 5E Boundary-BF16 + 100% Bulk PC/PTk-W4A4 (1x / 2x / 4x!)
        qm_t5e_pc = convert_bpe_to_sm89(model, bulk_mode="int4_pc_ptk", boundary_mode="bf16").to(device).eval()
        ev_t5e_pc_1x = evaluate_live_agent_silicon(qm_t5e_pc, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=7901, batch_size=16)
        ev_t5e_pc_2x = evaluate_live_agent_silicon(qm_t5e_pc, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=7902, batch_size=16)
        ev_t5e_pc_4x = evaluate_live_agent_silicon(qm_t5e_pc, tok, search_tool, eval_eps, eval_prose_pool, 5, 7, device, seed=7903, batch_size=8)
        del qm_t5e_pc
        torch.cuda.empty_cache()

        # 4. Real SM 8.9 Full-Model 1-Scalar PT-W4A4 (even readout in 1-scalar 4-bit!) (1x / 2x)
        qm_full_pt = convert_bpe_to_sm89(model, bulk_mode="int4_pt", boundary_mode="same").to(device).eval()
        ev_full_pt_1x = evaluate_live_agent_silicon(qm_full_pt, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=7901, batch_size=16)
        ev_full_pt_2x = evaluate_live_agent_silicon(qm_full_pt, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=7902, batch_size=16)
        del qm_full_pt
        torch.cuda.empty_cache()

        wall_s = round(time.perf_counter() - t0, 1)
        row = {
            "model": mname,
            "params": n_params,
            "eval_wall_s": wall_s,
            "live_bf16_1x": ev_bf16_1x,
            "live_bf16_2x_ood": ev_bf16_2x,
            "live_bf16_4x_ood": ev_bf16_4x,
            "live_sm89_t5e_pt_w4a4_1x": ev_t5e_pt_1x,
            "live_sm89_t5e_pt_w4a4_2x": ev_t5e_pt_2x,
            "live_sm89_t5e_pt_w4a4_4x": ev_t5e_pt_4x,
            "live_sm89_t5e_pc_ptk_w4a4_1x": ev_t5e_pc_1x,
            "live_sm89_t5e_pc_ptk_w4a4_2x": ev_t5e_pc_2x,
            "live_sm89_t5e_pc_ptk_w4a4_4x": ev_t5e_pc_4x,
            "live_sm89_full_pt_w4a4_1x": ev_full_pt_1x,
            "live_sm89_full_pt_w4a4_2x": ev_full_pt_2x,
        }
        summary["models"][mname] = row

        rec = make_receipt_v2(
            sprint="round6_track6b_regime_b",
            experiment="exp19_track6b_regime_b_2m_entity_live_tool_agent",
            env="rtx4060_wsl2_sm89",
            model=mname,
            seed=args.seed,
            params_neural=n_params,
            train_seq_len=512,
            K_train=1 if is_spinor else 6,
            steps=1200,
            wall_clock_s=wall_s,
            tokens_per_sec_train=0.0,
            metrics={
                "val_metric_name": "live_closed_loop_tool_acc_regime_b",
                "val_1x": ev_bf16_1x["all_acc"],
                "val_2x": ev_bf16_2x["all_acc"],
                "val_4x": ev_bf16_4x["all_acc"],
                "val_8x": None,
                "ood_drop_4x": round(ev_bf16_4x["all_acc"] - ev_bf16_1x["all_acc"], 4),
                "q15_metric": None,
                "w8a8_metric": None,
                "w4a4_metric": ev_t5e_pt_1x["all_acc"],
                "t5e_pt_w4a4_2x": ev_t5e_pt_2x["all_acc"],
                "t5e_pt_w4a4_4x": ev_t5e_pt_4x["all_acc"],
                "t5e_pc_ptk_w4a4_1x": ev_t5e_pc_1x["all_acc"],
                "t5e_pc_ptk_w4a4_2x": ev_t5e_pc_2x["all_acc"],
                "t5e_pc_ptk_w4a4_4x": ev_t5e_pc_4x["all_acc"],
                "full_pt_w4a4_1x": ev_full_pt_1x["all_acc"],
                "full_pt_w4a4_2x": ev_full_pt_2x["all_acc"],
                "retry_4tool_bf16_4x": ev_bf16_4x["retry_4tool_acc"],
                "retry_4tool_t5e_pt_w4_4x": ev_t5e_pt_4x["retry_4tool_acc"],
                "ms_per_episode_bf16_4x": ev_bf16_4x["ms_per_episode"],
                "ms_per_episode_t5e_pc_4x": ev_t5e_pc_4x["ms_per_episode"],
                "mean_tokens_4x": ev_bf16_4x["mean_episode_tokens"],
            },
            physics_audit={},
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"{mname}_regime_b_s{args.seed}.result_v2.json"))

        print(
            f"\n[REGIME B | {mname:22s}] BF16 (1x/2x/4x) = {100*ev_bf16_1x['all_acc']:5.1f}% / {100*ev_bf16_2x['all_acc']:5.1f}% / {100*ev_bf16_4x['all_acc']:5.1f}% "
            f"(4t@4x={100*ev_bf16_4x['retry_4tool_acc']:5.1f}%, len={ev_bf16_4x['mean_episode_tokens']:.0f} tok, {ev_bf16_4x['ms_per_episode']:.1f}ms/ep)\n"
            f"  SM89 T5E-PT-W4 (1x/2x/4x) = {100*ev_t5e_pt_1x['all_acc']:5.1f}% / {100*ev_t5e_pt_2x['all_acc']:5.1f}% / {100*ev_t5e_pt_4x['all_acc']:5.1f}% "
            f"(4t@4x={100*ev_t5e_pt_4x['retry_4tool_acc']:5.1f}%)\n"
            f"  SM89 T5E-PC-W4 (1x/2x/4x) = {100*ev_t5e_pc_1x['all_acc']:5.1f}% / {100*ev_t5e_pc_2x['all_acc']:5.1f}% / {100*ev_t5e_pc_4x['all_acc']:5.1f}% "
            f"({ev_t5e_pc_4x['ms_per_episode']:.1f}ms/ep)\n"
            f"  SM89 Full-PT-W4 (1x/2x)   = {100*ev_full_pt_1x['all_acc']:5.1f}% / {100*ev_full_pt_2x['all_acc']:5.1f}%",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    out_path = os.path.join(out_dir, "track6b_regime_b_2m_entity_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Track 6B Regime B summary -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
