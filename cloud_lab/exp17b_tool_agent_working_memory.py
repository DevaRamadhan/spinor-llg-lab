"""
Round 5 Phase 5.2 (Exp 17B) — Zero-Memorization Multi-Step Tool-Calling & Working-Memory Agent Shootout.

Directly tests the "Pure Cognitive Engine + Tools + Working Memory" paradigm:
  - Every episode samples a BRAND-NEW unseen external Tool Database `DB` (16 entities -> random values/links)
    and external Calculator `CALC`, so static weight memorization is mathematically 0% possible!
  - Models must read a multi-hop user query, emit structured `<CALL_DB>` and `<CALL_CALC>` tool invocations,
    parse real answers out of noisy search-snippet returns (`1x`, `2x`, `4x` OOD snippet length!), retain
    Turn-1 results in working memory across Turn-2 tool noise, invoke `<CALL_CALC>` with both retrieved values,
    and emit the final `<ANS>` — evaluated via TRUE LIVE CLOSED-LOOP AUTOREGRESSIVE EXECUTION!

Compares 3 architectures at strict `< 0.5%` parameter parity (`~120K`) & `~1.0x` FLOP parity in BOTH FP32
and zero-calibration 4-bit (`PT-W4A4` & `PC/PTk-W4A4`):
  1. `su2_4x1_trotter`   : Trotter-Strang Split-Operator Spinor-LLG (`O(1)` Cluster-Delta + Gauge memory, ZERO KV cache, ZERO LayerNorm!)
  2. `flat_deltanet_4x1` : Flat-Euclidean Gated DeltaNet (`O(1)` flat Delta memory + RMSNorm + SwiGLU)
  3. `alibi_gpt_4x1`     : Standard Causal Transformer (`O(T)` FULL EXACT KV CACHE + ALiBi + RMSNorm + SwiGLU)

Outputs:
  `cloud_lab/results/round5/exp17b_*_s42.json` (Schema v2.0) + `exp17b_summary.json`
"""

from __future__ import annotations
import argparse
import copy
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params  # noqa: E402
from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from cloud_lab.baselines_spec import ALiBiNoPETransformerModel, FlatGatedDeltaNetModel  # noqa: E402
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import _solve_dff, profile_flops_per_token  # noqa: E402
from cloud_lab.exp14c_trotter_spinor import TrotterSpinorModel  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402


# =============================================================================
# 1. Tool-Agent Vocabulary & Multi-Hop Episode Generator (0% Memorization!)
# =============================================================================

VOCAB_SIZE = 56
# 0..15  : E0..E15 (entities)
# 16..31 : V0..V15 (values 0..15)
Q_GET = 32
Q_CHAIN = 33
Q_ADD = 34
Q_SUB = 35
CALL_DB = 36
CALL_CALC = 37
OP_ADD = 38
OP_SUB = 39
RES = 40
LINK = 41
VAL = 42
ANS = 43
END = 44
SEP = 45
NOISE_LO, NOISE_HI = 46, 56  # 10 snippet distractor tokens (N0..N9)
PAD = 45  # reuse SEP safely with mask


def _noise_tokens(rng: np.random.Generator, lo: int, hi: int) -> List[int]:
    n = int(rng.integers(lo, hi + 1))
    return [int(x) for x in rng.integers(NOISE_LO, NOISE_HI, size=n)]


def sample_episode(
    rng: np.random.Generator,
    noise_lo: int = 2,
    noise_hi: int = 4,
    forced_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a brand-new unseen external Tool DB + multi-hop query + ground-truth agent trace."""
    # Random unseen entity values and pointer links for this episode ONLY
    vals = rng.integers(0, 16, size=16)
    links = rng.permutation(16)
    db_vals = {int(e): int(vals[e]) for e in range(16)}
    db_links = {int(e): int(links[e]) for e in range(16)}

    if forced_type is None:
        r = float(rng.random())
        qtype = "get" if r < 0.20 else ("chain" if r < 0.55 else ("add" if r < 0.78 else "sub"))
    else:
        qtype = forced_type

    tokens: List[int] = []
    agent_mask: List[bool] = []  # True ONLY on tokens the agent must predict!

    def _add(seq: List[int], is_agent: bool):
        tokens.extend(seq)
        agent_mask.extend([is_agent] * len(seq))

    if qtype == "get":
        e1 = int(rng.integers(0, 16))
        v1 = db_vals[e1]
        prompt = [Q_GET, e1, SEP]
        _add(prompt, False)
        _add([CALL_DB, e1, END], True)
        _add([RES] + _noise_tokens(rng, noise_lo, noise_hi) + [VAL, 16 + v1] + _noise_tokens(rng, noise_lo, noise_hi) + [END], False)
        _add([ANS, 16 + v1, END], True)
        expected_ans = 16 + v1
        mode = "val_only"
    elif qtype == "chain":
        e1 = int(rng.integers(0, 16))
        e2 = db_links[e1]
        if e2 == e1:
            e2 = (e1 + 1) % 16
            db_links[e1] = e2
        v2 = db_vals[e2]
        prompt = [Q_CHAIN, e1, SEP]
        _add(prompt, False)
        _add([CALL_DB, e1, END], True)
        _add([RES] + _noise_tokens(rng, noise_lo, noise_hi) + [LINK, e2] + _noise_tokens(rng, noise_lo, noise_hi) + [END], False)
        _add([CALL_DB, e2, END], True)
        _add([RES] + _noise_tokens(rng, noise_lo, noise_hi) + [VAL, 16 + v2] + _noise_tokens(rng, noise_lo, noise_hi) + [END], False)
        _add([ANS, 16 + v2, END], True)
        expected_ans = 16 + v2
        mode = "chain"
    else:
        e1, e2 = [int(x) for x in rng.choice(16, size=2, replace=False)]
        v1, v2 = db_vals[e1], db_vals[e2]
        is_add = (qtype == "add")
        q_tok = Q_ADD if is_add else Q_SUB
        op_tok = OP_ADD if is_add else OP_SUB
        v_ans = (v1 + v2) % 16 if is_add else (v1 - v2) % 16
        prompt = [q_tok, e1, e2, SEP]
        _add(prompt, False)
        _add([CALL_DB, e1, END], True)
        _add([RES] + _noise_tokens(rng, noise_lo, noise_hi) + [VAL, 16 + v1] + _noise_tokens(rng, noise_lo, noise_hi) + [END], False)
        _add([CALL_DB, e2, END], True)
        _add([RES] + _noise_tokens(rng, noise_lo, noise_hi) + [VAL, 16 + v2] + _noise_tokens(rng, noise_lo, noise_hi) + [END], False)
        _add([CALL_CALC, op_tok, 16 + v1, 16 + v2, END], True)
        _add([RES, VAL, 16 + v_ans, END], False)
        _add([ANS, 16 + v_ans, END], True)
        expected_ans = 16 + v_ans
        mode = "val_only"

    return {
        "qtype": qtype,
        "mode": mode,
        "prompt": prompt,
        "db_vals": db_vals,
        "db_links": db_links,
        "expected_ans": expected_ans,
        "tokens": tokens,
        "agent_mask": agent_mask,
    }


def sample_train_batch(batch_size: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack batch of multi-hop tool traces with loss computed strictly on agent-emitted tokens!"""
    eps = [sample_episode(rng, noise_lo=2, noise_hi=4) for _ in range(batch_size)]
    max_len = max(len(e["tokens"]) for e in eps)
    x = np.full((batch_size, max_len - 1), PAD, dtype=np.int64)
    y = np.full((batch_size, max_len - 1), -100, dtype=np.int64)
    for b, ep in enumerate(eps):
        toks = ep["tokens"]
        am = ep["agent_mask"]
        L = len(toks) - 1
        x[b, :L] = toks[:-1]
        for t in range(L):
            if am[t + 1]:
                y[b, t] = toks[t + 1]
    return torch.from_numpy(x), torch.from_numpy(y)


# =============================================================================
# 2. Live Closed-Loop Autoregressive Tool Execution Runtime
# =============================================================================

@torch.no_grad()
def evaluate_live_closed_loop(
    model: nn.Module,
    episodes: List[Dict[str, Any]],
    noise_lo: int,
    noise_hi: int,
    seed: int = 1799,
) -> Dict[str, float]:
    """TRUE live autoregressive agent rollout: model emits tool calls, Python runtime executes DB/CALC + injects OOD noise!"""
    model.eval()
    rng = np.random.default_rng(seed)
    n_tot = len(episodes)
    ok_all = 0
    ok_by_type = {"get": [0, 0], "chain": [0, 0], "math_3tool": [0, 0]}
    valid_calls = 0
    total_calls = 0

    # Batch-parallel live autoregressive loop over episodes of identical prompt/turn structure?
    # Simpler & 100% exact per-episode (or grouped in mini-batches by running all episodes concurrently!):
    # Let's run all N episodes cleanly in lockstep-padded batches of 32 for 10x faster CPU evaluation!
    for start in range(0, n_tot, 32):
        batch_eps = episodes[start : start + 32]
        seqs = [list(ep["prompt"]) for ep in batch_eps]
        done = [False] * len(batch_eps)
        success = [False] * len(batch_eps)
        hop_count = [0] * len(batch_eps)
        gen_buf: List[List[int]] = [[] for _ in batch_eps]

        for _step in range(28):  # max agent generation steps across up to 3 tool calls + answer
            active_idx = [i for i, d in enumerate(done) if not d]
            if not active_idx:
                break
            max_l = max(len(seqs[i]) for i in active_idx)
            x_np = np.full((len(active_idx), max_l), PAD, dtype=np.int64)
            lens = []
            for row, idx in enumerate(active_idx):
                s = seqs[idx]
                x_np[row, : len(s)] = s
                lens.append(len(s) - 1)
            xb = torch.from_numpy(x_np)
            logits = model(xb)["logits"]  # [Ba, max_l, V]
            next_toks = [int(logits[r, lens[r]].argmax(-1).item()) for r in range(len(active_idx))]

            for r, idx in enumerate(active_idx):
                nt = next_toks[r]
                seqs[idx].append(nt)
                gen_buf[idx].append(nt)
                ep = batch_eps[idx]

                if nt == END:
                    cmd = gen_buf[idx]
                    gen_buf[idx] = []
                    if len(cmd) == 3 and cmd[0] == ANS and cmd[2] == END:
                        success[idx] = (cmd[1] == ep["expected_ans"])
                        done[idx] = True
                    elif len(cmd) == 3 and cmd[0] == CALL_DB and (0 <= cmd[1] < 16):
                        valid_calls += 1
                        total_calls += 1
                        e = cmd[1]
                        hop_count[idx] += 1
                        if hop_count[idx] > 4:
                            done[idx] = True
                            continue
                        # Execute live external DB tool!
                        if ep["mode"] == "chain" and hop_count[idx] == 1:
                            payload = [LINK, ep["db_links"][e]]
                        else:
                            payload = [VAL, 16 + ep["db_vals"][e]]
                        ret = [RES] + _noise_tokens(rng, noise_lo, noise_hi) + payload + _noise_tokens(rng, noise_lo, noise_hi) + [END]
                        seqs[idx].extend(ret)
                    elif len(cmd) == 5 and cmd[0] == CALL_CALC and cmd[1] in (OP_ADD, OP_SUB) and (16 <= cmd[2] < 32) and (16 <= cmd[3] < 32):
                        valid_calls += 1
                        total_calls += 1
                        hop_count[idx] += 1
                        if hop_count[idx] > 4:
                            done[idx] = True
                            continue
                        a, b = cmd[2] - 16, cmd[3] - 16
                        ans_v = (a + b) % 16 if cmd[1] == OP_ADD else (a - b) % 16
                        seqs[idx].extend([RES, VAL, 16 + ans_v, END])
                    else:
                        total_calls += 1
                        done[idx] = True
                elif len(gen_buf[idx]) > 6:
                    done[idx] = True

        for i, ep in enumerate(batch_eps):
            qt = ep["qtype"]
            bucket = "math_3tool" if qt in ("add", "sub") else qt
            ok_by_type[bucket][1] += 1
            if success[i]:
                ok_all += 1
                ok_by_type[bucket][0] += 1

    return {
        "all_acc": round(ok_all / max(1, n_tot), 4),
        "get_1tool_acc": round(ok_by_type["get"][0] / max(1, ok_by_type["get"][1]), 4),
        "chain_2tool_acc": round(ok_by_type["chain"][0] / max(1, ok_by_type["chain"][1]), 4),
        "math_3tool_acc": round(ok_by_type["math_3tool"][0] / max(1, ok_by_type["math_3tool"][1]), 4),
        "tool_syntax_valid_pct": round(100.0 * valid_calls / max(1, total_calls), 1),
    }


def make_quant_model(model: nn.Module, per_ch_ptk: bool) -> Tuple[nn.Module, list]:
    qm = copy.deepcopy(model).eval()
    hooks = []
    for mod in qm.modules():
        if isinstance(mod, nn.Linear):
            if per_ch_ptk:
                mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=4))
            else:
                mod.weight.data.copy_(sym_quant_per_tensor(mod.weight.data, bits=4))
            if mod.bias is not None:
                mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=8))

            def _make_pre(_ptk=per_ch_ptk):
                def _pre(_m, inputs):
                    if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
                        q = sym_quant_per_token(inputs[0], bits=4) if _ptk else sym_quant_per_tensor(inputs[0], bits=4)
                        return (q,) + tuple(inputs[1:])
                    return inputs
                return _pre

            hooks.append(mod.register_forward_pre_hook(_make_pre()))
    return qm, hooks


def build_agent_model(name: str, target_params: int = 120000) -> nn.Module:
    if name == "su2_4x1_trotter":
        # H=20 (d_model=60), 4 distinct Trotter-Strang layers (RG Ewald + (S^2)^4 Cluster-Delta + SU(2) Gauge)
        # Note: RG lam_min=0.15 protects against OOD 2x/4x noisy snippet length!
        splits = [(4, 16, 0), (4, 12, 4), (4, 16, 0), (4, 12, 4)]
        return _solve_dff(
            lambda dff: TrotterSpinorModel(VOCAB_SIZE, VOCAB_SIZE, 20, dff, splits, K_per_layer=1, cluster_g=4, d_k=16, lam_min=0.15),
            target_params,
        )
    if name == "flat_deltanet_4x1":
        return _solve_dff(
            lambda dff: FlatGatedDeltaNetModel(VOCAB_SIZE, VOCAB_SIZE, d_model=64, n_heads=4, d_ff=dff, K=4, looped=False, causal=True, pool_mode="seq"),
            target_params,
        )
    if name == "alibi_gpt_4x1":
        return _solve_dff(
            lambda dff: ALiBiNoPETransformerModel(VOCAB_SIZE, VOCAB_SIZE, d_model=64, n_heads=4, d_ff=dff, K=4, looped=False, causal=True, pool_mode="seq"),
            target_params,
        )
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", "su2_4x1_trotter", "flat_deltanet_4x1", "alibi_gpt_4x1"], default="all")
    parser.add_argument("--steps", type=int, default=420)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round5")
    os.makedirs(out_dir, exist_ok=True)
    spath = os.path.join(out_dir, "exp17b_summary.json")
    full = json.load(open(spath)) if os.path.exists(spath) else {"models": {}}

    # Shared deterministic evaluation suite (96 unseen episodes: 20 get, 36 chain, 40 3-tool math!)
    erng = np.random.default_rng(1777)
    eval_eps = (
        [sample_episode(erng, forced_type="get") for _ in range(20)]
        + [sample_episode(erng, forced_type="chain") for _ in range(36)]
        + [sample_episode(erng, forced_type="add") for _ in range(20)]
        + [sample_episode(erng, forced_type="sub") for _ in range(20)]
    )

    models = ["su2_4x1_trotter", "flat_deltanet_4x1", "alibi_gpt_4x1"] if args.model == "all" else [args.model]
    print("\n================ EXP 17B: LIVE MULTI-STEP TOOL-CALLING & WORKING-MEMORY AGENT (120K) ================", flush=True)

    for mname in models:
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        model = build_agent_model(mname, target_params=120000)
        n_p, _ = count_params(model)
        x_prof, _ = sample_train_batch(2, np.random.default_rng(9))
        flops = profile_flops_per_token(model, x_prof)

        lr_base = 3.5e-3 if mname == "su2_4x1_trotter" else 3.0e-3
        opt = torch.optim.AdamW(model.parameters(), lr=lr_base, weight_decay=1e-4)
        warmup = max(30, args.steps // 10)
        t0 = time.perf_counter()

        for step in range(1, args.steps + 1):
            model.train()
            xb, yb = sample_train_batch(32, rng)
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
            for g in opt.param_groups:
                g["lr"] = lr_base * lr_s

            out = model(xb)
            loss = F.cross_entropy(out["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100)
            if "rho_term" in out:
                loss = loss + 0.02 * out["rho_term"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        model.eval()

        # Live closed-loop evaluation across 1x (2..4 noise), 2x (7..10 noise), and 4x (16..20 noise per side!)
        ev_1x = evaluate_live_closed_loop(model, eval_eps, noise_lo=2, noise_hi=4, seed=1701)
        ev_2x = evaluate_live_closed_loop(model, eval_eps, noise_lo=7, noise_hi=10, seed=1702)
        ev_4x = evaluate_live_closed_loop(model, eval_eps, noise_lo=16, noise_hi=20, seed=1703)

        # Zero-cal 4-bit live closed-loop evaluation (PT-W4A4 and PC/PTk-W4A4 on 1x & 2x!)
        qm_pt, h_pt = make_quant_model(model, per_ch_ptk=False)
        try:
            ev_pt_1x = evaluate_live_closed_loop(qm_pt, eval_eps, noise_lo=2, noise_hi=4, seed=1701)
            ev_pt_2x = evaluate_live_closed_loop(qm_pt, eval_eps, noise_lo=7, noise_hi=10, seed=1702)
        finally:
            for h in h_pt:
                h.remove()

        qm_pc, h_pc = make_quant_model(model, per_ch_ptk=True)
        try:
            ev_pc_1x = evaluate_live_closed_loop(qm_pc, eval_eps, noise_lo=2, noise_hi=4, seed=1701)
            ev_pc_2x = evaluate_live_closed_loop(qm_pc, eval_eps, noise_lo=7, noise_hi=10, seed=1702)
        finally:
            for h in h_pc:
                h.remove()

        x_g, _ = sample_train_batch(8, np.random.default_rng(77))
        geom = analyze_activation_geometry(model, x_g, K=1 if mname == "su2_4x1_trotter" else None)
        s_act = geom["peak_s_act"]["s_act"]
        s_res = geom["peak_s_resid_lower_bound"]["s_resid_sq_lower_bound"]
        k4 = geom["peak_excess_kurtosis"]["excess_kurtosis"]

        row = {
            "params": n_p,
            **flops,
            "wall_s": wall,
            "live_fp32_1x": ev_1x,
            "live_fp32_2x_ood": ev_2x,
            "live_fp32_4x_ood": ev_4x,
            "live_pt_w4a4_1x": ev_pt_1x,
            "live_pt_w4a4_2x": ev_pt_2x,
            "live_pc_ptk_w4a4_1x": ev_pc_1x,
            "live_pc_ptk_w4a4_2x": ev_pc_2x,
            "peak_s_act": s_act,
            "peak_s_resid": s_res,
            "peak_kappa4": k4,
        }
        full["models"][mname] = row

        rec = make_receipt_v2(
            sprint="round5_track5d_tool",
            experiment="exp17b_live_tool_agent_working_memory",
            env="cloud_cpu",
            model=mname,
            seed=args.seed,
            params_neural=n_p,
            train_seq_len=48,
            K_train=1 if mname == "su2_4x1_trotter" else 4,
            steps=args.steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(args.steps * 32 * 48) / max(0.1, wall),
            metrics={
                "val_metric_name": "live_agent_success_rate",
                "val_1x": ev_1x["all_acc"],
                "val_2x": ev_2x["all_acc"],
                "val_4x": ev_4x["all_acc"],
                "val_8x": None,
                "ood_drop_4x": round(ev_4x["all_acc"] - ev_1x["all_acc"], 4),
                "q15_metric": None,
                "w8a8_metric": None,
                "w4a4_metric": ev_pt_1x["all_acc"],
                "pc_ptk_w4a4_1x": ev_pc_1x["all_acc"],
                "math_3tool_1x": ev_1x["math_3tool_acc"],
                "math_3tool_4x": ev_4x["math_3tool_acc"],
            },
            physics_audit={
                "s_act": s_act,
                "s_resid_lower_bound": s_res,
                "peak_excess_kurtosis": k4,
                "flops_per_tok_k": flops["flops_per_tok_k"],
                "effective_reuse": flops["effective_reuse"],
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp17b_{mname}_s{args.seed}.json"))

        print(
            f"  [{mname:18s} | {n_p:6d}p | {flops['flops_per_tok_k']:5.1f}kF ({flops['effective_reuse']:.2f}x) | {wall:5.1f}s]\n"
            f"    Live FP32  : 1x={ev_1x['all_acc']*100:5.1f}% (3-tool={ev_1x['math_3tool_acc']*100:5.1f}%) | "
            f"2x={ev_2x['all_acc']*100:5.1f}% | 4x={ev_4x['all_acc']*100:5.1f}% (3-tool={ev_4x['math_3tool_acc']*100:5.1f}%)\n"
            f"    Live 4-Bit : PT-W4(1x/2x)={ev_pt_1x['all_acc']*100:5.1f}%/{ev_pt_2x['all_acc']*100:5.1f}% | "
            f"PC/PTk(1x/2x)={ev_pc_1x['all_acc']*100:5.1f}%/{ev_pc_2x['all_acc']*100:5.1f}% | "
            f"S={s_act:4.1f}, S_res={s_res:3.1f}, k4={k4:+6.1f}",
            flush=True,
        )

    with open(spath, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)
    print(f"\n[SAVED] Exp 17B summary -> {spath}", flush=True)


if __name__ == "__main__":
    main()
