"""
Round 6 Phase 6.0 (Exp 18A) — Hard 4-6 Hop Tool-Calling, `<ERR_EMPTY>` Recovery, & Multi-Variable Working-Memory Stress Shootout.

Implements the exact frozen Shared Tool-Protocol Contract (`reports/ROUND6_TOOL_CONTRACT.md`) with 0% possible
static weight memorization (brand-new unseen 16-entity DB + aliases + pointer graph every episode!):
  1. `CHAIN_4HOP`         : 4 sequential `<CALL_SEARCH>` pointer hops through noisy returns.
  2. `RETRY_RECOVER`      : Live `<ERR_EMPTY>` fault injection -> alias retry `<CALL_SEARCH> a1 <END>` (or instant `<ANS>` if primary hits).
  3. `ABSTAIN_DOUBLE_FAIL`: Both primary & fallback return `<ERR_EMPTY>` -> must emit `<ANS> <UNSOLVABLE> <END>` (0% hallucination!).
  4. `CHAIN_CALC_5HOP`    : Dual 2-hop pointer chains + `<CALL_CALC>` (5 live tool calls; retains `v1`, `e3`, `OP` across 2 noisy hops!).
  5. `EXPR3_RETRY_6HOP`   : `(val(e1) + val(e2)) - val(e3)` with live `<ERR_EMPTY>` retry on `e2` (5-6 live tool calls, up to ~280 tok @ 4x OOD!).

Compares 4 architectures at strict `< 0.4%` parameter parity (`~160K`) & `~1.0x` FLOP parity in TRUE LIVE CLOSED-LOOP
autoregressive rollouts under `FP32` (`1x`, `2x` OOD, `4x` OOD) AND zero-cal Linear 4-bit (`PT-W4A4` & `PC/PTk-W4A4`):
  1. `su2_4x1_trotter`   : 4-layer Trotter-Strang Spinor-LLG (`O(1)` working memory, ZERO KV cache, ZERO LayerNorm)
  2. `su2_6x1_trotter`   : 6-layer Trotter-Strang Spinor-LLG (`O(1)` working memory, ZERO KV cache — mirrors Local PC `trotter_6x1_28m`!)
  3. `flat_deltanet_4x1` : Flat-Euclidean Gated DeltaNet (`O(1)` flat Delta memory + RMSNorm + SwiGLU)
  4. `alibi_gpt_4x1`     : Standard Causal Transformer (`O(T)` FULL EXACT KV CACHE + ALiBi + RMSNorm + SwiGLU)

Outputs:
  `cloud_lab/results/round6/exp18a_*_s42.json` (Schema v2.0) + `exp18a_summary.json`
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
# 1. Frozen Round 6 Canonical Control Vocabulary (76 Tokens, 0% Memorization!)
# =============================================================================

VOCAB_SIZE = 76
# 0..15  : E0..E15   (primary entity IDs)
# 16..31 : A0..A15   (fallback alias IDs)
# 32..47 : V0..V15   (numeric values 0..15)
Q_TOK = 48            # <Q>
SEP = 49              # <SEP>
CALL_SEARCH = 50      # <CALL_SEARCH>
CALL_CALC = 51        # <CALL_CALC>
RES = 52              # <RES>
ERR_EMPTY = 53        # <ERR_EMPTY>
ANS = 54              # <ANS>
END = 55              # <END>
UNSOLVABLE = 56       # <UNSOLVABLE>
# Directive subtypes & operators & snippet tags
TASK_CHAIN4 = 57      # CHAIN4
TASK_RETRY = 58       # RETRY
TASK_CHCALC = 59      # CHCALC
TASK_EXPR3 = 60       # EXPR3
OP_ADD = 61           # ADD
OP_SUB = 62           # SUB
LINK = 63             # LINK
VAL = 64              # VAL
NOISE_LO, NOISE_HI = 65, 75  # 10 distractor snippet tokens (N0..N9)
PAD = 75              # dedicated PAD token (distinct from SEP!)


def _noise(rng: np.random.Generator, lo: int, hi: int) -> List[int]:
    n = int(rng.integers(lo, hi + 1))
    return [int(x) for x in rng.integers(NOISE_LO, NOISE_HI, size=n)]


def sample_hard_episode(
    rng: np.random.Generator,
    noise_lo: int = 2,
    noise_hi: int = 3,
    forced_family: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a brand-new unseen external world + 4-6 hop / <ERR_EMPTY> tool trace."""
    # Fresh unseen DB for this episode ONLY
    vals = rng.integers(0, 16, size=16)
    # Build a guaranteed cycle-free 4-hop permutation chain!
    perm = rng.permutation(16)
    db_vals = {int(e): int(vals[e]) for e in range(16)}
    db_links = {int(perm[i]): int(perm[(i + 1) % 16]) for i in range(16)}

    if forced_family is None:
        r = float(rng.random())
        if r < 0.22:
            fam = "chain4"
        elif r < 0.42:
            fam = "retry_recover"
        elif r < 0.54:
            fam = "abstain_double_fail"
        elif r < 0.77:
            fam = "chain_calc_5hop"
        else:
            fam = "expr3_retry_6hop"
    else:
        fam = forced_family

    tokens: List[int] = []
    agent_mask: List[bool] = []
    # Runtime lookup table: maps query_token (0..31) -> ("LINK", next_e) | ("VAL", v) | ("ERR_EMPTY", None)
    # For chain hops, entity queries return LINK on non-terminal nodes and VAL on terminal nodes (disambiguated cleanly per episode!)
    tool_db: Dict[int, Tuple[str, Optional[int]]] = {}

    def _add(seq: List[int], is_agent: bool):
        tokens.extend(seq)
        agent_mask.extend([is_agent] * len(seq))

    if fam == "chain4":
        e1, e2, e3, e4 = [int(x) for x in rng.choice(16, size=4, replace=False)]
        v4 = db_vals[e4]
        tool_db[e1] = ("LINK", e2)
        tool_db[e2] = ("LINK", e3)
        tool_db[e3] = ("LINK", e4)
        tool_db[e4] = ("VAL", 32 + v4)

        prompt = [Q_TOK, TASK_CHAIN4, e1, SEP]
        _add(prompt, False)
        for q_e, nxt in [(e1, e2), (e2, e3), (e3, e4)]:
            _add([CALL_SEARCH, q_e, END], True)
            _add([RES] + _noise(rng, noise_lo, noise_hi) + [LINK, nxt] + _noise(rng, noise_lo, noise_hi) + [END], False)
        _add([CALL_SEARCH, e4, END], True)
        _add([RES] + _noise(rng, noise_lo, noise_hi) + [VAL, 32 + v4] + _noise(rng, noise_lo, noise_hi) + [END], False)
        _add([ANS, 32 + v4, END], True)
        expected_ans = 32 + v4

    elif fam == "retry_recover":
        e1 = int(rng.integers(0, 16))
        a1 = 16 + int(rng.integers(0, 16))
        v1 = db_vals[e1]
        # 65% primary fails with <ERR_EMPTY> -> MUST recover via alias a1; 35% primary succeeds directly!
        primary_fails = bool(rng.random() < 0.65)
        prompt = [Q_TOK, TASK_RETRY, e1, a1, SEP]
        _add(prompt, False)
        _add([CALL_SEARCH, e1, END], True)
        if primary_fails:
            tool_db[e1] = ("ERR_EMPTY", None)
            tool_db[a1] = ("VAL", 32 + v1)
            _add([RES, ERR_EMPTY, END], False)
            _add([CALL_SEARCH, a1, END], True)
            _add([RES] + _noise(rng, noise_lo, noise_hi) + [VAL, 32 + v1] + _noise(rng, noise_lo, noise_hi) + [END], False)
        else:
            tool_db[e1] = ("VAL", 32 + v1)
            tool_db[a1] = ("VAL", 32 + v1)
            _add([RES] + _noise(rng, noise_lo, noise_hi) + [VAL, 32 + v1] + _noise(rng, noise_lo, noise_hi) + [END], False)
        _add([ANS, 32 + v1, END], True)
        expected_ans = 32 + v1

    elif fam == "abstain_double_fail":
        e1 = int(rng.integers(0, 16))
        a1 = 16 + int(rng.integers(0, 16))
        tool_db[e1] = ("ERR_EMPTY", None)
        tool_db[a1] = ("ERR_EMPTY", None)
        prompt = [Q_TOK, TASK_RETRY, e1, a1, SEP]
        _add(prompt, False)
        _add([CALL_SEARCH, e1, END], True)
        _add([RES, ERR_EMPTY, END], False)
        _add([CALL_SEARCH, a1, END], True)
        _add([RES, ERR_EMPTY, END], False)
        _add([ANS, UNSOLVABLE, END], True)
        expected_ans = UNSOLVABLE

    elif fam == "chain_calc_5hop":
        e1, e2, e3, e4 = [int(x) for x in rng.choice(16, size=4, replace=False)]
        v1, v2 = db_vals[e2], db_vals[e4]
        is_add = bool(rng.random() < 0.5)
        op_tok = OP_ADD if is_add else OP_SUB
        v_ans = (v1 + v2) % 16 if is_add else (v1 - v2) % 16

        tool_db[e1] = ("LINK", e2)
        tool_db[e2] = ("VAL", 32 + v1)
        tool_db[e3] = ("LINK", e4)
        tool_db[e4] = ("VAL", 32 + v2)

        prompt = [Q_TOK, TASK_CHCALC, op_tok, e1, e3, SEP]
        _add(prompt, False)
        # Chain 1: e1 -> e2 -> v1
        _add([CALL_SEARCH, e1, END], True)
        _add([RES] + _noise(rng, noise_lo, noise_hi) + [LINK, e2] + _noise(rng, noise_lo, noise_hi) + [END], False)
        _add([CALL_SEARCH, e2, END], True)
        _add([RES] + _noise(rng, noise_lo, noise_hi) + [VAL, 32 + v1] + _noise(rng, noise_lo, noise_hi) + [END], False)
        # Chain 2: e3 -> e4 -> v2 (must hold v1, e3, op_tok!)
        _add([CALL_SEARCH, e3, END], True)
        _add([RES] + _noise(rng, noise_lo, noise_hi) + [LINK, e4] + _noise(rng, noise_lo, noise_hi) + [END], False)
        _add([CALL_SEARCH, e4, END], True)
        _add([RES] + _noise(rng, noise_lo, noise_hi) + [VAL, 32 + v2] + _noise(rng, noise_lo, noise_hi) + [END], False)
        # Call 5: CALC
        _add([CALL_CALC, op_tok, 32 + v1, 32 + v2, END], True)
        _add([RES, VAL, 32 + v_ans, END], False)
        _add([ANS, 32 + v_ans, END], True)
        expected_ans = 32 + v_ans

    else:  # expr3_retry_6hop: (val(e1) + val(e2)) - val(e3) with 60% <ERR_EMPTY> retry on e2!
        e1, e2, e3 = [int(x) for x in rng.choice(16, size=3, replace=False)]
        a2 = 16 + int(rng.integers(0, 16))
        v1, v2, v3 = db_vals[e1], db_vals[e2], db_vals[e3]
        s12 = (v1 + v2) % 16
        v_fin = (s12 - v3) % 16
        e2_fails = bool(rng.random() < 0.60)

        tool_db[e1] = ("VAL", 32 + v1)
        tool_db[e3] = ("VAL", 32 + v3)
        if e2_fails:
            tool_db[e2] = ("ERR_EMPTY", None)
            tool_db[a2] = ("VAL", 32 + v2)
        else:
            tool_db[e2] = ("VAL", 32 + v2)
            tool_db[a2] = ("VAL", 32 + v2)

        prompt = [Q_TOK, TASK_EXPR3, e1, e2, a2, e3, SEP]
        _add(prompt, False)
        # Call 1: e1
        _add([CALL_SEARCH, e1, END], True)
        _add([RES] + _noise(rng, noise_lo, noise_hi) + [VAL, 32 + v1] + _noise(rng, noise_lo, noise_hi) + [END], False)
        # Call 2 (+ Call 3 retry if e2 returns <ERR_EMPTY>!)
        _add([CALL_SEARCH, e2, END], True)
        if e2_fails:
            _add([RES, ERR_EMPTY, END], False)
            _add([CALL_SEARCH, a2, END], True)
            _add([RES] + _noise(rng, noise_lo, noise_hi) + [VAL, 32 + v2] + _noise(rng, noise_lo, noise_hi) + [END], False)
        else:
            _add([RES] + _noise(rng, noise_lo, noise_hi) + [VAL, 32 + v2] + _noise(rng, noise_lo, noise_hi) + [END], False)
        # Call 3/4: CALC ADD v1 v2 -> s12
        _add([CALL_CALC, OP_ADD, 32 + v1, 32 + v2, END], True)
        _add([RES, VAL, 32 + s12, END], False)
        # Call 4/5: SEARCH e3 -> v3 (must retain s12 AND e3 across turns!)
        _add([CALL_SEARCH, e3, END], True)
        _add([RES] + _noise(rng, noise_lo, noise_hi) + [VAL, 32 + v3] + _noise(rng, noise_lo, noise_hi) + [END], False)
        # Call 5/6: CALC SUB s12 v3 -> v_fin
        _add([CALL_CALC, OP_SUB, 32 + s12, 32 + v3, END], True)
        _add([RES, VAL, 32 + v_fin, END], False)
        _add([ANS, 32 + v_fin, END], True)
        expected_ans = 32 + v_fin

    return {
        "family": fam,
        "prompt": prompt,
        "tool_db": tool_db,
        "expected_ans": expected_ans,
        "tokens": tokens,
        "agent_mask": agent_mask,
    }


def sample_train_batch(batch_size: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    eps = [sample_hard_episode(rng, noise_lo=1, noise_hi=2) for _ in range(batch_size)]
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
# 2. Live Closed-Loop Autoregressive Runtime (4-6 Hops + <ERR_EMPTY> Execution)
# =============================================================================

@torch.no_grad()
def evaluate_live_hard_agent(
    model: nn.Module,
    episodes: List[Dict[str, Any]],
    noise_lo: int,
    noise_hi: int,
    seed: int = 1801,
) -> Dict[str, float]:
    """TRUE live autoregressive agent rollout across all 5 hard families."""
    model.eval()
    rng = np.random.default_rng(seed)
    n_tot = len(episodes)
    ok_all = 0
    fams = ["chain4", "retry_recover", "abstain_double_fail", "chain_calc_5hop", "expr3_retry_6hop"]
    ok_by_fam = {f: [0, 0] for f in fams}
    valid_calls = 0
    total_calls = 0

    for start in range(0, n_tot, 25):
        batch_eps = episodes[start : start + 25]
        seqs = [list(ep["prompt"]) for ep in batch_eps]
        done = [False] * len(batch_eps)
        success = [False] * len(batch_eps)
        hop_count = [0] * len(batch_eps)
        gen_buf: List[List[int]] = [[] for _ in batch_eps]

        for _step in range(34):  # up to 6 tool calls + final ANS!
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
            logits = model(xb)["logits"]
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
                    elif len(cmd) == 3 and cmd[0] == CALL_SEARCH and (0 <= cmd[1] < 32):
                        valid_calls += 1
                        total_calls += 1
                        hop_count[idx] += 1
                        if hop_count[idx] > 7:
                            done[idx] = True
                            continue
                        q_key = cmd[1]
                        kind, payload = ep["tool_db"].get(q_key, ("ERR_EMPTY", None))
                        if kind == "ERR_EMPTY" or payload is None:
                            seqs[idx].extend([RES, ERR_EMPTY, END])
                        elif kind == "LINK":
                            ret = [RES] + _noise(rng, noise_lo, noise_hi) + [LINK, payload] + _noise(rng, noise_lo, noise_hi) + [END]
                            seqs[idx].extend(ret)
                        else:
                            ret = [RES] + _noise(rng, noise_lo, noise_hi) + [VAL, payload] + _noise(rng, noise_lo, noise_hi) + [END]
                            seqs[idx].extend(ret)
                    elif len(cmd) == 5 and cmd[0] == CALL_CALC and cmd[1] in (OP_ADD, OP_SUB) and (32 <= cmd[2] < 48) and (32 <= cmd[3] < 48):
                        valid_calls += 1
                        total_calls += 1
                        hop_count[idx] += 1
                        if hop_count[idx] > 7:
                            done[idx] = True
                            continue
                        a, b = cmd[2] - 32, cmd[3] - 32
                        ans_v = (a + b) % 16 if cmd[1] == OP_ADD else (a - b) % 16
                        seqs[idx].extend([RES, VAL, 32 + ans_v, END])
                    else:
                        total_calls += 1
                        done[idx] = True
                elif len(gen_buf[idx]) > 6:
                    done[idx] = True

        for i, ep in enumerate(batch_eps):
            f = ep["family"]
            ok_by_fam[f][1] += 1
            if success[i]:
                ok_all += 1
                ok_by_fam[f][0] += 1

    out = {"all_acc": round(ok_all / max(1, n_tot), 4)}
    for f in fams:
        out[f"{f}_acc"] = round(ok_by_fam[f][0] / max(1, ok_by_fam[f][1]), 4)
    out["tool_syntax_valid_pct"] = round(100.0 * valid_calls / max(1, total_calls), 1)
    return out


def make_quant_model_linear(model: nn.Module, per_ch_ptk: bool) -> Tuple[nn.Module, list]:
    """Symmetric Linear-Only W4A4 matching SM 8.9 `convert_linear_to_sm89` (`qkv_conv` kept FP32/BF16 for ALL models)."""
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


def build_hard_agent(name: str, target_params: int = 160000) -> nn.Module:
    if name == "su2_4x1_trotter":
        splits = [(4, 20, 0), (4, 16, 4), (4, 20, 0), (4, 16, 4)]
        return _solve_dff(
            lambda dff: TrotterSpinorModel(VOCAB_SIZE, VOCAB_SIZE, 24, dff, splits, K_per_layer=1, cluster_g=4, d_k=16, lam_min=0.10),
            target_params,
        )
    if name == "su2_6x1_trotter":
        splits = [(4, 16, 0), (4, 16, 0), (4, 12, 4), (4, 16, 0), (4, 12, 4), (4, 16, 0)]
        return _solve_dff(
            lambda dff: TrotterSpinorModel(VOCAB_SIZE, VOCAB_SIZE, 20, dff, splits, K_per_layer=1, cluster_g=4, d_k=16, lam_min=0.10),
            target_params,
        )
    if name == "flat_deltanet_4x1":
        return _solve_dff(
            lambda dff: FlatGatedDeltaNetModel(VOCAB_SIZE, VOCAB_SIZE, d_model=72, n_heads=4, d_ff=dff, K=4, looped=False, causal=True, pool_mode="seq"),
            target_params,
        )
    if name == "alibi_gpt_4x1":
        return _solve_dff(
            lambda dff: ALiBiNoPETransformerModel(VOCAB_SIZE, VOCAB_SIZE, d_model=72, n_heads=4, d_ff=dff, K=4, looped=False, causal=True, pool_mode="seq"),
            target_params,
        )
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", "su2_4x1_trotter", "su2_6x1_trotter", "flat_deltanet_4x1", "alibi_gpt_4x1"], default="all")
    parser.add_argument("--steps", type=int, default=560)
    parser.add_argument("--chunk_end", type=int, default=0, help="If >0 and <steps, train up to chunk_end, save temp ckpt, and exit cleanly (resume on next call!).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round6")
    os.makedirs(out_dir, exist_ok=True)
    spath = os.path.join(out_dir, "exp18a_summary.json")
    full = json.load(open(spath)) if os.path.exists(spath) else {"models": {}}

    # Shared deterministic evaluation suite (100 unseen episodes: 20 per family across all 5 hard families!)
    erng = np.random.default_rng(1888)
    eval_eps = (
        [sample_hard_episode(erng, forced_family="chain4") for _ in range(20)]
        + [sample_hard_episode(erng, forced_family="retry_recover") for _ in range(20)]
        + [sample_hard_episode(erng, forced_family="abstain_double_fail") for _ in range(20)]
        + [sample_hard_episode(erng, forced_family="chain_calc_5hop") for _ in range(20)]
        + [sample_hard_episode(erng, forced_family="expr3_retry_6hop") for _ in range(20)]
    )

    models = ["su2_4x1_trotter", "su2_6x1_trotter", "flat_deltanet_4x1", "alibi_gpt_4x1"] if args.model == "all" else [args.model]
    print(f"\n================ EXP 18A: HARD 4-6 HOP + <ERR_EMPTY> LIVE TOOL AGENT (160K, {args.steps} steps) ================", flush=True)

    for mname in models:
        ckpt_tmp = os.path.join(out_dir, f"_tmp_exp18a_{mname}_s{args.seed}.pt")
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        model = build_hard_agent(mname, target_params=160000)
        n_p, _ = count_params(model)
        x_prof, _ = sample_train_batch(2, np.random.default_rng(9))
        flops = profile_flops_per_token(model, x_prof)

        lr_base = 3.8e-3 if mname.startswith("su2_") else 3.2e-3
        opt = torch.optim.AdamW(model.parameters(), lr=lr_base, weight_decay=1e-4)
        warmup = max(40, args.steps // 10)

        start_step = 1
        wall_prev = 0.0
        if os.path.exists(ckpt_tmp):
            st = torch.load(ckpt_tmp, map_location="cpu", weights_only=False)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            rng.bit_generator.state = st["rng_state"]
            start_step = int(st["step"]) + 1
            wall_prev = float(st["wall_s"])
            print(f"  [RESUME {mname}] from step {start_step - 1}/{args.steps} (prev {wall_prev:.1f}s)", flush=True)

        stop_step = args.chunk_end if (args.chunk_end > 0 and args.chunk_end < args.steps) else args.steps
        t0 = time.perf_counter()
        last_loss = 0.0
        for step in range(start_step, stop_step + 1):
            model.train()
            xb, yb = sample_train_batch(20, rng)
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
            last_loss = float(loss.item())

        wall = round(wall_prev + (time.perf_counter() - t0), 1)

        if stop_step < args.steps:
            torch.save({
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "rng_state": rng.bit_generator.state,
                "step": stop_step,
                "wall_s": wall,
            }, ckpt_tmp)
            print(f"  [CHECKPOINT {mname}] saved step {stop_step}/{args.steps} (loss={last_loss:.4f}, total {wall:.1f}s)", flush=True)
            continue

        if os.path.exists(ckpt_tmp):
            os.remove(ckpt_tmp)

        model.eval()
        # Live closed-loop evaluation across 1x (1..2), 2x OOD (4..6), and 4x OOD (10..13 noise per side!)
        ev_1x = evaluate_live_hard_agent(model, eval_eps, noise_lo=1, noise_hi=2, seed=1801)
        ev_2x = evaluate_live_hard_agent(model, eval_eps, noise_lo=4, noise_hi=6, seed=1802)
        ev_4x = evaluate_live_hard_agent(model, eval_eps, noise_lo=10, noise_hi=13, seed=1803)

        # Zero-cal Linear 4-bit live closed-loop evaluation (PT-W4A4 & PC/PTk-W4A4 at 1x & 2x!)
        qm_pt, h_pt = make_quant_model_linear(model, per_ch_ptk=False)
        try:
            ev_pt_1x = evaluate_live_hard_agent(qm_pt, eval_eps, noise_lo=1, noise_hi=2, seed=1801)
            ev_pt_2x = evaluate_live_hard_agent(qm_pt, eval_eps, noise_lo=4, noise_hi=6, seed=1802)
        finally:
            for h in h_pt:
                h.remove()

        qm_pc, h_pc = make_quant_model_linear(model, per_ch_ptk=True)
        try:
            ev_pc_1x = evaluate_live_hard_agent(qm_pc, eval_eps, noise_lo=1, noise_hi=2, seed=1801)
            ev_pc_2x = evaluate_live_hard_agent(qm_pc, eval_eps, noise_lo=4, noise_hi=6, seed=1802)
        finally:
            for h in h_pc:
                h.remove()

        x_g, _ = sample_train_batch(8, np.random.default_rng(77))
        geom = analyze_activation_geometry(model, x_g, K=1 if mname.startswith("su2_") else None)
        s_act = geom["peak_s_act"]["s_act"]
        s_res = geom["peak_s_resid_lower_bound"]["s_resid_sq_lower_bound"]
        k4 = geom["peak_excess_kurtosis"]["excess_kurtosis"]

        row = {
            "params": n_p,
            **flops,
            "steps": args.steps,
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
            sprint="round6_phase60",
            experiment="exp18a_hard_tool_agent_4to6hop_errempty",
            env="cloud_cpu",
            model=mname,
            seed=args.seed,
            params_neural=n_p,
            train_seq_len=56,
            K_train=1 if mname.startswith("su2_") else 4,
            steps=args.steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(args.steps * 20 * 56) / max(0.1, wall),
            metrics={
                "val_metric_name": "live_hard_agent_success_rate",
                "val_1x": ev_1x["all_acc"],
                "val_2x": ev_2x["all_acc"],
                "val_4x": ev_4x["all_acc"],
                "val_8x": None,
                "ood_drop_4x": round(ev_4x["all_acc"] - ev_1x["all_acc"], 4),
                "q15_metric": None,
                "w8a8_metric": None,
                "w4a4_metric": ev_pt_1x["all_acc"],
                "pc_ptk_w4a4_1x": ev_pc_1x["all_acc"],
                "chain_calc_5hop_1x": ev_1x["chain_calc_5hop_acc"],
                "expr3_retry_6hop_1x": ev_1x["expr3_retry_6hop_acc"],
                "abstain_1x": ev_1x["abstain_double_fail_acc"],
            },
            physics_audit={
                "s_act": s_act,
                "s_resid_lower_bound": s_res,
                "peak_excess_kurtosis": k4,
                "flops_per_tok_k": flops["flops_per_tok_k"],
                "effective_reuse": flops["effective_reuse"],
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp18a_{mname}_s{args.seed}.json"))

        print(
            f"  [{mname:18s} | {n_p:6d}p | {flops['flops_per_tok_k']:5.1f}kF ({flops['effective_reuse']:.2f}x) | {wall:5.1f}s]\n"
            f"    Live FP32  : 1x={ev_1x['all_acc']*100:5.1f}% (ch4={ev_1x['chain4_acc']*100:4.0f}%, ret={ev_1x['retry_recover_acc']*100:4.0f}%, "
            f"abs={ev_1x['abstain_double_fail_acc']*100:4.0f}%, 5h={ev_1x['chain_calc_5hop_acc']*100:4.0f}%, 6h={ev_1x['expr3_retry_6hop_acc']*100:4.0f}%)\n"
            f"                 2x={ev_2x['all_acc']*100:5.1f}% | 4x={ev_4x['all_acc']*100:5.1f}% (5h={ev_4x['chain_calc_5hop_acc']*100:4.0f}%, 6h={ev_4x['expr3_retry_6hop_acc']*100:4.0f}%)\n"
            f"    Live 4-Bit : PT-W4(1x/2x)={ev_pt_1x['all_acc']*100:5.1f}%/{ev_pt_2x['all_acc']*100:5.1f}% | "
            f"PC/PTk(1x/2x)={ev_pc_1x['all_acc']*100:5.1f}%/{ev_pc_2x['all_acc']*100:5.1f}% | S={s_act:4.1f}, S_res={s_res:3.1f}, k4={k4:+6.1f}",
            flush=True,
        )

    with open(spath, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)
    print(f"\n[SAVED] Exp 18A summary -> {spath}", flush=True)


if __name__ == "__main__":
    main()
