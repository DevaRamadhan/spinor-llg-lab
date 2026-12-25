"""
Round 8 Phase 8.0 (Exp 21A — Track 8A / Gate 8A Toy Falsification Filter):
`TrotterSpinor v2.1` — RG Log-Spaced Multi-Scale `gamma` + Sparse Long-Horizon `beta` + `Ewald lam_min=0.002`
+ Asymmetric Layer Cluster Schedules `[(8),(8),(16),(16)]` & `[(4),(8),(16),(16)]`
+ Live `<ERR_EVICTED> -> <CALL_COLD>` vs `<ERR_EMPTY> -> alias retry` Discrimination!

Directly tests Cloud's Phase 7.2 forensic root-cause cure (`c82d0c9`: 37/40 Block 0-2 clusters decayed <10% by
500 tok due to uniform `gamma` bias=+3.8 -> 31-tok half-life) AND Local PC's `ea8602e` asymmetric speed candidates
in ONE 4-core parallel wave (`~395K` params, exact `<0.1%` param & FLOP parity, `nh=36, nd=32` divisible by 4, 8, & 16):
  1. `v2_base_g16`        : Exact Round 7 `TrotterSpinor v2` (`(16,16,16,16)`, uniform `gamma` bias 3.8, `beta` -0.5, `lam_min=0.05`)
  2. `v21_rg_g16`         : `v2.1` Full `g=16` (`(16,16,16,16)` + RG log-spaced `gamma` [16..4096t] + sparse `beta` [-0.5..-1.5] + `lam_min=0.002`)
  3. `v21_rg_asym_881616` : `v2.1` Asymmetric `(8,8,16,16)` + RG `gamma/beta/Ewald` (`ea8602e`: 72.0k tok/s = 1.73x > ALiBi)
  4. `v21_rg_asym_481616` : `v2.1` Asymmetric `(4,8,16,16)` + RG `gamma/beta/Ewald` (`ea8602e`: 73.5k tok/s = 1.77x > ALiBi)

Evaluates:
  - Stage 21A: `V=1,024` Tied BPE Prose (`FP32`, `T5E-PT-W4`, `T5E-PC-W4`, `Full-PT-W4`)
  - Stage 21B: Batched closed-loop live Tool-Agent across 4 task families (`lookup_1tool`, non-Markovian `nonmarkov_math`,
    `retry_err_empty`, and `<ERR_EVICTED> -> <CALL_COLD>` `evicted_escalate` sharing identical `<Q>` prefixes!)
    evaluated at `1x`, `2x OOD`, and **`4x OOD Long`** (`nonmarkov_math ~195 tok = 4.1x T_train=48`!) across BOTH
    Regime B (`train_words`) & Regime A (strictly unseen disjoint OOV `test_words`) in `FP32`, `T5E-PT-W4`, and `Full-PT-W4`!
  - Plus per-block live `gamma_t` horizon audit (`surv@100`, `surv@500`, `max_hl`), `S_act`, `kappa4`, `SO(3)` kick `lambda`!

Outputs:
  `cloud_lab/results/round8/exp21_*_s42.json` (Schema v2.0) + `exp21_summary.json`
"""

from __future__ import annotations
import concurrent.futures
import json
import math
import multiprocessing as mp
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

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import _apply_linear_quant, audit_kick_stability_v2  # noqa: E402
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import profile_flops_per_token  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import (  # noqa: E402
    PAD_ID,
    VOCAB_SIZE,
    TrotterSpinorBlockV2,
    build_or_load_bpe1024_with_tags,
    eval_bpe_prose,
    make_optimizer,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402


# Canonical control tags 0..15 + unused ASCII control bytes 0x00..0x02 shifted by BPE_OFFSET=16 -> 16..18!
Q_TAG = 1
END_Q = 2
CALL_SEARCH = 3
END_SEARCH = 4
RES = 5
END_RES = 6
ERR_EMPTY = 7
ANS = 8
END_ANS = 9
END = 10
CALL_CALC = 11
END_CALC = 12
OP_ADD = 13
OP_SUB = 14
TOK_VAL = 15
ERR_EVICTED = 16
CALL_COLD = 17
END_COLD = 18


# =============================================================================
# 1. `TrotterSpinor v2.1` (Per-Layer Asymmetric `g` + RG Log-Spaced `gamma` + Sparse `beta`)
# =============================================================================

class TiedTrotterSpinorV21(nn.Module):
    """`TrotterSpinor v2.1`: supports per-layer `cluster_g_by_layer` + RG multi-scale `gamma`/`beta` + `Ewald lam_min`."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        n_heads: int = 36,
        d_ff: int = 96,
        layer_splits: Optional[List[Tuple[int, int, int]]] = None,
        cluster_g_by_layer: Tuple[int, ...] = (16, 16, 16, 16),
        rg_multiscale: bool = True,
        lam_min: float = 0.002,
        tau_hl_min: float = 16.0,
        tau_hl_max: float = 4096.0,
        beta_fast: float = -0.5,
        beta_slow: float = -1.5,
    ):
        super().__init__()
        if layer_splits is None:
            layer_splits = [(4, 32, 0), (4, 32, 0), (0, 32, 4), (4, 32, 0)]
        assert len(cluster_g_by_layer) == len(layer_splits)
        self.vocab_size = vocab_size
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.n_layers = len(layer_splits)
        self.K_per_layer = 1
        self.cluster_g_by_layer = tuple(cluster_g_by_layer)
        self.rg_multiscale = bool(rg_multiscale)

        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.04)

        blocks = []
        for sp, cg in zip(layer_splits, cluster_g_by_layer):
            blk = TrotterSpinorBlockV2(
                n_heads=n_heads,
                d_ff=d_ff,
                layer_split=sp,
                cluster_g=cg,
                d_k=4 * cg,
                lam_min=lam_min,
                dt=0.55,
                h_max=4.0,
                spatial_bound=2.0,
                v2_copy=True,
            )
            if rg_multiscale and blk.glial.n_clusters > 0:
                Nc = blk.glial.n_clusters
                with torch.no_grad():
                    # Exact match to Local PC `ea8602e`: RG log-spaced half-lives [16, 4096] & beta [-0.5, -1.5]
                    if Nc == 1:
                        hls = torch.tensor([math.sqrt(tau_hl_min * tau_hl_max)], dtype=torch.float32)
                        fracs = torch.tensor([0.5], dtype=torch.float32)
                    else:
                        fracs = torch.linspace(0.0, 1.0, Nc, dtype=torch.float32)
                        hls = tau_hl_min * ((tau_hl_max / tau_hl_min) ** fracs)
                    gammas = (2.0 ** (-1.0 / hls)).clamp(1e-4, 1.0 - 1e-5)
                    gamma_biases = torch.log(gammas / (1.0 - gammas))
                    beta_biases = beta_fast + (beta_slow - beta_fast) * fracs
                    blk.glial.gate_proj.bias[:Nc].copy_(beta_biases)
                    blk.glial.gate_proj.bias[Nc:].copy_(gamma_biases)
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)

        self.readout = nn.Linear(self.d_model, vocab_size)
        nn.init.zeros_(self.readout.bias)
        self.readout.weight = self.embed.weight
        self.tau_out = nn.Parameter(torch.tensor(math.sqrt(3.0)))

        self.delta_state_floats = sum(
            (sp[1] // cg) * (4 * cg) * (3 * cg) for sp, cg in zip(layer_splits, cluster_g_by_layer)
        )

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None, return_state: bool = False) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        kt = self.K_per_layer if K is None else int(K)
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s0 = normalize_s2(h_emb)
        s = s0
        h_last = h_emb
        for idx, blk in enumerate(self.blocks):
            h_anc = s0 if idx == 0 else s
            for _ in range(kt):
                s, h_last = blk.step_tick(s, h_anc)
        s_flat = s.reshape(B, T, self.d_model)
        pre = self.tau_out.clamp(0.25, 10.0) * s_flat
        logits = self.readout(pre)
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_state:
            out["state"] = s
            out["h_last"] = h_last
            out["pre_readout"] = pre
        return out


def build_exp21_model(name: str) -> TiedTrotterSpinorV21:
    splits = [(4, 32, 0), (4, 32, 0), (0, 32, 4), (4, 32, 0)]
    if name == "v2_base_g16":
        return TiedTrotterSpinorV21(
            VOCAB_SIZE, 36, 96, splits, cluster_g_by_layer=(16, 16, 16, 16),
            rg_multiscale=False, lam_min=0.05,
        )
    if name == "v21_rg_g16":
        return TiedTrotterSpinorV21(
            VOCAB_SIZE, 36, 96, splits, cluster_g_by_layer=(16, 16, 16, 16),
            rg_multiscale=True, lam_min=0.002,
        )
    if name == "v21_rg_asym_881616":
        return TiedTrotterSpinorV21(
            VOCAB_SIZE, 36, 95, splits, cluster_g_by_layer=(8, 8, 16, 16),
            rg_multiscale=True, lam_min=0.002,
        )
    if name == "v21_rg_asym_481616":
        return TiedTrotterSpinorV21(
            VOCAB_SIZE, 36, 94, splits, cluster_g_by_layer=(4, 8, 16, 16),
            rg_multiscale=True, lam_min=0.002,
        )
    raise ValueError(f"Unknown Exp 21 model: {name}")


# =============================================================================
# 2. Non-Markovian `math_3tool` + Live `<ERR_EVICTED> -> <CALL_COLD>` Episode Generator
# =============================================================================

def sample_round8_episode(
    word_pool: List[int],
    val_pool: List[int],
    prose_toks: np.ndarray,
    rng: np.random.Generator,
    noise_lo: int = 2,
    noise_hi: int = 3,
    forced_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a live closed-loop Round 8 episode across 4 balanced families:
      1. `lookup_1tool`     : Markovian baseline
      2. `nonmarkov_math`   : Exact `math_3tool` stress! Must hold `w2 n2` across `<RES1>` AND `v1` across `<RES2>` AND `op` across BOTH!
      3. `retry_err_empty`  : `<Q> w1 n1 w2 n2 </Q>` -> `<ERR_EMPTY>` -> alias retry `<CALL_SEARCH> w2 n2`!
      4. `evicted_escalate` : IDENTICAL `<Q> w1 n1 w2 n2 </Q>` -> `<ERR_EVICTED>` -> Cold-Disk escalation `<CALL_COLD> w1 n1`!
    """
    qtypes = ("lookup_1tool", "nonmarkov_math", "retry_err_empty", "evicted_escalate")
    qtype = forced_type if forced_type is not None else qtypes[int(rng.integers(0, len(qtypes)))]

    def _noise() -> List[int]:
        ln = int(rng.integers(noise_lo, noise_hi + 1))
        st = int(rng.integers(0, len(prose_toks) - ln - 1))
        return prose_toks[st : st + ln].tolist()

    def _pick_vals(k: int) -> List[int]:
        return [val_pool[int(i)] for i in rng.choice(len(val_pool), size=k, replace=False)]

    ws = [word_pool[int(i)] for i in rng.choice(len(word_pool), size=2, replace=False)]
    nums = _pick_vals(4)
    w1, w2 = ws[0], ws[1]
    n1, n2, v1, v2 = nums[0], nums[1], nums[2], nums[3]

    segs: List[Tuple[List[int], bool]] = []
    db_hot: Dict[Tuple[int, int], Tuple[str, List[int]]] = {}  # (w, n) -> ("hit"|"empty"|"evicted", payload)
    db_cold: Dict[Tuple[int, int], List[int]] = {}

    if qtype == "lookup_1tool":
        db_hot[(w1, n1)] = ("hit", [v1])
        segs.append(([Q_TAG, w1, n1, END_Q], False))
        segs.append(([CALL_SEARCH, w1, n1, END_SEARCH], True))
        segs.append(([RES] + _noise() + [TOK_VAL, v1] + _noise() + [END_RES], False))
        segs.append(([ANS, v1, END_ANS, END], True))
        expected = [v1]

    elif qtype == "nonmarkov_math":
        is_add = bool(rng.random() < 0.5)
        op_tok = OP_ADD if is_add else OP_SUB
        # Deterministic modular calc result inside val_pool so CALC tool is exact & non-trivial!
        idx1 = val_pool.index(v1)
        idx2 = val_pool.index(v2)
        ans_v = val_pool[(idx1 + idx2) % len(val_pool)] if is_add else val_pool[(idx1 - idx2) % len(val_pool)]
        db_hot[(w1, n1)] = ("hit", [v1])
        db_hot[(w2, n2)] = ("hit", [v2])
        segs.append(([Q_TAG, op_tok, w1, n1, w2, n2, END_Q], False))
        segs.append(([CALL_SEARCH, w1, n1, END_SEARCH], True))
        segs.append(([RES] + _noise() + [TOK_VAL, v1] + _noise() + [END_RES], False))
        segs.append(([CALL_SEARCH, w2, n2, END_SEARCH], True))
        segs.append(([RES] + _noise() + [TOK_VAL, v2] + _noise() + [END_RES], False))
        segs.append(([CALL_CALC, v1, op_tok, v2, END_CALC], True))
        segs.append(([RES, TOK_VAL, ans_v, END_RES], False))
        segs.append(([ANS, ans_v, END_ANS, END], True))
        expected = [ans_v]

    elif qtype == "retry_err_empty":
        # Identical prompt structure to `evicted_escalate`, but DDR5 returns <ERR_EMPTY> -> alias retry!
        db_hot[(w1, n1)] = ("empty", [])
        db_hot[(w2, n2)] = ("hit", [v2])
        segs.append(([Q_TAG, w1, n1, w2, n2, END_Q], False))
        segs.append(([CALL_SEARCH, w1, n1, END_SEARCH], True))
        segs.append(([RES, ERR_EMPTY, END_RES], False))
        segs.append(([CALL_SEARCH, w2, n2, END_SEARCH], True))
        segs.append(([RES] + _noise() + [TOK_VAL, v2] + _noise() + [END_RES], False))
        segs.append(([ANS, v2, END_ANS, END], True))
        expected = [v2]

    else:  # evicted_escalate: IDENTICAL prompt to `retry_err_empty`, but DDR5 returns <ERR_EVICTED> -> <CALL_COLD> w1 n1!
        db_hot[(w1, n1)] = ("evicted", [])
        db_cold[(w1, n1)] = [v1]
        db_hot[(w2, n2)] = ("hit", [v2])
        segs.append(([Q_TAG, w1, n1, w2, n2, END_Q], False))
        segs.append(([CALL_SEARCH, w1, n1, END_SEARCH], True))
        segs.append(([RES, ERR_EVICTED, END_RES], False))
        segs.append(([CALL_COLD, w1, n1, END_COLD], True))
        segs.append(([RES] + _noise() + [TOK_VAL, v1] + _noise() + [END_RES], False))
        segs.append(([ANS, v1, END_ANS, END], True))
        expected = [v1]

    toks: List[int] = []
    amask: List[bool] = []
    for tlist, is_ag in segs:
        toks.extend(tlist)
        amask.extend([is_ag] * len(tlist))
    return {
        "qtype": qtype,
        "prompt": list(segs[0][0]),
        "tokens": toks,
        "agent_mask": amask,
        "db_hot": db_hot,
        "db_cold": db_cold,
        "val_pool": val_pool,
        "expected": expected,
        "w1": w1,
        "n1": n1,
        "w2": w2,
        "n2": n2,
        "v1": v1,
        "v2": v2,
    }


@torch.no_grad()
def eval_live_round8_agent(
    model: nn.Module,
    word_pool: List[int],
    val_pool: List[int],
    prose_toks: np.ndarray,
    quant_mode: str = "fp32",
    skip_readout: bool = True,
    n_eps: int = 32,
    noise_lo: int = 1,
    noise_hi: int = 5,
    seed: int = 8101,
) -> Dict[str, Any]:
    """Batched (B=16) true closed-loop live rollout evaluating all 4 task families + `<ERR_EVICTED>` vs `<ERR_EMPTY>`!"""
    if quant_mode == "fp32":
        eval_m, hooks = model, []
    else:
        eval_m, hooks = _apply_linear_quant(model, mode=quant_mode, skip_readout=skip_readout)

    val_idx = {v: i for i, v in enumerate(val_pool)}
    rng = np.random.default_rng(seed)
    qtypes = ("lookup_1tool", "nonmarkov_math", "retry_err_empty", "evicted_escalate")
    eps = [
        sample_round8_episode(word_pool, val_pool, prose_toks, rng, noise_lo=noise_lo, noise_hi=noise_hi, forced_type=qtypes[i % 4])
        for i in range(n_eps)
    ]

    per_type_ok = {qt: 0 for qt in qtypes}
    per_type_n = {qt: 0 for qt in qtypes}
    evicted_branch_ok = 0
    empty_branch_ok = 0
    math_v1_ok = math_e2_ok = 0
    seq_lens: List[int] = []
    math_lens: List[int] = []

    def _noise_eval() -> List[int]:
        ln = int(rng.integers(noise_lo, noise_hi + 1))
        st = int(rng.integers(0, len(prose_toks) - ln - 1))
        return prose_toks[st : st + ln].tolist()

    try:
        for st in range(0, n_eps, 16):
            batch = eps[st : st + 16]
            B_cur = len(batch)
            seqs = [list(ep["prompt"]) for ep in batch]
            done = [False] * B_cur
            calls = [0] * B_cur
            got_ans: List[Optional[List[int]]] = [None] * B_cur

            for _step in range(22):
                active = [i for i, d in enumerate(done) if not d]
                if not active:
                    break
                max_l = max(len(seqs[i]) for i in active)
                x = torch.full((len(active), max_l), PAD_ID, dtype=torch.long)
                lens = []
                for bi, idx in enumerate(active):
                    L = len(seqs[idx])
                    x[bi, :L] = torch.tensor(seqs[idx], dtype=torch.long)
                    lens.append(L - 1)
                logits = eval_m(x)["logits"]

                for bi, idx in enumerate(active):
                    ep = batch[idx]
                    qt = ep["qtype"]
                    ctx = seqs[idx]
                    nxt = int(logits[bi, lens[bi]].argmax().item())
                    ctx.append(nxt)

                    if nxt == END_SEARCH:
                        calls[idx] += 1
                        try:
                            s_i = len(ctx) - 1 - ctx[::-1].index(CALL_SEARCH)
                        except ValueError:
                            done[idx] = True
                            continue
                        arg = ctx[s_i + 1 : -1]
                        if qt == "nonmarkov_math" and calls[idx] == 2:
                            if len(arg) == 2 and arg[0] == ep["w2"] and arg[1] == ep["n2"]:
                                math_e2_ok += 1
                        if qt == "retry_err_empty" and calls[idx] == 2:
                            if len(arg) == 2 and arg[0] == ep["w2"] and arg[1] == ep["n2"]:
                                empty_branch_ok += 1
                        if len(arg) == 2 and (arg[0], arg[1]) in ep["db_hot"]:
                            status, pay = ep["db_hot"][(arg[0], arg[1])]
                            if status == "hit":
                                ctx.extend([RES] + _noise_eval() + [TOK_VAL] + pay + _noise_eval() + [END_RES])
                            elif status == "evicted":
                                ctx.extend([RES, ERR_EVICTED, END_RES])
                            else:
                                ctx.extend([RES, ERR_EMPTY, END_RES])
                        else:
                            ctx.extend([RES, ERR_EMPTY, END_RES])
                        if calls[idx] >= 4:
                            done[idx] = True

                    elif nxt == END_COLD:
                        calls[idx] += 1
                        try:
                            s_i = len(ctx) - 1 - ctx[::-1].index(CALL_COLD)
                        except ValueError:
                            done[idx] = True
                            continue
                        arg = ctx[s_i + 1 : -1]
                        if qt == "evicted_escalate" and calls[idx] == 2:
                            if len(arg) == 2 and arg[0] == ep["w1"] and arg[1] == ep["n1"]:
                                evicted_branch_ok += 1
                        if len(arg) == 2 and (arg[0], arg[1]) in ep["db_cold"]:
                            ctx.extend([RES] + _noise_eval() + [TOK_VAL] + ep["db_cold"][(arg[0], arg[1])] + _noise_eval() + [END_RES])
                        else:
                            ctx.extend([RES, ERR_EMPTY, END_RES])
                        if calls[idx] >= 4:
                            done[idx] = True

                    elif nxt == END_CALC:
                        calls[idx] += 1
                        try:
                            s_i = len(ctx) - 1 - ctx[::-1].index(CALL_CALC)
                        except ValueError:
                            done[idx] = True
                            continue
                        arg = ctx[s_i + 1 : -1]
                        if qt == "nonmarkov_math" and len(arg) == 3 and arg[0] == ep["v1"]:
                            math_v1_ok += 1
                        if len(arg) == 3 and arg[0] in val_idx and arg[2] in val_idx and arg[1] in (OP_ADD, OP_SUB):
                            i1, i2 = val_idx[arg[0]], val_idx[arg[2]]
                            av = val_pool[(i1 + i2) % len(val_pool)] if arg[1] == OP_ADD else val_pool[(i1 - i2) % len(val_pool)]
                            ctx.extend([RES, TOK_VAL, av, END_RES])
                        else:
                            ctx.extend([RES, ERR_EMPTY, END_RES])
                        if calls[idx] >= 4:
                            done[idx] = True

                    elif nxt == END:
                        try:
                            a0 = len(ctx) - 1 - ctx[::-1].index(ANS)
                            a1 = len(ctx) - 1 - ctx[::-1].index(END_ANS)
                            if a0 < a1:
                                got_ans[idx] = ctx[a0 + 1 : a1]
                        except ValueError:
                            got_ans[idx] = None
                        done[idx] = True

            for i, ep in enumerate(batch):
                qt = ep["qtype"]
                per_type_n[qt] += 1
                seq_lens.append(len(seqs[i]))
                if qt == "nonmarkov_math":
                    math_lens.append(len(seqs[i]))
                if got_ans[i] == ep["expected"]:
                    per_type_ok[qt] += 1
    finally:
        for h in hooks:
            h.remove()

    tot_ok = sum(per_type_ok.values())
    tot_n = max(1, sum(per_type_n.values()))
    res = {
        "all_acc": round(tot_ok / tot_n, 4),
        "mean_tok": round(float(np.mean(seq_lens)), 1),
        "math_mean_tok": round(float(np.mean(math_lens)) if math_lens else 0.0, 1),
        "math_e2_acc": round(math_e2_ok / max(1, per_type_n["nonmarkov_math"]), 4),
        "math_v1_acc": round(math_v1_ok / max(1, per_type_n["nonmarkov_math"]), 4),
        "evicted_cold_branch_acc": round(evicted_branch_ok / max(1, per_type_n["evicted_escalate"]), 4),
        "empty_alias_branch_acc": round(empty_branch_ok / max(1, per_type_n["retry_err_empty"]), 4),
    }
    for qt in qtypes:
        res[qt] = round(per_type_ok[qt] / max(1, per_type_n[qt]), 4)
    return res


@torch.no_grad()
def audit_live_gamma_horizon(model: TiedTrotterSpinorV21, x_long: torch.Tensor) -> List[Dict[str, Any]]:
    """Measure live per-block Cluster-Delta `gamma_t` half-life & survival at 100/500 tokens!"""
    B, T = x_long.shape
    h_emb = model.embed(x_long).reshape(B, T, model.n_heads, 3)
    s0 = normalize_s2(h_emb)
    s = s0
    rows = []
    for bi, blk in enumerate(model.blocks):
        g = blk.glial
        s_flat = s.reshape(B, T, 3 * model.n_heads)
        Nc = g.n_clusters
        gates = g.gate_proj(s_flat)
        beta = torch.sigmoid(gates[0, :, :Nc]).mean(dim=0)
        gamma = torch.sigmoid(gates[0, :, Nc:]).mean(dim=0)
        max_g = float(gamma.max().item())
        min_b = float(beta.min().item())
        max_hl = math.log(2.0) / max(1e-6, 1.0 - max_g)
        rows.append({
            "block": bi,
            "cluster_g": g.cluster_g,
            "Nc": Nc,
            "max_gamma": round(max_g, 5),
            "min_beta": round(min_b, 4),
            "max_halflife_tok": round(max_hl, 1),
            "surv_at_100tok": round(max_g ** 100, 4),
            "surv_at_500tok": round(max_g ** 500, 4),
            "n_surv_ge10pct_at_500": int((gamma.pow(500) >= 0.10).sum().item()),
        })
        s, _ = blk.step_tick(s, s0 if bi == 0 else s)
    return rows


# =============================================================================
# 3. Single-Core Parallel Worker (4 Models Simultaneously on 4 Xeon Cores!)
# =============================================================================

def _run_exp21_worker(args: Tuple[str, str, int, int, int]) -> Dict[str, Any]:
    mname, cache_path, seed, steps_prose, steps_agent = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 8021)

    data = build_or_load_bpe1024_with_tags(cache_path)
    tr_toks = data["train_tokens"]
    va_toks = data["val_tokens"]
    va_bpt = data["val_bytes_per_tok"]
    train_words = data["train_words"]
    test_words = data["test_words"]
    val_pool = data["val_pool"]

    model = build_exp21_model(mname)
    n_params, _ = count_params(model)
    x_prof = torch.from_numpy(va_toks[:48].copy()).unsqueeze(0)
    fl = profile_flops_per_token(model, x_prof, K=1)

    # ---- Stage 21A: V=1,024 Tied BPE Prose Pretraining ----
    t0 = time.perf_counter()
    model.train()
    opt = make_optimizer(model, lr=3.5e-3)
    B_p, T_p = 8, 48
    max_s = len(tr_toks) - T_p - 1
    for step in range(steps_prose):
        frac = step / max(1, steps_prose - 1)
        lr = 3.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        starts = rng.integers(0, max_s, size=B_p)
        xb = torch.from_numpy(np.stack([tr_toks[s : s + T_p] for s in starts], axis=0))
        yb = torch.from_numpy(np.stack([tr_toks[s + 1 : s + T_p + 1] for s in starts], axis=0))
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(xb)["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    wall_p = round(time.perf_counter() - t0, 1)

    model.eval()
    p_fp32 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="fp32")
    p_pt4 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pt_w4a4", skip_readout=True)
    p_pc4 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pc_ptk_w4a4", skip_readout=True)
    p_fpt4 = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pt_w4a4", skip_readout=False)
    print(f"  [21A-prose | {mname:18s}] done in {wall_p:.1f}s | FP32={p_fp32['bpb']:.4f} PT4={p_pt4['bpb']:.4f}", flush=True)

    # ---- Stage 21B: Non-Markovian Multi-Hop + `<ERR_EVICTED>` Tool-Agent Fine-Tuning ----
    t1 = time.perf_counter()
    model.train()
    opt_ft = make_optimizer(model, lr=3.5e-3)
    B_ft, T_ft = 8, 56
    n_prose_ft = 1  # 12.5% prose + 87.5% live tool episodes (7 eps/step x 360 = 2,520 eps; variable noise 1..5 fits <=55t!)
    max_s_ft = len(tr_toks) - T_ft - 1
    for step in range(steps_agent):
        frac = step / max(1, steps_agent - 1)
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
            ep = sample_round8_episode(train_words, val_pool, tr_toks, rng, noise_lo=1, noise_hi=5)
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
        if step + 1 == steps_agent // 2:
            print(f"  [21B-agent | {mname:18s}] step {step+1}/{steps_agent} loss={loss.item():.3f} ({time.perf_counter()-t1:.1f}s)", flush=True)
    wall_a = round(time.perf_counter() - t1, 1)

    model.eval()
    # Batched (B=16) closed-loop live evals:
    # 1x (math ~47t), 2x (math ~102t ~ 2x T_train), and 4x OOD Long (math ~212t ~ 3.8x T_train=56!)
    regB_1x = eval_live_round8_agent(model, train_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=1, noise_hi=5, seed=8201)
    regB_2x = eval_live_round8_agent(model, train_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=14, noise_hi=18, seed=8202)
    regB_4x = eval_live_round8_agent(model, train_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=40, noise_hi=48, seed=8203)
    regB_4x_pt4 = eval_live_round8_agent(model, train_words, val_pool, va_toks, "pt_w4a4", True, n_eps=32, noise_lo=40, noise_hi=48, seed=8203)

    regA_1x = eval_live_round8_agent(model, test_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=1, noise_hi=5, seed=8301)
    regA_4x = eval_live_round8_agent(model, test_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=40, noise_hi=48, seed=8303)
    regA_1x_pt4 = eval_live_round8_agent(model, test_words, val_pool, va_toks, "pt_w4a4", True, n_eps=32, noise_lo=1, noise_hi=5, seed=8301)
    regA_1x_fpt4 = eval_live_round8_agent(model, test_words, val_pool, va_toks, "pt_w4a4", False, n_eps=32, noise_lo=1, noise_hi=5, seed=8301)

    x_g = torch.from_numpy(np.stack([va_toks[i * 48 : (i + 1) * 48] for i in range(4)], axis=0))
    geom = analyze_activation_geometry(model, x_g, K=1)
    kick = audit_kick_stability_v2(model, x_g[:2], eps=0.05)
    horizon = audit_live_gamma_horizon(model, torch.from_numpy(va_toks[:256].copy()).unsqueeze(0))
    prose_ret = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="fp32")

    row = {
        "model": mname,
        "cluster_g_by_layer": list(model.cluster_g_by_layer),
        "rg_multiscale": model.rg_multiscale,
        "params": int(n_params),
        "flops_per_tok_k": round(fl["flops_per_tok_k"], 2),
        "effective_reuse": round(fl["effective_reuse"], 2),
        "delta_state_kb": round(model.delta_state_floats * 4 / 1024.0, 2),
        "wall_prose_s": wall_p,
        "wall_agent_s": wall_a,
        "tau_out": round(float(model.tau_out.item()), 4),
        "prose_pre_fp32_bpb": p_fp32["bpb"],
        "prose_pre_t5e_pt_w4_bpb": p_pt4["bpb"],
        "prose_pre_t5e_pc_w4_bpb": p_pc4["bpb"],
        "prose_pre_full_pt_w4_bpb": p_fpt4["bpb"],
        "prose_retention_bpb": prose_ret["bpb"],
        "regime_b_1x_fp32": regB_1x,
        "regime_b_2x_fp32": regB_2x,
        "regime_b_4x_fp32": regB_4x,
        "regime_b_4x_t5e_pt_w4": regB_4x_pt4,
        "regime_a_oov_1x_fp32": regA_1x,
        "regime_a_oov_4x_fp32": regA_4x,
        "regime_a_oov_1x_t5e_pt_w4": regA_1x_pt4,
        "regime_a_oov_1x_full_pt_w4": regA_1x_fpt4,
        "peak_s_act": round(float(geom["peak_s_act"]["s_act"]), 2),
        "peak_s_resid": round(float(geom["peak_s_resid_lower_bound"]["s_resid_sq_lower_bound"]), 2),
        "peak_kappa4": round(float(geom["peak_excess_kurtosis"]["excess_kurtosis"]), 2),
        "so3_kick": kick,
        "gamma_horizon_by_block": horizon,
    }
    print(
        f"[Exp 21A | {mname:18s} | {n_params:,}p | state={row['delta_state_kb']:5.1f}KB] Prose={p_fp32['bpb']:.4f} (PT4={p_pt4['bpb']:.4f})\n"
        f"    RegB(1x/2x/4x/4xPT4)={100*regB_1x['all_acc']:5.1f}%/{100*regB_2x['all_acc']:5.1f}%/{100*regB_4x['all_acc']:5.1f}%/{100*regB_4x_pt4['all_acc']:5.1f}% "
        f"| 4x_math({regB_4x['math_mean_tok']:.0f}t)={100*regB_4x['nonmarkov_math']:5.1f}% (v1={100*regB_4x['math_v1_acc']:4.0f}%, e2={100*regB_4x['math_e2_acc']:4.0f}%) "
        f"| evict={100*regB_1x['evicted_escalate']:5.1f}%/empty={100*regB_1x['retry_err_empty']:5.1f}%\n"
        f"    RegA-OOV(1x/4x/PT4/FullPT4)={100*regA_1x['all_acc']:5.1f}%/{100*regA_4x['all_acc']:5.1f}%/{100*regA_1x_pt4['all_acc']:5.1f}%/{100*regA_1x_fpt4['all_acc']:5.1f}% "
        f"| S_act={row['peak_s_act']:.1f} k4={row['peak_kappa4']:+.1f} lyap={kick['lyap_per_layer']:+.3f} "
        f"| blk0_hl={horizon[0]['max_halflife_tok']:.0f}t ({wall_p+wall_a:.0f}s)",
        flush=True,
    )
    return row


def main():
    t0 = time.perf_counter()
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round8")
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round7", "bpe1024_tags_cache.npz")
    # Build cache once on main process before spawning 4 parallel workers!
    data = build_or_load_bpe1024_with_tags(cache_path)

    models = ["v2_base_g16", "v21_rg_g16", "v21_rg_asym_881616", "v21_rg_asym_481616"]
    s_prose, s_agent = 100, 360
    results: Dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        futs = [ex.submit(_run_exp21_worker, (m, cache_path, 42, s_prose, s_agent)) for m in models]
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            results[row["model"]] = row

    ordered = {k: results[k] for k in models}
    for mname, row in ordered.items():
        rec = make_receipt_v2(
            sprint="round8_phase80_track8a_toy",
            experiment="exp21_rg_gamma_and_asym_v21",
            env="cloud_cpu_4core",
            model=mname,
            seed=42,
            params_neural=row["params"],
            train_seq_len=56,
            K_train=1,
            steps=s_prose + s_agent,
            wall_clock_s=round(row["wall_prose_s"] + row["wall_agent_s"], 1),
            tokens_per_sec_train=round((s_agent * 8 * 56) / max(1.0, row["wall_agent_s"]), 1),
            metrics={
                "val_metric_name": "regB_1x_2x_4x_nonmarkov_and_evicted_acc",
                "val_1x": row["regime_b_1x_fp32"]["all_acc"],
                "val_2x": row["regime_b_2x_fp32"]["all_acc"],
                "val_4x": row["regime_b_4x_fp32"]["all_acc"],
                "val_8x": None,
                "ood_drop_4x": round(row["regime_b_1x_fp32"]["all_acc"] - row["regime_b_4x_fp32"]["all_acc"], 4),
                "q15_metric": None,
                "w8a8_metric": None,
                "w4a4_metric": row["regime_b_4x_t5e_pt_w4"]["all_acc"],
                "regB_4x_nonmarkov_math": row["regime_b_4x_fp32"]["nonmarkov_math"],
                "regB_4x_math_v1_acc": row["regime_b_4x_fp32"]["math_v1_acc"],
                "regB_1x_evicted_escalate": row["regime_b_1x_fp32"]["evicted_escalate"],
                "regB_1x_retry_err_empty": row["regime_b_1x_fp32"]["retry_err_empty"],
                "regA_oov_1x_fp32": row["regime_a_oov_1x_fp32"]["all_acc"],
                "regA_oov_4x_fp32": row["regime_a_oov_4x_fp32"]["all_acc"],
                "regA_oov_1x_pt_w4": row["regime_a_oov_1x_t5e_pt_w4"]["all_acc"],
                "regA_oov_1x_full_pt_w4": row["regime_a_oov_1x_full_pt_w4"]["all_acc"],
                "prose_pre_fp32_bpb": row["prose_pre_fp32_bpb"],
                "prose_pre_t5e_pt_w4_bpb": row["prose_pre_t5e_pt_w4_bpb"],
            },
            physics_audit={
                "cluster_g_by_layer": row["cluster_g_by_layer"],
                "delta_state_kb": row["delta_state_kb"],
                "flops_per_tok_k": row["flops_per_tok_k"],
                "peak_s_act": row["peak_s_act"],
                "peak_kappa4": row["peak_kappa4"],
                "so3_kick": row["so3_kick"],
                "blk0_max_halflife_tok": row["gamma_horizon_by_block"][0]["max_halflife_tok"],
                "blk0_surv_at_500tok": row["gamma_horizon_by_block"][0]["surv_at_500tok"],
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp21_{mname}_s42.json"))

    summary = {
        "experiment": "exp21_rg_gamma_and_asym_v21",
        "steps_prose": s_prose,
        "steps_agent": s_agent,
        "n_train_words": len(data["train_words"]),
        "n_test_oov_words": len(data["test_words"]),
        "total_wall_s": round(time.perf_counter() - t0, 1),
        "models": ordered,
    }
    sp = os.path.join(out_dir, "exp21_summary.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Exp 21A summary -> {sp} in {summary['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
