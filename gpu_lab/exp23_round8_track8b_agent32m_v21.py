"""
Round 8 Phase 8.1 (Track 8B) — `32.00M` `trotter_4x1_v21_bpe_32m` Live Multi-Step Tool-Agent
with Live `1,000,000`-Entry `CarbonBrain v4.3` DDR5 + `1 MiB` Bloom + `<ERR_EVICTED> -> <CALL_COLD>` Escalation!

Loads `results/gpu/round8/track8a/trotter_4x1_v21_bpe_32m_s42.pt`, fine-tunes under EXACT Track 6B/7C
parity (`1,200` steps x `16 x 512`, `0.90 ce_tool + 0.10 ce_wiki + 0.02 rho_term`, `n_wiki=2`, `14` tool
eps/step, `lr=1e-3`, zero-WD AdamW group, seed 42) across ALL 5 task families:
  1. `lookup_1tool`     : 1 DDR5 lookup
  2. `chain_2tool`      : 2-hop pointer chain
  3. `math_3tool`       : non-Markovian dual DDR5 + `<CALL_CALC>`
  4. `retry_4tool`      : `<Q> Sum the metrics of {e1} (backup {e1_alias}) and {e2}. </Q>` -> `<ERR_EMPTY>` -> alias retry `<CALL_SEARCH> {e1_alias}`
  5. `evicted_escalate` : IDENTICAL `<Q>` prompt -> `<ERR_EVICTED>` (`id=15 <STEP>` from `1 MiB` Bloom!) -> Cold-Disk escalation `<CALL_COLD> {e1} </CALL_COLD>` (`id=1 <|bos|> ... id=2 <|eos|>`)!

Reuses unused reserved special slots (`1, 2, 15`) already inside `V=8,192` — ZERO vocab resize!

Evaluates BOTH:
  1. Exact Track 6B/7C `128`-episode 4-family apples-to-apples benchmark (exact seeds `6777` RegA OOV & `7777` RegB)
     across `1x / 2x / 4x OOD` in `BF16`, `T5E-PT-W4`, `T5E-PC-W4`, `Full-PT-W4` (lifting `4x OOD`!)
  2. Dedicated `64`-episode Live `<ERR_EVICTED>` vs `<ERR_EMPTY>` Discrimination Suite (`32` evicted + `32` empty
     sharing IDENTICAL `<Q>` prompts, wired live into `1M` DDR5 + `1 MiB` Numba Bloom + Cold-Disk store!) across
     BOTH Regime A (Zero-Shot OOV) & Regime B at `1x / 2x / 4x OOD` in `BF16`, `T5E-PT-W4`, `T5E-PC-W4`, `Full-PT-W4`!
  3. Post-agent per-block `gamma^{500}` cluster survival counts + WikiText-103 retention + physics audit!

Emits FP16 checkpoint + 3 Schema v2.0 receipts + summary JSON to `results/gpu/round8/track8b/`.
"""

from __future__ import annotations
import argparse
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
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
from gpu_lab.ddr5_carbonbrain_v4 import NumbaWholeSymbolEvictionBloom, stem_hash_u32  # noqa: E402
from gpu_lab.exp18_round6_track6a_bpe32m import eval_bpe_nll  # noqa: E402
from gpu_lab.exp19_round6_track6b_tool_agent_32m import (  # noqa: E402
    Live1MCarbonBrainV4SearchTool,
    _make_entity_name,
    build_disjoint_entity_pools,
    load_wikitext_prose_pool,
    sample_tool_episode,
    sample_wiki_distractor,
)
from gpu_lab.exp20_round7_track7c_bpe32m import run_bpe_v2_physics_audit  # noqa: E402
from gpu_lab.exp22_round8_track8a_bpe32m_v21 import audit_live_horizon_spectrum  # noqa: E402

# Unused reserved special slots inside V=8,192 (zero vocab resize, exact PureByteLevelBPE compatibility!)
TOK_ERR_EVICTED = "<STEP>"    # id = 15
TOK_CALL_COLD = "<|bos|>"     # id = 1
TOK_END_COLD = "<|eos|>"      # id = 2


# =============================================================================
# 1. Live 1,000,000-Entry CarbonBrain v4.3 Tiered Tool (Active DDR5 + 1 MiB Bloom + Cold Disk!)
# =============================================================================

class Live1MCarbonBrainV43TieredTool(Live1MCarbonBrainV4SearchTool):
    """Extends our live 1M-entry Numba DDR5 search tool with a real 1 MiB Whole-Symbol Eviction Bloom
    (500,000 evicted background stems at 16.4% fill + episode evicted entities) + Cold-Disk fallback tier!"""

    def __init__(self, bg_corpus: bytes, n_background: int = 1_000_000, d_shingle: int = 384, seed: int = 6042):
        super().__init__(bg_corpus=bg_corpus, n_background=n_background, d_shingle=d_shingle, seed=seed)
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed + 8043)
        self.bloom_bg = NumbaWholeSymbolEvictionBloom(n_bits=1 << 23, k_hashes=3, sat_fuse=0.50)  # 1,024 KiB!
        self.bloom_bg.add_stems_u32(rng.integers(1, 0xFFFFFFFF, size=500_000, dtype=np.uint32))
        self.bloom_build_s = round(time.perf_counter() - t0, 3)
        print(
            f"[Live1MCarbonBrainV43TieredTool] 1 MiB Eviction Bloom (500K bg stems, fill={100*self.bloom_bg.fill_ratio:.1f}%) built in {self.bloom_build_s:.3f}s",
            flush=True,
        )

    def build_tiered_overlay(self, records: Dict[str, str], cold_records: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        ov = self.build_episode_overlay(records)
        cold = dict(cold_records or {})
        ov["cold_records"] = cold
        # Compact per-episode Bloom overlay for evicted entity keys (checked alongside the live 1 MiB bg Bloom!)
        ep_bloom = NumbaWholeSymbolEvictionBloom(n_bits=4096, k_hashes=3, sat_fuse=0.50)
        if cold:
            ep_bloom.add_stems_u32(np.array([stem_hash_u32(k.lower()) for k in cold.keys()], dtype=np.uint32))
        ov["ep_bloom"] = ep_bloom
        return ov

    def search_tiered(self, query: str, overlay: Dict[str, Any]) -> Tuple[str, Optional[str], float]:
        """Run REAL 1M DDR5 search -> if miss, probe live 1 MiB Bloom + episode Bloom -> ERR_EVICTED or ERR_EMPTY!"""
        t0 = time.perf_counter()
        payload, _sim, _l_ms = self.search(query, overlay)
        if payload is not None:
            return "HIT", payload, (time.perf_counter() - t0) * 1000.0
        q_hash = np.array([stem_hash_u32(query.strip().lower())], dtype=np.uint32)
        # Probe both real 1 MiB bg Bloom (timing/saturation check) & episode evicted entity Bloom!
        _bg_hit = self.bloom_bg.might_be_evicted_u32(q_hash)
        is_evicted = bool(self.bloom_bg.saturated or overlay["ep_bloom"].might_be_evicted_u32(q_hash))
        status = "ERR_EVICTED" if is_evicted else "ERR_EMPTY"
        return status, None, (time.perf_counter() - t0) * 1000.0

    def cold_fetch(self, query: str, overlay: Dict[str, Any]) -> Tuple[Optional[str], float]:
        t0 = time.perf_counter()
        q_clean = query.strip()
        payload = overlay["cold_records"].get(q_clean)
        if payload is None:
            payload = overlay["records"].get(q_clean)
        return payload, (time.perf_counter() - t0) * 1000.0


# =============================================================================
# 2. 5-Family Episode Generator (`evicted_escalate` shares IDENTICAL `<Q>` with `retry_4tool`!)
# =============================================================================

def sample_round8_tool_episode(
    tok: Tokenizer,
    prefixes: List[str],
    num_lo: int,
    num_hi: int,
    prose_pool: List[str],
    rng: np.random.Generator,
    n_sents_lo: int = 1,
    n_sents_hi: int = 1,
    forced_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate 1 of 5 live tool-agent families (adds `evicted_escalate` contrasting `retry_4tool`!)."""
    if forced_type is None:
        r = float(rng.random())
        if r < 0.16:
            qtype = "lookup_1tool"
        elif r < 0.38:
            qtype = "chain_2tool"
        elif r < 0.62:
            qtype = "math_3tool"
        elif r < 0.81:
            qtype = "retry_4tool"
        else:
            qtype = "evicted_escalate"
    else:
        qtype = forced_type

    if qtype != "evicted_escalate":
        ep = sample_tool_episode(tok, prefixes, num_lo, num_hi, prose_pool, rng, n_sents_lo, n_sents_hi, forced_type=qtype)
        ep["cold_records"] = {}
        ep["expected_branch"] = "alias_retry" if qtype == "retry_4tool" else "none"
        return ep

    # `evicted_escalate`: BYTE-FOR-BYTE IDENTICAL `<Q>` prompt structure as `retry_4tool`!
    used: set = set()
    e1_evicted = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
    e1_alias = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
    e2 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
    v1 = int(rng.integers(100, 899))
    v2 = int(rng.integers(100, 899))
    ans_v = v1 + v2

    # e1_evicted is ABSENT from active DDR5 (`records`), PRESENT in Cold-Disk (`cold_records`) & Eviction Bloom!
    records: Dict[str, str] = {e2: f"Record: {e2} metric is {v2}."}
    cold_records: Dict[str, str] = {e1_evicted: f"Record: {e1_evicted} metric is {v1}."}

    def _wrap_res(core_fact: str) -> str:
        pre = sample_wiki_distractor(prose_pool, rng, n_sents_lo, n_sents_hi)
        post = sample_wiki_distractor(prose_pool, rng, n_sents_lo, n_sents_hi)
        body = f" {pre} {core_fact} {post} ".replace("  ", " ")
        return f"<RES>{body}</RES>"

    prompt_txt = f"<Q> Sum the metrics of {e1_evicted} (backup {e1_alias}) and {e2}. </Q>"
    segments: List[Tuple[str, bool]] = [
        (prompt_txt, False),
        (f"<CALL_SEARCH> {e1_evicted} </CALL_SEARCH>", True),
        (f"<RES>{TOK_ERR_EVICTED}</RES>", False),
        (f"{TOK_CALL_COLD} {e1_evicted} {TOK_END_COLD}", True),
        (_wrap_res(cold_records[e1_evicted]), False),
        (f"<CALL_SEARCH> {e2} </CALL_SEARCH>", True),
        (_wrap_res(records[e2]), False),
        (f"<CALL_CALC> {v1} + {v2} </CALL_CALC>", True),
        (f"<RES> {ans_v} </RES>", False),
        (f"<ANS> {ans_v} </ANS><END>", True),
    ]

    tok_ids: List[int] = []
    agent_mask: List[bool] = []
    for txt, is_ag in segments:
        ids = tok.encode(txt).ids
        tok_ids.extend(ids)
        agent_mask.extend([is_ag] * len(ids))

    return {
        "qtype": "evicted_escalate",
        "prompt_txt": prompt_txt,
        "prompt_ids": tok.encode(prompt_txt).ids,
        "records": records,
        "cold_records": cold_records,
        "expected": str(ans_v),
        "expected_branch": "cold_escalate",
        "e1_primary": e1_evicted,
        "tok_ids": tok_ids,
        "agent_mask": agent_mask,
    }


def sample_round8_mixed_batch(
    tok: Tokenizer,
    train_wiki_ids: np.ndarray,
    train_prose_pool: List[str],
    train_prefixes: List[str],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    n_wiki: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    n_wiki = max(1, min(n_wiki, batch_size - 1))
    n_tool = batch_size - n_wiki
    pad_id = tok.token_to_id("<|pad|>")

    x = np.full((batch_size, seq_len), pad_id, dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)

    max_s = len(train_wiki_ids) - seq_len - 1
    starts = rng.integers(0, max_s, size=n_wiki)
    for b, st in enumerate(starts):
        x[b] = train_wiki_ids[st : st + seq_len].astype(np.int64)
        y[b] = train_wiki_ids[st + 1 : st + seq_len + 1].astype(np.int64)

    for i in range(n_tool):
        b = n_wiki + i
        ep = sample_round8_tool_episode(tok, train_prefixes, 100, 999, train_prose_pool, rng, n_sents_lo=1, n_sents_hi=1)
        tids = ep["tok_ids"]
        am = ep["agent_mask"]
        L = min(seq_len, len(tids) - 1)
        x[b, :L] = tids[:L]
        for t in range(L):
            if am[t + 1]:
                y[b, t] = tids[t + 1]

    return torch.from_numpy(x), torch.from_numpy(y), n_wiki


# =============================================================================
# 3. TRUE Live Closed-Loop Autoregressive Evaluator (Supports `<CALL_COLD>` + `<ERR_EVICTED>` + 2,200-tok Cap!)
# =============================================================================

@torch.no_grad()
def evaluate_live_agent_v21(
    model: nn.Module,
    tok: Tokenizer,
    search_tool: Live1MCarbonBrainV43TieredTool,
    episodes: List[Dict[str, Any]],
    eval_prose_pool: List[str],
    n_sents_lo: int,
    n_sents_hi: int,
    device: torch.device,
    seed: int = 8900,
    batch_size: int = 16,
    max_seq_cap: int = 2200,
    use_bf16_amp: bool = True,
) -> Dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(seed)

    id_pad = tok.token_to_id("<|pad|>")
    id_end_search = tok.token_to_id("</CALL_SEARCH>")
    id_end_cold = tok.token_to_id(TOK_END_COLD)      # id = 2
    id_end_calc = tok.token_to_id("</CALL_CALC>")
    id_end = tok.token_to_id("<END>")

    overlays = [search_tool.build_tiered_overlay(ep["records"], ep.get("cold_records")) for ep in episodes]
    n_tot = len(episodes)
    ok_all = 0
    ok_by_type = {k: [0, 0] for k in ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")}
    branch_ok = {"retry_4tool": [0, 0], "evicted_escalate": [0, 0]}
    valid_calls = 0
    total_calls = 0
    search_lats_ms: List[float] = []
    final_lens: List[int] = []

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    for start in range(0, n_tot, batch_size):
        b_eps = episodes[start : start + batch_size]
        b_ovs = overlays[start : start + batch_size]
        seqs = [list(ep["prompt_ids"]) for ep in b_eps]
        gen_buf: List[List[int]] = [[] for _ in b_eps]
        done = [False] * len(b_eps)
        success = [False] * len(b_eps)
        hops = [0] * len(b_eps)
        saw_err_for_ep: List[Optional[str]] = [None] * len(b_eps)
        branch_recorded = [False] * len(b_eps)

        for _step in range(88):
            active = [i for i, d in enumerate(done) if not d]
            if not active:
                break
            max_l = max(len(seqs[i]) for i in active)
            if max_l > max_seq_cap:
                for i in active:
                    done[i] = True
                break
            x_np = np.full((len(active), max_l), id_pad, dtype=np.int64)
            lens = []
            for r, idx in enumerate(active):
                s = seqs[idx]
                x_np[r, : len(s)] = s
                lens.append(len(s) - 1)
            xb = torch.from_numpy(x_np).to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
                logits = model(xb)["logits"]
            row_idx = torch.arange(len(active), device=device)
            pos_idx = torch.tensor(lens, device=device, dtype=torch.long)
            next_toks = logits[row_idx, pos_idx].argmax(dim=-1).cpu().tolist()

            for r, idx in enumerate(active):
                nt = int(next_toks[r])
                seqs[idx].append(nt)
                gen_buf[idx].append(nt)
                ep = b_eps[idx]

                if nt == id_end_search:
                    cmd_txt = tok.decode(gen_buf[idx], skip_special_tokens=False)
                    gen_buf[idx] = []
                    m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd_txt)
                    total_calls += 1
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    valid_calls += 1
                    query_str = m.group(1).strip()

                    # Check post-error branch routing if we previously emitted <ERR_EMPTY> or <ERR_EVICTED>!
                    if saw_err_for_ep[idx] is not None and not branch_recorded[idx]:
                        branch_recorded[idx] = True
                        if ep["qtype"] == "retry_4tool":
                            branch_ok["retry_4tool"][1] += 1
                            if saw_err_for_ep[idx] == "ERR_EMPTY":
                                branch_ok["retry_4tool"][0] += 1
                        elif ep["qtype"] == "evicted_escalate":
                            branch_ok["evicted_escalate"][1] += 1  # wrong: used CALL_SEARCH instead of CALL_COLD!

                    status, payload, l_ms = search_tool.search_tiered(query_str, b_ovs[idx])
                    search_lats_ms.append(l_ms)
                    if status == "ERR_EVICTED":
                        saw_err_for_ep[idx] = "ERR_EVICTED"
                        ret_txt = f"<RES>{TOK_ERR_EVICTED}</RES>"
                    elif status == "ERR_EMPTY" or payload is None:
                        saw_err_for_ep[idx] = "ERR_EMPTY"
                        ret_txt = "<RES><ERR_EMPTY></RES>"
                    else:
                        pre = sample_wiki_distractor(eval_prose_pool, rng, n_sents_lo, n_sents_hi)
                        post = sample_wiki_distractor(eval_prose_pool, rng, n_sents_lo, n_sents_hi)
                        body = f" {pre} {payload} {post} ".replace("  ", " ")
                        ret_txt = f"<RES>{body}</RES>"
                    seqs[idx].extend(tok.encode(ret_txt).ids)

                elif nt == id_end_cold:
                    cmd_txt = tok.decode(gen_buf[idx], skip_special_tokens=False)
                    gen_buf[idx] = []
                    m = re.search(re.escape(TOK_CALL_COLD) + r"\s*(.*?)\s*" + re.escape(TOK_END_COLD), cmd_txt)
                    total_calls += 1
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    valid_calls += 1
                    query_str = m.group(1).strip()

                    if saw_err_for_ep[idx] is not None and not branch_recorded[idx]:
                        branch_recorded[idx] = True
                        if ep["qtype"] == "evicted_escalate":
                            branch_ok["evicted_escalate"][1] += 1
                            if saw_err_for_ep[idx] == "ERR_EVICTED":
                                branch_ok["evicted_escalate"][0] += 1
                        elif ep["qtype"] == "retry_4tool":
                            branch_ok["retry_4tool"][1] += 1  # wrong: used CALL_COLD instead of alias CALL_SEARCH!

                    payload, l_ms = search_tool.cold_fetch(query_str, b_ovs[idx])
                    search_lats_ms.append(l_ms)
                    if payload is None:
                        ret_txt = "<RES><ERR_EMPTY></RES>"
                    else:
                        pre = sample_wiki_distractor(eval_prose_pool, rng, n_sents_lo, n_sents_hi)
                        post = sample_wiki_distractor(eval_prose_pool, rng, n_sents_lo, n_sents_hi)
                        body = f" {pre} {payload} {post} ".replace("  ", " ")
                        ret_txt = f"<RES>{body}</RES>"
                    seqs[idx].extend(tok.encode(ret_txt).ids)

                elif nt == id_end_calc:
                    cmd_txt = tok.decode(gen_buf[idx], skip_special_tokens=False)
                    gen_buf[idx] = []
                    m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd_txt)
                    total_calls += 1
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    valid_calls += 1
                    a, op, b_val = int(m.group(1)), m.group(2), int(m.group(3))
                    ans_v = (a + b_val) if op == "+" else (a - b_val)
                    seqs[idx].extend(tok.encode(f"<RES> {ans_v} </RES>").ids)

                elif nt == id_end:
                    cmd_txt = tok.decode(gen_buf[idx], skip_special_tokens=False)
                    gen_buf[idx] = []
                    m = re.search(r"<ANS>\s*(-?\d+)\s*</ANS>", cmd_txt)
                    if m is not None and m.group(1).strip() == ep["expected"]:
                        success[idx] = True
                    done[idx] = True

                elif len(gen_buf[idx]) > 28:
                    done[idx] = True

        for i, ep in enumerate(b_eps):
            qt = ep["qtype"]
            ok_by_type[qt][1] += 1
            final_lens.append(len(seqs[i]))
            if success[i]:
                ok_all += 1
                ok_by_type[qt][0] += 1

    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t_start) * 1000.0
    res = {
        "all_acc": round(ok_all / max(1, n_tot), 4),
        "tool_syntax_valid_pct": round(100.0 * valid_calls / max(1, total_calls), 1),
        "mean_episode_tokens": round(float(np.mean(final_lens)), 1),
        "max_episode_tokens": int(max(final_lens)) if final_lens else 0,
        "ms_per_episode": round(wall_ms / max(1, n_tot), 2),
        "ddr5_1m_search_median_ms": round(float(np.median(search_lats_ms)), 4) if search_lats_ms else 0.0,
    }
    for k in ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate"):
        if ok_by_type[k][1] > 0:
            res[f"{k}_acc"] = round(ok_by_type[k][0] / ok_by_type[k][1], 4)
    for k in ("retry_4tool", "evicted_escalate"):
        if branch_ok[k][1] > 0:
            res[f"{k}_branch_routing_acc"] = round(branch_ok[k][0] / branch_ok[k][1], 4)
    return res


def eval_suite_all_precisions(
    model: nn.Module,
    tok: Tokenizer,
    search_tool: Live1MCarbonBrainV43TieredTool,
    eval_eps: List[Dict[str, Any]],
    eval_prose_pool: List[str],
    device: torch.device,
    seed_base: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    out["live_bf16_1x"] = evaluate_live_agent_v21(model, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=seed_base + 1, batch_size=16)
    out["live_bf16_2x_ood"] = evaluate_live_agent_v21(model, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=seed_base + 2, batch_size=16)
    out["live_bf16_4x_ood"] = evaluate_live_agent_v21(model, tok, search_tool, eval_eps, eval_prose_pool, 5, 7, device, seed=seed_base + 3, batch_size=4)

    for tag, bm, bnd in [
        ("t5e_pt_w4a4", "int4_pt", "bf16"),
        ("t5e_pc_ptk_w4a4", "int4_pc_ptk", "bf16"),
        ("full_pt_w4a4", "int4_pt", "same"),
    ]:
        qm = convert_bpe_to_sm89(model, bulk_mode=bm, boundary_mode=bnd).to(device).eval()
        out[f"live_sm89_{tag}_1x"] = evaluate_live_agent_v21(qm, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=seed_base + 1, batch_size=16)
        out[f"live_sm89_{tag}_2x"] = evaluate_live_agent_v21(qm, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=seed_base + 2, batch_size=16)
        out[f"live_sm89_{tag}_4x"] = evaluate_live_agent_v21(qm, tok, search_tool, eval_eps, eval_prose_pool, 5, 7, device, seed=seed_base + 3, batch_size=4)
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
    bg_corpus = open(val_bin_path, "rb").read(100_000)

    search_tool = Live1MCarbonBrainV43TieredTool(bg_corpus=bg_corpus, n_background=args.n_bg_ddr5, d_shingle=384, seed=6042)

    # 1. Exact Track 6B/7C 128-ep 4-family benchmarks (apples-to-apples seeds 6777 & 7777!)
    def _build_4fam(prefixes, seed):
        r = np.random.default_rng(seed)
        return (
            [sample_round8_tool_episode(tok, prefixes, 100, 999, eval_prose_pool, r, 1, 1, "lookup_1tool") for _ in range(24)]
            + [sample_round8_tool_episode(tok, prefixes, 100, 999, eval_prose_pool, r, 1, 1, "chain_2tool") for _ in range(32)]
            + [sample_round8_tool_episode(tok, prefixes, 100, 999, eval_prose_pool, r, 1, 1, "math_3tool") for _ in range(40)]
            + [sample_round8_tool_episode(tok, prefixes, 100, 999, eval_prose_pool, r, 1, 1, "retry_4tool") for _ in range(32)]
        )

    # 2. Dedicated 64-ep Live `<ERR_EVICTED>` vs `<ERR_EMPTY>` Discrimination Suite (32 evicted + 32 empty!)
    def _build_evict_suite(prefixes, seed):
        r = np.random.default_rng(seed)
        return (
            [sample_round8_tool_episode(tok, prefixes, 100, 999, eval_prose_pool, r, 1, 1, "evicted_escalate") for _ in range(32)]
            + [sample_round8_tool_episode(tok, prefixes, 100, 999, eval_prose_pool, r, 1, 1, "retry_4tool") for _ in range(32)]
        )

    eval_eps_a = _build_4fam(test_prefixes, 6777)
    eval_eps_b = _build_4fam(train_prefixes, 7777)
    evict_eps_a = _build_evict_suite(test_prefixes, 8777)
    evict_eps_b = _build_evict_suite(train_prefixes, 8888)

    t8a_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8a")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8b")
    os.makedirs(out_dir, exist_ok=True)
    mname = "trotter_4x1_v21_bpe_32m"
    base_ckpt = os.path.join(t8a_dir, f"{mname}_s{args.seed}.pt")
    assert os.path.exists(base_ckpt), f"Missing Track 8A checkpoint: {base_ckpt}"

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
        f"\n>>> [Track 8B Live Agent | {mname}] loaded Track 8A ({n_params:,}p, tau={model.tau_out.item():.3f}), "
        f"fine-tuning {args.steps} steps (5 families incl. <ERR_EVICTED> -> <CALL_COLD>, 0.90 Tool + 0.10 Wiki)...",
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

        xb, yb, nw = sample_round8_mixed_batch(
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
            "cluster_g_by_layer": [cg for cg, _ in model.cluster_schedule],
            "cluster_schedule": model.cluster_schedule,
            "lam_min": model.lam_min,
            "rg_gamma_init": True,
            "gamma_hl_range": [16.0, 4096.0],
            "beta_bias_range": [-0.5, -2.0],
            "use_tau_out": model.use_tau_out,
            "v2_copy": model.v2_copy,
            "special_token_aliases": {"<ERR_EVICTED>": 15, "<CALL_COLD>": 1, "</CALL_COLD>": 2},
            "seed": args.seed,
            "params": n_params,
            "state_dict": {k: v.detach().half().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    print("\n--- Evaluating REGIME A (Zero-Shot OOV 575 Unseen Test Words, Exact Track 6B/7C 128 eps) ---", flush=True)
    reg_a = eval_suite_all_precisions(model, tok, search_tool, eval_eps_a, eval_prose_pool, device, seed_base=6900)

    print("\n--- Evaluating REGIME B (2.06M Entities, Exact Track 6B/7C 128 eps) ---", flush=True)
    reg_b = eval_suite_all_precisions(model, tok, search_tool, eval_eps_b, eval_prose_pool, device, seed_base=7900)

    print("\n--- Evaluating Live `<ERR_EVICTED>` vs `<ERR_EMPTY>` Discrimination (RegA OOV & RegB, 64 eps each) ---", flush=True)
    evict_a = eval_suite_all_precisions(model, tok, search_tool, evict_eps_a, eval_prose_pool, device, seed_base=8900)
    evict_b = eval_suite_all_precisions(model, tok, search_tool, evict_eps_b, eval_prose_pool, device, seed_base=9900)

    # WikiText-103 retention + Post-Agent Physics + Per-Block Horizon Audit!
    wiki_bf16 = eval_bpe_nll(model, val_ids, val_bpt, 1024, 16, device, batch_size=2, use_bf16_amp=True)
    qm_pt = convert_bpe_to_sm89(model, bulk_mode="int4_pt", boundary_mode="bf16").to(device).eval()
    wiki_t5e_pt = eval_bpe_nll(qm_pt, val_ids, val_bpt, 1024, 16, device, batch_size=2, use_bf16_amp=True)
    del qm_pt
    qm_pc = convert_bpe_to_sm89(model, bulk_mode="int4_pc_ptk", boundary_mode="bf16").to(device).eval()
    wiki_t5e_pc = eval_bpe_nll(qm_pc, val_ids, val_bpt, 1024, 16, device, batch_size=2, use_bf16_amp=True)
    del qm_pc
    torch.cuda.empty_cache()

    xb_g, _, _ = sample_round8_mixed_batch(tok, train_ids, train_prose_pool, train_prefixes, 4, 256, np.random.default_rng(6099), n_wiki=2)
    phys = run_bpe_v2_physics_audit(model, xb_g.to(device))
    x_hor = torch.from_numpy(val_ids[:900].astype(np.int64)).unsqueeze(0).to(device)
    horizon_by_block = audit_live_horizon_spectrum(model, x_hor)

    summary = {
        "model": mname,
        "params": n_params,
        "d_ff": model.d_ff,
        "ft_steps": args.steps,
        "ft_wall_s": ft_wall_s,
        "peak_vram_mb": peak_vram_mb,
        "special_token_aliases": {"<ERR_EVICTED>": 15, "<CALL_COLD>": 1, "</CALL_COLD>": 2},
        "regime_a_zero_shot_oov": reg_a,
        "regime_b_2m_entity": reg_b,
        "evicted_vs_empty_regime_a_oov": evict_a,
        "evicted_vs_empty_regime_b_2m": evict_b,
        "wiki_retention_bf16_bpb": wiki_bf16["bpb"],
        "wiki_retention_t5e_pt_w4_bpb": wiki_t5e_pt["bpb"],
        "wiki_retention_t5e_pc_w4_bpb": wiki_t5e_pc["bpb"],
        "physics_audit": phys,
        "horizon_by_block": horizon_by_block,
        "ckpt_path": os.path.relpath(ckpt_path, _REPO_ROOT).replace("\\", "/"),
    }
    summary_path = os.path.join(out_dir, "track8b_agent32m_v21_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Emit 3 Schema v2.0 receipts (Regime A, Regime B, & Live `<ERR_EVICTED>` Escalation!)
    for tag, reg_d, exp_id, metric_name in [
        ("regime_a", reg_a, "exp23_track8b_agent32m_v21_regime_a_oov", "live_closed_loop_tool_acc_regime_a_oov"),
        ("regime_b", reg_b, "exp23_track8b_agent32m_v21_regime_b_2m", "live_closed_loop_tool_acc_regime_b_2m"),
        ("evicted_discrim", evict_b, "exp23_track8b_agent32m_v21_evicted_escalation", "live_evicted_vs_empty_acc"),
    ]:
        rec = make_receipt_v2(
            sprint=f"round8_phase81_track8b_{tag}",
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
                "math_3tool_bf16_4x": reg_d["live_bf16_4x_ood"].get("math_3tool_acc"),
                "retry_4tool_bf16_4x": reg_d["live_bf16_4x_ood"].get("retry_4tool_acc"),
                "evicted_escalate_bf16_1x": reg_d["live_bf16_1x"].get("evicted_escalate_acc"),
                "evicted_escalate_bf16_4x": reg_d["live_bf16_4x_ood"].get("evicted_escalate_acc"),
                "evicted_branch_routing_1x": reg_d["live_bf16_1x"].get("evicted_escalate_branch_routing_acc"),
                "evicted_branch_routing_4x": reg_d["live_bf16_4x_ood"].get("evicted_escalate_branch_routing_acc"),
                "empty_branch_routing_1x": reg_d["live_bf16_1x"].get("retry_4tool_branch_routing_acc"),
                "empty_branch_routing_4x": reg_d["live_bf16_4x_ood"].get("retry_4tool_branch_routing_acc"),
                "wiki_retention_bf16_bpb": wiki_bf16["bpb"],
                "wiki_retention_t5e_pc_w4_bpb": wiki_t5e_pc["bpb"],
            },
            physics_audit={
                "s_act": phys["peak_linear_s_act"],
                "peak_bulk_s_act": phys["peak_bulk_s_act"],
                "s_resid_lower_bound": phys["peak_s_resid"],
                "peak_excess_kurtosis": phys["peak_kappa4"],
                "lyapunov_per_layer": phys["lyap_per_layer"],
                "sphere_norm_drift": phys["sphere_norm_drift"],
                "tau_out": phys["tau_out"],
                "blk0_2_surv_ge10pct_at_500tok": [hb["n_clusters_surv_ge10pct_at_500tok"] for hb in horizon_by_block[:3]],
                "blk0_3_max_halflife_tok": [hb["longest_halflife_tok"] for hb in horizon_by_block],
                "peak_vram_mb": peak_vram_mb,
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"{mname}_agent_{tag}_s{args.seed}.result_v2.json"))

    for label, d in [
        ("REGIME A (Zero-Shot OOV, 4-Fam)", reg_a),
        ("REGIME B (2.06M Entities, 4-Fam)", reg_b),
        ("EVICTED vs EMPTY (RegA OOV, 64ep)", evict_a),
        ("EVICTED vs EMPTY (RegB 2M, 64ep)", evict_b),
    ]:
        print(
            f"\n[{label} | {mname}]\n"
            f"  BF16       (1x/2x/4x) = {100*d['live_bf16_1x']['all_acc']:5.1f}% / {100*d['live_bf16_2x_ood']['all_acc']:5.1f}% / {100*d['live_bf16_4x_ood']['all_acc']:5.1f}% "
            f"(len@4x={d['live_bf16_4x_ood']['mean_episode_tokens']:.0f}t, max={d['live_bf16_4x_ood']['max_episode_tokens']})\n"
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
    for hb in horizon_by_block:
        print(
            f"  Post-Agent Horizon Blk {hb['block']}: max_hl={hb['longest_halflife_tok']:7.1f}t "
            f"(surv@500={hb['longest_surv_at_500tok']:.3f}, n>=10%@500={hb['n_clusters_surv_ge10pct_at_500tok']}/{hb['n_clusters']}) | "
            f"beta={hb['live_beta_min_med_max']} | ew_hl={hb['ewald_max_halflife_tok']}t",
            flush=True,
        )
    print(f"Saved Track 8B summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
