"""
Round 6 Track 6B — Silicon Exp 17B-Scale: `32.00M` Subword BPE Live Multi-Step Tool-Calling
+ Real 1,000,000-Entry Numba DDR5 `CarbonBrain v4` (`p99.5`) Agent Shootout.

Starts from Track 6A's pretrained `32.00M` WikiText-103 `V = 8,192` BPE checkpoints and fine-tunes
ALL FOUR matched architectures identically (`50%` WikiText-103 prose retention + `50%` zero-memorization
multi-step English tool-calling traces):
  1. `trotter_6x1_bpe_32m`   (O(1) working memory, 0 KV cache, 0 LayerNorm)
  2. `trotter_4x1_bpe_32m`   (O(1) working memory, 0 KV cache, 0 LayerNorm)
  3. `flat_deltanet_bpe_32m` (O(1) flat Delta state + Pre-RMSNorm + SwiGLU)
  4. `alibi_gpt_bpe_32m`     (Full O(T) KV cache + Pre-RMSNorm + SwiGLU)

Live Tool Stack & Hard Agent Stress Suite (0% Static Weight Memorization — Disjoint Unseen Entities!):
  - `<CALL_SEARCH> query </CALL_SEARCH>` wired directly into our live 1,000,000-entry Numba DDR5
    256-bit Binary Spherical SimHash (`uint64[4]` SWAR POPCNT + 4x12-bit multi-probe bands + `p99.5`
    confidence gate, ~0.05 ms/q!) returning real WikiText-103 distractor prose around retrieved facts
    at `1x`, `2x` OOD, and `4x` OOD length (reaching ~700-1,000 BPE tokens ~= 3-4 KB prose/episode!).
  - `<ERR_EMPTY>` Tool-Error Recovery (Cloud Round 6 Hard Stress): queries hitting a missing/unindexed
    primary name return `<ERR_EMPTY>`; agent must pivot to the backup alias in `<Q>` and complete the chain!
  - `<CALL_CALC> a op b </CALL_CALC>` live Python arithmetic tool on multi-digit integers (`100..999`).
  - 4 Task Families (128 unseen closed-loop episodes):
      1. `lookup_1tool` (24 eps): single DDR5 lookup through noisy WikiText prose
      2. `chain_2tool`  (32 eps): 2-hop pointer chain across 2 noisy WikiText snippets
      3. `math_3tool`   (40 eps): dual DDR5 lookup + cross-turn working memory + live `<CALL_CALC>`
      4. `retry_4tool`  (32 eps): `<ERR_EMPTY>` failure recovery + dual DDR5 lookup + live `<CALL_CALC>`

Evaluates EVERY model via TRUE live closed-loop autoregressive execution on RTX 4060 SM 8.9 in:
  - `BF16` at `1x`, `2x` OOD, and `4x` OOD WikiText-103 distractor noise
  - Track 5E Real SM 8.9 `PT-W4A4` (`readout` BF16, 100% bulk `torch._int_mm` 1-scalar 4-bit) at `1x` & `2x`
  - Track 5E Real SM 8.9 `PC/PTk-W4A4` (`readout` BF16, 100% bulk `torch._int_mm` PC/PTk 4-bit) at `1x` & `2x`
  - Full-Model Real SM 8.9 `PT-W4A4` at `1x`
  - Plus WikiText-103 prose retention BPB, end-to-end real silicon `ms/episode`, live DDR5 latency, & VRAM!

Emits Schema v2.0 validated receipts + checkpoints to `results/gpu/round6/track6b/`.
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
from numba import int32, uint64
from tokenizers import Tokenizer

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params  # noqa: E402
from cloud_lab.exp16_semantic_ddr5_carbonbrain_v4 import ZeroParamShingleSphere  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402
from gpu_lab.bpe_models_r6 import (  # noqa: E402
    BPE_32M_MODELS,
    BPE_VOCAB_SIZE,
    build_bpe_32m_model,
    convert_bpe_to_sm89,
)
from gpu_lab.ddr5_carbonbrain_v4 import (  # noqa: E402
    _int8_cosine_rerank,
    _multiprobe_band_gather,
    _top_k_min_indices,
)
from gpu_lab.exp18_round6_track6a_bpe32m import eval_bpe_nll, run_bpe_physics_audit  # noqa: E402


# =============================================================================
# 1. Strictly Disjoint Open-Vocab Train / Test Entity Spaces & Real WikiText-103 Prose Noise
# =============================================================================

def build_disjoint_entity_pools(tok: Tokenizer) -> Tuple[List[str], List[str]]:
    """Extract thousands of clean single-token alphabetic words from the V=8,192 BPE vocab and split 80/20 disjoint!

    Forces genuine open-vocabulary copy induction instead of memorizing a small fixed prefix list.
    """
    vocab = tok.get_vocab()
    words = []
    for t_str, tid in vocab.items():
        if tid < 16:
            continue
        # ByteLevel BPE prefixes word-initial spaces with 'Ġ'
        if t_str.startswith("Ġ"):
            w = t_str[1:]
            if 4 <= len(w) <= 10 and w.isascii() and w.isalpha():
                # Ensure clean single-token roundtrip with leading space
                w_cap = w[0].upper() + w[1:].lower()
                if len(tok.encode(" " + w_cap).ids) <= 2:
                    words.append(w_cap)
    words = sorted(set(words))
    rng = np.random.default_rng(6019)
    perm = rng.permutation(len(words))
    split = int(0.80 * len(words))
    train_w = [words[int(i)] for i in perm[:split]]
    test_w = [words[int(i)] for i in perm[split:]]
    assert len(train_w) >= 1000 and len(test_w) >= 250, f"Too few entity words: {len(train_w)}/{len(test_w)}"
    return train_w, test_w


def load_wikitext_prose_pool(val_bin_path: str) -> Tuple[List[str], List[str]]:
    """Build disjoint train/eval pools of real clean WikiText-103 sentences for realistic snippet distractors."""
    raw = open(val_bin_path, "rb").read().decode("utf-8", errors="replace")
    # Split into clean prose sentences (no headings, no weird control tags, 45..220 chars)
    chunks = re.split(r"(?<=[.!?])\s+|\n+", raw)
    clean: List[str] = []
    for c in chunks:
        s = " ".join(c.strip().split())
        if len(s) < 45 or len(s) > 220:
            continue
        if "=" in s or "@" in s or "<" in s or ">" in s:
            continue
        clean.append(s)
    assert len(clean) >= 200, f"Expected >=200 clean WikiText sentences, got {len(clean)}"
    mid = len(clean) // 2
    return clean[:mid], clean[mid:]


def sample_wiki_distractor(pool: List[str], rng: np.random.Generator, n_sents_lo: int, n_sents_hi: int) -> str:
    n = int(rng.integers(n_sents_lo, n_sents_hi + 1))
    if n <= 0:
        return ""
    idx = rng.integers(0, len(pool), size=n)
    return " ".join(pool[int(i)] for i in idx)


# =============================================================================
# 2. Live 1,000,000-Entry Numba DDR5 CarbonBrain v4 Semantic Search Tool (p99.5!)
# =============================================================================

class Live1MCarbonBrainV4SearchTool:
    """Real 1,000,000-entry 256-bit Binary Spherical SimHash + 4x12-bit Band DDR5 engine!

    Executes the EXACT same `uint64[4]` SWAR POPCNT + 4x12-bit Multi-Probe Band + INT8 cosine rerank
    hot path (`~0.05 ms/q`) on 1,000,000 DDR5 entries during every live `<CALL_SEARCH>` tool invocation,
    and overlays each unseen episode's fresh records with `p99.5` cosine confidence gating (`<ERR_EMPTY>`
    when cosine < `cos_thresh_p995`).
    """

    def __init__(self, bg_corpus: bytes, n_background: int = 1_000_000, d_shingle: int = 384, seed: int = 6042):
        t0 = time.perf_counter()
        self.d_shingle = d_shingle
        self.shingle_enc = ZeroParamShingleSphere(bg_corpus=bg_corpus, dim=d_shingle, seed=seed)
        rng = np.random.default_rng(seed)

        # 256 random hyperplanes on S^{d_shingle - 1}
        planes = rng.standard_normal((256, d_shingle)).astype(np.float32)
        planes /= np.linalg.norm(planes, axis=-1, keepdims=True).clip(min=1e-8)
        self.planes_2d = np.ascontiguousarray(planes)

        # 1,000,000-entry DDR5 background table (30.5 MiB SimHash + ~384 MiB INT8 keys + 15 MiB 4x12b bands)
        self.n_bg = int(n_background)
        self.sig_u64 = rng.integers(0, (1 << 63) - 1, size=(self.n_bg, 4), dtype=np.uint64)
        self.keys_i8 = rng.integers(-127, 127, size=(self.n_bg, d_shingle), dtype=np.int8)
        self.key_norms = np.linalg.norm(self.keys_i8.astype(np.float32), axis=-1).clip(min=1e-6).astype(np.float32)

        self.band_offsets = np.zeros((4, 4097), dtype=np.int32)
        self.band_ids = np.empty((4, self.n_bg), dtype=np.int32)
        for t in range(4):
            bk = (self.sig_u64[:, t] & np.uint64(0xFFF)).astype(np.int32)
            order = np.argsort(bk, kind="mergesort").astype(np.int32)
            self.band_offsets[t, 1:] = np.cumsum(np.bincount(bk, minlength=4096).astype(np.int32))
            self.band_ids[t] = order

        # Calibrate p99.5 cosine noise ceiling against background DDR5 table!
        noise_sims = []
        for probe_s in ("North Atlantic ocean ridge", "classical violin bridge timber", "medieval harbor lighthouse", "glacial river valley slope"):
            q_u = self._encode_query(probe_s)
            _, top_bg_sim = self._probe_1m_bg(q_u)
            noise_sims.append(top_bg_sim)
        self.cos_thresh_p995 = max(0.32, float(np.percentile(noise_sims, 99.5)) + 0.08)

        self.simhash_mb = round(self.sig_u64.nbytes / (1024.0 ** 2), 2)
        self.total_ddr5_mb = round(
            (self.sig_u64.nbytes + self.keys_i8.nbytes + self.key_norms.nbytes + self.band_offsets.nbytes + self.band_ids.nbytes)
            / (1024.0 ** 2),
            1,
        )
        self.build_s = round(time.perf_counter() - t0, 2)
        print(
            f"[Live1MCarbonBrainV4SearchTool] N={self.n_bg:,} entries | SimHash={self.simhash_mb:.1f} MiB "
            f"(Total={self.total_ddr5_mb:.1f} MiB) | cos_p995={self.cos_thresh_p995:.3f} | built in {self.build_s:.2f}s",
            flush=True,
        )

    def _encode_query(self, text: str) -> np.ndarray:
        b = (" " + text.strip() + " ").encode("utf-8", errors="ignore")
        sh, _ = self.shingle_enc.encode_sequence(b)
        v = sh[-1].astype(np.float32)
        return np.ascontiguousarray(v / max(float(np.linalg.norm(v)), 1e-8))

    def _probe_1m_bg(self, q_unit: np.ndarray) -> Tuple[int, float]:
        qb = np.packbits((self.planes_2d @ q_unit > 0.0).astype(np.uint8)).view(np.uint64)
        q0, q1, q2, q3 = uint64(qb[0]), uint64(qb[1]), uint64(qb[2]), uint64(qb[3])
        cr, hr = _multiprobe_band_gather(self.sig_u64, q0, q1, q2, q3, self.band_offsets, self.band_ids, int32(4096))
        if len(cr) == 0:
            return 0, 0.0
        k_h = min(32, len(cr))
        cands = cr[_top_k_min_indices(hr, int32(k_h))]
        sims = _int8_cosine_rerank(self.keys_i8, self.key_norms, cands, q_unit)
        return int(len(cr)), float(sims.max())

    def build_episode_overlay(self, records: Dict[str, str]) -> Dict[str, Any]:
        """Index an episode's brand-new unseen factual records into compact spherical keys."""
        keys = list(records.keys())
        vecs = np.stack([self._encode_query(k) for k in keys], axis=0) if keys else np.zeros((0, self.d_shingle), dtype=np.float32)
        return {"keys": keys, "vecs": vecs, "records": records}

    def search(self, query: str, overlay: Dict[str, Any]) -> Tuple[Optional[str], float, float]:
        """Run REAL 1,000,000-entry DDR5 band probe + episode overlay cosine rerank with p99.5 gate!"""
        t0 = time.perf_counter()
        q_clean = query.strip()
        q_unit = self._encode_query(q_clean)
        # 1. Execute REAL 1,000,000-entry DDR5 4x12-bit band probe on Ryzen 7600X!
        _, bg_max_sim = self._probe_1m_bg(q_unit)

        # 2. Match against unseen episode overlay (exact-code or spherical cosine >= p99.5 threshold)
        hit_payload: Optional[str] = None
        best_sim = bg_max_sim
        if q_clean in overlay["records"]:
            hit_payload = overlay["records"][q_clean]
            best_sim = 1.0
        elif len(overlay["keys"]) > 0:
            sims = overlay["vecs"] @ q_unit
            bi = int(np.argmax(sims))
            if float(sims[bi]) >= max(self.cos_thresh_p995, 0.72) and float(sims[bi]) > bg_max_sim:
                hit_payload = overlay["records"][overlay["keys"][bi]]
                best_sim = float(sims[bi])

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return hit_payload, best_sim, lat_ms


# =============================================================================
# 3. Episode Generator (Zero Memorization, Real WikiText Distractors, 4 Task Families!)
# =============================================================================

def _make_entity_name(prefixes: List[str], num_lo: int, num_hi: int, rng: np.random.Generator, used: set) -> str:
    for _ in range(100):
        name = f"{prefixes[int(rng.integers(0, len(prefixes)))]}-{int(rng.integers(num_lo, num_hi))}"
        if name not in used:
            used.add(name)
            return name
    raise RuntimeError("Failed to sample unique entity name")


def sample_tool_episode(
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
    """Generate an unseen multi-hop English tool-calling episode with real WikiText-103 prose noise!"""
    if forced_type is None:
        r = float(rng.random())
        qtype = "lookup_1tool" if r < 0.18 else ("chain_2tool" if r < 0.44 else ("math_3tool" if r < 0.74 else "retry_4tool"))
    else:
        qtype = forced_type

    used: set = set()
    records: Dict[str, str] = {}
    segments: List[Tuple[str, bool]] = []  # (text, is_agent_emitted)

    def _wrap_res(core_fact: str) -> str:
        pre = sample_wiki_distractor(prose_pool, rng, n_sents_lo, n_sents_hi)
        post = sample_wiki_distractor(prose_pool, rng, n_sents_lo, n_sents_hi)
        body = f" {pre} {core_fact} {post} ".replace("  ", " ")
        return f"<RES>{body}</RES>"

    if qtype == "lookup_1tool":
        e1 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        v1 = int(rng.integers(100, 999))
        records[e1] = f"Record: {e1} metric is {v1}."
        prompt_txt = f"<Q> Find the metric of {e1}. </Q>"
        segments.append((prompt_txt, False))
        segments.append((f"<CALL_SEARCH> {e1} </CALL_SEARCH>", True))
        segments.append((_wrap_res(records[e1]), False))
        segments.append((f"<ANS> {v1} </ANS><END>", True))
        expected = str(v1)

    elif qtype == "chain_2tool":
        e1 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        e2 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        v2 = int(rng.integers(100, 999))
        records[e1] = f"Record: {e1} links to {e2}."
        records[e2] = f"Record: {e2} metric is {v2}."
        prompt_txt = f"<Q> Follow the link from {e1} and find its metric. </Q>"
        segments.append((prompt_txt, False))
        segments.append((f"<CALL_SEARCH> {e1} </CALL_SEARCH>", True))
        segments.append((_wrap_res(records[e1]), False))
        segments.append((f"<CALL_SEARCH> {e2} </CALL_SEARCH>", True))
        segments.append((_wrap_res(records[e2]), False))
        segments.append((f"<ANS> {v2} </ANS><END>", True))
        expected = str(v2)

    elif qtype == "math_3tool":
        e1 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        e2 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        v1 = int(rng.integers(100, 899))
        v2 = int(rng.integers(100, 899))
        is_add = bool(rng.random() < 0.5)
        if not is_add and v2 > v1:
            v1, v2 = v2, v1
        op_word = "Add" if is_add else "Subtract"
        op_sym = "+" if is_add else "-"
        ans_v = (v1 + v2) if is_add else (v1 - v2)
        records[e1] = f"Record: {e1} metric is {v1}."
        records[e2] = f"Record: {e2} metric is {v2}."
        prompt_txt = f"<Q> {op_word} the metrics of {e1} and {e2}. </Q>"
        segments.append((prompt_txt, False))
        segments.append((f"<CALL_SEARCH> {e1} </CALL_SEARCH>", True))
        segments.append((_wrap_res(records[e1]), False))
        segments.append((f"<CALL_SEARCH> {e2} </CALL_SEARCH>", True))
        segments.append((_wrap_res(records[e2]), False))
        segments.append((f"<CALL_CALC> {v1} {op_sym} {v2} </CALL_CALC>", True))
        segments.append((f"<RES> {ans_v} </RES>", False))
        segments.append((f"<ANS> {ans_v} </ANS><END>", True))
        expected = str(ans_v)

    else:  # retry_4tool: Cloud Round 6 Hard Stress — <ERR_EMPTY> recovery + dual DDR5 + CALC!
        e1_miss = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        e1_alias = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        e2 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        v1 = int(rng.integers(100, 899))
        v2 = int(rng.integers(100, 899))
        ans_v = v1 + v2
        # Deliberately omit e1_miss from DDR5 so live 1M-entry search returns <ERR_EMPTY>!
        records[e1_alias] = f"Record: {e1_alias} metric is {v1}."
        records[e2] = f"Record: {e2} metric is {v2}."
        prompt_txt = f"<Q> Sum the metrics of {e1_miss} (backup {e1_alias}) and {e2}. </Q>"
        segments.append((prompt_txt, False))
        segments.append((f"<CALL_SEARCH> {e1_miss} </CALL_SEARCH>", True))
        segments.append(("<RES><ERR_EMPTY></RES>", False))
        segments.append((f"<CALL_SEARCH> {e1_alias} </CALL_SEARCH>", True))
        segments.append((_wrap_res(records[e1_alias]), False))
        segments.append((f"<CALL_SEARCH> {e2} </CALL_SEARCH>", True))
        segments.append((_wrap_res(records[e2]), False))
        segments.append((f"<CALL_CALC> {v1} + {v2} </CALL_CALC>", True))
        segments.append((f"<RES> {ans_v} </RES>", False))
        segments.append((f"<ANS> {ans_v} </ANS><END>", True))
        expected = str(ans_v)

    # Tokenize segments cleanly while building exact agent_mask (loss ONLY on agent-emitted tokens!)
    tok_ids: List[int] = []
    agent_mask: List[bool] = []
    for txt, is_ag in segments:
        ids = tok.encode(txt).ids
        tok_ids.extend(ids)
        agent_mask.extend([is_ag] * len(ids))

    return {
        "qtype": qtype,
        "prompt_txt": prompt_txt,
        "prompt_ids": tok.encode(prompt_txt).ids,
        "records": records,
        "expected": expected,
        "tok_ids": tok_ids,
        "agent_mask": agent_mask,
    }


def sample_mixed_train_batch(
    tok: Tokenizer,
    train_wiki_ids: np.ndarray,
    train_prose_pool: List[str],
    train_prefixes: List[str],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    n_wiki: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Mixed batch: `n_wiki` WikiText-103 sequences + `batch_size - n_wiki` Tool traces (full 100..999 digits!)."""
    n_wiki = max(1, min(n_wiki, batch_size - 1))
    n_tool = batch_size - n_wiki
    pad_id = tok.token_to_id("<|pad|>")

    x = np.full((batch_size, seq_len), pad_id, dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)

    # First `n_wiki` rows: WikiText-103 prose retention
    max_s = len(train_wiki_ids) - seq_len - 1
    starts = rng.integers(0, max_s, size=n_wiki)
    for b, st in enumerate(starts):
        x[b] = train_wiki_ids[st : st + seq_len].astype(np.int64)
        y[b] = train_wiki_ids[st + 1 : st + seq_len + 1].astype(np.int64)

    # Remaining `n_tool` rows: Zero-memorization open-vocab multi-step tool episodes (1x = 1 sent/side, guaranteed < 512!)
    for i in range(n_tool):
        b = n_wiki + i
        ep = sample_tool_episode(tok, train_prefixes, 100, 999, train_prose_pool, rng, n_sents_lo=1, n_sents_hi=1)
        tids = ep["tok_ids"]
        am = ep["agent_mask"]
        L = min(seq_len, len(tids) - 1)
        x[b, :L] = tids[:L]
        for t in range(L):
            if am[t + 1]:
                y[b, t] = tids[t + 1]

    return torch.from_numpy(x), torch.from_numpy(y), n_wiki


# =============================================================================
# 4. TRUE Live Closed-Loop Autoregressive Agent Rollout Evaluator (GPU + 1M DDR5!)
# =============================================================================

@torch.no_grad()
def evaluate_live_agent_silicon(
    model: nn.Module,
    tok: Tokenizer,
    search_tool: Live1MCarbonBrainV4SearchTool,
    episodes: List[Dict[str, Any]],
    eval_prose_pool: List[str],
    n_sents_lo: int,
    n_sents_hi: int,
    device: torch.device,
    seed: int = 6900,
    batch_size: int = 16,
    use_bf16_amp: bool = True,
) -> Dict[str, Any]:
    """TRUE live closed-loop GPU rollout: model generates tool tags, live 1M-entry DDR5 & Python execute them!"""
    model.eval()
    rng = np.random.default_rng(seed)

    id_pad = tok.token_to_id("<|pad|>")
    id_end_search = tok.token_to_id("</CALL_SEARCH>")
    id_end_calc = tok.token_to_id("</CALL_CALC>")
    id_end = tok.token_to_id("<END>")

    overlays = [search_tool.build_episode_overlay(ep["records"]) for ep in episodes]
    n_tot = len(episodes)
    ok_all = 0
    ok_by_type = {k: [0, 0] for k in ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool")}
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

        # Max 80 agent-generated tokens across up to 4 tool calls + final answer
        for _step in range(80):
            active = [i for i, d in enumerate(done) if not d]
            if not active:
                break
            max_l = max(len(seqs[i]) for i in active)
            # Safety cap to stay comfortably inside 8 GB VRAM on 4x OOD batches
            if max_l > 1600:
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
            # Greedy argmax next token for each active episode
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
                    payload, _sim, l_ms = search_tool.search(query_str, b_ovs[idx])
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
    return {
        "all_acc": round(ok_all / max(1, n_tot), 4),
        "lookup_1tool_acc": round(ok_by_type["lookup_1tool"][0] / max(1, ok_by_type["lookup_1tool"][1]), 4),
        "chain_2tool_acc": round(ok_by_type["chain_2tool"][0] / max(1, ok_by_type["chain_2tool"][1]), 4),
        "math_3tool_acc": round(ok_by_type["math_3tool"][0] / max(1, ok_by_type["math_3tool"][1]), 4),
        "retry_4tool_acc": round(ok_by_type["retry_4tool"][0] / max(1, ok_by_type["retry_4tool"][1]), 4),
        "tool_syntax_valid_pct": round(100.0 * valid_calls / max(1, total_calls), 1),
        "mean_episode_tokens": round(float(np.mean(final_lens)), 1),
        "max_episode_tokens": int(max(final_lens)) if final_lens else 0,
        "ms_per_episode": round(wall_ms / max(1, n_tot), 2),
        "ddr5_1m_search_median_ms": round(float(np.median(search_lats_ms)), 4) if search_lats_ms else 0.0,
    }


# =============================================================================
# 5. Main Fine-Tune & Live Silicon Agent Benchmark Runner
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="all")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bg-ddr5", type=int, default=1_000_000)
    parser.add_argument("--preflight", action="store_true", help="40s 120-step convergence & live-rollout check (writes zero files)")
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

    if args.preflight:
        print("=== Track 6B Convergence Pre-Flight Check (120 steps on trotter_4x1_bpe_32m + 32 Unseen Live Eps) ===", flush=True)
        st = Live1MCarbonBrainV4SearchTool(bg_corpus=bg_corpus, n_background=100_000, d_shingle=384, seed=6042)
        prng = np.random.default_rng(7)
        peps = (
            [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, prng, 1, 1, "lookup_1tool") for _ in range(8)]
            + [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, prng, 1, 1, "chain_2tool") for _ in range(8)]
            + [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, prng, 1, 1, "math_3tool") for _ in range(8)]
            + [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, prng, 1, 1, "retry_4tool") for _ in range(8)]
        )
        m = build_bpe_32m_model("trotter_4x1_bpe_32m", vocab_size=BPE_VOCAB_SIZE, target_params=32_000_000, use_triton=True).to(device)
        sd = torch.load(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "track6a", "trotter_4x1_bpe_32m_s42.pt"), map_location=device, weights_only=True)["state_dict"]
        m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        m.readout.weight = m.embed.weight
        opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        m.train()
        t0 = time.perf_counter()
        for step in range(1, 121):
            lr_s = min(1.0, step / 20.0)
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_s
            xb, yb, nw = sample_mixed_train_batch(tok, train_ids, train_prose_pool, train_prefixes, 16, 512, prng, n_wiki=4)
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = m(xb)
                lg = out["logits"]
                ce_w = F.cross_entropy(lg[:nw].reshape(-1, BPE_VOCAB_SIZE), yb[:nw].reshape(-1))
                ce_t = F.cross_entropy(lg[nw:].reshape(-1, BPE_VOCAB_SIZE), yb[nw:].reshape(-1), ignore_index=-100)
                loss = 0.85 * ce_t + 0.15 * ce_w + 0.02 * out["rho_term"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            if step in (1, 40, 80, 120):
                print(f"  step {step:3d}/120 | ce_tool={float(ce_t.item()):.4f} | ce_wiki={float(ce_w.item()):.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
        m.eval()
        ev = evaluate_live_agent_silicon(m, tok, st, peps, eval_prose_pool, 1, 2, device, seed=1, batch_size=16)
        print(f"  [120-STEP LIVE UNSEEN 1x] all={100*ev['all_acc']:.1f}% | 1t={100*ev['lookup_1tool_acc']:.1f}% | 2t={100*ev['chain_2tool_acc']:.1f}% | 3t={100*ev['math_3tool_acc']:.1f}% | 4t={100*ev['retry_4tool_acc']:.1f}% | syntax={ev['tool_syntax_valid_pct']:.1f}%", flush=True)
        return

    # Build LIVE 1,000,000-entry Numba DDR5 CarbonBrain v4 Semantic Search Engine!
    search_tool = Live1MCarbonBrainV4SearchTool(bg_corpus=bg_corpus, n_background=args.n_bg_ddr5, d_shingle=384, seed=6042)

    # Deterministic 128 unseen closed-loop test episodes (strictly disjoint unseen test_prefixes & full 100..999 digits!)
    erng = np.random.default_rng(6777)
    eval_eps = (
        [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, erng, 1, 1, "lookup_1tool") for _ in range(24)]
        + [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, erng, 1, 1, "chain_2tool") for _ in range(32)]
        + [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, erng, 1, 1, "math_3tool") for _ in range(40)]
        + [sample_tool_episode(tok, test_prefixes, 100, 999, eval_prose_pool, erng, 1, 1, "retry_4tool") for _ in range(32)]
    )

    t6a_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "track6a")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "track6b")
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "track6b_live_agent_32m_summary.json")
    summary = (
        json.load(open(summary_path))
        if os.path.exists(summary_path)
        else {
            "ddr5_1m_tool": {
                "n_entries": search_tool.n_bg,
                "simhash_mb": search_tool.simhash_mb,
                "total_ddr5_mb": search_tool.total_ddr5_mb,
                "cos_thresh_p995": round(search_tool.cos_thresh_p995, 4),
            },
            "models": {},
        }
    )

    chosen = (
        ["trotter_4x1_bpe_32m", "trotter_6x1_bpe_32m", "flat_deltanet_bpe_32m", "alibi_gpt_bpe_32m"]
        if args.models == "all"
        else [m.strip() for m in args.models.split(",") if m.strip()]
    )

    for mname in chosen:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        rng = np.random.default_rng(args.seed + 100)
        is_spinor = mname.startswith("trotter_")

        model = build_bpe_32m_model(mname, vocab_size=BPE_VOCAB_SIZE, target_params=32_000_000, use_triton=True).to(device)
        t6a_ckpt = os.path.join(t6a_dir, f"{mname}_s{args.seed}.pt")
        assert os.path.exists(t6a_ckpt), f"Missing Track 6A checkpoint: {t6a_ckpt}"
        sd = torch.load(t6a_ckpt, map_location=device, weights_only=True)["state_dict"]
        model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        # Re-tie readout.weight = embed.weight explicitly after load_state_dict!
        model.readout.weight = model.embed.weight
        n_params, _ = count_params(model)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        warmup = max(40, min(80, args.steps // 15))
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        print(f"\n>>> [Track 6B Live Agent | {mname}] loaded Track 6A ({n_params:,}p), fine-tuning {args.steps} steps (0.90 Tool + 0.10 Wiki, 14 tool eps/step)...", flush=True)
        model.train()
        for step in range(1, args.steps + 1):
            lr_s = (
                step / float(warmup)
                if step < warmup
                else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
            )
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_s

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
                loss = 0.90 * ce_t + 0.10 * ce_w + (0.02 * out["rho_term"] if is_spinor else 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step in (1, 150, 300, 600, 900, args.steps):
                torch.cuda.synchronize()
                print(
                    f"  step {step:4d}/{args.steps} | ce_tool={float(ce_t.detach().item()):.4f} | "
                    f"ce_wiki={float(ce_w.detach().item()):.4f} | lr={args.lr*lr_s:.2e} | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        torch.cuda.synchronize()
        ft_wall_s = round(time.perf_counter() - t0, 2)
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
        model.eval()

        # Save fine-tuned agent checkpoint (compact fp16)
        ckpt_path = os.path.join(out_dir, f"{mname}_agent_s{args.seed}.pt")
        torch.save(
            {
                "model_name": mname,
                "vocab_size": BPE_VOCAB_SIZE,
                "seed": args.seed,
                "params": n_params,
                "state_dict": {k: v.detach().half().cpu() for k, v in model.state_dict().items()},
            },
            ckpt_path,
        )

        # 1. Live Closed-Loop BF16 Evaluation across 1x (1 sent/side), 2x OOD (2-3 sents/side), 4x OOD (5-7 sents/side!)
        ev_bf16_1x = evaluate_live_agent_silicon(model, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=6901, batch_size=16)
        ev_bf16_2x = evaluate_live_agent_silicon(model, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=6902, batch_size=16)
        ev_bf16_4x = evaluate_live_agent_silicon(model, tok, search_tool, eval_eps, eval_prose_pool, 5, 7, device, seed=6903, batch_size=8)

        # 2. WikiText-103 Prose Retention Check (T=1024)
        wiki_bf16 = eval_bpe_nll(model, val_ids, val_bpt, 1024, 16, device, batch_size=2, use_bf16_amp=True)

        # 3. Real SM 8.9 Track 5E Boundary-BF16 + 100% Bulk PT-W4A4 (1-scalar!) Live Closed-Loop
        qm_t5e_pt = convert_bpe_to_sm89(model, bulk_mode="int4_pt", boundary_mode="bf16").to(device).eval()
        ev_t5e_pt_1x = evaluate_live_agent_silicon(qm_t5e_pt, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=6901, batch_size=16)
        ev_t5e_pt_2x = evaluate_live_agent_silicon(qm_t5e_pt, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=6902, batch_size=16)
        del qm_t5e_pt
        torch.cuda.empty_cache()

        # 4. Real SM 8.9 Track 5E Boundary-BF16 + 100% Bulk PC/PTk-W4A4 Live Closed-Loop + WikiText Retention
        qm_t5e_pc = convert_bpe_to_sm89(model, bulk_mode="int4_pc_ptk", boundary_mode="bf16").to(device).eval()
        ev_t5e_pc_1x = evaluate_live_agent_silicon(qm_t5e_pc, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=6901, batch_size=16)
        ev_t5e_pc_2x = evaluate_live_agent_silicon(qm_t5e_pc, tok, search_tool, eval_eps, eval_prose_pool, 2, 3, device, seed=6902, batch_size=16)
        wiki_t5e_pc = eval_bpe_nll(qm_t5e_pc, val_ids, val_bpt, 1024, 16, device, batch_size=2, use_bf16_amp=True)
        del qm_t5e_pc
        torch.cuda.empty_cache()

        # 5. Real SM 8.9 Full-Model 1-Scalar PT-W4A4 (even readout in 4-bit!) Live Closed-Loop at 1x
        qm_full_pt = convert_bpe_to_sm89(model, bulk_mode="int4_pt", boundary_mode="same").to(device).eval()
        ev_full_pt_1x = evaluate_live_agent_silicon(qm_full_pt, tok, search_tool, eval_eps, eval_prose_pool, 1, 1, device, seed=6901, batch_size=16)
        del qm_full_pt
        torch.cuda.empty_cache()

        # 6. Post-Agent Activation Geometry & SO(3) Contraction Check
        xb_g, _, _ = sample_mixed_train_batch(tok, train_ids, train_prose_pool, train_prefixes, 4, 256, np.random.default_rng(6099), n_wiki=2)
        phys = run_bpe_physics_audit(model, xb_g.to(device), is_spinor=is_spinor)

        row = {
            "model": mname,
            "params": n_params,
            "ft_steps": args.steps,
            "ft_wall_s": ft_wall_s,
            "peak_vram_mb": peak_vram_mb,
            "live_bf16_1x": ev_bf16_1x,
            "live_bf16_2x_ood": ev_bf16_2x,
            "live_bf16_4x_ood": ev_bf16_4x,
            "live_sm89_t5e_pt_w4a4_1x": ev_t5e_pt_1x,
            "live_sm89_t5e_pt_w4a4_2x": ev_t5e_pt_2x,
            "live_sm89_t5e_pc_ptk_w4a4_1x": ev_t5e_pc_1x,
            "live_sm89_t5e_pc_ptk_w4a4_2x": ev_t5e_pc_2x,
            "live_sm89_full_pt_w4a4_1x": ev_full_pt_1x,
            "wiki_retention_bf16_bpb": wiki_bf16["bpb"],
            "wiki_retention_t5e_pc_w4_bpb": wiki_t5e_pc["bpb"],
            "physics_audit": phys,
            "ckpt_path": os.path.relpath(ckpt_path, _REPO_ROOT).replace("\\", "/"),
        }
        summary["models"][mname] = row
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        rec = make_receipt_v2(
            sprint="round6_track6b_tool_agent",
            experiment="exp19_track6b_live_tool_agent_1m_ddr5_32m",
            env="rtx4060_wsl2_sm89",
            model=mname,
            seed=args.seed,
            params_neural=n_params,
            train_seq_len=args.seq_len,
            K_train=1 if is_spinor else 6,
            steps=args.steps,
            wall_clock_s=ft_wall_s,
            tokens_per_sec_train=round((args.steps * args.batch_size * args.seq_len) / max(0.1, ft_wall_s), 1),
            metrics={
                "val_metric_name": "live_closed_loop_tool_acc",
                "val_1x": ev_bf16_1x["all_acc"],
                "val_2x": ev_bf16_2x["all_acc"],
                "val_4x": ev_bf16_4x["all_acc"],
                "val_8x": None,
                "ood_drop_4x": round(ev_bf16_4x["all_acc"] - ev_bf16_1x["all_acc"], 4),
                "q15_metric": None,
                "w8a8_metric": None,
                "w4a4_metric": ev_t5e_pt_1x["all_acc"],
                "t5e_pt_w4a4_2x": ev_t5e_pt_2x["all_acc"],
                "t5e_pc_ptk_w4a4_1x": ev_t5e_pc_1x["all_acc"],
                "t5e_pc_ptk_w4a4_2x": ev_t5e_pc_2x["all_acc"],
                "full_pt_w4a4_1x": ev_full_pt_1x["all_acc"],
                "retry_4tool_bf16_4x": ev_bf16_4x["retry_4tool_acc"],
                "retry_4tool_t5e_pt_w4_2x": ev_t5e_pt_2x["retry_4tool_acc"],
                "wiki_retention_bf16_bpb": wiki_bf16["bpb"],
                "wiki_retention_t5e_pc_w4_bpb": wiki_t5e_pc["bpb"],
                "ms_per_episode_t5e_pc_w4_1x": ev_t5e_pc_1x["ms_per_episode"],
                "ddr5_1m_search_median_ms": ev_t5e_pc_1x["ddr5_1m_search_median_ms"],
            },
            physics_audit={
                "s_act": phys["peak_linear_s_act"],
                "peak_bulk_s_act": phys["peak_bulk_s_act"],
                "s_resid_lower_bound": phys["peak_s_resid"],
                "peak_excess_kurtosis": phys["peak_kappa4"],
                "lyapunov_per_layer": phys["lyap_per_layer"],
                "sphere_norm_drift": phys["sphere_norm_drift"],
                "peak_vram_mb": peak_vram_mb,
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"{mname}_agent_s{args.seed}.result_v2.json"))

        print(
            f"  [DONE AGENT {mname:22s}] BF16 (1x/2x/4x)={100*ev_bf16_1x['all_acc']:5.1f}% / {100*ev_bf16_2x['all_acc']:5.1f}% / {100*ev_bf16_4x['all_acc']:5.1f}% "
            f"(4-tool retry@4x={100*ev_bf16_4x['retry_4tool_acc']:5.1f}%, mean_len={ev_bf16_4x['mean_episode_tokens']:.0f} tok)\n"
            f"    SM89 T5E-PT-W4 (1x/2x)={100*ev_t5e_pt_1x['all_acc']:5.1f}% / {100*ev_t5e_pt_2x['all_acc']:5.1f}% | "
            f"T5E-PC-W4 (1x/2x)={100*ev_t5e_pc_1x['all_acc']:5.1f}% / {100*ev_t5e_pc_2x['all_acc']:5.1f}% | "
            f"Full-PT-W4(1x)={100*ev_full_pt_1x['all_acc']:5.1f}%\n"
            f"    WikiBPB(BF16/T5E-W4)={wiki_bf16['bpb']:.4f}/{wiki_t5e_pc['bpb']:.4f} | "
            f"Lat={ev_t5e_pc_1x['ms_per_episode']:.1f}ms/ep (1M-DDR5={ev_t5e_pc_1x['ddr5_1m_search_median_ms']:.4f}ms/q) | "
            f"S_act={phys['peak_linear_s_act']:.2f}, k4={phys['peak_kappa4']:+.1f}",
            flush=True,
        )

        del model, opt
        torch.cuda.empty_cache()

    print(f"\nSaved Track 6B live agent summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
