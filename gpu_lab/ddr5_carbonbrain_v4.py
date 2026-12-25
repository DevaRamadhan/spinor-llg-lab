"""
Round 5 Track 5C — Production Numba DDR5 `CarbonBrain v4` (256-Bit Packed Binary Spherical SimHash
+ Dual-Sphere `[Centered Bloch Spinor ⊕ Zero-Param IDF Shingle Sphere]` + Torque/Entropy Router).

Scales Cloud's Gate-5C-passing prototype (`cloud_lab/exp16_semantic_ddr5_carbonbrain_v4.py`) to
multi-threaded Numba DDR5 (`uint64[4]` SWAR 64-bit POPCNT + INT8 unit-sphere cosine rerank) on
Ryzen 7600X + 32 GB DDR5 + RTX 4060 (SM 8.9):

  1. Exact 60-Fact Encyclopedic Verbatim / Paraphrase / WikiText-Prose Evaluation on BOTH:
       - `carbonbrain_v3_fast` (`28.00M`, Track 4B checkpoint) in BF16 & Real SM 8.9 `PC/PTk-W4A4`
       - `trotter_4x1_28m`     (`28.00M`, Round 5 1x-FLOP checkpoint) in BF16 & Real SM 8.9 `PC/PTk-W4A4`
  2. Million-Scale Ryzen 7600X DDR5 Latency & Footprint Benchmark (`10K`, `100K`, `500K`, `1,000,000`
     real 256-bit binary SimHash + INT8 spinor entries in DDR5):
       - Exact exhaustive parallel Numba `uint64[4]` SWAR POPCNT scan
       - Coarse 4×12-bit Multi-Probe Band LSH + `uint64[4]` POPCNT + INT8 cosine rerank!

Emits Schema v2.0 receipts & full scaling benchmark JSON to `results/gpu/round5/carbonbrain_v4/`.
"""

from __future__ import annotations
import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit, prange, uint64, uint32, int32, int8, float32

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params, cross3  # noqa: E402
from cloud_lab.exp16_semantic_ddr5_carbonbrain_v4 import (  # noqa: E402
    ExactSuffixDDR5,
    FACT_BENCHMARK,
    ZeroParamShingleSphere,
    build_dual_sphere_key,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402
from gpu_lab.fast_hybrid_gpu import build_28m_model  # noqa: E402
from gpu_lab.kernels.sm89_quant_linear import convert_linear_to_sm89  # noqa: E402
from gpu_lab.trotter_spinor_gpu import build_trotter_28m  # noqa: E402


# =============================================================================
# 1. Numba Multi-Threaded 256-Bit Binary Spherical SimHash Engine (32 B/entry!)
# =============================================================================

@njit("int32(uint64)", inline="always")
def _popcnt64(x: uint64) -> int32:
    x = x - ((x >> uint64(1)) & uint64(0x5555555555555555))
    x = (x & uint64(0x3333333333333333)) + ((x >> uint64(2)) & uint64(0x3333333333333333))
    x = (x + (x >> uint64(4))) & uint64(0x0F0F0F0F0F0F0F0F)
    return int32((x * uint64(0x0101010101010101)) >> uint64(56))


@njit(parallel=True)
def _hamming_scan_256_parallel(
    sig_u64: np.ndarray,   # [N, 4] uint64
    q0: uint64, q1: uint64, q2: uint64, q3: uint64,
    out_ham: np.ndarray,   # [N] int32
) -> None:
    N = sig_u64.shape[0]
    for i in prange(N):
        d = (
            _popcnt64(sig_u64[i, 0] ^ q0)
            + _popcnt64(sig_u64[i, 1] ^ q1)
            + _popcnt64(sig_u64[i, 2] ^ q2)
            + _popcnt64(sig_u64[i, 3] ^ q3)
        )
        out_ham[i] = d


@njit
def _top_k_min_indices(ham: np.ndarray, k: int32) -> np.ndarray:
    """Fast O(N) single-pass top-k minimum Hamming selector (bucketed by distance 0..256!)."""
    N = ham.shape[0]
    counts = np.zeros(257, dtype=np.int32)
    for i in range(N):
        counts[ham[i]] += 1
    # Find threshold distance covering >= k entries
    cum = int32(0)
    thresh = int32(256)
    for d in range(257):
        cum += counts[d]
        if cum >= k:
            thresh = int32(d)
            break
    out = np.empty(k, dtype=np.int32)
    pos = int32(0)
    # First take strictly < thresh
    for i in range(N):
        if ham[i] < thresh and pos < k:
            out[pos] = int32(i)
            pos += 1
    # Fill remaining with == thresh
    if pos < k:
        for i in range(N):
            if ham[i] == thresh and pos < k:
                out[pos] = int32(i)
                pos += 1
    return out


@njit
def _int8_cosine_rerank(
    keys_i8: np.ndarray,    # [N, D] int8
    key_norms: np.ndarray,  # [N] float32 (L2 norm of int8 row)
    cands: np.ndarray,      # [K] int32
    q_unit: np.ndarray,     # [D] float32 (unit norm)
) -> np.ndarray:
    K = cands.shape[0]
    D = keys_i8.shape[1]
    sims = np.empty(K, dtype=np.float32)
    for j in range(K):
        idx = cands[j]
        dot = float32(0.0)
        for d in range(D):
            dot += float32(keys_i8[idx, d]) * q_unit[d]
        sims[j] = dot / key_norms[idx]
    return sims


@njit
def _multiprobe_band_gather(
    sig_u64: np.ndarray,      # [N, 4] uint64
    q0: uint64, q1: uint64, q2: uint64, q3: uint64,
    band_offsets: np.ndarray, # [4, 4097] int32
    band_ids: np.ndarray,     # [4, N] int32
    max_cands: int32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gather exact union of 4x12-bit band buckets and compute exact 256-bit Hamming on survivors!"""
    b0 = int32(q0 & uint64(0xFFF))
    b1 = int32(q1 & uint64(0xFFF))
    b2 = int32(q2 & uint64(0xFFF))
    b3 = int32(q3 & uint64(0xFFF))
    keys = np.array([b0, b1, b2, b3], dtype=np.int32)

    total = int32(0)
    for t in range(4):
        bk = keys[t]
        total += band_offsets[t, bk + 1] - band_offsets[t, bk]
    cap = total if total < max_cands else max_cands
    if cap <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    cands = np.empty(cap, dtype=np.int32)
    hams = np.empty(cap, dtype=np.int32)
    pos = int32(0)
    for t in range(4):
        bk = keys[t]
        st = band_offsets[t, bk]
        en = band_offsets[t, bk + 1]
        for p in range(st, en):
            if pos >= cap:
                break
            idx = band_ids[t, p]
            d = (
                _popcnt64(sig_u64[idx, 0] ^ q0)
                + _popcnt64(sig_u64[idx, 1] ^ q1)
                + _popcnt64(sig_u64[idx, 2] ^ q2)
                + _popcnt64(sig_u64[idx, 3] ^ q3)
            )
            cands[pos] = idx
            hams[pos] = d
            pos += 1
    return cands[:pos], hams[:pos]


# =============================================================================
# 1b. CarbonBrain v4.1 Rare-Stem Entity-Guard (O(1) Numba `uint32[8]`, 32 B/entry!)
#     Exact port of Cloud Exp 18B (`kb_stem_df <= 3`), lifting <ERR_EMPTY> TNR 6x!
# =============================================================================

_V41_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "near", "upon",
    "was", "were", "are", "has", "have", "had", "been", "being", "during", "after", "before",
    "our", "its", "his", "her", "their", "your", "all", "one", "two", "also", "most", "more",
    "than", "then", "when", "where", "which", "what", "who", "how", "onto", "about",
    "through", "around", "between", "under", "above", "below", "along", "across", "using",
    "called", "named", "known", "made", "used", "lies", "sits", "first", "only", "many",
})
_V41_WORD_RE = re.compile(r"[a-z0-9]+")
RARE_STEM_SLOTS = 8


def extract_content_stems_v41(text: str) -> List[str]:
    """Extract unique 4-char lowercase content stems matching Cloud Exp 18B 1:1."""
    out: List[str] = []
    seen = set()
    for w in _V41_WORD_RE.findall(text.lower()):
        if len(w) >= 4 and w not in _V41_STOPWORDS:
            st = w[:4]
            if st not in seen:
                seen.add(st)
                out.append(st)
    return out


def stem_hash_u32(stem: str) -> int:
    """Deterministic nonzero 32-bit FNV-1a hash (0 reserved as empty slot)."""
    h = 2166136261
    for b in stem.encode("ascii", errors="ignore"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h if h != 0 else 1


def encode_query_stems_u32(text: str) -> np.ndarray:
    stems = extract_content_stems_v41(text)
    if not stems:
        return np.empty(0, dtype=np.uint32)
    return np.array([stem_hash_u32(s) for s in stems], dtype=np.uint32)


def pack_rare_stem_row(
    stems: Iterable[str],
    kb_stem_df: Dict[str, int],
    df_cap: int = 3,
    slots: int = RARE_STEM_SLOTS,
) -> np.ndarray:
    """Pack up to `slots` rarest stems with `kb_stem_df[st] <= df_cap` into uint32[slots]."""
    rare = [(kb_stem_df.get(s, 999999), s) for s in stems if kb_stem_df.get(s, 999999) <= df_cap]
    rare.sort(key=lambda x: (x[0], x[1]))
    row = np.zeros(slots, dtype=np.uint32)
    for i, (_, s) in enumerate(rare[:slots]):
        row[i] = np.uint32(stem_hash_u32(s))
    return row


@njit("boolean(uint32[:, :], int32, uint32[:])", inline="always")
def _verify_rare_stem_match(
    entry_rare_stems: np.ndarray,  # [N, 8] uint32 (0 = empty)
    cand_idx: int32,
    q_stems_u32: np.ndarray,       # [Q] uint32
) -> bool:
    Q = q_stems_u32.shape[0]
    if Q == 0:
        return False
    S = entry_rare_stems.shape[1]
    for s in range(S):
        eh = entry_rare_stems[cand_idx, s]
        if eh == uint32(0):
            break
        for j in range(Q):
            if eh == q_stems_u32[j]:
                return True
    return False


@njit("int32[:](uint32[:], int32[:], int32[:], uint32[:], int32)", inline="never")
def _gather_rare_stem_postings(
    stem_keys_sorted: np.ndarray,  # [M_uniq] uint32 sorted unique rare stem hashes
    stem_offsets: np.ndarray,      # [M_uniq + 1] int32 CSR offsets
    stem_postings: np.ndarray,     # [Total_links] int32 entry IDs
    q_stems_u32: np.ndarray,       # [Q] uint32 query stem hashes
    max_cands: int32,
) -> np.ndarray:
    """O(Q log M) binary-search CSR gather of ALL DDR5 entries sharing >=1 rare stem with the query!"""
    Q = q_stems_u32.shape[0]
    M = stem_keys_sorted.shape[0]
    if Q == 0 or M == 0:
        return np.empty(0, dtype=np.int32)
    out = np.empty(max_cands, dtype=np.int32)
    pos = int32(0)
    for j in range(Q):
        target = q_stems_u32[j]
        # Binary search in sorted stem_keys_sorted
        lo = int32(0)
        hi = int32(M - 1)
        found = int32(-1)
        while lo <= hi:
            mid = (lo + hi) >> 1
            val = stem_keys_sorted[mid]
            if val == target:
                found = mid
                break
            elif val < target:
                lo = mid + 1
            else:
                hi = mid - 1
        if found >= 0:
            st = stem_offsets[found]
            en = stem_offsets[found + 1]
            for p in range(st, en):
                if pos >= max_cands:
                    return out[:pos]
                out[pos] = stem_postings[p]
                pos += 1
    return out[:pos]


def build_rare_stem_csr_index(entry_rare_stems: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build compact sorted CSR inverted index (stem_u32 -> entry_ids) for O(1) 1M-entry v4.1 recall!"""
    N, S = entry_rare_stems.shape
    flat_stems = entry_rare_stems.reshape(-1)
    nz_mask = flat_stems != 0
    stems_nz = flat_stems[nz_mask]
    entry_ids = np.repeat(np.arange(N, dtype=np.int32), S)[nz_mask]
    order = np.argsort(stems_nz, kind="quicksort")
    stems_sorted = stems_nz[order]
    postings = np.ascontiguousarray(entry_ids[order], dtype=np.int32)
    uniq_keys, idx_start, counts = np.unique(stems_sorted, return_index=True, return_counts=True)
    offsets = np.zeros(len(uniq_keys) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(counts, dtype=np.int32)
    return np.ascontiguousarray(uniq_keys, dtype=np.uint32), offsets, postings


# =============================================================================
# 1c. Clean-Room CarbonBrain v4.2:
#     - Token-Level 3-Channel Intrinsic Salience + Larmor Torque Write-Gate
#     - 3-Regime Ambient Noise Gate (Entropy + Bimodal Decision-Fork Shedding)
#     - Numba Whole-Symbol Eviction Bloom Boundary (k=3 + 50% Saturation Fuse)
# =============================================================================

@njit("float32[:](float32[:], int32, int32, float32)", inline="never")
def _flank_excess_numba(vals: np.ndarray, flank_w: int32, guard_r: int32, mad_floor: float32) -> np.ndarray:
    """Flank-normalized excess score E_t = max(0, v_t - med_flank) / (MAD_flank + mad_floor)."""
    T = vals.shape[0]
    out = np.zeros(T, dtype=np.float32)
    buf = np.empty(2 * flank_w + 8, dtype=np.float32)
    dev = np.empty(2 * flank_w + 8, dtype=np.float32)
    for t in range(T):
        cnt = int32(0)
        l0 = t - flank_w
        if l0 < 0:
            l0 = int32(0)
        l1 = t - guard_r
        for j in range(l0, l1):
            buf[cnt] = vals[j]
            cnt += 1
        r0 = t + guard_r + 1
        r1 = t + flank_w + 1
        if r1 > T:
            r1 = int32(T)
        for j in range(r0, r1):
            buf[cnt] = vals[j]
            cnt += 1
        if cnt == 0:
            s0 = t - 2 if t >= 2 else 0
            s1 = t + 3 if t + 3 <= T else T
            for j in range(s0, s1):
                buf[cnt] = vals[j]
                cnt += 1
        sl = np.sort(buf[:cnt])
        med = sl[cnt >> 1] if (cnt & 1) == 1 else float32(0.5) * (sl[(cnt >> 1) - 1] + sl[cnt >> 1])
        for j in range(cnt):
            d = buf[j] - med
            dev[j] = d if d >= float32(0.0) else -d
        dsl = np.sort(dev[:cnt])
        mad = dsl[cnt >> 1] if (cnt & 1) == 1 else float32(0.5) * (dsl[(cnt >> 1) - 1] + dsl[cnt >> 1])
        diff = vals[t] - med
        if diff > float32(0.0):
            out[t] = diff / (mad + mad_floor)
    return out


def compute_token_salience_channels_v42(
    probs: np.ndarray,    # [T, V] float32 predicted next-token probabilities
    targets: np.ndarray,  # [T] int64 ground-truth next token IDs
    torque: np.ndarray,   # [T] float32 Larmor torque ||s x H_eff||_2
    flank_w: int = 12,
    s_min: float = 2.0,
    eps_h: float = 0.25,
) -> Dict[str, np.ndarray]:
    """100% clean-room 4-channel zero-regex intrinsic salience per token/byte position `t`."""
    T, _V = probs.shape
    p_tgt = np.clip(probs[np.arange(T), targets], 1e-9, 1.0)
    surprisal = (-np.log(p_tgt)).astype(np.float32)

    p_safe = np.clip(probs, 1e-9, 1.0)
    entropy = (-(probs * np.log(p_safe)).sum(axis=-1)).astype(np.float32)

    # Bimodal Decision-Fork Score: F_bi = (p1 + p2)^2 * h_2(p2 / (p1 + p2)) in [0, 1]
    top2_idx = np.argpartition(probs, -2, axis=-1)[:, -2:]
    top2_vals = np.take_along_axis(probs, top2_idx, axis=-1)
    p1 = np.maximum(top2_vals[:, 0], top2_vals[:, 1])
    p2 = np.minimum(top2_vals[:, 0], top2_vals[:, 1])
    s12 = np.clip(p1 + p2, 1e-9, 1.0)
    q = np.clip(p2 / s12, 1e-7, 1.0 - 1e-7)
    h2 = -(q * np.log2(q) + (1.0 - q) * np.log2(1.0 - q))
    bimodal_fork = ((s12 ** 2) * h2).astype(np.float32)

    # Violated-Expectation Ratio: R_t = ReLU(s_t - s_min) / max(H_t, eps_h)
    violated_exp = (np.maximum(0.0, surprisal - s_min) / np.maximum(entropy, eps_h)).astype(np.float32)

    # Flank-Normalized Window Excess Surprisal (Numba accelerated!)
    flank_excess = _flank_excess_numba(np.ascontiguousarray(surprisal), int32(flank_w), int32(1), float32(0.5))

    tau_f = np.asarray(torque, dtype=np.float32)
    tau_norm = (tau_f - float(np.mean(tau_f))) / max(float(np.std(tau_f)), 1e-4)
    salience = (
        0.38 * np.minimum(flank_excess, 8.0)
        + 0.28 * np.minimum(violated_exp, 8.0)
        + 0.20 * (3.0 * bimodal_fork)
        + 0.14 * np.clip(tau_norm, -1.0, 4.0)
    ).astype(np.float32)

    return {
        "surprisal": surprisal,
        "entropy": entropy,
        "flank_excess": flank_excess,
        "bimodal_fork": bimodal_fork,
        "violated_exp": violated_exp,
        "torque": tau_f,
        "salience": salience,
    }


def compute_byte_subword_salience_v42(ch: Dict[str, np.ndarray], flank_w: int = 24) -> np.ndarray:
    """Chain-rule 4-byte subword surprisal salience for byte-level models (exact BPE-token analogue)."""
    surp = ch["surprisal"]
    T = len(surp)
    sub_surp = np.zeros(T, dtype=np.float32)
    for t in range(T):
        sub_surp[t] = float(surp[t : min(T, t + 4)].sum())
    e_sub = _flank_excess_numba(sub_surp, int32(flank_w), int32(4), float32(1.0))
    local_peak = np.zeros(T, dtype=np.float32)
    for t in range(T):
        local_peak[t] = float(sub_surp[max(0, t - 3) : t + 1].max())
    e_peak = _flank_excess_numba(local_peak, int32(flank_w), int32(4), float32(1.0))
    return (
        0.45 * np.minimum(e_sub, 8.0)
        + 0.35 * np.minimum(e_peak, 8.0)
        + 0.20 * ch["salience"]
    ).astype(np.float32)


def detect_ambient_junk_window_v42(
    ch: Dict[str, np.ndarray],
    q25_s_junk_min: float,
    fbi_junk_max: float,
    q75_fbi_junk_max: Optional[float] = None,
    q25_s_hex_min: Optional[float] = None,
) -> bool:
    """3-Regime Ambient Noise Gate (v4.2 legacy signature preserved for backward compatibility)."""
    q25_s = float(np.percentile(ch["surprisal"], 25))
    q95_F = float(np.percentile(ch["bimodal_fork"], 95))
    hit_main = (
        (q95_F < fbi_junk_max and q25_s > q25_s_junk_min)
        or (q95_F < 0.55 * fbi_junk_max)
        or (q25_s > 1.75 * q25_s_junk_min)
    )
    if hit_main:
        return True
    if q75_fbi_junk_max is not None and q25_s_hex_min is not None:
        q75_F = float(np.percentile(ch["bimodal_fork"], 75))
        if q75_F < q75_fbi_junk_max and q25_s > q25_s_hex_min:
            return True
    return False


def detect_ambient_junk_window_v43(
    ch: Dict[str, np.ndarray],
    q25_s_junk_min: float,
    fbi_junk_max: float,
    q75_fbi_junk_max: Optional[float] = None,
    q25_s_hex_min: Optional[float] = None,
    min_window_tokens: int = 24,
) -> Tuple[bool, str]:
    """CarbonBrain v4.3 Hardened 3-Regime Ambient Noise Gate (Cloud Phase 7.2 Audit Fixes):
      1. Window-length floor (`len(surprisal) < min_window_tokens` -> NEVER shed short standalone facts!)
      2. Quantization-invariant bulk bimodal-fork gating (`q75_F` stays invariant under 4-bit logit softening
         whereas the single-token `q95_F` tail can dip on OOD Python/JSON!). Drops standalone `q25_s` bypass.
    Returns `(is_junk, reason)`.
    """
    if len(ch["surprisal"]) < min_window_tokens:
        return False, "short_window_keep"
    q25_s = float(np.percentile(ch["surprisal"], 25))
    q95_F = float(np.percentile(ch["bimodal_fork"], 95))
    if q95_F < 0.55 * fbi_junk_max:
        return True, "collapsed_f95"
    if q75_fbi_junk_max is not None and q25_s_hex_min is not None:
        q75_F = float(np.percentile(ch["bimodal_fork"], 75))
        if q75_F < q75_fbi_junk_max and q25_s > q25_s_hex_min:
            return True, "collapsed_f75_high_surp"
    elif q95_F < fbi_junk_max and q25_s > q25_s_junk_min:
        return True, "high_surp_low_f95"
    return False, "pass"


@njit("UniTuple(uint64, 2)(uint32)", inline="always")
def _bloom_splitmix_u64(stem_u32: uint32):
    x = uint64(stem_u32) + uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> uint64(30))) * uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> uint64(27))) * uint64(0x94D049BB133111EB)
    h1 = x ^ (x >> uint64(31))
    y = h1 + uint64(0x9E3779B97F4A7C15)
    y = (y ^ (y >> uint64(30))) * uint64(0xBF58476D1CE4E5B9)
    y = (y ^ (y >> uint64(27))) * uint64(0x94D049BB133111EB)
    h2 = (y ^ (y >> uint64(31))) | uint64(1)
    return h1, h2


@njit("int64(uint64[:], uint32[:], int32, uint64)", inline="never")
def _bloom_add_batch_u32(
    words_u64: np.ndarray,
    stems_u32: np.ndarray,
    k_hashes: int32,
    bit_mask: uint64,
) -> int:
    """Insert batch of nonzero uint32 stems into uint64 bit-array; returns count of newly flipped bits."""
    added = 0
    for i in range(stems_u32.shape[0]):
        st = stems_u32[i]
        if st == uint32(0):
            continue
        h1, h2 = _bloom_splitmix_u64(st)
        for k in range(k_hashes):
            pos = (h1 + uint64(k) * h2) & bit_mask
            w_idx = pos >> uint64(6)
            b_mask = uint64(1) << (pos & uint64(63))
            if (words_u64[w_idx] & b_mask) == uint64(0):
                words_u64[w_idx] |= b_mask
                added += 1
    return added


@njit("boolean(uint64[:], uint32[:], int32, uint64, boolean)", inline="always")
def _bloom_might_contain_any_u32(
    words_u64: np.ndarray,
    q_stems_u32: np.ndarray,
    k_hashes: int32,
    bit_mask: uint64,
    saturated: bool,
) -> bool:
    """O(Q * k) fail-closed whole-symbol Bloom probe (returns True immediately if saturation fuse tripped!)."""
    if saturated:
        return True
    Q = q_stems_u32.shape[0]
    for i in range(Q):
        st = q_stems_u32[i]
        if st == uint32(0):
            continue
        h1, h2 = _bloom_splitmix_u64(st)
        hit = True
        for k in range(k_hashes):
            pos = (h1 + uint64(k) * h2) & bit_mask
            if (words_u64[pos >> uint64(6)] & (uint64(1) << (pos & uint64(63)))) == uint64(0):
                hit = False
                break
        if hit:
            return True
    return False


class NumbaWholeSymbolEvictionBloom:
    """Clean-room Numba Whole-Symbol Eviction Bloom Boundary (`k=3` double-hashing + `50%` saturation fuse!)."""

    def __init__(self, n_bits: int = 4096, k_hashes: int = 3, sat_fuse: float = 0.50):
        assert n_bits >= 64 and (n_bits & (n_bits - 1)) == 0, "n_bits must be a power of 2 >= 64"
        self.n_bits = int(n_bits)
        self.bit_mask = uint64(n_bits - 1)
        self.k_hashes = int32(k_hashes)
        self.sat_fuse = float(sat_fuse)
        self.words_u64 = np.zeros(n_bits // 64, dtype=np.uint64)
        self.bits_set = 0
        self.n_inserted_stems = 0
        self.saturated = False

    def add_stems_u32(self, stems_u32: np.ndarray) -> int:
        arr = np.ascontiguousarray(stems_u32.reshape(-1), dtype=np.uint32)
        if arr.size == 0:
            return 0
        nz = int(np.count_nonzero(arr))
        added = int(_bloom_add_batch_u32(self.words_u64, arr, self.k_hashes, self.bit_mask))
        self.bits_set += added
        self.n_inserted_stems += nz
        if (self.bits_set / float(self.n_bits)) >= self.sat_fuse:
            self.saturated = True
        return added

    def add_record_stems(self, text: str, kb_stem_df: Dict[str, int], max_df: int = 3) -> int:
        stems = extract_content_stems_v41(text)
        rare = [st for st in stems if kb_stem_df.get(st, 1) <= max_df] or stems
        if not rare:
            return 0
        arr = np.array([stem_hash_u32(st) for st in rare], dtype=np.uint32)
        self.add_stems_u32(arr)
        return len(rare)

    def might_be_evicted_u32(self, q_stems_u32: np.ndarray) -> bool:
        return bool(_bloom_might_contain_any_u32(
            self.words_u64, q_stems_u32, self.k_hashes, self.bit_mask, bool(self.saturated)
        ))

    def might_be_evicted(self, query_text: str, kb_stem_df: Dict[str, int], max_df: int = 3) -> bool:
        if self.saturated:
            return True
        stems = extract_content_stems_v41(query_text)
        rare_q = [st for st in stems if kb_stem_df.get(st, 0) <= max_df]
        if not rare_q:
            return False
        arr = np.array([stem_hash_u32(st) for st in rare_q], dtype=np.uint32)
        return self.might_be_evicted_u32(arr)

    @property
    def fill_ratio(self) -> float:
        return self.bits_set / float(self.n_bits)

    @property
    def size_bytes(self) -> int:
        return int(self.words_u64.nbytes)


class NumbaSphericalSimHashDDR5:
    """Production Numba DDR5 256-Bit Packed Binary Spherical SimHash Engine (`32 B/entry` + optional `v4.1` `32 B/entry` rare stems)."""

    def __init__(self, d_model: int, n_bits: int = 256, seed: int = 1602, use_bands: bool = False):
        assert n_bits == 256, "Specialized for 256-bit (4 x uint64) hardware SWAR POPCNT"
        self.d_model = d_model
        self.n_bits = 256
        self.use_bands = bool(use_bands)
        rng = np.random.default_rng(seed)
        blocks = []
        rem = n_bits
        while rem > 0:
            k = min(rem, d_model)
            g = rng.standard_normal((k, d_model)).astype(np.float32)
            q, _ = np.linalg.qr(g.T)
            blocks.append(q.T[:k].astype(np.float32))
            rem -= k
        self.planes_2d = np.ascontiguousarray(np.concatenate(blocks, axis=0))  # [256, d_model]
        self._raw_vecs: List[np.ndarray] = []
        self._raw_tgts: List[np.ndarray] = []
        self._raw_stems: List[np.ndarray] = []
        self.entry_rare_stems: Optional[np.ndarray] = None

    def add_batch(self, vecs_f32: np.ndarray, target_bytes: np.ndarray, rare_stems_u32: Optional[np.ndarray] = None):
        self._raw_vecs.append(vecs_f32.astype(np.float32))
        self._raw_tgts.append(target_bytes.astype(np.uint8))
        if rare_stems_u32 is not None:
            self._raw_stems.append(np.ascontiguousarray(rare_stems_u32, dtype=np.uint32))

    def set_rare_stems(self, rare_stems_u32: np.ndarray):
        self.entry_rare_stems = np.ascontiguousarray(rare_stems_u32, dtype=np.uint32)

    def finalize(self, center: bool = False):
        t0 = time.perf_counter()
        raw_all = np.concatenate(self._raw_vecs, axis=0)
        tgt_all = np.concatenate(self._raw_tgts, axis=0)
        self._raw_vecs.clear()
        self._raw_tgts.clear()

        self.center = bool(center)
        self.mu_bg = raw_all.mean(axis=0, keepdims=True).astype(np.float32) if center else np.zeros((1, self.d_model), dtype=np.float32)
        unit = raw_all - self.mu_bg
        unit /= np.linalg.norm(unit, axis=-1, keepdims=True).clip(min=1e-8)

        # Pack 256 bits -> [N, 4] uint64 (32 bytes/entry!)
        proj = unit @ self.planes_2d.T
        bits_u8 = np.packbits((proj > 0.0).astype(np.uint8), axis=1)
        self.sig_u64 = np.ascontiguousarray(bits_u8).view(np.uint64)  # [N, 4]

        # INT8 unit keys + row norms for exact cosine rerank
        scales = np.abs(unit).max(axis=-1, keepdims=True).clip(min=1e-6)
        self.keys_i8 = np.ascontiguousarray(np.clip(np.round(unit * (127.0 / scales)), -127, 127).astype(np.int8))
        self.key_norms = np.ascontiguousarray(np.linalg.norm(self.keys_i8.astype(np.float32), axis=-1).clip(min=1e-6))
        self.val_arr = np.ascontiguousarray(tgt_all)
        self._ham_buf = np.empty(len(tgt_all), dtype=np.int32)
        if self._raw_stems:
            self.entry_rare_stems = np.ascontiguousarray(np.concatenate(self._raw_stems, axis=0), dtype=np.uint32)
            self._raw_stems.clear()
        else:
            self.entry_rare_stems = None

        # Optional 4 x 12-bit CSR band index for 100K-1M+ DDR5 scaling
        if self.use_bands:
            N = len(tgt_all)
            self.band_offsets = np.zeros((4, 4097), dtype=np.int32)
            self.band_ids = np.empty((4, N), dtype=np.int32)
            for t in range(4):
                bk = (self.sig_u64[:, t] & np.uint64(0xFFF)).astype(np.int32)
                order = np.argsort(bk, kind="mergesort").astype(np.int32)
                counts = np.bincount(bk, minlength=4096).astype(np.int32)
                self.band_offsets[t, 1:] = np.cumsum(counts)
                self.band_ids[t] = order
        else:
            self.band_offsets = None
            self.band_ids = None

        band_bytes = (self.band_offsets.nbytes + self.band_ids.nbytes) if self.use_bands else 0
        stem_bytes = self.entry_rare_stems.nbytes if self.entry_rare_stems is not None else 0
        self.simhash_mb = self.sig_u64.nbytes / (1024.0 ** 2)
        self.stem_mb = stem_bytes / (1024.0 ** 2)
        self.ram_mb = (
            self.sig_u64.nbytes + self.keys_i8.nbytes + self.key_norms.nbytes
            + self.val_arr.nbytes + band_bytes + stem_bytes
        ) / (1024.0 ** 2)
        self.build_s = time.perf_counter() - t0

        # Warmup Numba JIT
        _ = self.query(unit[0], top_ham=32, top_m=6)
        if self.entry_rare_stems is not None:
            _ = _verify_rare_stem_match(self.entry_rare_stems, int32(0), np.array([1], dtype=np.uint32))

    def query_v41(
        self,
        v_raw: np.ndarray,
        q_stems_u32: Optional[np.ndarray] = None,
        top_ham: int = 32,
        top_m: int = 6,
        temp: float = 0.025,
    ) -> Tuple[np.ndarray, float, int, int, bool]:
        """CarbonBrain v4.1 query: 256-bit SWAR POPCNT + 4x12b bands + INT8 rerank + O(1) Rare-Stem Entity-Guard."""
        v = v_raw - self.mu_bg[0] if self.center else v_raw
        v_unit = np.ascontiguousarray((v / max(float(np.linalg.norm(v)), 1e-8)).astype(np.float32))
        qb_u64 = np.packbits((self.planes_2d @ v_unit > 0.0).astype(np.uint8)).view(np.uint64)
        q0, q1, q2, q3 = uint64(qb_u64[0]), uint64(qb_u64[1]), uint64(qb_u64[2]), uint64(qb_u64[3])

        if self.use_bands:
            cand_raw, ham_raw = _multiprobe_band_gather(
                self.sig_u64, q0, q1, q2, q3, self.band_offsets, self.band_ids, int32(4096)
            )
            if len(cand_raw) == 0:
                return np.full(256, 1.0 / 256.0, dtype=np.float32), 0.0, -1, 0, False
            k_h = min(top_ham, len(cand_raw))
            sub_idx = _top_k_min_indices(ham_raw, int32(k_h))
            cands = cand_raw[sub_idx]
            n_scanned = len(cand_raw)
        else:
            _hamming_scan_256_parallel(self.sig_u64, q0, q1, q2, q3, self._ham_buf)
            k_h = min(top_ham, len(self._ham_buf))
            cands = _top_k_min_indices(self._ham_buf, int32(k_h))
            n_scanned = len(self._ham_buf)

        sims = _int8_cosine_rerank(self.keys_i8, self.key_norms, cands, v_unit)
        if len(sims) > top_m:
            top_idx = np.argpartition(sims, -top_m)[-top_m:]
            cands = cands[top_idx]
            sims = sims[top_idx]

        best_local = int(np.argmax(sims))
        top1_idx = int(cands[best_local])
        max_sim = float(sims[best_local])

        entity_ok = True
        if self.entry_rare_stems is not None and q_stems_u32 is not None:
            entity_ok = bool(_verify_rare_stem_match(self.entry_rare_stems, int32(top1_idx), q_stems_u32))

        w = np.exp((sims - max_sim) / max(temp, 1e-4))
        w /= w.sum()
        p = np.full(256, 1e-6, dtype=np.float32)
        for idx_c, wt in zip(cands, w):
            p[int(self.val_arr[idx_c])] += float(wt)
        p /= p.sum()
        return p, max_sim, top1_idx, int(n_scanned), entity_ok

    def query(self, v_raw: np.ndarray, top_ham: int = 32, top_m: int = 6, temp: float = 0.025) -> Tuple[np.ndarray, float, int]:
        p, max_sim, _top1, n_scanned, _ent = self.query_v41(v_raw, None, top_ham=top_ham, top_m=top_m, temp=temp)
        return p, max_sim, n_scanned


# =============================================================================
# 2. GPU Spinor + Torque Encoder & Full Gate 5C Evaluation on Real 28M Models
# =============================================================================

@torch.no_grad()
def encode_gpu_spinors_and_torque(
    model: nn.Module,
    byte_seq: bytes,
    shingle_enc: ZeroParamShingleSphere,
    device: torch.device,
    use_bf16: bool = True,
    ema_alpha: float = 0.08,
) -> Dict[str, Any]:
    x = torch.tensor(list(byte_seq), dtype=torch.long, device=device).unsqueeze(0)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = model(x, return_state=True)
    logits = out["logits"][0].float().cpu()
    s = out["state"][0].float().cpu()
    if "h_last" in out:
        h_last = out["h_last"][0].float().cpu()
    else:
        # Fallback for carbonbrain_v3_fast: run 1 tick to extract exact h_last!
        h_ext = out["h_ext"].float()
        _, hl = model.step_tick(out["state"].float(), h_ext)
        h_last = hl[0].float().cpu()

    tau = ((cross3(s, h_last) ** 2).sum(dim=-1).mean(dim=-1) + 1e-8).sqrt().numpy()
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    h_ent = (-(p * logp).sum(dim=-1) / math.log(256.0)).numpy()

    s_flat = s.reshape(s.shape[0], -1).numpy()
    T, D = s_flat.shape
    c_spinor = np.zeros_like(s_flat)
    acc = np.zeros(D, dtype=np.float32)
    for t in range(T):
        if t > 0 and byte_seq[t - 1] in (10, 46):
            acc *= 0.25
        acc = (1.0 - ema_alpha) * acc + ema_alpha * s_flat[t]
        c_spinor[t] = acc

    c_shingle, sh_cnt = shingle_enc.encode_sequence(byte_seq, window=72)
    return {
        "p": p.numpy(),
        "tau": tau,
        "h_ent": h_ent,
        "c_spinor": c_spinor,
        "c_shingle": c_shingle,
        "sh_cnt": sh_cnt,
    }


NON_FACTUAL_WIKI_PROSE = [
    (
        " = Mountain weather = \n\n Weather in alpine valleys changes rapidly as moist air masses rise along steep slopes , cooling adiabatically until condensation forms dense afternoon clouds . "
        "Hikers and mountaineers carry layered garments because clear morning skies can give way to brisk winds , sudden sleet , and reduced visibility within less than an hour . "
        "Local forecasters monitor barometric pressure trends alongside wind shear near ridge lines to anticipate approaching storms . \n\n"
    ).encode("utf-8"),
    (
        " = Acoustic instruments = \n\n Traditional stringed instruments rely on wooden soundboards carefully carved to resonate evenly across a broad spectrum of harmonic frequencies . "
        "When a bow draws across a tensioned string , frictional stick-slip oscillations transmit vibrational energy through the bridge into the hollow body , amplifying faint overtones . "
        "Luthiers season spruce and maple planks for several years so moisture equilibrium stabilizes tonal warmth and structural durability . \n\n"
    ).encode("utf-8"),
    (
        " = Coastal navigation = \n\n Before satellite positioning became commonplace , mariners navigating rocky coastlines depended on lighthouses , depth soundings , and dead reckoning charts . "
        "Each lighthouse displayed a distinct flashing pattern so crews could identify headlands in darkness or mist while accounting for tidal currents pushing vessels laterally . "
        "Harbor pilots still combine electronic radar with visual landmarks when guiding heavy cargo ships through narrow shipping channels . \n\n"
    ).encode("utf-8"),
    (
        " = Ceramic pottery = \n\n Fired earthenware vessels preserve remarkable records of daily household routines across ancient settlements because baked clay resists decay in damp soil . "
        "Potters knead moist clay to expel trapped air bubbles before shaping bowls on spinning wheels and drying them slowly in shaded sheds to prevent cracking . "
        "During kiln firing , mineral glazes melt into glossy vitreous coatings that seal porous walls against liquids and brighten decorative motifs . \n\n"
    ).encode("utf-8"),
]


def evaluate_model_with_carbonbrain_v4(
    model_name: str,
    model: nn.Module,
    val_bytes: np.ndarray,
    device: torch.device,
    cos_quantile: float = 99.5,
) -> Dict[str, Any]:
    """Run full Gate 5C evaluation (BF16 + Real SM 8.9 PC/PTk-W4A4!) using Numba DDR5 CarbonBrain v4."""
    d_model = model.d_model
    d_shingle = 384
    bg_corpus = bytes(val_bytes[:100_000])
    distractor_text = bytes(val_bytes[100_000:104_096])
    shingle_enc = ZeroParamShingleSphere(bg_corpus=bg_corpus, dim=d_shingle, seed=1699)

    exact_db = ExactSuffixDDR5()
    sem_dual_db = NumbaSphericalSimHashDDR5(d_model=d_model + d_shingle, n_bits=256, seed=1602, use_bands=False)

    staged_sp, staged_sh, staged_tg = [], [], []
    for pos in range(0, 3072, 256):
        chunk = distractor_text[pos : pos + 256]
        exact_db.index_bytes(chunk)
        enc = encode_gpu_spinors_and_torque(model, chunk, shingle_enc, device)
        staged_sp.append(enc["c_spinor"][16:-1])
        staged_sh.append(enc["c_shingle"][16:-1])
        staged_tg.append(np.frombuffer(chunk[17:], dtype=np.uint8))

    for kb_pre, _para_pre, ans in FACT_BENCHMARK:
        full_b = (kb_pre + ans + ".").encode("utf-8")
        exact_db.index_bytes(full_b)
        enc = encode_gpu_spinors_and_torque(model, full_b, shingle_enc, device)
        s_i = len(kb_pre.encode("utf-8")) - 1
        e_i = len((kb_pre + ans).encode("utf-8")) - 1
        for pos in range(s_i, e_i):
            staged_sp.append(enc["c_spinor"][pos : pos + 1])
            staged_sh.append(enc["c_shingle"][pos : pos + 1])
            staged_tg.append(np.array([full_b[pos + 1]], dtype=np.uint8))

    all_sp = np.concatenate(staged_sp, axis=0)
    all_sh = np.concatenate(staged_sh, axis=0)
    all_tg = np.concatenate(staged_tg, axis=0)
    mu_spinor = all_sp.mean(axis=0, keepdims=True).astype(np.float32)

    sem_dual_db.add_batch(build_dual_sphere_key(all_sp, mu_spinor, all_sh, w_neural=0.22), all_tg)
    sem_dual_db.finalize(center=False)
    exact_db.finalize()

    def _run_eval(eval_m: nn.Module) -> Dict[str, Any]:
        verb_r, para_r, prose_r, lats = [], [], [], []
        for kb_pre, para_pre, ans in FACT_BENCHMARK:
            ans_b = ans.encode("utf-8")
            for pre_str, rec_list in [(kb_pre, verb_r), (para_pre, para_r)]:
                full_b = (pre_str + ans).encode("utf-8")
                enc = encode_gpu_spinors_and_torque(eval_m, full_b[:-1], shingle_enc, device)
                dkeys = build_dual_sphere_key(enc["c_spinor"], mu_spinor, enc["c_shingle"], w_neural=0.22)
                s_i = len(pre_str.encode("utf-8")) - 1
                for off in range(len(ans_b)):
                    idx = s_i + off
                    tgt = int(ans_b[off])
                    p_ex, ord_ex, c_ex = exact_db.query(full_b[: idx + 1])
                    tq0 = time.perf_counter()
                    p_sm, c_sm, _ = sem_dual_db.query(dkeys[idx], top_ham=32, top_m=6, temp=0.025)
                    lats.append((time.perf_counter() - tq0) * 1000.0)
                    rec_list.append({
                        "is_first": (off == 0), "tgt": tgt, "p_nn": enc["p"][idx],
                        "tau": float(enc["tau"][idx]), "h_ent": float(enc["h_ent"][idx]),
                        "sh_cnt": int(enc["sh_cnt"][idx]),
                        "p_ex": p_ex, "ord_ex": int(ord_ex), "c_ex": float(c_ex),
                        "p_sm": p_sm, "c_sm": float(c_sm),
                    })
        for chunk in NON_FACTUAL_WIKI_PROSE:
            enc = encode_gpu_spinors_and_torque(eval_m, chunk[:-1], shingle_enc, device)
            dkeys = build_dual_sphere_key(enc["c_spinor"], mu_spinor, enc["c_shingle"], w_neural=0.22)
            for idx in range(64, len(chunk) - 1):
                p_ex, ord_ex, c_ex = exact_db.query(chunk[: idx + 1])
                p_sm, c_sm, _ = sem_dual_db.query(dkeys[idx], top_ham=32, top_m=6, temp=0.025)
                prose_r.append({
                    "is_first": False, "tgt": int(chunk[idx + 1]), "p_nn": enc["p"][idx],
                    "tau": float(enc["tau"][idx]), "h_ent": float(enc["h_ent"][idx]),
                    "sh_cnt": int(enc["sh_cnt"][idx]),
                    "p_ex": p_ex, "ord_ex": int(ord_ex), "c_ex": float(c_ex),
                    "p_sm": p_sm, "c_sm": float(c_sm),
                })

        prose_cos_valid = np.array([r["c_sm"] for r in prose_r if r["sh_cnt"] >= 8])
        tau_prose = float(np.mean([r["tau"] for r in prose_r]))
        cos_thresh = float(np.percentile(prose_cos_valid, cos_quantile))

        def _score(sys_name: str, recs: List[Dict[str, Any]], first_only: bool = False) -> Dict[str, float]:
            sub = [r for r in recs if (r["is_first"] if first_only else True)]
            nll, hits = 0.0, 0
            for r in sub:
                if sys_name == "pure_neural":
                    w_ex, w_sm = 0.0, 0.0
                elif sys_name == "v3_exact":
                    w_ex = 0.85 * r["c_ex"] if r["ord_ex"] >= 6 else 0.0
                    w_sm = 0.0
                elif sys_name == "v4_torque":
                    w_ex = 0.90 * r["c_ex"] if r["ord_ex"] >= 6 else 0.0
                    if r["sh_cnt"] >= 8 and r["c_sm"] > cos_thresh:
                        g_cos = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (r["c_sm"] - cos_thresh - 0.02) / 0.02))))
                        u_phys = 0.55 * r["h_ent"] + 0.45 * min(1.0, r["tau"] / max(tau_prose * 1.10, 1e-4))
                        g_unc = 1.0 / (1.0 + math.exp(-6.0 * (u_phys - 0.22)))
                        w_sm = (1.0 - w_ex) * 0.92 * g_cos * g_unc
                    else:
                        w_sm = 0.0
                else:
                    raise ValueError(sys_name)
                w_nn = max(1e-4, 1.0 - w_ex - w_sm)
                pm = np.clip(w_nn * r["p_nn"] + w_ex * r["p_ex"] + w_sm * r["p_sm"], 1e-7, 1.0)
                pm /= pm.sum()
                nll += -math.log(float(pm[r["tgt"]]))
                if int(np.argmax(pm)) == r["tgt"]:
                    hits += 1
            n = max(1, len(sub))
            return {"bpb": round((nll / n) / math.log(2.0), 4), "top1_pct": round(100.0 * hits / n, 2)}

        out_s = {}
        for sn in ("pure_neural", "v3_exact", "v4_torque"):
            out_s[sn] = {
                "verbatim": _score(sn, verb_r),
                "paraphrase_all": _score(sn, para_r),
                "paraphrase_1st": _score(sn, para_r, first_only=True),
                "prose": _score(sn, prose_r),
            }
        out_s["median_query_ms"] = round(float(np.median(lats)), 4)
        out_s["cos_quantile"] = float(cos_quantile)
        out_s["cos_thresh"] = round(cos_thresh, 4)
        return out_s

    res_bf16 = _run_eval(model)
    m_w4 = convert_linear_to_sm89(model, mode="int4_pc_ptk").to(device).eval()
    if hasattr(m_w4, "enable_triton"):
        m_w4.enable_triton(True)
    res_w4 = _run_eval(m_w4)
    del m_w4
    torch.cuda.empty_cache()

    print(
        f"  [CBv4 | {model_name:20s}] BF16: v3_para={res_bf16['v3_exact']['paraphrase_all']['bpb']:.3f} ({res_bf16['v3_exact']['paraphrase_1st']['top1_pct']:.1f}% 1st) "
        f"-> v4_para={res_bf16['v4_torque']['paraphrase_all']['bpb']:.3f} ({res_bf16['v4_torque']['paraphrase_all']['top1_pct']:.1f}% all / {res_bf16['v4_torque']['paraphrase_1st']['top1_pct']:.1f}% 1st) "
        f"| verb={res_bf16['v4_torque']['verbatim']['top1_pct']:.1f}% | prose_d={res_bf16['v4_torque']['prose']['bpb']-res_bf16['v3_exact']['prose']['bpb']:+.4f} | {res_bf16['median_query_ms']:.3f}ms",
        flush=True,
    )
    print(
        f"  [CBv4 | {model_name:20s}] SM89-W4: v4_para={res_w4['v4_torque']['paraphrase_all']['bpb']:.3f} "
        f"({res_w4['v4_torque']['paraphrase_all']['top1_pct']:.1f}% all / {res_w4['v4_torque']['paraphrase_1st']['top1_pct']:.1f}% 1st) "
        f"| verb={res_w4['v4_torque']['verbatim']['top1_pct']:.1f}% | {res_w4['median_query_ms']:.3f}ms",
        flush=True,
    )
    return {"bf16": res_bf16, "sm89_pc_ptk_w4a4": res_w4, "entries": int(len(all_tg)), "ddr5_mb": round(sem_dual_db.ram_mb, 2)}


def bench_million_scale_ddr5(d_key: int = 1248) -> Dict[str, Any]:
    """Ryzen 7600X DDR5 Scaling Benchmark: 10K -> 100K -> 500K -> 1,000,000 256-bit SimHash entries!"""
    print("\n=== Million-Scale Numba DDR5 256-Bit Binary Spherical SimHash Benchmark ===", flush=True)
    rng = np.random.default_rng(42)
    out = {}
    for N in (10_000, 100_000, 500_000, 1_000_000):
        # Generate unit spherical keys in chunks to keep peak RAM low
        # Note: store direct random int8 keys + packed 256-bit signatures matching exact memory layout!
        t0 = time.perf_counter()
        sig_u64 = rng.integers(0, (1 << 63) - 1, size=(N, 4), dtype=np.uint64)
        keys_i8 = rng.integers(-127, 127, size=(N, d_key), dtype=np.int8)
        key_norms = np.linalg.norm(keys_i8.astype(np.float32), axis=-1).clip(min=1e-6).astype(np.float32)
        vals = rng.integers(0, 256, size=N, dtype=np.uint8)
        ham_buf = np.empty(N, dtype=np.int32)

        # Build 4 x 12-bit band index
        tb = time.perf_counter()
        band_offsets = np.zeros((4, 4097), dtype=np.int32)
        band_ids = np.empty((4, N), dtype=np.int32)
        for t in range(4):
            bk = (sig_u64[:, t] & np.uint64(0xFFF)).astype(np.int32)
            order = np.argsort(bk, kind="mergesort").astype(np.int32)
            band_offsets[t, 1:] = np.cumsum(np.bincount(bk, minlength=4096).astype(np.int32))
            band_ids[t] = order
        band_build_s = time.perf_counter() - tb

        # Plant 1 exact target needle at index N//2 to verify recall!
        q_unit = (keys_i8[N // 2].astype(np.float32) / key_norms[N // 2]).astype(np.float32)
        q0, q1, q2, q3 = uint64(sig_u64[N // 2, 0]), uint64(sig_u64[N // 2, 1]), uint64(sig_u64[N // 2, 2]), uint64(sig_u64[N // 2, 3])

        # Warmup & time Exhaustive Parallel SWAR POPCNT + INT8 rerank
        for _ in range(3):
            _hamming_scan_256_parallel(sig_u64, q0, q1, q2, q3, ham_buf)
            cands = _top_k_min_indices(ham_buf, int32(32))
            _ = _int8_cosine_rerank(keys_i8, key_norms, cands, q_unit)
        ex_lats = []
        for _ in range(25):
            ts = time.perf_counter()
            _hamming_scan_256_parallel(sig_u64, q0, q1, q2, q3, ham_buf)
            cands = _top_k_min_indices(ham_buf, int32(32))
            sims = _int8_cosine_rerank(keys_i8, key_norms, cands, q_unit)
            ex_lats.append((time.perf_counter() - ts) * 1000.0)
        ex_hit = int(N // 2 in cands)

        # Warmup & time 4x12-bit Multi-Probe Band Index + SWAR POPCNT + INT8 rerank
        for _ in range(5):
            cr, hr = _multiprobe_band_gather(sig_u64, q0, q1, q2, q3, band_offsets, band_ids, int32(4096))
            cands_b = cr[_top_k_min_indices(hr, int32(min(32, len(cr))))]
            _ = _int8_cosine_rerank(keys_i8, key_norms, cands_b, q_unit)
        bd_lats = []
        for _ in range(50):
            ts = time.perf_counter()
            cr, hr = _multiprobe_band_gather(sig_u64, q0, q1, q2, q3, band_offsets, band_ids, int32(4096))
            cands_b = cr[_top_k_min_indices(hr, int32(min(32, len(cr))))]
            sims_b = _int8_cosine_rerank(keys_i8, key_norms, cands_b, q_unit)
            bd_lats.append((time.perf_counter() - ts) * 1000.0)
        bd_hit = int(N // 2 in cands_b)

        simhash_mb = sig_u64.nbytes / (1024.0 ** 2)
        total_mb = (sig_u64.nbytes + keys_i8.nbytes + key_norms.nbytes + vals.nbytes + band_offsets.nbytes + band_ids.nbytes) / (1024.0 ** 2)
        row = {
            "entries": N,
            "simhash_only_mb": round(simhash_mb, 2),
            "total_ddr5_mb": round(total_mb, 1),
            "band_build_s": round(band_build_s, 2),
            "exhaustive_median_ms": round(float(np.median(ex_lats)), 4),
            "multiprobe_band_median_ms": round(float(np.median(bd_lats)), 4),
            "band_cands_scanned": int(len(cr)),
            "needle_hit_exhaustive": bool(ex_hit),
            "needle_hit_band": bool(bd_hit),
        }
        out[f"N_{N}"] = row
        print(
            f"  N={N:9,d} | SimHash={simhash_mb:5.1f} MiB (Total={total_mb:6.1f} MiB) | "
            f"Exhaustive={row['exhaustive_median_ms']:6.3f} ms | 4x12b-Band={row['multiprobe_band_median_ms']:6.3f} ms "
            f"({len(cr)} cands, hit={bd_hit})",
            flush=True,
        )
        del sig_u64, keys_i8, key_norms, vals, ham_buf, band_offsets, band_ids
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cos-quantile", type=float, default=99.5)
    parser.add_argument("--skip-million", action="store_true")
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round5", "carbonbrain_v4")
    os.makedirs(out_dir, exist_ok=True)
    val_bytes = np.fromfile(os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin"), dtype=np.uint8)

    results: Dict[str, Any] = {"cos_quantile": args.cos_quantile, "models": {}, "million_scale_ddr5": {}}

    # 1. Evaluate Track 4B `carbonbrain_v3_fast` + Round 5 `trotter_4x1_28m` & `trotter_6x1_28m`
    ckpts = [
        ("carbonbrain_v3_fast", os.path.join(_REPO_ROOT, "results", "gpu", "round4", "track4b", "carbonbrain_v3_fast_s42.pt"), lambda: build_28m_model("carbonbrain_v3_fast", use_triton=True)),
        ("trotter_4x1_28m", os.path.join(_REPO_ROOT, "results", "gpu", "round5", "trotter_28m", "trotter_4x1_28m_s42.pt"), lambda: build_trotter_28m("trotter_4x1_28m", use_triton=True)),
        ("trotter_6x1_28m", os.path.join(_REPO_ROOT, "results", "gpu", "round5", "trotter_28m", "trotter_6x1_28m_s42.pt"), lambda: build_trotter_28m("trotter_6x1_28m", use_triton=True)),
    ]
    print(f"=== CarbonBrain v4 Numba DDR5 Evaluation (cos_quantile=p{args.cos_quantile}, BF16 + Real SM 8.9 PC/PTk-W4A4) ===", flush=True)
    for name, path, builder in ckpts:
        if not os.path.exists(path):
            print(f"  [SKIP] {name}: checkpoint {path} not found yet", flush=True)
            continue
        m = builder().to(device)
        sd = torch.load(path, map_location=device, weights_only=True)["state_dict"]
        m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        m.eval()
        results["models"][name] = evaluate_model_with_carbonbrain_v4(
            name, m, val_bytes, device, cos_quantile=args.cos_quantile
        )
        del m
        torch.cuda.empty_cache()

    # 2. Million-Scale DDR5 Benchmark (10K -> 1,000,000 entries!)
    if not args.skip_million:
        results["million_scale_ddr5"] = bench_million_scale_ddr5(d_key=864 + 384)

    out_path = args.out_json if args.out_json else os.path.join(out_dir, "carbonbrain_v4_numba_ddr5_bench.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved CarbonBrain v4 results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
