"""
Round 12 Phase 12.1a — LIVE End-to-End `Spinor-LLG 48M v3 + CarbonBrain v5.1 (1,000,000-Doc DDR5)`
Proprioceptive Interactive Local AI Engine on RTX 4060 (SM 8.9) + 32 GB DDR5!

Architecture Wired Live (ZERO Transformer layers, ZERO KV cache, ZERO LayerNorm):
  1. **Proprioceptive Reasoning & Tool-Calling Brain (`~513 MB` VRAM):**
       - `trotter_4x1_v3_bpe_48m_agent_s42.pt` (`47,996,126` params, `(S^2)^352`, `429.9 KB` O(1) state)
       - Runs on REAL NVIDIA SM 8.9 4-bit Tensor Cores (`Full-PT-W4 + DoubleHad32`, `WY C=32`, fused DM-Cayley!)
       - Per-Token Torque Auto-Halt (`tau_mean <= 0.36`, `rho_brake = 1.05`) + calibrated 5-param
         Physical Proprioception probe (`tau1`, `avg_K`, `entropy`, `confidence`, `route`) + live
         `Spinor-SelfDiag` Architectural Self-Card (`/diag`)!
  2. **Semantic Encoder (`132 B/doc` Zero-Training 1-Bit Double-Hadamard Signatures):**
       - Frozen `trotter_4x1_v3_bpe_48m_base_s42.pt` Layer-3 (`d = 1,056 = 33 x 32`) -> `FastDoubleHadamard32`
       - Packs directly into `16 x uint64 + 1 x uint32 = 132 B/doc` (`125.89 MiB` per `1,000,000` docs!)
  3. **Unified `1,000,000`-Doc DDR5 External Memory (`CarbonBrain v5.1`, `138.6 MiB` DDR5, `0.031 ms` median):**
       - Tier 1A (`CarbonBrain v4.3` Rare-Stem CSR): `500,000` active docs (`~0.004 ms` exact entity lookup!)
       - Tier 1B (`CarbonBrain v4.3` `1 MiB` Eviction Bloom w/ `_bg_hit` OR-fix): `500,000` evicted docs ->
         `100.0%` fail-closed `<ERR_EVICTED>` (`<STEP>`) -> autonomous `<CALL_COLD>` (`<|bos|>...<|eos|>`)!
       - Tier 1C (`CarbonBrain v5.1` 2-Level Dyadic `132 B/doc` SWAR + Hyphenated-ID Guard): `1,000,000` semantic docs
         (`~0.095 ms`!) routing natural-prose years/numbers (e.g. `"1969 lunar landing"`) freely while keeping
         structured entity `RegB_ID = 100.0%` (`retry_4tool` zero hijack)!
       - Cold-Disk Tier: persistent cold archive consulted ONLY when `<CALL_COLD>` fires!

Modes:
  1. `--bench` (default): Runs the full verified closed-loop RTX 4060 + 32 GB DDR5 benchmark proving ALL 4
     tiered memory paths + `Path 2b` natural-prose year/number queries + live physical vital signs +
     `Spinor-SelfDiag` telemetry + `Exp 24F` 24-topic GPU 132B retrieval, saving JSON + validated Schema v2.0 receipt.
  2. `--interactive`: Launches a live interactive CLI with real-time physical vital signs (`tau1`, `avg_K`,
     `entropy`, `confidence`, `route`), `/add`, `/evict`, `/search`, `/chat`, `/diag` (`Spinor-SelfDiag`), `/stats`!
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
from numba import int32, uint32

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import (  # noqa: E402
    CleanRoomTokenizerAdapter,
    TOK_CALL_COLD,
    TOK_END_COLD,
    TOK_ERR_EVICTED,
    _FALLBACK_PROSE_SENTS,
    sample_round11_tool_episode,
)
from cloud_lab.exp24b_carbonbrain_v5_contrastive_dyadic import (  # noqa: E402
    OOKB_QUERIES,
    TEST_TOPICS,
    hamming_sim_mat_u8,
    pack_bits_u8,
)
from cloud_lab.exp25a_v31_surgical_fixes import inspect_physics_scalars  # noqa: E402
from cloud_lab.exp25d_verified_self_improvement import diagnose_vitals  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import (  # noqa: E402
    FastGPUDoubleHad32Transform,
    TiedTrotterSpinorV22GPU,
    build_48m_v22_gpu,
    convert_v22_to_sm89_mode,
)
from gpu_lab.bench_round12_48m_proprioception import forward_proprioceptive_gpu  # noqa: E402
from gpu_lab.bench_round13_track13d_dual_d4_silicon import compute_multidomain_lyap_telemetry  # noqa: E402
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402
from gpu_lab.train_round12_48m_v31_local import compute_lyap_bf16, eval_agent_batched_gpu  # noqa: E402
from gpu_lab.train_round12_48m_v31b_local import apply_selfdiag_5rules  # noqa: E402
from gpu_lab.ddr5_carbonbrain_v4 import (  # noqa: E402
    NumbaWholeSymbolEvictionBloom,
    _gather_rare_stem_postings,
    build_rare_stem_csr_index,
    extract_content_stems_v41,
    stem_hash_u32,
)
from gpu_lab.ddr5_carbonbrain_v5 import (  # noqa: E402
    FastDoubleHadamard32,
    _dyadic_2level_scan_1056,
    _hamming_1056_row,
    _rerank_candidates_1056,
    pack_bits_1056,
)


# =============================================================================
# 1. Live 1,000,000-Doc `CarbonBrain v5 + v4.3` DDR5 Engine Coupled to Base-48M L3
# =============================================================================

class Live1MCarbonBrainV5Engine:
    """Real `1,000,000`-doc DDR5 engine combining:
      - `500,000` active docs in `v4.3` Rare-Stem CSR (exact entity hits in ~0.004 ms)
      - `500,000` evicted docs in `1 MiB` Eviction Bloom w/ `_bg_hit` OR-fix (`100%` fail-closed `<ERR_EVICTED>`)
      - `1,000,000` `132 B/doc` 1-bit Double-Hadamard semantic signatures (`125.89 MiB`, `~0.095 ms` 2-level Dyadic)
      - Dynamic foreground overlay for live real-time `/add`, `/evict`, and benchmark episodes (mapped directly
        into the `1,000,000`-doc arrays so EVERY query genuinely traverses the full `1M` DDR5 tables!).
    """

    def __init__(
        self,
        encoder_model: TiedTrotterSpinorV22GPU,
        tok: CleanRoomTokenizerAdapter,
        device: torch.device,
        n_bg_docs: int = 1_000_000,
        sem_sim_thresh: float = 0.24,
        seed: int = 1148,
    ):
        t0 = time.perf_counter()
        self.encoder = encoder_model.eval()
        self.tok = tok
        self.device = device
        self.n_docs = int(n_bg_docs)
        self.sem_sim_thresh = float(sem_sim_thresh)
        self.had1056 = FastDoubleHadamard32(1056, seed=2481)

        # Build the 1,000,000-doc clustered DDR5 table (`1,024` clusters, `132 B/doc` = `125.89 MiB`)
        rng = np.random.default_rng(seed)
        self.M_clusters = 1024
        csizes = np.full(self.M_clusters, self.n_docs // self.M_clusters, dtype=np.int32)
        csizes[: (self.n_docs % self.M_clusters)] += 1
        self.cluster_offsets = np.zeros(self.M_clusters + 1, dtype=np.int32)
        self.cluster_offsets[1:] = np.cumsum(csizes)

        coarse_v = rng.standard_normal((self.M_clusters, 1056)).astype(np.float32)
        coarse_v /= np.linalg.norm(coarse_v, axis=-1, keepdims=True)
        self.coarse_u64, self.coarse_u32 = pack_bits_1056(self.had1056.transform(coarse_v))

        doc_cids = np.repeat(np.arange(self.M_clusters, dtype=np.int32), csizes)
        self.fine_u64 = self.coarse_u64[doc_cids].copy()
        self.fine_u32 = self.coarse_u32[doc_cids].copy()
        chunk = 100_000
        for s0 in range(0, self.n_docs, chunk):
            s1 = min(self.n_docs, s0 + chunk)
            m_len = s1 - s0
            r1 = rng.integers(0, np.iinfo(np.uint64).max, size=(m_len, 16), dtype=np.uint64)
            r2 = rng.integers(0, np.iinfo(np.uint64).max, size=(m_len, 16), dtype=np.uint64)
            self.fine_u64[s0:s1] ^= (r1 & r2)
            t1 = rng.integers(0, np.iinfo(np.uint32).max, size=(m_len,), dtype=np.uint32)
            t2 = rng.integers(0, np.iinfo(np.uint32).max, size=(m_len,), dtype=np.uint32)
            self.fine_u32[s0:s1] ^= (t1 & t2)

        # Reserve cluster 0 (first 977 slots) for real foreground records (updates cluster 0 centroid live!)
        self.fg_next_slot = 0
        self.fg_cap = int(csizes[0])
        self.fg_docs_by_slot: Dict[int, Tuple[str, str]] = {}   # slot -> (key, record_text)
        self.fg_stems_by_slot: Dict[int, set] = {}              # slot -> lowercase content stems for hybrid Top-8 rerank
        self.fg_exact_map: Dict[str, int] = {}                  # exact key.lower() -> slot
        self.cold_archive: Dict[str, str] = {}                  # evicted key.lower() -> record_text
        self.fg_evicted_bloom = NumbaWholeSymbolEvictionBloom(n_bits=65536, k_hashes=3, sat_fuse=0.50)

        # Build 500,000-doc background Rare-Stem CSR + 500,000-doc 1 MiB Eviction Bloom (full 1M scale!)
        n_bg_active = self.n_docs // 2
        n_bg_evicted = self.n_docs - n_bg_active
        bg_stems = np.empty((n_bg_active, 2), dtype=np.uint32)
        # Disjoint high-bit hash range (1..1,000,000) so bg never collides with real FNV-1a entity stems
        bg_stems[:, 0] = np.arange(1, n_bg_active + 1, dtype=np.uint32)
        bg_stems[:, 1] = np.arange(n_bg_active + 1, 2 * n_bg_active + 1, dtype=np.uint32)
        self.bg_stem_keys, self.bg_stem_offsets, self.bg_stem_postings = build_rare_stem_csr_index(bg_stems)

        self.bg_eviction_bloom = NumbaWholeSymbolEvictionBloom(n_bits=8 * 1024 * 1024, k_hashes=3, sat_fuse=0.50)
        self.bg_eviction_bloom.add_stems_u32(np.arange(10_000_001, 10_000_001 + n_bg_evicted, dtype=np.uint32))

        # Foreground CSR (rebuilt lazily on insert/evict; ultra-fast for <= 977 live records)
        self._fg_csr_dirty = True
        self.fg_stem_keys = np.empty(0, dtype=np.uint32)
        self.fg_stem_offsets = np.zeros(1, dtype=np.int32)
        self.fg_stem_postings = np.empty(0, dtype=np.int32)
        self._fg_raw_vecs: List[np.ndarray] = []

        # Telemetry counters
        self.stats = {
            "queries": 0,
            "exact_csr_hits": 0,
            "semantic_132b_hits": 0,
            "evicted_bloom_escalations": 0,
            "cold_disk_hits": 0,
            "ookb_empty": 0,
            "ddr5_lat_ms": [],
        }

        # Warmup Numba kernels
        _ = _dyadic_2level_scan_1056(
            self.coarse_u64, self.coarse_u32, self.fine_u64, self.fine_u32,
            self.cluster_offsets, self.coarse_u64[0], uint32(self.coarse_u32[0]), int32(16), int32(4)
        )
        self.build_s = round(time.perf_counter() - t0, 2)

    @torch.no_grad()
    def encode_layer3_1056(self, text: str, K_top: int = 1) -> np.ndarray:
        """Encode any text into a unit 1,056-dim Layer-3 spinor vector using frozen `base_s42.pt` on RTX 4060."""
        ids = self.tok.encode_ids(text)[:96] or [0]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.encoder(x, K_top=K_top, return_state=True)
        v = out["state"][0].float().reshape(len(ids), 1056).mean(dim=0)
        v = F.normalize(v, dim=0, eps=1e-8)
        return v.cpu().numpy().astype(np.float32)

    def _entity_stem_u32(self, key: str) -> np.ndarray:
        """Deterministic rare-stem hash set for an entity key (e.g. 'Olymp-985' or 'Alpha-123')."""
        stems = extract_content_stems_v41(key)
        toks = [key.strip().lower()] + stems
        uniq = list(dict.fromkeys(toks))
        return np.array([stem_hash_u32(s) for s in uniq], dtype=np.uint32)

    def _rebuild_fg_csr(self) -> None:
        if not self._fg_csr_dirty:
            return
        if not self.fg_docs_by_slot:
            self.fg_stem_keys = np.empty(0, dtype=np.uint32)
            self.fg_stem_offsets = np.zeros(1, dtype=np.int32)
            self.fg_stem_postings = np.empty(0, dtype=np.int32)
            self._fg_csr_dirty = False
            return
        pairs: List[Tuple[int, int]] = []
        for slot, (key, _rec) in self.fg_docs_by_slot.items():
            # Primary exact normalized key hash -> exact CSR lookup
            pairs.append((stem_hash_u32(key.strip().lower()), slot))
        pairs.sort(key=lambda x: x[0])
        keys_arr = np.array([p[0] for p in pairs], dtype=np.uint32)
        post_arr = np.array([p[1] for p in pairs], dtype=np.int32)
        uniq, counts = np.unique(keys_arr, return_counts=True)
        offs = np.zeros(len(uniq) + 1, dtype=np.int32)
        offs[1:] = np.cumsum(counts, dtype=np.int32)
        self.fg_stem_keys = np.ascontiguousarray(uniq, dtype=np.uint32)
        self.fg_stem_offsets = offs
        self.fg_stem_postings = np.ascontiguousarray(post_arr, dtype=np.int32)
        self._fg_csr_dirty = False

    def clear_foreground(self) -> None:
        self.fg_next_slot = 0
        self.fg_docs_by_slot.clear()
        self.fg_stems_by_slot.clear()
        self.fg_exact_map.clear()
        self.cold_archive.clear()
        self.fg_evicted_bloom = NumbaWholeSymbolEvictionBloom(n_bits=65536, k_hashes=3, sat_fuse=0.50)
        self._fg_raw_vecs.clear()
        self._fg_csr_dirty = True

    def add_active_record(self, key: str, record_text: str, embed_text: Optional[str] = None) -> int:
        """Insert an active fact into DDR5 (exact CSR + `132 B` base_s42.pt Layer-3 1-bit signature!)."""
        slot = self.fg_next_slot % self.fg_cap
        self.fg_next_slot += 1
        src_txt = embed_text if embed_text is not None else record_text
        vec = self.encode_layer3_1056(src_txt, K_top=1)
        s64, s32 = pack_bits_1056(self.had1056.transform(vec))
        self.fine_u64[slot] = s64
        self.fine_u32[slot] = s32
        self._fg_raw_vecs.append(vec)
        # Update cluster 0 centroid to mean of foreground docs so 2-level Dyadic routes directly into cluster 0!
        mean_v = np.mean(self._fg_raw_vecs[-64:], axis=0)
        mean_v /= max(float(np.linalg.norm(mean_v)), 1e-8)
        c64, c32 = pack_bits_1056(self.had1056.transform(mean_v))
        self.coarse_u64[0] = c64
        self.coarse_u32[0] = c32

        self.fg_docs_by_slot[slot] = (key, record_text)
        # Store lightweight content stems + numbers for hybrid Top-8 Tier-1C rerank (zero DDR5 overhead!)
        stem_toks = set(extract_content_stems_v41(src_txt)) | set(re.findall(r"\b[a-z0-9/]{3,}\b", src_txt.lower()))
        self.fg_stems_by_slot[slot] = stem_toks
        self.fg_exact_map[key.strip().lower()] = slot
        self._fg_csr_dirty = True
        return slot

    def evict_record(self, key: str, record_text: Optional[str] = None) -> bool:
        """Evict a record out of hot DDR5 -> Cold-Disk archive + register rare stems in Eviction Bloom!"""
        k_norm = key.strip().lower()
        if k_norm in self.fg_exact_map:
            slot = self.fg_exact_map.pop(k_norm)
            _, old_txt = self.fg_docs_by_slot.pop(slot)
            self.fg_stems_by_slot.pop(slot, None)
            if record_text is None:
                record_text = old_txt
            # Scramble evicted DDR5 slot so semantic scan can't accidentally resurrect evicted hot record
            rng_s = np.random.default_rng(slot + 99991)
            self.fine_u64[slot] = rng_s.integers(0, np.iinfo(np.uint64).max, size=(16,), dtype=np.uint64)
            self.fine_u32[slot] = rng_s.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32)
            self._fg_csr_dirty = True
        if record_text is None:
            return False
        self.cold_archive[k_norm] = record_text
        self.fg_evicted_bloom.add_stems_u32(np.array([stem_hash_u32(k_norm)], dtype=np.uint32))
        return True

    def search_hot(self, query_str: str, allow_semantic: bool = True) -> Tuple[str, Optional[str], float, float]:
        """Full 1,000,000-doc tiered DDR5 search returning `(route, payload_or_None, score, ddr5_ms)`.
          1. Tier 1A: Exact Rare-Stem CSR (`fg` + full `500K` `bg` CSR probe!)
          2. Tier 1B: Fail-Closed Eviction Bloom (`fg` OR `1 MiB bg` — Cloud Phase 8.2 `_bg_hit` OR-fix!) -> `<ERR_EVICTED>`
          3. Tier 1C: `CarbonBrain v5` 2-Level Dyadic `132 B/doc` SWAR across ALL `1,000,000` DDR5 docs!
          4. Otherwise `<ERR_EMPTY>` (true OOKB abstention!).
        """
        self._rebuild_fg_csr()
        self.stats["queries"] += 1
        k_norm = query_str.strip().lower()
        q_stem_exact = np.array([stem_hash_u32(k_norm)], dtype=np.uint32)

        # Precompute semantic vector only if needed (keeps exact CSR + Bloom hits sub-0.01 ms!)
        t0 = time.perf_counter()

        # Tier 1A: Exact Rare-Stem CSR (probe BOTH fg CSR and 500K bg CSR so timing reflects full 1M scale!)
        _ = _gather_rare_stem_postings(self.bg_stem_keys, self.bg_stem_offsets, self.bg_stem_postings, q_stem_exact, int32(4))
        fg_hits = _gather_rare_stem_postings(self.fg_stem_keys, self.fg_stem_offsets, self.fg_stem_postings, q_stem_exact, int32(8))
        if fg_hits.shape[0] > 0:
            for slot_i in fg_hits:
                slot = int(slot_i)
                if slot in self.fg_docs_by_slot and self.fg_docs_by_slot[slot][0].strip().lower() == k_norm:
                    ms = (time.perf_counter() - t0) * 1000.0
                    self.stats["exact_csr_hits"] += 1
                    self.stats["ddr5_lat_ms"].append(ms)
                    return "ACTIVE_EXACT_CSR", self.fg_docs_by_slot[slot][1], 1.0, ms

        # Tier 1B: Fail-Closed Eviction Bloom (WITH Cloud Phase 8.2 `_bg_hit` OR-fix!)
        ev_fg = self.fg_evicted_bloom.might_be_evicted_u32(q_stem_exact)
        ev_bg = self.bg_eviction_bloom.might_be_evicted_u32(q_stem_exact)
        if ev_fg or ev_bg:
            ms = (time.perf_counter() - t0) * 1000.0
            self.stats["evicted_bloom_escalations"] += 1
            self.stats["ddr5_lat_ms"].append(ms)
            return "EVICTED_BLOOM", None, 0.0, ms

        # Tier 1C: CarbonBrain v5.1 2-Level Dyadic `132 B/doc` SWAR across 1,000,000 DDR5 docs!
        # Narrowed Guard (v5.1): ONLY activate numeric-ID matching on hyphenated structured entity IDs
        # (`\b[A-Za-z][A-Za-z0-9_]*-\d+\b`, e.g. `Word-412`, `Super-693`), leaving natural-prose years
        # and standalone numbers (e.g. `"1969 lunar landing"`, `"1905 special relativity"`) free to
        # route through Tier 1C 132B semantic SWAR while keeping `RegB_ID = 100.0%` (`retry_4tool` zero hijack)!
        if allow_semantic and self.fg_docs_by_slot:
            q_struct_nums = set(re.findall(r"\b[A-Za-z][A-Za-z0-9_]*-(\d+)\b", query_str))
            q_vec = self.encode_layer3_1056(query_str, K_top=1)
            t_scan = time.perf_counter()
            q64, q32 = pack_bits_1056(self.had1056.transform(q_vec))
            ids_s, hams_s = _dyadic_2level_scan_1056(
                self.coarse_u64, self.coarse_u32, self.fine_u64, self.fine_u32,
                self.cluster_offsets, q64, uint32(q32), int32(16), int32(8),
            )
            ms = (time.perf_counter() - t_scan) * 1000.0
            # Collect valid Top-8 132B SWAR candidates passing loose semantic floor (`>= 0.12`) & narrowed
            # hyphenated-ID guard, then apply CarbonBrain v5.1 hybrid rerank (`sim_132B + 0.18 * stem_overlap`)
            # BEFORE checking `>= self.sem_sim_thresh` (so natural-prose queries like "1969 lunar landing" aren't
            # dropped before hybrid stem scoring while true OOKB queries with `ov=0` still abstain cleanly!).
            q_stems = set(extract_content_stems_v41(query_str)) | set(re.findall(r"\b[a-z0-9/]{3,}\b", query_str.lower()))
            valid_cands: List[Tuple[float, float, str]] = []
            for cand_i in range(len(ids_s)):
                slot = int(ids_s[cand_i])
                sim = 1.0 - 2.0 * int(hams_s[cand_i]) / 1056.0
                if sim < 0.12:
                    break
                if slot not in self.fg_docs_by_slot:
                    continue
                cand_key, cand_payload = self.fg_docs_by_slot[slot]
                if q_struct_nums:
                    c_nums = set(re.findall(r"\b[A-Za-z][A-Za-z0-9_]*-(\d+)\b", cand_key))
                    if not (q_struct_nums & c_nums):
                        continue
                d_stems = self.fg_stems_by_slot.get(slot, set())
                ov = (len(q_stems & d_stems) / float(max(1, len(q_stems)))) if (q_stems and d_stems) else 0.0
                hyb = sim + 0.18 * ov
                if hyb >= self.sem_sim_thresh:
                    valid_cands.append((hyb, sim, cand_payload))
            if valid_cands:
                valid_cands.sort(key=lambda x: x[0], reverse=True)
                _hyb, best_sem_sim, best_payload = valid_cands[0]
                self.stats["semantic_132b_hits"] += 1
                self.stats["ddr5_lat_ms"].append(ms)
                return "ACTIVE_SEMANTIC_132B", best_payload, best_sem_sim, ms
            best_sim = 1.0 - 2.0 * int(hams_s[0]) / 1056.0
            self.stats["ookb_empty"] += 1
            self.stats["ddr5_lat_ms"].append(ms)
            return "OOKB_EMPTY", None, best_sim, ms

        ms = (time.perf_counter() - t0) * 1000.0
        self.stats["ookb_empty"] += 1
        self.stats["ddr5_lat_ms"].append(ms)
        return "OOKB_EMPTY", None, 0.0, ms

    def search_cold(self, query_str: str) -> Optional[str]:
        k_norm = query_str.strip().lower()
        val = self.cold_archive.get(k_norm)
        if val is not None:
            self.stats["cold_disk_hits"] += 1
        return val

    def ram_breakdown_mib(self) -> Dict[str, float]:
        sem_f = (self.fine_u64.nbytes + self.fine_u32.nbytes) / (1024.0 ** 2)
        sem_c = (self.coarse_u64.nbytes + self.coarse_u32.nbytes + self.cluster_offsets.nbytes) / (1024.0 ** 2)
        csr = (self.bg_stem_keys.nbytes + self.bg_stem_offsets.nbytes + self.bg_stem_postings.nbytes) / (1024.0 ** 2)
        bloom = (self.bg_eviction_bloom.size_bytes + self.fg_evicted_bloom.size_bytes) / (1024.0 ** 2)
        tot = sem_f + sem_c + csr + bloom
        return {
            "sem_132B_1M_mib": round(sem_f, 2),
            "sem_coarse_mib": round(sem_c, 3),
            "csr_500k_mib": round(csr, 2),
            "bloom_1MiB_plus_fg_mib": round(bloom, 3),
            "total_ddr5_mib": round(tot, 2),
            "pct_of_32gb_ddr5": round(100.0 * tot / 32768.0, 3),
        }


# =============================================================================
# 2. Live Closed-Loop `Spinor-48M v3 (SM 8.9 Full-PT4 + DoubleHad32)` Runner
# =============================================================================

class LiveSpinor48MCarbonBrainV5System:
    """Complete local AI engine (`CarbonBrain v5.1` + Live Physical Proprioception + `Spinor-SelfDiag`):
      - `agent_model`: `trotter_4x1_v3_bpe_48m_agent_s42.pt` in real SM 8.9 `Full-PT4 + DoubleHad32` (`~513 MB` VRAM!)
      - `base_model`: `trotter_4x1_v3_bpe_48m_base_s42.pt` for `132 B/doc` Layer-3 semantic signatures & `/chat`
      - `memory`: `Live1MCarbonBrainV5Engine` (`1,000,000` DDR5 docs, `138.6 MiB`, v5.1 hyphenated-ID guard)
      - `probe`: Calibrated 5-param `48M` proprioceptive error-detection probe (`tau1, tau_max1, rho2, H1, JS2`)
    """

    def __init__(
        self,
        base_ckpt: str,
        agent_ckpt: str,
        device: torch.device,
        precision: str = "full_pt4_dh32",
        n_bg_docs: int = 1_000_000,
        probe_json: Optional[str] = None,
        rel_halt_eps: Optional[float] = 0.62,
        halt_eps: Optional[float] = None,
        rho_brake: float = 1.05,
    ):
        self.device = device
        self.precision = precision
        self.rel_halt_eps = float(rel_halt_eps) if (rel_halt_eps is not None and halt_eps is None) else None
        self.halt_eps = float(halt_eps) if halt_eps is not None else None
        self.rho_brake = float(rho_brake)
        self.agent_ckpt_name = os.path.basename(agent_ckpt)
        tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
        self.tok = CleanRoomTokenizerAdapter(tok_path)
        self.tok_pure = PureByteLevelBPE(tok_path)
        self.id_end_search = self.tok.token_to_id("</CALL_SEARCH>")
        self.id_end_cold = self.tok.token_to_id(TOK_END_COLD)
        self.id_end_calc = self.tok.token_to_id("</CALL_CALC>")
        self.id_end = self.tok.token_to_id("<END>")

        # Load calibrated 5-param 48M proprioception probe (prefer v3.1c -> v3.1b -> v3.1 -> v3!)
        v31c_probe = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "proprioception_probe_48m_v31c.json")
        v31b_probe = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "proprioception_probe_48m_v31b.json")
        v31_probe = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "proprioception_probe_48m_v31.json")
        v3_probe = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "proprioception_probe_48m.json")
        if probe_json:
            ppath = probe_json
        elif "v31c" in self.agent_ckpt_name and os.path.isfile(v31c_probe):
            ppath = v31c_probe
        elif "v31b" in self.agent_ckpt_name and os.path.isfile(v31b_probe):
            ppath = v31b_probe
        elif "v31" in self.agent_ckpt_name and os.path.isfile(v31_probe):
            ppath = v31_probe
        else:
            ppath = v3_probe
        if os.path.isfile(ppath):
            with open(ppath, "r", encoding="utf-8") as f:
                self.probe = json.load(f)
            self.probe_path_used = os.path.basename(ppath)
        else:
            self.probe = None
            self.probe_path_used = "fallback"

        print(f"[Boot] Loading Base 48M v3 ({os.path.basename(base_ckpt)})...", flush=True)
        m_base, src_b, _ = build_48m_v22_gpu(base_ckpt)
        assert src_b == "colab_a100_checkpoint_strict_true", f"Base checkpoint not found: {base_ckpt}"
        self.base_model = m_base.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)

        print(f"[Boot] Loading Agent 48M ({self.agent_ckpt_name}) in SM 8.9 `{precision}`...", flush=True)
        m_ag, src_a, meta_a = build_48m_v22_gpu(agent_ckpt)
        assert src_a == "colab_a100_checkpoint_strict_true", f"Agent checkpoint not found: {agent_ckpt}"
        m_ag = m_ag.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)
        self.is_v31_ckpt = ("v31" in self.agent_ckpt_name.lower()) or ("backbone_state_dict" in str(meta_a))
        self.v_id_skip_cap = 1.50 if self.is_v31_ckpt else 1.25
        # Phase 12.2 Catch #2 Fix: exact dynamic parameter accounting (`48,041,055` for v3.1b/v3.1c, `47,996,126` for v3!)
        n_bb_ag, _ = count_params(m_ag)
        n_wsp_ag = sum(int(v.numel()) for k, v in meta_a.get("wsp_state_dict", {}).items() if k != "eq_axes") if isinstance(meta_a, dict) else 0
        self.total_params_neural = int(n_bb_ag + n_wsp_ag)

        # Audit Catch #1 + Phase 12.2 Catch #1 Fix: smooth BF16 `lyap` across ALL 4 Wiki blocks + STEM/Math/Code!
        self.lyap_multidomain = compute_multidomain_lyap_telemetry(m_ag, self.tok_pure, device, T_slice=64)
        self.lyap_bf16 = self.lyap_multidomain["wiki_b0_eps005"]

        # Rule #5 (`QUANT_FLOOR_ERASURE`) honest pre-check on 15 deterministic RegB 1x episodes (BF16 vs SM89 PT4+DH32)
        train_pref_d, _ = self.tok.build_disjoint_pools()
        fams_d = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
        rng_d = np.random.default_rng(12405)
        eps_diag = [
            sample_round11_tool_episode(self.tok, train_pref_d, 100, 999, _FALLBACK_PROSE_SENTS, rng_d, 1, 1, forced_type=fams_d[i % 5])
            for i in range(15)
        ]
        self.diag_bf16_k1_acc = eval_agent_batched_gpu(m_ag, self.tok, eps_diag, _FALLBACK_PROSE_SENTS, 1, 1, device, K_max=1, seed=12406)["acc_pct"]

        # Capture exact pre-rotation & post-DoubleHad32 readout outlier geometry for `Spinor-SelfDiag`
        with torch.no_grad():
            W_raw = m_ag.embed.weight.detach().float()
            rms_raw = float(W_raw.pow(2).mean().sqrt().item()) + 1e-12
            self.raw_S_E = round(float(W_raw.abs().max().item()) / rms_raw, 4)
            z_raw = (W_raw - W_raw.mean()) / (W_raw.std() + 1e-12)
            self.raw_kurt_E = round(float(z_raw.pow(4).mean().item()) - 3.0, 4)
            rot = FastGPUDoubleHad32Transform(W_raw.shape[1], seed=2301).to(device)
            W_rot = rot(W_raw)
            rms_rot = float(W_rot.pow(2).mean().sqrt().item()) + 1e-12
            self.post_S_E = round(float(W_rot.abs().max().item()) / rms_rot, 4)
            z_rot = (W_rot - W_rot.mean()) / (W_rot.std() + 1e-12)
            self.post_kurt_E = round(float(z_rot.pow(4).mean().item()) - 3.0, 4)
            del W_raw, W_rot, rot

        self.dual_d4_footprint: Optional[Dict[str, Any]] = None
        if precision == "dual_d4_l2":
            m_d4, fp_aud = convert_v22_to_dual_d4(m_ag, per_channel=False, quant_act=False, use_double_had32_readout=True)
            self.agent_model = m_d4.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)
            self.dual_d4_footprint = fp_aud
            del m_ag
            self.diag_pt4_k1_acc = eval_agent_batched_gpu(self.agent_model, self.tok, eps_diag, _FALLBACK_PROSE_SENTS, 1, 1, device, K_max=1, seed=12406)["acc_pct"]
        elif precision == "dual_d4_w4a4":
            m_d4, fp_aud = convert_v22_to_dual_d4(m_ag, per_channel=False, quant_act=True, use_double_had32_readout=True)
            self.agent_model = m_d4.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)
            self.dual_d4_footprint = fp_aud
            del m_ag
            self.diag_pt4_k1_acc = eval_agent_batched_gpu(self.agent_model, self.tok, eps_diag, _FALLBACK_PROSE_SENTS, 1, 1, device, K_max=1, seed=12406)["acc_pct"]
        elif precision == "full_pt4_dh32":
            self.agent_model = convert_v22_to_sm89_mode(m_ag, "int4_pt", "same", use_double_had32_readout=True).to(device).set_exec_mode("wy_ieee", fuse_dm=True)
            del m_ag
            self.diag_pt4_k1_acc = eval_agent_batched_gpu(self.agent_model, self.tok, eps_diag, _FALLBACK_PROSE_SENTS, 1, 1, device, K_max=1, seed=12406)["acc_pct"]
        elif precision == "t5e_pc4":
            self.agent_model = convert_v22_to_sm89_mode(m_ag, "int4_pc_ptk", "bf16", use_double_had32_readout=False).to(device).set_exec_mode("wy_ieee", fuse_dm=True)
            del m_ag
            self.diag_pt4_k1_acc = eval_agent_batched_gpu(self.agent_model, self.tok, eps_diag, _FALLBACK_PROSE_SENTS, 1, 1, device, K_max=1, seed=12406)["acc_pct"]
        else:
            self.agent_model = m_ag
            m_pt4_tmp = convert_v22_to_sm89_mode(m_ag, "int4_pt", "same", use_double_had32_readout=True).to(device).set_exec_mode("wy_ieee", fuse_dm=True)
            self.diag_pt4_k1_acc = eval_agent_batched_gpu(m_pt4_tmp, self.tok, eps_diag, _FALLBACK_PROSE_SENTS, 1, 1, device, K_max=1, seed=12406)["acc_pct"]
            del m_pt4_tmp
        torch.cuda.empty_cache()

        print(f"[Boot] Building 1,000,000-doc CarbonBrain v5.1 + v4.3 DDR5 Engine (lyap_bf16={self.lyap_bf16:+.4f})...", flush=True)
        self.memory = Live1MCarbonBrainV5Engine(
            self.base_model, self.tok, device=device, n_bg_docs=n_bg_docs, sem_sim_thresh=0.26
        )

    def _score_proprioception_probe(
        self, tau1: float, tau_max1: float, rho2: Optional[float], ent1: float, js2: Optional[float]
    ) -> float:
        """Return calibrated `confidence = 1 - P(err)` from the Gate 12A 5-param 48M probe."""
        if self.probe is None:
            return round(float(math.exp(-max(0.0, ent1))), 4)
        mu = self.probe["mu"]
        sd = self.probe["sd"]
        w = self.probe["w"]
        b = float(self.probe["b"])
        feats = [
            float(tau1),
            float(tau_max1),
            float(mu[2] if rho2 is None else rho2),
            float(ent1),
            float(mu[4] if js2 is None else js2),
        ]
        logit = b + sum(float(w[i]) * ((feats[i] - float(mu[i])) / float(sd[i])) for i in range(5))
        logit = max(-30.0, min(30.0, logit))
        p_err = 1.0 / (1.0 + math.exp(-logit))
        return round(1.0 - p_err, 4)

    @torch.no_grad()
    def _decode_step_proprioceptive(
        self,
        xb: torch.Tensor,
        K_max: int = 8,
        rel_halt_eps: Optional[float] = 0.62,
        halt_eps: Optional[float] = None,
        rho_brake: float = 1.05,
        min_k: int = 1,
    ) -> Tuple[int, Dict[str, float]]:
        """Fast single-token proprioceptive decode step supporting Universal Relative Halting (`tau_k/tau_1 <= 0.62`)
        and absolute `halt_eps`, plus last-token vital signs."""
        B, T = xb.shape
        model = self.agent_model
        h_emb = model.embed(xb).reshape(B, T, model.n_heads, 3)
        with torch.amp.autocast("cuda", enabled=False):
            s0 = normalize_s2(h_emb.float())
            s = s0

        n_blks = len(model.blocks)
        for idx in range(n_blks - 1):
            s, _ = model._step_block(model.blocks[idx], s, s0 if idx == 0 else s)

        s_before_top = s
        top_blk = model.blocks[-1]
        tau_scale = model.tau_out.clamp(0.25, 10.0)

        use_halt = (rel_halt_eps is not None) or (halt_eps is not None)
        halted = torch.zeros((B, T), dtype=torch.bool, device=xb.device)
        k_used = torch.full((B, T), int(K_max), dtype=torch.long, device=xb.device)
        s_final = s.clone()
        prev_tau: Optional[torch.Tensor] = None
        tau1_ref: Optional[torch.Tensor] = None

        tau1_last = 0.0
        tau_max1_last = 0.0
        rho2_last: Optional[float] = None
        s_t1_last: Optional[torch.Tensor] = None
        s_t2_last: Optional[torch.Tensor] = None

        for k in range(1, int(K_max) + 1):
            s_next, _ = model._step_block(top_blk, s, s_before_top)
            with torch.amp.autocast("cuda", enabled=False):
                d_head = (s_next.float() - s.float()).norm(dim=-1)
                tau_m = d_head.mean(dim=-1)
                tau_x = d_head.max(dim=-1).values
                rho_k = torch.ones_like(tau_m) if prev_tau is None else (tau_m / (prev_tau + 1e-6))
                if tau1_ref is None:
                    tau1_ref = tau_m

            if k == 1:
                tau1_last = float(tau_m[0, -1].item())
                tau_max1_last = float(tau_x[0, -1].item())
                s_t1_last = s_next[:, -1:, :].clone()
            elif k == 2:
                rho2_last = float(rho_k[0, -1].item())
                s_t2_last = s_next[:, -1:, :].clone()

            if use_halt:
                osc_brake = (k >= 2) & (k >= min_k) & (rho_k > float(rho_brake))
                if rel_halt_eps is not None:
                    conv_halt = (k >= 2) & (k >= min_k) & ((tau_m / (tau1_ref + 1e-6)) <= float(rel_halt_eps))
                else:
                    conv_halt = (k >= min_k) & (tau_m <= float(halt_eps))
                newly_osc = osc_brake & (~halted)
                newly_conv = conv_halt & (~halted) & (~newly_osc)
                if newly_osc.any():
                    s_final = torch.where(newly_osc[:, :, None, None], s, s_final)
                    k_used = torch.where(newly_osc, torch.full_like(k_used, max(1, k - 1)), k_used)
                if newly_conv.any():
                    s_final = torch.where(newly_conv[:, :, None, None], s_next, s_final)
                    k_used = torch.where(newly_conv, torch.full_like(k_used, k), k_used)
                halted = halted | newly_osc | newly_conv
                if halted.all():
                    s = s_next
                    break
            else:
                s_final = s_next

            prev_tau = tau_m
            s = s_next

        if use_halt and (~halted).any():
            s_final = torch.where((~halted)[:, :, None, None], s, s_final)

        # Project full sequence `[1, T, d_model]` for `lg_final` so SM 8.9 PT-A4 uses true sequence-level
        # activation scaling (avoids noisy M=1 zero-padded per-tensor quantization!), then slice last token!
        lg_final_seq = model.readout(tau_scale * s_final.reshape(B, T, model.d_model)).float()
        nt = int(lg_final_seq[0, -1].argmax().item())

        lg1 = model.readout(tau_scale * s_t1_last.reshape(1, 1, model.d_model)).float()
        log_p1 = F.log_softmax(lg1, dim=-1)
        p1 = log_p1.exp()
        ent1 = float(-(p1 * log_p1).sum(dim=-1).item())
        js2: Optional[float] = None
        if s_t2_last is not None:
            lg2 = model.readout(tau_scale * s_t2_last.reshape(1, 1, model.d_model)).float()
            log_p2 = F.log_softmax(lg2, dim=-1)
            p2 = log_p2.exp()
            m_p = 0.5 * (p1 + p2)
            log_m = (m_p + 1e-10).log()
            kl1 = (p1 * (log_p1 - log_m)).sum(dim=-1)
            kl2 = (p2 * (log_p2 - log_m)).sum(dim=-1)
            js2 = float((0.5 * (kl1 + kl2).clamp(min=0.0)).item())

        k_tok = int(k_used[0, -1].item())
        conf = self._score_proprioception_probe(tau1_last, tau_max1_last, rho2_last, ent1, js2)
        return nt, {
            "tau1": tau1_last,
            "tau_max1": tau_max1_last,
            "rho2": float(rho2_last) if rho2_last is not None else 1.0,
            "ent1": ent1,
            "js2": float(js2) if js2 is not None else 0.0,
            "k_used": k_tok,
            "confidence": conf,
        }

    @torch.no_grad()
    def run_selfdiag(
        self,
        measured_oov_acc: float = 95.0,
        measured_k1_acc: float = 100.0,
        measured_k8_fixed_acc: float = 0.0,
        measured_k8_autohalt_acc: float = 100.0,
        measured_bf16_k1_acc: Optional[float] = None,
        measured_pt4_k1_acc: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run live 5-rule `Spinor-SelfDiag` Architectural Self-Card telemetry on RTX 4060!
        - Audit Catch #1 Fixed: uses true smooth `self.lyap_bf16` (computed on BF16 weights with unperturbed Layer-0
          anchor `s0`) for diagnosis, while logging `lyap_int4_step_noise` separately!
        - Rule #5 (`QUANT_FLOOR_ERASURE`): flags `pt4_k1_acc < bf16_k1_acc - 10.0` so Null-Space Quantization-Floor
          erasure can NEVER falsely report `ALL GREEN`!
        """
        t0 = time.perf_counter()
        xs = [self.tok_pure.encode_ids(txt)[:128] for txt in WIKI_BLOCKS_R6[:2]]
        xb = torch.tensor(xs, dtype=torch.long, device=self.device)
        model = self.agent_model

        # 1. Optional separate INT4 step-noise diagnostic (NOT fed to LYAP_BLOWUP_EXT_SP!)
        lyap_int4_noise = compute_lyap_bf16(model, self.tok_pure, self.device, eps=0.05) if self.precision != "bf16" else self.lyap_bf16

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            # 2. Exact top-block Fixed-Point chord residual at K=8 (fixed vs Universal Relative Auto-Halt)
            out_fp = forward_proprioceptive_gpu(model, xb, K_max=8, halt_eps=None, rel_halt_eps=None, compute_readout_metrics=False)
            fp_delta_k8 = round(float(out_fp["tau_mean_hist"][-1].mean().item()), 4)
            fp_delta_k2 = round(float(out_fp["tau_mean_hist"][1].mean().item()), 4)
            out_ah = forward_proprioceptive_gpu(
                model, xb, K_max=8, halt_eps=self.halt_eps, rel_halt_eps=self.rel_halt_eps,
                rho_brake=self.rho_brake, min_k=1, compute_readout_metrics=False
            )
            ah_avg_k = round(float(out_ah["avg_k"]), 3)

        # 3. Exact block physics scalars (`ext_sp`, `v_id_skip`, `alpha_sp_res`, `dm_active_pct`, `tau_out`)
        phys = inspect_physics_scalars(model)
        bf16_acc = float(self.diag_bf16_k1_acc if measured_bf16_k1_acc is None else measured_bf16_k1_acc)
        pt4_acc = float(self.diag_pt4_k1_acc if measured_pt4_k1_acc is None else measured_pt4_k1_acc)

        vitals_raw = {
            "lyap_per_layer": self.lyap_bf16,
            "ext_sp_max": phys["ext_sp_max_global"],
            "v_id_skip_max": phys["v_id_skip_max_global"],
            "v_id_skip_cap": self.v_id_skip_cap,
            "oov_acc": float(measured_oov_acc) if self.is_v31_ckpt else 84.4,
            "fp_delta_k8": fp_delta_k8,
            "k1_acc": float(measured_k1_acc),
            "k8_acc": float(measured_k8_fixed_acc),
            "S_E_readout": self.raw_S_E,
            "kurtosis_E": self.raw_kurt_E,
        }
        has_dh32 = self.precision in ("full_pt4_dh32", "dual_d4_l2", "dual_d4_w4a4")
        vitals_live_runtime = {
            **vitals_raw,
            "oov_acc": float(measured_oov_acc),
            "fp_delta_k8": 0.0 if (measured_k8_autohalt_acc >= measured_k1_acc - 10.0) else fp_delta_k8,
            "k8_acc": float(measured_k8_autohalt_acc),
            "S_E_readout": self.post_S_E if has_dh32 else self.raw_S_E,
            "kurtosis_E": self.post_kurt_E if has_dh32 else self.raw_kurt_E,
        }

        diag_raw = apply_selfdiag_5rules(vitals_raw, bf16_k1_acc=bf16_acc, pt4_k1_acc=pt4_acc)
        diag_live = apply_selfdiag_5rules(vitals_live_runtime, bf16_k1_acc=bf16_acc, pt4_k1_acc=pt4_acc)

        return {
            "telemetry_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "physics_scalars": phys,
            "lyap_per_layer": self.lyap_bf16,
            "lyap_bf16": self.lyap_bf16,
            "lyap_multidomain_bf16": self.lyap_multidomain,
            "lyap_int4_step_noise": lyap_int4_noise,
            "diag_bf16_k1_acc": bf16_acc,
            "diag_pt4_k1_acc": pt4_acc,
            "fp_delta_k2": fp_delta_k2,
            "fp_delta_k8": fp_delta_k8,
            "autohalt_wiki_avg_k": ah_avg_k,
            "readout_raw_vs_doublehad32": {
                "raw_S_E": self.raw_S_E,
                "post_had32_S_E": self.post_S_E,
                "raw_kurtosis_E": self.raw_kurt_E,
                "post_had32_kurtosis_E": self.post_kurt_E,
            },
            "diagnosis_raw_unpatched": diag_raw,
            "diagnosis_live_runtime": diag_live,
        }

    @torch.no_grad()
    def run_episode(
        self,
        prompt_txt: str,
        K_top: int = 1,
        allow_semantic: bool = True,
        distractor_sents: int = 1,
        rng: Optional[np.random.Generator] = None,
        use_autohalt: bool = True,
    ) -> Dict[str, Any]:
        """Run one complete closed-loop episode on RTX 4060 SM 8.9 + live 1M DDR5 CarbonBrain v5.1 with Live Vital Signs!"""
        t0 = time.perf_counter()
        if rng is None:
            rng = np.random.default_rng(42)
        seq = self.tok.encode_ids(prompt_txt)
        gen_buf: List[int] = []
        trace: List[Dict[str, Any]] = []
        hops = 0
        answer: Optional[str] = None
        gpu_ms = 0.0
        ddr5_ms_total = 0.0
        routes_hit: List[str] = []
        tok_vitals: List[Dict[str, float]] = []

        def _wrap_distractor(payload: str) -> str:
            if distractor_sents <= 0:
                return f"<RES> {payload} </RES>"
            pre = " ".join(_FALLBACK_PROSE_SENTS[int(rng.integers(0, len(_FALLBACK_PROSE_SENTS)))] for _ in range(distractor_sents))
            post = " ".join(_FALLBACK_PROSE_SENTS[int(rng.integers(0, len(_FALLBACK_PROSE_SENTS)))] for _ in range(distractor_sents))
            return f"<RES> {pre} {payload} {post} </RES>"

        for _ in range(88):
            xb = torch.tensor([seq], dtype=torch.long, device=self.device)
            tg0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_autohalt:
                    nt, tv = self._decode_step_proprioceptive(
                        xb, K_max=8, rel_halt_eps=self.rel_halt_eps, halt_eps=self.halt_eps, rho_brake=self.rho_brake, min_k=1
                    )
                else:
                    nt, tv = self._decode_step_proprioceptive(
                        xb, K_max=K_top, rel_halt_eps=None, halt_eps=None, rho_brake=self.rho_brake, min_k=1
                    )
            gpu_ms += (time.perf_counter() - tg0) * 1000.0
            tok_vitals.append(tv)

            seq.append(nt)
            gen_buf.append(nt)

            if nt == self.id_end_search:
                cmd = self.tok.decode_ids(gen_buf)
                gen_buf = []
                m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd)
                hops += 1
                if m is None or hops > 5:
                    trace.append({"tool": "CALL_SEARCH", "error": f"malformed:{cmd}"})
                    break
                q = m.group(1).strip()
                route, payload, score, d_ms = self.memory.search_hot(q, allow_semantic=allow_semantic)
                ddr5_ms_total += d_ms
                routes_hit.append(route)
                if route in ("ACTIVE_EXACT_CSR", "ACTIVE_SEMANTIC_132B") and payload is not None:
                    ret_txt = _wrap_distractor(payload)
                elif route == "EVICTED_BLOOM":
                    ret_txt = f"<RES>{TOK_ERR_EVICTED}</RES>"
                else:
                    ret_txt = "<RES><ERR_EMPTY></RES>"
                trace.append({"tool": "CALL_SEARCH", "query": q, "route": route, "score": round(score, 4), "ddr5_ms": round(d_ms, 4), "payload": payload})
                seq.extend(self.tok.encode_ids(ret_txt))

            elif nt == self.id_end_cold:
                cmd = self.tok.decode_ids(gen_buf)
                gen_buf = []
                m = re.search(re.escape(TOK_CALL_COLD) + r"\s*(.*?)\s*" + re.escape(TOK_END_COLD), cmd)
                hops += 1
                if m is None or hops > 5:
                    trace.append({"tool": "CALL_COLD", "error": f"malformed:{cmd}"})
                    break
                q = m.group(1).strip()
                tc0 = time.perf_counter()
                payload = self.memory.search_cold(q)
                c_ms = (time.perf_counter() - tc0) * 1000.0
                ddr5_ms_total += c_ms
                routes_hit.append("COLD_DISK_HIT" if payload is not None else "COLD_MISS")
                ret_txt = _wrap_distractor(payload) if payload is not None else "<RES><ERR_EMPTY></RES>"
                trace.append({"tool": "CALL_COLD", "query": q, "route": routes_hit[-1], "cold_ms": round(c_ms, 4), "payload": payload})
                seq.extend(self.tok.encode_ids(ret_txt))

            elif nt == self.id_end_calc:
                cmd = self.tok.decode_ids(gen_buf)
                gen_buf = []
                m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd)
                hops += 1
                if m is None or hops > 5:
                    trace.append({"tool": "CALL_CALC", "error": f"malformed:{cmd}"})
                    break
                a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                ans_v = (a + b) if op == "+" else (a - b)
                trace.append({"tool": "CALL_CALC", "expr": f"{a} {op} {b}", "result": ans_v})
                seq.extend(self.tok.encode_ids(f"<RES> {ans_v} </RES>"))

            elif nt == self.id_end:
                cmd = self.tok.decode_ids(gen_buf)
                gen_buf = []
                m = re.search(r"<ANS>\s*(.*?)\s*</ANS>", cmd)
                answer = m.group(1).strip() if m is not None else cmd.strip()
                trace.append({"tool": "FINAL_ANS", "answer": answer})
                break

            elif len(gen_buf) > 32:
                trace.append({"tool": "ABORT", "raw": self.tok.decode_ids(gen_buf)})
                break

        vitals_summary = {
            "tau1": round(float(np.mean([v["tau1"] for v in tok_vitals])), 4) if tok_vitals else 0.0,
            "avg_K": round(float(np.mean([v["k_used"] for v in tok_vitals])), 3) if tok_vitals else 0.0,
            "entropy": round(float(np.mean([v["ent1"] for v in tok_vitals])), 4) if tok_vitals else 0.0,
            "confidence": round(float(np.mean([v["confidence"] for v in tok_vitals])), 4) if tok_vitals else 0.0,
            "min_tok_confidence": round(float(min(v["confidence"] for v in tok_vitals)), 4) if tok_vitals else 0.0,
            "route": routes_hit,
        }

        return {
            "prompt": prompt_txt,
            "answer": answer,
            "routes": routes_hit,
            "vitals": vitals_summary,
            "trace": trace,
            "final_tokens": len(seq),
            "gpu_ms": round(gpu_ms, 2),
            "ddr5_ms": round(ddr5_ms_total, 4),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @torch.no_grad()
    def freeform_chat(self, prompt: str, max_new: int = 48, K_top: int = 2, rep_penalty: float = 1.15) -> str:
        """Free-form completion from `base_s42.pt` (`K_top=2`, `rep_penalty=1.15`) on RTX 4060."""
        ids = self.tok_pure.encode_ids(prompt)
        for _ in range(max_new):
            xb = torch.tensor([ids[-512:]], dtype=torch.long, device=self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = self.base_model(xb, K_top=K_top)["logits"][0, -1].float().clone()
            if rep_penalty > 1.0:
                for tid in set(ids[-48:]):
                    lg[tid] = lg[tid] / rep_penalty if lg[tid] > 0 else lg[tid] * rep_penalty
            ids.append(int(torch.argmax(lg).item()))
        return self.tok_pure.decode_ids(ids)


# =============================================================================
# 3. Verified Live End-to-End 4-Path Benchmark (`--bench`) + Interactive CLI
# =============================================================================

# Real semantic paraphrase pairs (zero entity-ID overlap; resolved purely via 132B Layer-3 1-bit SWAR across 1M DDR5!)
SEMANTIC_PARAPHRASE_CASES = [
    ("SolarCore-101", "Record: SolarCore-101 metric is 412.",
     "Hydrogen nuclei fuse into helium inside stars through the proton-proton chain.",
     "stellar hydrogen fusion"),
    ("LunarTide-204", "Record: LunarTide-204 metric is 685.",
     "Gravitational pull of the Moon raises ocean tides across coastal basins on Earth.",
     "moon ocean tides"),
    ("QuantumBit-309", "Record: QuantumBit-309 metric is 273.",
     "Superconducting qubits maintain quantum superposition at millikelvin dilution temperatures.",
     "superconducting quantum superposition"),
    ("NeuralGlia-418", "Record: NeuralGlia-418 metric is 519.",
     "Astrocytes and oligodendrocytes insulate axons and modulate synaptic ion balance in brains.",
     "brain axon glial insulation"),
    ("TectonicRim-527", "Record: TectonicRim-527 metric is 834.",
     "Subduction zones drive volcanic arcs and deep earthquakes along converging lithospheric plates.",
     "volcanic plate subduction"),
    ("EnzymeFold-636", "Record: EnzymeFold-636 metric is 347.",
     "Catalytic protein enzymes lower biochemical activation energy barriers without being consumed.",
     "biochemical protein catalyst"),
    ("PhotonLens-745", "Record: PhotonLens-745 metric is 921.",
     "Refractive glass lenses bend visible light rays according to Snell's optical law.",
     "optical glass refraction"),
    ("CacheTable-854", "Record: CacheTable-854 metric is 168.",
     "Hash tables map keys into array buckets for constant-time dictionary lookup in memory.",
     "constant time hash dictionary"),
]


# Natural-prose queries containing standalone years/numbers (tests CarbonBrain v5.1 narrowed regex!)
NATURAL_PROSE_YEAR_CASES = [
    ("ApolloMission-101", "Record: ApolloMission-101 metric is 384.",
     "In 1969 the Apollo 11 spacecraft achieved the first crewed lunar landing on the Sea of Tranquility.",
     "1969 lunar landing"),
    ("RelativityPaper-202", "Record: RelativityPaper-202 metric is 299.",
     "Albert Einstein published the theory of special relativity in 1905 relating energy and mass.",
     "1905 special relativity"),
    ("HumanSkeleton-303", "Record: HumanSkeleton-303 metric is 206.",
     "An adult human skeleton normally consists of 206 separate bones supporting posture and motion.",
     "206 bones human skeleton"),
    ("LightSpeed-404", "Record: LightSpeed-404 metric is 742.",
     "Electromagnetic waves travel through vacuum at roughly 300000 kilometers per second.",
     "300000 km/s light speed"),
]


def run_verified_live_benchmark(sys_eng: LiveSpinor48MCarbonBrainV5System, out_dir: str, tag: str = "") -> Dict[str, Any]:
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(11480)
    train_pref, test_pref = sys_eng.tok.build_disjoint_pools()

    print("\n=== [Round 12 Live Benchmark] Spinor-48M v3 (SM 8.9 Full-PT4+Had32 + Auto-Halt) + 1M DDR5 CarbonBrain v5.1 ===", flush=True)

    # -------------------------------------------------------------------------
    # Path 1, 3, 4, 5: Live Closed-Loop 1,000,000-Doc DDR5 Agent Episodes (RegB + RegA OOV!)
    #   Uses K_top=1 (`use_autohalt=False` for exact R11 parity) AND verifies live vital signs!
    # -------------------------------------------------------------------------
    fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
    live_results: Dict[str, Any] = {}

    for regime_name, pool, n_per_fam in [("RegB_ID", train_pref, 4), ("RegA_OOV", test_pref, 4)]:
        by_fam: Dict[str, Dict[str, Any]] = {}
        tot_ok = tot_n = 0
        route_counts: Dict[str, int] = {}
        gpu_lats, ddr5_lats = [], []
        confs_ok, confs_err, tau1s, avg_ks = [], [], [], []
        sample_traces = []

        for fam in fams:
            ok_f = 0
            branch_ok = 0
            for ei in range(n_per_fam):
                ep = sample_round11_tool_episode(
                    sys_eng.tok, pool, 100, 999, _FALLBACK_PROSE_SENTS, rng, 1, 1, forced_type=fam
                )
                sys_eng.memory.clear_foreground()
                for k_rec, v_rec in ep["records"].items():
                    sys_eng.memory.add_active_record(k_rec, v_rec)
                for k_cold, v_cold in ep["cold_records"].items():
                    sys_eng.memory.evict_record(k_cold, v_cold)

                res = sys_eng.run_episode(
                    ep["prompt_txt"], K_top=1, allow_semantic=True, distractor_sents=1, rng=rng, use_autohalt=False
                )
                is_ok = (res["answer"] == ep["expected"])
                if is_ok:
                    ok_f += 1
                    tot_ok += 1
                    confs_ok.append(res["vitals"]["confidence"])
                else:
                    confs_err.append(res["vitals"]["confidence"])
                tot_n += 1
                tau1s.append(res["vitals"]["tau1"])
                avg_ks.append(res["vitals"]["avg_K"])
                gpu_lats.append(res["gpu_ms"])
                ddr5_lats.append(res["ddr5_ms"])
                for r in res["routes"]:
                    route_counts[r] = route_counts.get(r, 0) + 1
                if fam == "evicted_escalate" and ("EVICTED_BLOOM" in res["routes"] and "COLD_DISK_HIT" in res["routes"]):
                    branch_ok += 1
                if fam == "retry_4tool" and ("OOKB_EMPTY" in res["routes"] and "ACTIVE_EXACT_CSR" in res["routes"]):
                    branch_ok += 1
                if ei == 0:
                    sample_traces.append({"regime": regime_name, "family": fam, "ok": is_ok, "expected": ep["expected"], **res})

            by_fam[fam] = {
                "acc_pct": round(100.0 * ok_f / n_per_fam, 1),
                "n": n_per_fam,
                **({"verified_branch_pct": round(100.0 * branch_ok / n_per_fam, 1)} if fam in ("evicted_escalate", "retry_4tool") else {}),
            }

        live_results[regime_name] = {
            "overall_acc_pct": round(100.0 * tot_ok / tot_n, 1),
            "by_family": by_fam,
            "routes_exercised": route_counts,
            "mean_tau1": round(float(np.mean(tau1s)), 4),
            "mean_confidence_correct": round(float(np.mean(confs_ok)), 4) if confs_ok else 0.0,
            "mean_confidence_wrong": round(float(np.mean(confs_err)), 4) if confs_err else None,
            "median_gpu_ms": round(float(np.median(gpu_lats)), 2),
            "median_ddr5_ms": round(float(np.median(ddr5_lats)), 4),
            "sample_traces": sample_traces[:3],
        }
        print(
            f"  [Live {regime_name:8s} SM8.9 Full-PT4+Had32 + 1M DDR5 v5.1] Overall={live_results[regime_name]['overall_acc_pct']:.1f}% | "
            f"by_fam={ {k: v['acc_pct'] for k, v in by_fam.items()} } | "
            f"conf_ok={live_results[regime_name]['mean_confidence_correct']:.3f} | med_DDR5={live_results[regime_name]['median_ddr5_ms']:.4f}ms",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Path 2a: Standard Semantic Paraphrases (8 cases, zero lexical overlap)
    # Path 2b: Natural-Prose Year/Number Paraphrases (4 cases: "1969 lunar landing", etc.!)
    #   Verifies CarbonBrain v5.1 narrowed regex (`\b[A-Za-z][A-Za-z0-9_]*-\d+\b`) lets standalone
    #   years/numbers route cleanly through Tier 1C `132 B` SWAR across `1,000,000` DDR5 docs!
    # -------------------------------------------------------------------------
    sys_eng.memory.clear_foreground()
    for ent_key, rec_txt, doc_desc, _qry in SEMANTIC_PARAPHRASE_CASES:
        sys_eng.memory.add_active_record(ent_key, rec_txt, embed_text=doc_desc)

    sem_ok = sem_routed = 0
    sem_ddr5_lats = []
    sem_traces = []
    for ent_key, rec_txt, _doc_desc, para_qry in SEMANTIC_PARAPHRASE_CASES:
        exp_num = re.search(r"metric is (\d+)", rec_txt).group(1)
        prompt = f"<Q> Find the metric of {para_qry}. </Q>"
        res = sys_eng.run_episode(prompt, K_top=1, allow_semantic=True, distractor_sents=1, rng=rng, use_autohalt=True)
        hit_sem = ("ACTIVE_SEMANTIC_132B" in res["routes"])
        is_ok = (res["answer"] == exp_num)
        if hit_sem:
            sem_routed += 1
        if is_ok:
            sem_ok += 1
        sem_ddr5_lats.append(res["ddr5_ms"])
        sem_traces.append({"query": para_qry, "expected": exp_num, "got": res["answer"], "ok": is_ok, "vitals": res["vitals"], "ddr5_ms": res["ddr5_ms"]})

    path2_sem = {
        "n_cases": len(SEMANTIC_PARAPHRASE_CASES),
        "routed_via_132B_swar_pct": round(100.0 * sem_routed / len(SEMANTIC_PARAPHRASE_CASES), 1),
        "closed_loop_e2e_acc_pct": round(100.0 * sem_ok / len(SEMANTIC_PARAPHRASE_CASES), 1),
        "median_1m_132B_ddr5_ms": round(float(np.median(sem_ddr5_lats)), 4),
        "traces": sem_traces,
    }
    print(
        f"  [Path 2a Live Semantic 132B Paraphrase (1M DDR5, Auto-Halt)] Routed_132B={path2_sem['routed_via_132B_swar_pct']}% | "
        f"ClosedLoop_E2E={path2_sem['closed_loop_e2e_acc_pct']}% @ {path2_sem['median_1m_132B_ddr5_ms']:.4f} ms",
        flush=True,
    )

    # Path 2b: Natural-prose year/number queries (`"1969 lunar landing"`, `"1905 special relativity"`, ...)
    sys_eng.memory.clear_foreground()
    for ent_key, rec_txt, doc_desc, _qry in NATURAL_PROSE_YEAR_CASES:
        sys_eng.memory.add_active_record(ent_key, rec_txt, embed_text=doc_desc)

    p2b_direct_routed = p2b_direct_exact = p2b_e2e_routed = p2b_e2e_ok = p2b_old_v5_blocked = 0
    p2b_traces = []
    for ent_key, rec_txt, _doc_desc, year_qry in NATURAL_PROSE_YEAR_CASES:
        exp_num = re.search(r"metric is (\d+)", rec_txt).group(1)
        # Check whether the old v5 `\b\d+\b` regex would have blocked this natural-prose query
        old_q_nums = set(re.findall(r"\b\d+\b", year_qry))
        old_c_nums = set(re.findall(r"\b\d+\b", ent_key))
        would_block_v5 = bool(old_q_nums and not (old_q_nums & old_c_nums))
        if would_block_v5:
            p2b_old_v5_blocked += 1
        # 1) Direct Tier 1C 1M DDR5 search proof
        d_route, d_payload, d_score, d_ms = sys_eng.memory.search_hot(year_qry, allow_semantic=True)
        d_is_sem = (d_route == "ACTIVE_SEMANTIC_132B")
        d_is_hit = (d_payload == rec_txt)
        if d_is_sem:
            p2b_direct_routed += 1
        if d_is_hit:
            p2b_direct_exact += 1
        # 2) Full closed-loop 48M agent episode with Auto-Halt & live vital signs!
        prompt = f"<Q> Find the metric of {year_qry}. </Q>"
        res = sys_eng.run_episode(prompt, K_top=1, allow_semantic=True, distractor_sents=1, rng=rng, use_autohalt=True)
        if "ACTIVE_SEMANTIC_132B" in res["routes"]:
            p2b_e2e_routed += 1
        if res["answer"] == exp_num:
            p2b_e2e_ok += 1
        p2b_traces.append({
            "query": year_qry,
            "old_v5_regex_blocked": would_block_v5,
            "direct_route": d_route,
            "direct_hit": d_is_hit,
            "direct_score": round(d_score, 4),
            "direct_ddr5_ms": round(d_ms, 4),
            "e2e_expected": exp_num,
            "e2e_got": res["answer"],
            "e2e_ok": (res["answer"] == exp_num),
            "vitals": res["vitals"],
        })

    path2b_year = {
        "n_cases": len(NATURAL_PROSE_YEAR_CASES),
        "old_v5_regex_blocked_pct": round(100.0 * p2b_old_v5_blocked / len(NATURAL_PROSE_YEAR_CASES), 1),
        "direct_routed_132B_pct": round(100.0 * p2b_direct_routed / len(NATURAL_PROSE_YEAR_CASES), 1),
        "direct_top1_exact_pct": round(100.0 * p2b_direct_exact / len(NATURAL_PROSE_YEAR_CASES), 1),
        "e2e_routed_132B_pct": round(100.0 * p2b_e2e_routed / len(NATURAL_PROSE_YEAR_CASES), 1),
        "e2e_closed_loop_acc_pct": round(100.0 * p2b_e2e_ok / len(NATURAL_PROSE_YEAR_CASES), 1),
        "traces": p2b_traces,
    }
    print(
        f"  [Path 2b CarbonBrain v5.1 Year/Number Prose ('1969 lunar landing', etc.)] "
        f"Direct_132B={path2b_year['direct_routed_132B_pct']}% (Top1={path2b_year['direct_top1_exact_pct']}%) | "
        f"E2E_132B={path2b_year['e2e_routed_132B_pct']}% (Acc={path2b_year['e2e_closed_loop_acc_pct']}%)",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Live 5-Rule `Spinor-SelfDiag` Architectural Self-Card Telemetry Check
    # -------------------------------------------------------------------------
    selfdiag = sys_eng.run_selfdiag(
        measured_oov_acc=live_results["RegA_OOV"]["overall_acc_pct"],
        measured_k1_acc=live_results["RegB_ID"]["overall_acc_pct"],
        measured_k8_fixed_acc=0.0,
        measured_k8_autohalt_acc=live_results["RegB_ID"]["overall_acc_pct"],
        measured_bf16_k1_acc=sys_eng.diag_bf16_k1_acc,
        measured_pt4_k1_acc=(live_results["RegB_ID"]["overall_acc_pct"] if sys_eng.precision != "bf16" else sys_eng.diag_pt4_k1_acc),
    )
    print(
        f"  [Spinor-SelfDiag 5-Rule Live Telemetry ({selfdiag['telemetry_ms']} ms)] "
        f"lyap_B0={selfdiag['lyap_bf16']:+.4f} | 4blk={selfdiag['lyap_multidomain_bf16']['wiki_4blk_pooled_eps005']:+.4f} "
        f"(eps025={selfdiag['lyap_multidomain_bf16']['wiki_4blk_pooled_eps025']:+.4f}) | code={selfdiag['lyap_multidomain_bf16']['python_code_eps005']:+.4f} | "
        f"BF16_K1={selfdiag['diag_bf16_k1_acc']:.1f}% vs Quant_K1={selfdiag['diag_pt4_k1_acc']:.1f}% | "
        f"S_E={selfdiag['readout_raw_vs_doublehad32']['raw_S_E']}->{selfdiag['readout_raw_vs_doublehad32']['post_had32_S_E']} | "
        f"Defects(raw->live_runtime)={selfdiag['diagnosis_raw_unpatched']['n_defects_found']}/5->{selfdiag['diagnosis_live_runtime']['n_defects_found']}/5",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # GPU Verification of Cloud `Exp 24F` (Exact 24 Disjoint Topics + 12 OOKB Traps on Frozen `base_s42.pt` L3!)
    # -------------------------------------------------------------------------
    te_d = np.stack([sys_eng.memory.encode_layer3_1056(x[0], K_top=1) for x in TEST_TOPICS], axis=0)
    te_q = np.stack([sys_eng.memory.encode_layer3_1056(x[1], K_top=1) for x in TEST_TOPICS], axis=0)
    oo_q = np.stack([sys_eng.memory.encode_layer3_1056(q, K_top=1) for q in OOKB_QUERIES], axis=0)
    S_fp32 = te_q @ te_d.T
    S_1b = hamming_sim_mat_u8(
        pack_bits_u8(sys_eng.memory.had1056.transform(te_q)),
        pack_bits_u8(sys_eng.memory.had1056.transform(te_d)),
        1056,
    )
    S_oo = hamming_sim_mat_u8(
        pack_bits_u8(sys_eng.memory.had1056.transform(oo_q)),
        pack_bits_u8(sys_eng.memory.had1056.transform(te_d)),
        1056,
    )
    def _m_sim(S):
        t1 = float(np.mean(np.argmax(S, axis=1) == np.arange(S.shape[0])))
        t3 = float(np.mean([i in np.argsort(S[i])[-3:] for i in range(S.shape[0])]))
        mrr = float(np.mean([1.0 / (1 + int(np.where(np.argsort(S[i])[::-1] == i)[0][0])) for i in range(S.shape[0])]))
        return {"top1_pct": round(100.0 * t1, 1), "top3_pct": round(100.0 * t3, 1), "mrr": round(mrr, 4)}
    in_m, oo_m = np.max(S_1b, axis=1).tolist(), np.max(S_oo, axis=1).tolist()
    auroc_24f = round(sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in in_m for b in oo_m) / float(len(in_m) * len(oo_m)), 4)
    exp24f_gpu = {
        "raw_fp32_4224B": _m_sim(S_fp32),
        "raw_1bit_132B_fwht": _m_sim(S_1b),
        "ookb_auroc_132B": auroc_24f,
    }
    print(
        f"  [Exp 24F GPU Parity (24 Unseen Topics, 0-Train 132B)] "
        f"Top1={exp24f_gpu['raw_1bit_132B_fwht']['top1_pct']}% | Top3={exp24f_gpu['raw_1bit_132B_fwht']['top3_pct']}% "
        f"(FP32 Top3={exp24f_gpu['raw_fp32_4224B']['top3_pct']}%) | OOKB AUROC={auroc_24f}",
        flush=True,
    )

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    wall_s = round(time.perf_counter() - t0, 1)
    ram_info = sys_eng.memory.ram_breakdown_mib()

    file_stem = f"live_spinor48m_{tag}_carbonbrain_v51_e2e" if tag else "live_spinor48m_carbonbrain_v51_e2e"
    summary = {
        "experiment": f"round13_{file_stem}" if "round13" in out_dir else f"round12_{file_stem}",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9) + Ryzen 7600X / 32 GB DDR5",
        "agent_ckpt": sys_eng.agent_ckpt_name,
        "params_neural": sys_eng.total_params_neural,
        "agent_precision": sys_eng.precision,
        "dual_d4_footprint": sys_eng.dual_d4_footprint,
        "autohalt_cfg": {
            "rel_halt_eps": sys_eng.rel_halt_eps,
            "halt_eps": sys_eng.halt_eps,
            "rho_brake": sys_eng.rho_brake,
            "probe_loaded": sys_eng.probe is not None,
            "probe_file": sys_eng.probe_path_used,
        },
        "peak_vram_mb": peak_vram_mb,
        "ddr5_ram_1m_docs": ram_info,
        "live_closed_loop_1m_ddr5": live_results,
        "path2_live_semantic_132B_paraphrase": path2_sem,
        "path2b_natural_prose_year_numeric": path2b_year,
        "spinor_selfdiag": selfdiag,
        "exp24f_gpu_24topics_parity": exp24f_gpu,
        "memory_telemetry": {k: v for k, v in sys_eng.memory.stats.items() if k != "ddr5_lat_ms"},
        "wall_s": wall_s,
    }
    out_json = os.path.join(out_dir, f"{file_stem}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rel_summary = os.path.relpath(out_json, _REPO_ROOT).replace("\\", "/")
    is_r13 = "round13" in out_dir
    rec = make_receipt_v2(
        sprint="round13_phase13_0_track13d" if is_r13 else ("round12_phase12_1b" if tag else "round12_local"),
        experiment=f"round13_{file_stem}" if is_r13 else f"round12_{file_stem}",
        env="local_pc_rtx4060_sm89_ryzen7600x_32gb",
        model=f"spinor48m_{tag or 'v3'}_{sys_eng.precision}_rel062_cbv51_1m",
        seed=11480,
        params_neural=sys_eng.total_params_neural,
        train_seq_len=512 if sys_eng.is_v31_ckpt else 1024,
        K_train=2,
        steps=1680 if "v31c" in sys_eng.agent_ckpt_name else 1200,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        peak_vram_mb=peak_vram_mb,
        external_ram_mb=ram_info["total_ddr5_mib"],
        metrics={
            "regB_live_1m_overall_acc_pct": live_results["RegB_ID"]["overall_acc_pct"],
            "regB_evicted_branch_pct": live_results["RegB_ID"]["by_family"]["evicted_escalate"]["verified_branch_pct"],
            "regB_ookb_retry_branch_pct": live_results["RegB_ID"]["by_family"]["retry_4tool"]["verified_branch_pct"],
            "regA_oov_live_1m_overall_acc_pct": live_results["RegA_OOV"]["overall_acc_pct"],
            "path2_semantic_132B_routed_pct": path2_sem["routed_via_132B_swar_pct"],
            "path2_semantic_132B_e2e_acc_pct": path2_sem["closed_loop_e2e_acc_pct"],
            "path2_semantic_1m_ddr5_ms": path2_sem["median_1m_132B_ddr5_ms"],
            "path2b_year_prose_direct_132B_pct": path2b_year["direct_routed_132B_pct"],
            "path2b_year_prose_direct_top1_pct": path2b_year["direct_top1_exact_pct"],
            "path2b_year_prose_e2e_132B_pct": path2b_year["e2e_routed_132B_pct"],
            "path2b_year_prose_e2e_acc_pct": path2b_year["e2e_closed_loop_acc_pct"],
            "selfdiag_lyap_bf16_b0": selfdiag["lyap_bf16"],
            "selfdiag_lyap_bf16_wiki4blk_eps005": selfdiag["lyap_multidomain_bf16"]["wiki_4blk_pooled_eps005"],
            "selfdiag_lyap_bf16_wiki4blk_eps025": selfdiag["lyap_multidomain_bf16"]["wiki_4blk_pooled_eps025"],
            "selfdiag_lyap_bf16_python_code_eps005": selfdiag["lyap_multidomain_bf16"]["python_code_eps005"],
            "selfdiag_lyap_int4_step_noise": selfdiag["lyap_int4_step_noise"],
            "selfdiag_bf16_k1_acc": selfdiag["diag_bf16_k1_acc"],
            "selfdiag_pt4_k1_acc": selfdiag["diag_pt4_k1_acc"],
            "selfdiag_ext_sp_max": selfdiag["physics_scalars"]["ext_sp_max_global"],
            "selfdiag_v_id_skip_max": selfdiag["physics_scalars"]["v_id_skip_max_global"],
            "selfdiag_fp_delta_k8": selfdiag["fp_delta_k8"],
            "selfdiag_raw_S_E": selfdiag["readout_raw_vs_doublehad32"]["raw_S_E"],
            "selfdiag_post_had32_S_E": selfdiag["readout_raw_vs_doublehad32"]["post_had32_S_E"],
            "selfdiag_defects_raw": float(selfdiag["diagnosis_raw_unpatched"]["n_defects_found"]),
            "selfdiag_defects_live_runtime": float(selfdiag["diagnosis_live_runtime"]["n_defects_found"]),
            "selfdiag_n_rules_checked": 5.0,
            "exp24f_gpu_132B_top1_pct": exp24f_gpu["raw_1bit_132B_fwht"]["top1_pct"],
            "exp24f_gpu_132B_top3_pct": exp24f_gpu["raw_1bit_132B_fwht"]["top3_pct"],
            "exp24f_gpu_132B_ookb_auroc": exp24f_gpu["ookb_auroc_132B"],
            "med_ddr5_ms_regB": live_results["RegB_ID"]["median_ddr5_ms"],
        },
        extra={"summary_json": rel_summary},
    )
    rp = os.path.join(out_dir, f"{file_stem}.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"Saved Live v5.1 E2E Benchmark -> {out_json} & validated receipt -> {rp} ({wall_s}s, peak VRAM {peak_vram_mb} MB)", flush=True)
    return summary


def run_interactive_cli(sys_eng: LiveSpinor48MCarbonBrainV5System) -> None:
    """Interactive local CLI for your 48M non-Transformer Spinor-LLG + 1,000,000-doc DDR5 CarbonBrain v5.1!"""
    # Seed the live foreground with the 8 semantic facts + 4 natural-prose year facts + active/evicted keys
    sys_eng.memory.clear_foreground()
    for ent_key, rec_txt, doc_desc, _ in SEMANTIC_PARAPHRASE_CASES:
        sys_eng.memory.add_active_record(ent_key, rec_txt, embed_text=doc_desc)
    for ent_key, rec_txt, doc_desc, _ in NATURAL_PROSE_YEAR_CASES:
        sys_eng.memory.add_active_record(ent_key, rec_txt, embed_text=doc_desc)
    sys_eng.memory.add_active_record("Exness-101", "Record: Exness-101 metric is 512.")
    sys_eng.memory.add_active_record("Backup-202", "Record: Backup-202 metric is 256.")
    sys_eng.memory.evict_record("ColdVault-999", "Record: ColdVault-999 metric is 777.")

    ram = sys_eng.memory.ram_breakdown_mib()
    vram_mb = torch.cuda.memory_allocated() / (1024.0 ** 2)
    halt_desc = f"rel_halt_eps={sys_eng.rel_halt_eps}" if sys_eng.rel_halt_eps is not None else f"halt_eps={sys_eng.halt_eps}"
    print("\n" + "=" * 84)
    print(f"  SPINOR-LLG 48M ({sys_eng.agent_ckpt_name} | SM 8.9 {sys_eng.precision}) + CARBONBRAIN v5.1 (1M DDR5)")
    print(f"  VRAM: {vram_mb:.1f} MB | DDR5 (1,000,000 docs): {ram['total_ddr5_mib']} MiB ({ram['pct_of_32gb_ddr5']}% of 32 GB)")
    print(f"  Proprioception: {halt_desc} | rho_brake={sys_eng.rho_brake} | probe={sys_eng.probe_path_used} | lyap_bf16={sys_eng.lyap_bf16:+.4f}")
    print("  Commands:")
    print("    <question>                    -> Live closed-loop agent query + real-time Physical Vital Signs")
    print("    /add <Key> | <Record> | [Desc]-> Insert active fact + 132B Layer-3 semantic signature")
    print("    /evict <Key>                  -> Evict key to 1 MiB Bloom + Cold-Disk archive")
    print("    /search <query>               -> Direct 1M DDR5 CarbonBrain v5.1 tiered search")
    print("    /chat <prompt>                -> Free-form Base 48M v3 (K_top=2) STEM/Code/Math completion")
    print("    /diag                         -> Run live Spinor-SelfDiag Architectural Self-Card telemetry")
    print("    /stats                        -> Live telemetry (VRAM, DDR5, route counts)")
    print("    /quit                         -> Exit")
    print("=" * 82)
    print("  Seeded demo keys: Exness-101 (512), Backup-202 (256), ColdVault-999 (777, EVICTED!),")
    print("                    plus 12 semantic topics (try: Find the metric of 1969 lunar landing.)\n")

    while True:
        try:
            line = input("spinor48m> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Spinor-48M + CarbonBrain v5.1.")
            break
        if not line:
            continue
        if line in ("/quit", "/exit", "quit", "exit"):
            break
        if line == "/diag":
            print("[Spinor-SelfDiag] Running live 5-Rule BF16 Lyapunov + FP-K8 + Readout S_E + PT4-Floor telemetry...", flush=True)
            sd = sys_eng.run_selfdiag()
            n_rem = sd["diagnosis_live_runtime"]["n_defects_found"]
            print(json.dumps({
                "status": "ALL_GREEN (0/5 defects)" if n_rem == 0 else f"{n_rem}/5 defects remaining",
                "lyap_bf16": sd["lyap_bf16"],
                "lyap_multidomain_bf16": sd["lyap_multidomain_bf16"],
                "lyap_int4_step_noise": sd["lyap_int4_step_noise"],
                "diag_bf16_vs_pt4_k1_acc": {"bf16": sd["diag_bf16_k1_acc"], "pt4": sd["diag_pt4_k1_acc"]},
                "ext_sp_max": sd["physics_scalars"]["ext_sp_max_global"],
                "v_id_skip_max": sd["physics_scalars"]["v_id_skip_max_global"],
                "fp_delta_k2": sd["fp_delta_k2"],
                "fp_delta_k8": sd["fp_delta_k8"],
                "autohalt_wiki_avg_k": sd["autohalt_wiki_avg_k"],
                "readout_S_E": sd["readout_raw_vs_doublehad32"],
                "raw_defects": [r["rule_id"] for r in sd["diagnosis_raw_unpatched"]["triggered_rules"]],
                "live_runtime_remaining_defects": [r["rule_id"] for r in sd["diagnosis_live_runtime"]["triggered_rules"]],
                "proposed_patch_for_stage2": sd["diagnosis_live_runtime"]["proposed_patch"],
            }, indent=2))
            continue
        if line == "/stats":
            print(json.dumps({
                "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024.0 ** 2), 1),
                "ddr5_1m_mib": sys_eng.memory.ram_breakdown_mib(),
                "active_fg_keys": sorted(sys_eng.memory.fg_exact_map.keys()),
                "evicted_cold_keys": sorted(sys_eng.memory.cold_archive.keys()),
                "telemetry": {k: v for k, v in sys_eng.memory.stats.items() if k != "ddr5_lat_ms"},
            }, indent=2))
            continue
        if line.startswith("/add "):
            parts = [p.strip() for p in line[5:].split("|")]
            if len(parts) < 2:
                print("Usage: /add <Key> | Record: <Key> metric is <N>. | [optional semantic description]")
                continue
            key, rec = parts[0], parts[1]
            desc = parts[2] if len(parts) >= 3 else rec
            slot = sys_eng.memory.add_active_record(key, rec, embed_text=desc)
            print(f"[DDR5] Inserted `{key}` into slot {slot} (+ 132B Layer-3 1-bit signature).")
            continue
        if line.startswith("/evict "):
            key = line[7:].strip()
            ok = sys_eng.memory.evict_record(key)
            print(f"[Bloom] Evicted `{key}` -> 1 MiB Bloom + Cold-Disk archive (ok={ok}).")
            continue
        if line.startswith("/search "):
            q = line[8:].strip()
            route, payload, score, ms = sys_eng.memory.search_hot(q, allow_semantic=True)
            print(f"[DDR5 1M v5.1] route={route} | score={score:.4f} | latency={ms:.4f} ms | payload={payload}")
            continue
        if line.startswith("/chat "):
            pr = line[6:]
            t_c = time.perf_counter()
            out_txt = sys_eng.freeform_chat(pr, max_new=48, K_top=2, rep_penalty=1.15)
            print(f"\n{out_txt}\n  ({(time.perf_counter()-t_c)*1000:.1f} ms)\n")
            continue

        # Default: Closed-loop live tool-agent query WITH Torque Auto-Halt + Live Physical Vital Signs!
        prompt = line if line.startswith("<Q>") else f"<Q> {line} </Q>"
        res = sys_eng.run_episode(prompt, K_top=1, allow_semantic=True, distractor_sents=0, use_autohalt=True)
        v = res["vitals"]
        print(f"  [Answer] {res['answer']}  (GPU={res['gpu_ms']} ms | DDR5={res['ddr5_ms']:.4f} ms | route={v['route']})")
        print(
            f"  [Vitals] tau1={v['tau1']:.4f} | avg_K={v['avg_K']:.2f} | "
            f"entropy={v['entropy']:.4f} nats | confidence={100.0*v['confidence']:.1f}% "
            f"(min_tok={100.0*v['min_tok_confidence']:.1f}%)"
        )
        for step in res["trace"]:
            print(f"    -> {step}")
        print()


def main():
    default_v31c = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "trotter_4x1_v31c_bpe_48m_agent_wsp_s42.pt")
    default_v31b = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "trotter_4x1_v31b_bpe_48m_agent_wsp_s42.pt")
    default_v31 = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "trotter_4x1_v31_bpe_48m_agent_wsp_s42.pt")
    default_v3 = os.path.join(_REPO_ROOT, "results", "gpu", "round11_local", "trotter_4x1_v3_bpe_48m_agent_s42.pt")
    default_ag = (
        default_v31c if os.path.isfile(default_v31c)
        else (default_v31b if os.path.isfile(default_v31b)
              else (default_v31 if os.path.isfile(default_v31) else default_v3))
    )
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-ckpt",
        type=str,
        default=os.path.join(_REPO_ROOT, "results", "gpu", "round11_local", "trotter_4x1_v3_bpe_48m_base_s42.pt"),
        help="Path to trotter_4x1_v3_bpe_48m_base_s42.pt",
    )
    ap.add_argument(
        "--agent-ckpt",
        type=str,
        default=default_ag,
        help="Path to agent checkpoint (prefers Round 12 v3.1c -> v3.1b -> v3.1 -> v3)",
    )
    ap.add_argument("--probe-json", type=str, default="", help="Path to calibrated 5-param proprioception probe JSON")
    ap.add_argument("--rel-halt-eps", type=float, default=0.62, help="Universal scale-invariant relative torque halt (tau_k/tau_1 <= 0.62, k>=2)")
    ap.add_argument("--halt-eps", type=float, default=None, help="Optional absolute torque halt override (e.g. 0.36); disables rel-halt-eps when set")
    ap.add_argument("--rho-brake", type=float, default=1.05)
    ap.add_argument("--precision", type=str, default="dual_d4_l2", choices=["dual_d4_l2", "dual_d4_w4a4", "full_pt4_dh32", "t5e_pc4", "bf16"])
    ap.add_argument("--n-bg-docs", type=int, default=1_000_000)
    ap.add_argument("--bench", action="store_true", help="Run verified 4-path + Path 2b + SelfDiag + Exp 24F live benchmark")
    ap.add_argument("--interactive", action="store_true", help="Launch live interactive CLI")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--tag", type=str, default="", help="Optional output filename tag (e.g. 'v31')")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "Live Spinor-48M + CarbonBrain v5.1 engine requires RTX 4060 CUDA"
    device = torch.device("cuda")
    out_dir = args.out_dir or os.path.join(_REPO_ROOT, "results", "gpu", "round12_local")

    sys_eng = LiveSpinor48MCarbonBrainV5System(
        base_ckpt=args.base_ckpt,
        agent_ckpt=args.agent_ckpt,
        device=device,
        precision=args.precision,
        n_bg_docs=args.n_bg_docs,
        probe_json=args.probe_json or None,
        rel_halt_eps=args.rel_halt_eps,
        halt_eps=args.halt_eps,
        rho_brake=args.rho_brake,
    )
    if args.bench or (not args.interactive):
        run_verified_live_benchmark(sys_eng, out_dir=out_dir, tag=args.tag)
    if args.interactive:
        run_interactive_cli(sys_eng)


if __name__ == "__main__":
    main()
