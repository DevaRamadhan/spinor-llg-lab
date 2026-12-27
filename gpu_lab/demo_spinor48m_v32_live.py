"""
Round 14 Phase 14.1b — Unified Live Engine & Interactive CLI for `Spinor-48M v3.2` (`C3a: Carbon-LLB-Zeeman`)
+ `3,841 tok/s` `O(1)` CUDA-Graphed Dual-Shell `D_4` L2 Streaming (`23.16 MB < 24 MB` L2, `~77 MB` VRAM)
+ Zero-Leak `2/352 Spinor-WSP` Coprocessor (`Linear(6, 8)`, FP32 rotors)
+ `1,000,000`-Doc `CarbonBrain v5.3` DDR5+L3 Engine (`180 B/doc` Westworld Episodic Safeguard + 4-Domain Analogy!).

Drop-in ready for Colab's `trotter_4x1_v32_bpe_48m_{base,agent}_s42.pt` (strict=True `load_v32_dedup_into_model`),
AND self-testable right now on RTX 4060 pre-flight weights via `--bench`!

Usage:
  # 1. Pre-flight verification benchmark (no .pt needed; or pass --agent-ckpt / --base-ckpt once Colab lands!):
  python gpu_lab/demo_spinor48m_v32_live.py --bench

  # 2. Live interactive chat / agent / Westworld memory / 4-domain analogy / WSP coprocessor CLI:
  python gpu_lab/demo_spinor48m_v32_live.py --interactive \
      --base-ckpt results/gpu/round14_local/trotter_4x1_v32_bpe_48m_base_s42.pt \
      --agent-ckpt results/gpu/round14_local/trotter_4x1_v32_bpe_48m_agent_s42.pt
"""

from __future__ import annotations
import argparse
import copy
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
    TOK_CALL_COLD,
    TOK_END_COLD,
    TOK_ERR_EVICTED,
    CleanRoomTokenizerAdapter,
    _FALLBACK_PROSE_SENTS,
)
from cloud_lab.colab.run_round14_48m_v32_colab import (  # noqa: E402
    audit_selfdiag_v32_4domain,
    forward_c3a_autohalt_eval,
    load_v32_dedup_into_model,
)
from cloud_lab.exp24a2_looped_anti_overthink_showdown import (  # noqa: E402
    MOD_M,
    N_MAX_VARS,
    ChainInputEncoder,
    generate_chain_batch,
    make_so3_z_rot,
)
from cloud_lab.exp26b_glial_ema_and_4domain_cb import FOUR_DOMAIN_ISOMORPHISM_KB  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.ddr5_carbonbrain_v4 import (  # noqa: E402
    NumbaWholeSymbolEvictionBloom,
    _gather_rare_stem_postings,
    build_rare_stem_csr_index,
    extract_content_stems_v41,
    stem_hash_u32,
)
from gpu_lab.ddr5_carbonbrain_v5 import (  # noqa: E402
    DOMAIN_ID_TO_NAME,
    DOMAIN_NAME_TO_ID,
    FLAG_CURRENT,
    FLAG_SUPERSEDED,
    NO_SUPERSEDE,
    FastDoubleHadamard32,
    StructuralKeyBProjector,
    _dyadic_2level_scan_1056,
    _dyadic_2level_scan_256_cross_domain,
    _hamming_1056_row,
    pack_bits_1056,
    pack_bits_256,
    pack_episodic_flags,
    render_episodic_tag,
    unpack_episodic_domain,
)
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402
from gpu_lab.kernels.triton_o1_decode_step import FusedStreamingSpinorC3aDecoder  # noqa: E402
from gpu_lab.models_c3a_v32 import SpinorC3aV32GPU  # noqa: E402
from gpu_lab.train_round12_48m_v31_local import _sym_quant_pt  # noqa: E402


# =============================================================================
# 1. Zero-Leak `2/352 Spinor-WSP` Coprocessor Adapter for `Spinor-48M v3.2` (`C3a`)
# =============================================================================

class SpinorWSP2of352V32Adapter(nn.Module):
    """Locked Zero-Leak `2/352` (`+44,929` params) SO(3) Equatorial Phase-Rotor Coprocessor for `SpinorC3aV32GPU`:
      - 100% state_dict compatible with `SpinorWSP2of352AdapterV31bFP32` (`Linear(6, 8)` on rotor heads `0..1`).
      - Routes shared `Block 3` through `base_model._step_block_c3a` (or `_step_block` on legacy `v2.2`),
        maintaining EXACT **`0.000000` gradient leakage** into shared `Block 3` parameters!
      - ALL SO(3) rotor arithmetic executes inside `autocast(enabled=False)` (strict FP32) -> zero BF16 angular drift
        even on `H = 12` OOD chains and `Full-PT4` quantization!
    """

    def __init__(self, d_model: int = 1056):
        super().__init__()
        self.d_model = int(d_model)
        self.algo_enc = ChainInputEncoder(self.d_model)
        self.algo_head = nn.Linear(6, MOD_M, bias=True)
        ang = torch.arange(MOD_M, dtype=torch.float32) * (2.0 * math.pi / float(MOD_M))
        eq_k = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], dim=-1)
        self.register_buffer("eq_axes", eq_k)
        self.cop_k_emb = nn.Embedding(N_MAX_VARS, 16)
        self.cop_q_emb = nn.Embedding(N_MAX_VARS, 16)
        self.cop_theta = nn.Embedding(MOD_M, 1)
        self.cop_temp = nn.Parameter(torch.tensor(16.0))
        with torch.no_grad():
            eye16 = torch.eye(N_MAX_VARS, dtype=torch.float32)
            self.cop_k_emb.weight.copy_(eye16)
            self.cop_q_emb.weight.copy_(eye16)
            self.cop_theta.weight.copy_(ang[:, None])
            self.algo_head.weight.zero_()
            self.algo_head.bias.zero_()
            self.algo_head.weight[:, 0:3].copy_(4.0 * self.eq_axes)

    def _init_spinors_fp32(
        self, batch: Dict[str, torch.Tensor], n_heads: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = batch["var_id"].shape
        dev = batch["var_id"].device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s0 = normalize_s2(self.algo_enc(batch).float().view(B, T, n_heads, 3))
            is_r = batch["is_root"].float()[..., None]
            root_ang = self.cop_theta(batch["delta"]).float().squeeze(-1)
            e_root = torch.stack([torch.cos(root_ang), torch.sin(root_ang), torch.zeros_like(root_ang)], dim=-1)
            u_n = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32).view(1, 1, 3)
            u_unres = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32).view(1, 1, 3)
            p0 = normalize_s2(is_r * e_root + (1.0 - is_r) * u_n)
            p1 = normalize_s2(is_r * u_n + (1.0 - is_r) * u_unres)
            s = torch.cat([p0.unsqueeze(2), p1.unsqueeze(2), s0[:, :, 2:, :]], dim=2)
            p = torch.ones((B, T, n_heads, 1), device=dev, dtype=torch.float32)
            return s, s.clone(), p

    def _step_tick(
        self,
        base_model: nn.Module,
        s: torch.Tensor,
        s_anc: torch.Tensor,
        p: torch.Tensor,
        s0_bnd: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        quant_bits: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        dev = s.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            if quant_bits is not None:
                s_q = normalize_s2(_sym_quant_pt(s.float().reshape(B, T, self.d_model), quant_bits).view(B, T, H, 3))
            else:
                s_q = s.float()

        # Shared Block 3 forward pass (zero gradient leak back because `algo_head` reads STRICTLY `[:, :, :2, :]`!)
        if hasattr(base_model, "_step_block_c3a"):
            m_q = p * s_q
            s_next_blk, p_next, _m_next = base_model._step_block_c3a(
                base_model.blocks[-1], s_q, p, m_q, s_anc, s0_bnd
            )
        else:
            s_next_blk, _ = base_model._step_block(base_model.blocks[-1], s_q, s_anc)
            p_next = p

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            kq = self.cop_k_emb(batch["var_id"]).float()
            qq = self.cop_q_emb(batch["parent_id"]).float()
            if quant_bits is not None:
                kq = _sym_quant_pt(kq, quant_bits)
                qq = _sym_quant_pt(qq, quant_bits)
            cop_att = F.softmax(self.cop_temp.float().clamp(0.5, 24.0) * torch.matmul(qq, kq.transpose(-2, -1)), dim=-1)
            par_phase = torch.matmul(cop_att, s_q[:, :, 0, :])
            par_flag = torch.matmul(cop_att, s_q[:, :, 1, :])

            R_z = make_so3_z_rot(self.cop_theta(batch["delta"]).float().squeeze(-1))
            if quant_bits is not None:
                R_z = _sym_quant_pt(R_z, quant_bits)
            par_eq = torch.cat([par_phase[..., :2], torch.zeros_like(par_phase[..., 2:3])], dim=-1)
            rot_phase = torch.einsum("btij,btj->bti", R_z, par_eq)

            is_r = batch["is_root"].float()[..., None]
            self_res = torch.sigmoid(14.0 * (s_q[:, :, 1, 2:3] - 0.5))
            par_res = torch.sigmoid(14.0 * (par_flag[..., 2:3] - 0.5))
            do_upd = (1.0 - is_r) * (1.0 - self_res) * par_res

            eq_ax = self.eq_axes.float()
            eq_dots = torch.einsum("bti,ki->btk", rot_phase, eq_ax)
            rot_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * eq_dots, dim=-1), eq_ax)

            self_eq = torch.cat([s_q[:, :, 0, :2], torch.zeros_like(s_q[:, :, 0, 2:3])], dim=-1)
            sd_dots = torch.einsum("bti,ki->btk", self_eq, eq_ax)
            self_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * sd_dots, dim=-1), eq_ax)

            u_n = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32).view(1, 1, 3)
            u_unres = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32).view(1, 1, 3)
            self_keep = self_res * self_snapped + (1.0 - self_res) * u_n

            h_p0 = normalize_s2(do_upd * rot_snapped + (1.0 - do_upd) * self_keep)
            now_res = torch.clamp(self_res + do_upd, 0.0, 1.0)
            h_p1 = normalize_s2(now_res * u_n + (1.0 - now_res) * u_unres)

            p0_next = normalize_s2(0.05 * s_q[:, :, 0, :] + h_p0)
            p1_next = normalize_s2(0.05 * s_q[:, :, 1, :] + h_p1)
            s_out = torch.cat([p0_next.unsqueeze(2), p1_next.unsqueeze(2), s_next_blk.float()[:, :, 2:, :]], dim=2)
            return s_out, p_next

    def forward_algo(
        self,
        base_model: nn.Module,
        batch: Dict[str, torch.Tensor],
        n_loops: int = 5,
        quant_bits: Optional[int] = None,
        halt_eps: Optional[float] = None,
    ) -> Dict[str, Any]:
        s, s_anc, p = self._init_spinors_fp32(batch, base_model.n_heads)
        s0_bnd = s_anc
        B, T = s.size(0), s.size(1)
        dev = s.device
        halted = torch.zeros(B, dtype=torch.bool, device=dev)
        k_used = torch.full((B,), int(n_loops), dtype=torch.long, device=dev)
        s_final = s.clone()

        for k in range(1, int(n_loops) + 1):
            s_next, p = self._step_tick(base_model, s, s_anc, p, s0_bnd, batch, quant_bits=quant_bits)
            if halt_eps is not None:
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    tau_b = (s_next[:, :, :2, :] - s[:, :, :2, :]).norm(dim=-1).max(dim=-1).values.max(dim=-1).values
                    newly = (tau_b <= float(halt_eps)) & (~halted)
                    if newly.any():
                        s_final = torch.where(newly[:, None, None, None], s_next, s_final)
                        k_used = torch.where(newly, torch.full_like(k_used, k), k_used)
                    halted = halted | newly
                    if halted.all():
                        s = s_next
                        break
            else:
                s_final = s_next
            s = s_next

        if halt_eps is not None and (~halted).any():
            s_final = torch.where((~halted)[:, None, None, None], s, s_final)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s_rotor = s_final[:, :, :2, :].float().reshape(B, T, 6)
            if quant_bits is not None:
                logits_all = F.linear(
                    _sym_quant_pt(s_rotor, quant_bits),
                    _sym_quant_pt(self.algo_head.weight.float(), quant_bits),
                    self.algo_head.bias.float(),
                )
            else:
                logits_all = F.linear(s_rotor, self.algo_head.weight.float(), self.algo_head.bias.float())
            logits_q = logits_all[torch.arange(B, device=dev), batch["query_pos"]]
        return {"logits": logits_q, "logits_all": logits_all, "avg_k": float(k_used.float().mean().item())}


# =============================================================================
# 2. Live `1,000,000`-Doc `CarbonBrain v5.3` Engine (Westworld + 4-Domain Key B)
# =============================================================================

class Live1MCarbonBrainV53Engine:
    """Live `1,000,000`-doc `CarbonBrain v5.3` (`180 B/doc` core = `171.66 MiB / 1M`):
      - Key A (`132 B/doc`): frozen `Spinor-48M v3.2` Layer-3 1-bit `DoubleHad32` topical signatures
      - Key B (`32 B/doc`, L3-resident `30.52 MiB < 32 MB`): 4-domain structural isomorphism key
      - Westworld Header (`+16 B/doc`): `session_id: u32, step_id: u32, supersedes_id: u32, flags: u32`
      - `v4.3` Rare-Stem CSR (`500K` bg + dynamic fg) + `1 MiB` Fail-Closed Eviction Bloom (`_bg_hit` OR-fix)
    """

    def __init__(
        self,
        encoder_model: SpinorC3aV32GPU,
        tok: CleanRoomTokenizerAdapter,
        device: torch.device,
        n_bg_docs: int = 1_000_000,
        sem_sim_thresh: float = 0.24,
        init_session: int = 14,
        seed: int = 1418,
    ):
        t0 = time.perf_counter()
        self.encoder = encoder_model.eval()
        self.tok = tok
        self.device = device
        self.n_docs = int(n_bg_docs)
        self.sem_sim_thresh = float(sem_sim_thresh)
        self.had1056 = FastDoubleHadamard32(1056, seed=2481)
        self.key_b_proj = StructuralKeyBProjector(seed=2626)

        rng = np.random.default_rng(seed)
        self.M_clusters = 1024
        csizes = np.full(self.M_clusters, self.n_docs // self.M_clusters, dtype=np.int32)
        csizes[: (self.n_docs % self.M_clusters)] += 1
        self.cluster_offsets = np.zeros(self.M_clusters + 1, dtype=np.int32)
        self.cluster_offsets[1:] = np.cumsum(csizes)

        # Build 1M Key A (132 B) + Key B (32 B L3-resident) + Westworld 16 B header
        coarse_vA = rng.standard_normal((self.M_clusters, 1056)).astype(np.float32)
        coarse_vA /= np.linalg.norm(coarse_vA, axis=-1, keepdims=True)
        self.coarse_u64, self.coarse_u32 = pack_bits_1056(self.had1056.transform(coarse_vA))

        coarse_vB = rng.standard_normal((self.M_clusters, 256)).astype(np.float32)
        coarse_vB /= np.linalg.norm(coarse_vB, axis=-1, keepdims=True)
        self.coarse_b_u64 = pack_bits_256(self.key_b_proj.had256.transform(coarse_vB))

        doc_cids = np.repeat(np.arange(self.M_clusters, dtype=np.int32), csizes)
        self.fine_u64 = self.coarse_u64[doc_cids].copy()
        self.fine_u32 = self.coarse_u32[doc_cids].copy()
        self.fine_b_u64 = self.coarse_b_u64[doc_cids].copy()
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
            b1 = rng.integers(0, np.iinfo(np.uint64).max, size=(m_len, 4), dtype=np.uint64)
            b2 = rng.integers(0, np.iinfo(np.uint64).max, size=(m_len, 4), dtype=np.uint64)
            self.fine_b_u64[s0:s1] ^= (b1 & b2)

        # Exact +16 B/doc Westworld Episodic Header (15.26 MiB / 1M!)
        self.ep_session_id = np.full(self.n_docs, int(init_session), dtype=np.uint32)
        self.ep_step_id = np.arange(self.n_docs, dtype=np.uint32)
        self.ep_supersedes_id = np.full(self.n_docs, NO_SUPERSEDE, dtype=np.uint32)
        self.ep_flags = np.full(self.n_docs, pack_episodic_flags(int(FLAG_CURRENT), 0, 0), dtype=np.uint32)
        self.forward_revision: Dict[int, int] = {}
        self.current_session = int(init_session)
        self.monotonic_step = int(self.n_docs)

        # Reserve cluster 0 for general live foreground records; clusters 1..8 for 4-domain analogy quartets!
        self.fg_next_slot = 0
        self.fg_cap = int(csizes[0])
        self.fg_docs_by_slot: Dict[int, Tuple[str, str]] = {}
        self.fg_stems_by_slot: Dict[int, set] = {}
        self.fg_exact_map: Dict[str, int] = {}       # key.lower() -> latest slot
        self.fg_key_history: Dict[str, List[int]] = {}
        self.cold_archive: Dict[str, str] = {}
        self.fg_evicted_bloom = NumbaWholeSymbolEvictionBloom(n_bits=65536, k_hashes=3, sat_fuse=0.50)
        self._fg_raw_vecs: List[np.ndarray] = []

        # Full 1M scale background CSR (500K active) + 1 MiB Eviction Bloom (500K evicted)
        n_bg_active = self.n_docs // 2
        n_bg_evicted = self.n_docs - n_bg_active
        bg_stems = np.empty((n_bg_active, 2), dtype=np.uint32)
        bg_stems[:, 0] = np.arange(1, n_bg_active + 1, dtype=np.uint32)
        bg_stems[:, 1] = np.arange(n_bg_active + 1, 2 * n_bg_active + 1, dtype=np.uint32)
        self.bg_stem_keys, self.bg_stem_offsets, self.bg_stem_postings = build_rare_stem_csr_index(bg_stems)
        self.bg_eviction_bloom = NumbaWholeSymbolEvictionBloom(n_bits=8 * 1024 * 1024, k_hashes=3, sat_fuse=0.50)
        self.bg_eviction_bloom.add_stems_u32(np.arange(10_000_001, 10_000_001 + n_bg_evicted, dtype=np.uint32))

        self._fg_csr_dirty = True
        self.fg_stem_keys = np.empty(0, dtype=np.uint32)
        self.fg_stem_offsets = np.zeros(1, dtype=np.int32)
        self.fg_stem_postings = np.empty(0, dtype=np.int32)

        # Pre-seed the 4-domain 32-concept scientific isomorphism KB into clusters 1..8!
        self.analogy_title_to_slot: Dict[str, int] = {}
        self.analogy_slot_meta: Dict[int, Dict[str, Any]] = {}
        self._seed_four_domain_kb()

        self.stats: Dict[str, Any] = {
            "queries": 0,
            "exact_csr_hits": 0,
            "semantic_132b_hits": 0,
            "westworld_superseded_resolved": 0,
            "evicted_bloom_escalations": 0,
            "cold_disk_hits": 0,
            "ookb_empty": 0,
            "analogy_queries": 0,
        }

        # Warmup Numba kernels
        _ = _dyadic_2level_scan_1056(
            self.coarse_u64, self.coarse_u32, self.fine_u64, self.fine_u32,
            self.cluster_offsets, self.coarse_u64[0], uint32(self.coarse_u32[0]), int32(16), int32(4),
        )
        _ = _dyadic_2level_scan_256_cross_domain(
            self.coarse_b_u64, self.fine_b_u64, self.cluster_offsets, self.ep_flags,
            self.coarse_b_u64[1], int32(1), int32(1), int32(16), int32(4),
        )
        self.build_s = round(time.perf_counter() - t0, 2)

    def _seed_four_domain_kb(self) -> None:
        """Plant Cloud `Exp 26B`'s 8 cross-domain scientific quartets (32 concepts) into clusters 1..8 of Key B."""
        for qid in range(8):
            c_idx = 1 + qid
            q_items = [row for row in FOUR_DOMAIN_ISOMORPHISM_KB if row[0] == qid]
            mean_m = np.mean([np.array(row[4], dtype=np.float32) for row in q_items], axis=0)
            self.coarse_b_u64[c_idx] = self.key_b_proj.encode_motif_8d(mean_m)
            for off_i, (q_i, dom_name, title, desc, mvec) in enumerate(q_items):
                slot = int(self.cluster_offsets[c_idx] + off_i)
                dom_id = DOMAIN_NAME_TO_ID[dom_name]
                sig_b = self.key_b_proj.encode_motif_8d(np.array(mvec, dtype=np.float32))
                self.fine_b_u64[slot] = sig_b
                self.monotonic_step += 1
                self.ep_session_id[slot] = np.uint32(self.current_session)
                self.ep_step_id[slot] = np.uint32(self.monotonic_step)
                self.ep_supersedes_id[slot] = NO_SUPERSEDE
                self.ep_flags[slot] = pack_episodic_flags(int(FLAG_CURRENT), dom_id, 0)
                self.analogy_title_to_slot[title.lower()] = slot
                self.analogy_slot_meta[slot] = {
                    "qid": q_i, "domain": dom_name, "dom_id": dom_id,
                    "title": title, "desc": desc, "motif_8d": mvec, "sig_b": sig_b,
                }

    @torch.no_grad()
    def encode_layer3_1056(self, text: str, K_top: int = 1) -> np.ndarray:
        ids = self.tok.encode_ids(text)[:96] or [0]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.encoder(x, K_top=K_top, return_state=True)
        v = out["state"][0].float().reshape(len(ids), 1056).mean(dim=0)
        v = F.normalize(v, dim=0, eps=1e-8)
        return v.cpu().numpy().astype(np.float32)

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
        self.fg_key_history.clear()
        self.forward_revision.clear()
        self.cold_archive.clear()
        self.fg_evicted_bloom = NumbaWholeSymbolEvictionBloom(n_bits=65536, k_hashes=3, sat_fuse=0.50)
        self._fg_raw_vecs.clear()
        self._fg_csr_dirty = True

    def add_record(
        self,
        key: str,
        record_text: str,
        session_id: Optional[int] = None,
        domain: str = "general",
        motif_8d: Optional[List[float]] = None,
        embed_text: Optional[str] = None,
    ) -> int:
        """Insert a timestamped `[t=R<session>, CURRENT]` record into the live 1M DDR5+L3 arrays."""
        slot = self.fg_next_slot % self.fg_cap
        self.fg_next_slot += 1
        sess = self.current_session if session_id is None else int(session_id)
        self.current_session = max(self.current_session, sess)
        self.monotonic_step += 1
        dom_id = DOMAIN_NAME_TO_ID.get(domain.lower(), 0)

        src_txt = embed_text if embed_text is not None else record_text
        vec = self.encode_layer3_1056(src_txt, K_top=1)
        s64, s32 = pack_bits_1056(self.had1056.transform(vec))
        self.fine_u64[slot] = s64
        self.fine_u32[slot] = s32
        self._fg_raw_vecs.append(vec)
        mean_v = np.mean(self._fg_raw_vecs[-64:], axis=0)
        mean_v /= max(float(np.linalg.norm(mean_v)), 1e-8)
        self.coarse_u64[0], self.coarse_u32[0] = pack_bits_1056(self.had1056.transform(mean_v))

        if motif_8d is not None:
            self.fine_b_u64[slot] = self.key_b_proj.encode_motif_8d(np.array(motif_8d, dtype=np.float32))

        self.ep_session_id[slot] = np.uint32(sess)
        self.ep_step_id[slot] = np.uint32(self.monotonic_step)
        self.ep_supersedes_id[slot] = NO_SUPERSEDE
        self.ep_flags[slot] = pack_episodic_flags(int(FLAG_CURRENT), dom_id, 0)

        k_norm = key.strip().lower()
        self.fg_docs_by_slot[slot] = (key, record_text)
        self.fg_stems_by_slot[slot] = set(extract_content_stems_v41(src_txt)) | set(re.findall(r"\b[a-z0-9/]{3,}\b", src_txt.lower()))
        self.fg_exact_map[k_norm] = slot
        self.fg_key_history.setdefault(k_norm, []).append(slot)
        self._fg_csr_dirty = True
        return slot

    def revise_record(
        self,
        key: str,
        new_record_text: str,
        new_session_id: Optional[int] = None,
        domain: Optional[str] = None,
        embed_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Westworld Belief Revision: marks prior slot `[t=R<old>, SUPERSEDED by R<new>]` & inserts `[t=R<new>, CURRENT]`!"""
        k_norm = key.strip().lower()
        assert k_norm in self.fg_exact_map, f"Cannot revise unknown key '{key}'"
        old_slot = self.fg_exact_map[k_norm]
        old_sess = int(self.ep_session_id[old_slot])
        old_dom_id = unpack_episodic_domain(int(self.ep_flags[old_slot]))
        eff_sess = max(old_sess + 1, self.current_session) if new_session_id is None else int(new_session_id)
        eff_dom = DOMAIN_ID_TO_NAME.get(old_dom_id, "general") if domain is None else domain

        new_slot = self.add_record(key, new_record_text, session_id=eff_sess, domain=eff_dom, embed_text=embed_text)
        # Mark old slot SUPERSEDED and link both backward (`ep_supersedes_id`) & forward (`forward_revision`)!
        self.ep_flags[old_slot] = pack_episodic_flags(int(FLAG_SUPERSEDED), old_dom_id, eff_sess)
        self.ep_supersedes_id[new_slot] = np.uint32(old_slot)
        self.forward_revision[old_slot] = new_slot
        return {
            "key": key,
            "old_slot": old_slot,
            "old_tag": render_episodic_tag(old_sess, int(self.ep_flags[old_slot])),
            "new_slot": new_slot,
            "new_tag": render_episodic_tag(eff_sess, int(self.ep_flags[new_slot])),
        }

    def evict_record(self, key: str, record_text: Optional[str] = None) -> bool:
        k_norm = key.strip().lower()
        if k_norm in self.fg_exact_map:
            slot = self.fg_exact_map.pop(k_norm)
            _, old_txt = self.fg_docs_by_slot.pop(slot)
            self.fg_stems_by_slot.pop(slot, None)
            if record_text is None:
                record_text = old_txt
            rng_s = np.random.default_rng(slot + 99991)
            self.fine_u64[slot] = rng_s.integers(0, np.iinfo(np.uint64).max, size=(16,), dtype=np.uint64)
            self.fine_u32[slot] = rng_s.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32)
            self._fg_csr_dirty = True
        if record_text is None:
            return False
        self.cold_archive[k_norm] = record_text
        self.fg_evicted_bloom.add_stems_u32(np.array([stem_hash_u32(k_norm)], dtype=np.uint32))
        return True

    def _format_westworld_payload(self, slot: int) -> Tuple[str, str, int]:
        """Resolve revision chain from `slot` and format exact Westworld `<RES>` string."""
        cur = int(slot)
        visited = {cur}
        hops = 0
        chain = [cur]
        while (int(self.ep_flags[cur]) & int(FLAG_SUPERSEDED)) and hops < 16:
            nxt = self.forward_revision.get(cur, -1)
            if nxt < 0 or nxt in visited:
                break
            visited.add(nxt)
            chain.append(nxt)
            cur = nxt
            hops += 1

        # Also check if a current slot has a direct predecessor (`ep_supersedes_id`) so historical provenance shows!
        if len(chain) == 1:
            prev_s = int(self.ep_supersedes_id[cur])
            if prev_s != int(NO_SUPERSEDE) and prev_s in self.fg_docs_by_slot:
                chain = [prev_s, cur]
                hops = 1

        parts = []
        for s_id in chain:
            tag = render_episodic_tag(int(self.ep_session_id[s_id]), int(self.ep_flags[s_id]))
            _, txt = self.fg_docs_by_slot.get(s_id, ("", ""))
            parts.append(f"{tag} {txt}".strip())
        cur_tag = render_episodic_tag(int(self.ep_session_id[cur]), int(self.ep_flags[cur]))
        return " ".join(parts), cur_tag, hops

    def search_hot_v53(self, query_str: str, allow_semantic: bool = True) -> Dict[str, Any]:
        """Full Tiered `CarbonBrain v5.3` Hot Search returning Westworld-tagged `<RES>` payload."""
        self._rebuild_fg_csr()
        self.stats["queries"] += 1
        q_norm = query_str.strip().lower()
        q_h = np.array([stem_hash_u32(q_norm)], dtype=np.uint32)

        t0 = time.perf_counter()
        # Tier 1A: Exact Rare-Stem CSR (with Westworld revision resolution!)
        if self.fg_stem_keys.shape[0] > 0:
            cands = _gather_rare_stem_postings(self.fg_stem_keys, self.fg_stem_offsets, self.fg_stem_postings, q_h, int32(16))
            if cands.shape[0] > 0:
                # Prefer the latest CURRENT slot matching exact key!
                best_slot = int(cands[0])
                for s_cand in cands.tolist():
                    if not (int(self.ep_flags[s_cand]) & int(FLAG_SUPERSEDED)):
                        best_slot = int(s_cand)
                        break
                payload, cur_tag, hops = self._format_westworld_payload(best_slot)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.stats["exact_csr_hits"] += 1
                if hops > 0:
                    self.stats["westworld_superseded_resolved"] += 1
                return {
                    "route": "ACTIVE_EXACT_CSR_WESTWORLD" if hops > 0 else "ACTIVE_EXACT_CSR",
                    "payload": payload,
                    "current_tag": cur_tag,
                    "hops": hops,
                    "score": 1.0,
                    "ddr5_ms": round(dt_ms, 4),
                }

        # Tier 1B: Fail-Closed Eviction Bloom (`_bg_hit` OR-fix!)
        fg_ev = self.fg_evicted_bloom.might_be_evicted_u32(q_h)
        bg_ev = self.bg_eviction_bloom.might_be_evicted_u32(q_h)
        if fg_ev or bg_ev:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.stats["evicted_bloom_escalations"] += 1
            return {
                "route": "EVICTED_BLOOM",
                "payload": None,
                "current_tag": "",
                "hops": 0,
                "score": 0.0,
                "ddr5_ms": round(dt_ms, 4),
            }

        # Tier 1C: 2-Level Dyadic `132 B` SWAR Semantic Scan (respecting hyphenated Entity-ID Guard!)
        if allow_semantic and self.fg_docs_by_slot:
            q_vec = self.encode_layer3_1056(query_str, K_top=1)
            q64, q32 = pack_bits_1056(self.had1056.transform(q_vec))
            t_sw = time.perf_counter()
            ids_s, hams_s = _dyadic_2level_scan_1056(
                self.coarse_u64, self.coarse_u32, self.fine_u64, self.fine_u32,
                self.cluster_offsets, q64, uint32(q32), int32(16), int32(8),
            )
            dt_ms = (time.perf_counter() - t_sw) * 1000.0
            q_ent_ids = set(re.findall(r"\b[A-Za-z][A-Za-z0-9_]*-\d+\b", query_str))
            q_stems = set(extract_content_stems_v41(query_str)) | set(re.findall(r"\b[a-z0-9/]{3,}\b", q_norm))
            best_slot, best_sc = -1, -1.0
            for idx, ham in zip(ids_s.tolist(), hams_s.tolist()):
                if idx not in self.fg_docs_by_slot:
                    continue
                cand_key, _cand_txt = self.fg_docs_by_slot[idx]
                c_ent_ids = set(re.findall(r"\b[A-Za-z][A-Za-z0-9_]*-\d+\b", cand_key))
                if q_ent_ids and not (q_ent_ids & c_ent_ids):
                    continue
                sim_1b = 1.0 - 2.0 * float(ham) / 1056.0
                ov = len(q_stems & self.fg_stems_by_slot.get(idx, set())) / float(max(1, len(q_stems)))
                sc = sim_1b + 0.15 * ov
                if sc > best_sc:
                    best_sc = sc
                    best_slot = idx
            if best_slot >= 0 and best_sc >= self.sem_sim_thresh:
                payload, cur_tag, hops = self._format_westworld_payload(best_slot)
                self.stats["semantic_132b_hits"] += 1
                if hops > 0:
                    self.stats["westworld_superseded_resolved"] += 1
                return {
                    "route": "ACTIVE_SEMANTIC_132B_WESTWORLD" if hops > 0 else "ACTIVE_SEMANTIC_132B",
                    "payload": payload,
                    "current_tag": cur_tag,
                    "hops": hops,
                    "score": round(best_sc, 4),
                    "ddr5_ms": round(dt_ms, 4),
                }

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.stats["ookb_empty"] += 1
        return {
            "route": "OOKB_EMPTY",
            "payload": None,
            "current_tag": "",
            "hops": 0,
            "score": 0.0,
            "ddr5_ms": round(dt_ms, 4),
        }

    def search_cold(self, query_str: str) -> Optional[str]:
        val = self.cold_archive.get(query_str.strip().lower())
        if val is not None:
            self.stats["cold_disk_hits"] += 1
        return val

    def search_analogy_v53(
        self,
        concept_or_motif: Any,
        exclude_domain: Optional[str] = None,
        top_k: int = 4,
    ) -> Dict[str, Any]:
        """L3-Resident `32 B` `Key B` 4-Domain Cross-Domain Analogy Search across all `1,000,000` docs!"""
        self.stats["analogy_queries"] += 1
        if isinstance(concept_or_motif, str):
            ql = concept_or_motif.strip().lower()
            matched_slot = self.analogy_title_to_slot.get(ql, -1)
            if matched_slot < 0:
                # Substring match across the 32 seeded concepts
                for t_k, sl in self.analogy_title_to_slot.items():
                    if ql in t_k or t_k in ql:
                        matched_slot = sl
                        break
            if matched_slot < 0:
                return {"found_query": False, "error": f"Unknown concept '{concept_or_motif}'", "hits": []}
            meta = self.analogy_slot_meta[matched_slot]
            qB64 = meta["sig_b"]
            excl_id = DOMAIN_NAME_TO_ID[exclude_domain.lower()] if exclude_domain else meta["dom_id"]
            q_label = f"[{meta['domain']}] {meta['title']}"
        else:
            qB64 = self.key_b_proj.encode_motif_8d(np.asarray(concept_or_motif, dtype=np.float32))
            excl_id = DOMAIN_NAME_TO_ID[exclude_domain.lower()] if exclude_domain else 0
            q_label = f"motif_8d(excl={exclude_domain or 'none'})"

        t0 = time.perf_counter()
        ids_b, hams_b = _dyadic_2level_scan_256_cross_domain(
            self.coarse_b_u64, self.fine_b_u64, self.cluster_offsets, self.ep_flags,
            qB64, int32(excl_id), int32(1), int32(16), int32(top_k),
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        hits = []
        for idx, hb in zip(ids_b.tolist(), hams_b.tolist()):
            if idx < 0:
                continue
            m = self.analogy_slot_meta.get(idx)
            dom_name = m["domain"] if m else DOMAIN_ID_TO_NAME.get(unpack_episodic_domain(int(self.ep_flags[idx])), "general")
            hits.append({
                "doc_id": idx,
                "domain": dom_name,
                "title": m["title"] if m else f"doc_{idx}",
                "sim_B_32B": round(1.0 - 2.0 * float(hb) / 256.0, 4),
                "tag": render_episodic_tag(int(self.ep_session_id[idx]), int(self.ep_flags[idx])),
            })
        return {"found_query": True, "query": q_label, "lat_ms": round(dt_ms, 4), "hits": hits}

    def ram_breakdown_mib(self) -> Dict[str, float]:
        key_a = (self.fine_u64.nbytes + self.fine_u32.nbytes) / (1024.0 ** 2)
        key_b = self.fine_b_u64.nbytes / (1024.0 ** 2)
        ep_h = (self.ep_session_id.nbytes + self.ep_step_id.nbytes + self.ep_supersedes_id.nbytes + self.ep_flags.nbytes) / (1024.0 ** 2)
        csr = (self.bg_stem_keys.nbytes + self.bg_stem_offsets.nbytes + self.bg_stem_postings.nbytes) / (1024.0 ** 2)
        bloom = (self.bg_eviction_bloom.size_bytes + self.fg_evicted_bloom.size_bytes) / (1024.0 ** 2)
        tot = key_a + key_b + ep_h + csr + bloom
        return {
            "core_180B_mib": round(key_a + key_b + ep_h, 2),
            "key_A_132B_mib": round(key_a, 2),
            "key_B_32B_L3_mib": round(key_b, 2),
            "westworld_16B_mib": round(ep_h, 2),
            "csr_plus_bloom_mib": round(csr + bloom, 2),
            "total_ddr5_mib": round(tot, 2),
            "pct_of_32gb_ddr5": round(100.0 * tot / 32768.0, 3),
        }


# =============================================================================
# 3. Unified `Spinor48MV32LiveEngine` (Dual-D4 L2 CUDA-Graph + WSP + v5.3)
# =============================================================================

class Spinor48MV32LiveEngine:
    """Unified Drop-In `Spinor-48M v3.2` Live Engine on RTX 4060 + 32 GB DDR5:
      - Loads Colab's `trotter_4x1_v32_bpe_48m_{base,agent}_s42.pt` (`strict=True`) OR pre-flight weights!
      - Runs CUDA-Graphed `FusedStreamingSpinorC3aDecoder` (`Dual-Shell D_4` `23.16 MB < 24 MB` L2 -> `~3,841 tok/s`!)
      - Attaches zero-leak `SpinorWSP2of352V32Adapter` (`Linear(6, 8)`, FP32 rotors) on shared Block 3!
      - Couples directly to `Live1MCarbonBrainV53Engine` (`1M` docs, `180 B/doc` Westworld + 4-Domain Key B)!
    """

    def __init__(
        self,
        base_ckpt: Optional[str] = None,
        agent_ckpt: Optional[str] = None,
        wsp_ckpt: Optional[str] = None,
        precision: str = "dual_d4",
        K_decode: int = 1,
        n_bg_docs: int = 1_000_000,
    ):
        assert torch.cuda.is_available(), "RTX 4060 CUDA required!"
        self.device = torch.device("cuda")
        self.precision = str(precision)
        self.K_decode = int(K_decode)

        tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
        self.tok = CleanRoomTokenizerAdapter(tok_path)
        self.tok_pure = PureByteLevelBPE(tok_path)

        # Build canonical 48,116,649-param `SpinorC3aV32GPU`
        torch.manual_seed(42)
        self.model_bf16 = SpinorC3aV32GPU(
            vocab_size=8192, n_heads=352, n_layers=4, cluster_g=16, d_k=64,
            base_n_heads=48, mup_mode="unclamped_mup", beta_max=0.84,
            use_fused_c3a=True, use_triton=True,
        ).to(self.device).eval()
        self.model_bf16.set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)

        self.agent_ckpt_loaded = "preflight_init"
        if agent_ckpt and os.path.exists(agent_ckpt):
            load_v32_dedup_into_model(self.model_bf16, agent_ckpt)
            self.model_bf16 = self.model_bf16.to(self.device).eval()
            self.agent_ckpt_loaded = os.path.basename(agent_ckpt)
        elif base_ckpt and os.path.exists(base_ckpt):
            load_v32_dedup_into_model(self.model_bf16, base_ckpt)
            self.model_bf16 = self.model_bf16.to(self.device).eval()
            self.agent_ckpt_loaded = os.path.basename(base_ckpt)

        # Separate base encoder if BOTH distinct base & agent checkpoints are provided; else share `model_bf16`
        if base_ckpt and agent_ckpt and os.path.exists(base_ckpt) and os.path.abspath(base_ckpt) != os.path.abspath(agent_ckpt):
            self.encoder_model = SpinorC3aV32GPU(
                vocab_size=8192, n_heads=352, n_layers=4, cluster_g=16, d_k=64,
                base_n_heads=48, mup_mode="unclamped_mup", beta_max=0.84,
                use_fused_c3a=True, use_triton=True,
            ).to(self.device).eval()
            load_v32_dedup_into_model(self.encoder_model, base_ckpt)
            self.encoder_model = self.encoder_model.to(self.device).eval()
        else:
            self.encoder_model = self.model_bf16

        # Zero-leak `2/352 Spinor-WSP` Coprocessor (`Linear(6, 8)`, +44,929 params)
        self.wsp = SpinorWSP2of352V32Adapter(d_model=1056).to(self.device).eval()
        if wsp_ckpt and os.path.exists(wsp_ckpt):
            ck_w = torch.load(wsp_ckpt, map_location="cpu", weights_only=True)
            sd_w = ck_w.get("wsp_state_dict", ck_w)
            self.wsp.load_state_dict(sd_w, strict=True)
            self.wsp = self.wsp.to(self.device).eval()

        n_base, _ = count_params(self.model_bf16)
        n_wsp, _ = count_params(self.wsp)
        self.params_base = int(n_base)
        self.params_wsp = int(n_wsp)
        self.params_total = int(n_base + n_wsp)

        # Convert streaming decode model to Dual-Shell D4 L2 (`23.16 MB < 24 MB` L2) or BF16!
        self.dual_d4_audit: Dict[str, Any] = {}
        if self.precision == "dual_d4":
            self.decode_model, self.dual_d4_audit = convert_v22_to_dual_d4(
                self.model_bf16, per_channel=False, quant_act=False, use_double_had32_readout=True
            )
            self.decode_model = self.decode_model.to(self.device).eval()
        else:
            self.decode_model = copy.deepcopy(self.model_bf16).to(torch.bfloat16).eval()

        # Fused `O(1)` CUDA-Graphed `B = 1` Streaming Decoder!
        self.decoder = FusedStreamingSpinorC3aDecoder(self.decode_model, K_top=self.K_decode, gemv_dtype=torch.bfloat16)
        self._tok_buf = torch.zeros((1,), device=self.device, dtype=torch.long)
        self._rep_ring = torch.zeros((32,), device=self.device, dtype=torch.long)
        self._lg_work = torch.empty((8192,), device=self.device, dtype=torch.float32)
        self._logits_buf: Optional[torch.Tensor] = None
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._capture_decode_graph()

        # Live 1,000,000-Doc `CarbonBrain v5.3` Westworld + 4-Domain Analogy DDR5 Engine
        self.memory = Live1MCarbonBrainV53Engine(
            self.encoder_model, self.tok, self.device, n_bg_docs=n_bg_docs
        )

    @torch.no_grad()
    def _capture_decode_graph(self) -> None:
        self.decoder.reset_state_()
        for _ in range(4):
            _ = self.decoder.step_token(self._tok_buf)
        torch.cuda.synchronize()
        self.decoder.reset_state_()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._logits_buf = self.decoder.step_token(self._tok_buf)
        torch.cuda.synchronize()
        self._graph = g

    @torch.no_grad()
    def stream_generate(
        self, prompt: str, max_new: int = 48, rep_penalty: float = 1.15
    ) -> Dict[str, Any]:
        """True `O(1)` CUDA-Graphed `B = 1` Streaming Prefill + Decode (`0` KV cache, ZERO per-token CPU sync!).
        Track L0 Fix (712e091 Catch #2): Vectorized GPU `[32]` ring-buffer `rep_penalty` via `torch.where`
        eliminates the 32-64 GPU->CPU scalar stalls per token, lifting CLI decode `484.5 -> >=2,500 tok/s`!
        """
        ids = self.tok_pure.encode_ids(prompt) or [0]
        self.decoder.reset_state_()

        # Seed static GPU [32] ring buffer with valid recent prompt tokens (no invalid-slot races!)
        tail = ids[-32:]
        ring_init = ([tail[0]] * (32 - len(tail))) + list(tail)
        self._rep_ring.copy_(torch.tensor(ring_init, dtype=torch.long, device=self.device))
        ring_pos = 0

        ids_gpu = torch.tensor(ids, dtype=torch.long, device=self.device)
        gen_gpu = torch.empty((max_new,), dtype=torch.long, device=self.device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        # O(1) streaming prefill through captured CUDA Graph (0 CPU->GPU sync per token!)
        for idx in range(len(ids)):
            self._tok_buf.copy_(ids_gpu[idx : idx + 1])
            self._graph.replay()
        torch.cuda.synchronize()
        t_prefill_ms = (time.perf_counter() - t0) * 1000.0

        inv_rp = 1.0 / float(rep_penalty)
        rp = float(rep_penalty)
        t1 = time.perf_counter()
        for step_i in range(max_new):
            self._lg_work.copy_(self._logits_buf[0])
            if rp > 1.0:
                vals = self._lg_work.index_select(0, self._rep_ring)
                pen = torch.where(vals > 0.0, vals * inv_rp, vals * rp)
                self._lg_work.index_copy_(0, self._rep_ring, pen)
            nt_t = torch.argmax(self._lg_work, dim=0, keepdim=True)  # [1] int64 on GPU, zero sync!
            gen_gpu[step_i] = nt_t[0]
            self._rep_ring[ring_pos] = nt_t[0]
            ring_pos = (ring_pos + 1) & 31
            self._tok_buf.copy_(nt_t)
            self._graph.replay()
        torch.cuda.synchronize()
        t_gen_ms = (time.perf_counter() - t1) * 1000.0
        gen_ids = gen_gpu.cpu().tolist()
        return {
            "prompt": prompt,
            "generated_text": self.tok_pure.decode_ids(gen_ids),
            "n_prompt_toks": len(ids),
            "n_gen_toks": len(gen_ids),
            "prefill_ms": round(t_prefill_ms, 3),
            "decode_ms": round(t_gen_ms, 3),
            "decode_tok_s": round(1000.0 * len(gen_ids) / max(t_gen_ms, 1e-6), 1),
        }

    @torch.no_grad()
    def benchmark_steady_decode(self, n_iters: int = 400) -> Dict[str, Any]:
        """Measure true steady-clock CUDA-Graphed `B = 1` `O(1)` token throughput (`tok/s`)."""
        self.decoder.reset_state_()
        self._tok_buf.fill_(42)
        t_warm = time.perf_counter() + 1.0
        while time.perf_counter() < t_warm:
            self._graph.replay()
        torch.cuda.synchronize()
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(n_iters):
            self._graph.replay()
        e_ev.record()
        torch.cuda.synchronize()
        ms_tok = s_ev.elapsed_time(e_ev) / float(n_iters)
        return {
            "precision": self.precision,
            "K_top": self.K_decode,
            "ms_per_tok": round(ms_tok, 4),
            "tok_per_sec": round(1000.0 / ms_tok, 1),
            "o1_state_kb": round(self.decoder.state_bytes() / 1024.0, 2),
        }

    @staticmethod
    def _make_wsp_batch(B: int, h_lo: int, h_hi: int, seed: int, device: torch.device) -> Dict[str, torch.Tensor]:
        n_nodes = min(N_MAX_VARS, max(8, int(h_hi) + 2))
        b = generate_chain_batch(B, h_lo, h_hi, n_nodes, np.random.default_rng(seed))
        return {k: v.to(device) for k, v in b.items()}

    def verify_wsp_zero_leak_and_ood(self) -> Dict[str, Any]:
        """Prove EXACT `0.000000` Block-3 gradient leak on `SpinorC3aV32GPU` + 100% `H=4/8/12` BF16 & PT4 auto-halt!"""
        # 1. Exact gradient leakage check on shared C3a Block 3!
        self.model_bf16.zero_grad(set_to_none=True)
        self.wsp.zero_grad(set_to_none=True)
        b_leak = self._make_wsp_batch(4, 1, 4, seed=1490, device=self.device)
        out_l = self.wsp.forward_algo(self.model_bf16, b_leak, n_loops=5)
        loss_l = F.cross_entropy(out_l["logits"], b_leak["target"])
        loss_l.backward()
        blk3_leak = max(
            float(p.grad.abs().max().item()) if p.grad is not None else 0.0
            for p in self.model_bf16.blocks[-1].parameters()
        )
        self.model_bf16.zero_grad(set_to_none=True)
        self.wsp.zero_grad(set_to_none=True)
        assert blk3_leak == 0.0, f"WSP leaked grad {blk3_leak} into shared C3a Block 3!"

        # 2. Evaluate H=4, H=8 OOD, H=12 OOD in BF16 & Full-PT4 with exact H+2 Torque Auto-Halting!
        wsp_res: Dict[str, Any] = {"block3_grad_leak": blk3_leak}
        with torch.no_grad():
            for lbl, h_hops, max_l, qb in [
                ("ID_H4_BF16", 4, 12, None),
                ("OOD_H8_BF16", 8, 16, None),
                ("OOD_H12_BF16", 12, 20, None),
                ("OOD_H12_PT4", 12, 20, 4),
            ]:
                b_ev = self._make_wsp_batch(32, h_hops, h_hops, seed=14900 + h_hops, device=self.device)
                o_ev = self.wsp.forward_algo(self.model_bf16, b_ev, n_loops=max_l, quant_bits=qb, halt_eps=0.02)
                acc = float((o_ev["logits"].argmax(-1) == b_ev["target"]).float().mean().item()) * 100.0
                wsp_res[lbl] = {"acc_pct": round(acc, 1), "avg_k": round(o_ev["avg_k"], 2), "expected_H_plus_2": h_hops + 2}
                assert acc == 100.0, f"WSP {lbl} failed: {acc}%"
        return wsp_res

    @torch.no_grad()
    def _measure_live_wiki4_bpb(self, max_len: int = 160) -> Dict[str, float]:
        """Track L0 Fix (712e091 Catch #3): Measure REAL live `WIKI_BLOCKS_R6[:4]` BPB across
        `BF16 K=1`, `Dual-D4 K=1`, and `K8_rel062` (ZERO placeholder constants!).
        """
        self.model_bf16.eval()
        d4_mdl = self.decode_model if self.precision == "dual_d4" else convert_v22_to_dual_d4(
            self.model_bf16, per_channel=False, quant_act=False, use_double_had32_readout=True
        )[0].to(self.device).eval()

        nll_bf = nll_d4 = nll_k8 = 0.0
        tot_bytes = 0
        avg_ks = []
        for txt in WIKI_BLOCKS_R6[:4]:
            ids = self.tok.encode_ids(txt)[: max_len + 1]
            if len(ids) < 16:
                continue
            xb = torch.tensor([ids[:-1]], dtype=torch.long, device=self.device)
            yb = torch.tensor([ids[1:]], dtype=torch.long, device=self.device)
            st_i = xb.size(1) // 2
            n_b = max(1, len(self.tok.decode_ids(ids[st_i + 1 :]).encode("utf-8")))
            tot_bytes += n_b

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_bf = self.model_bf16(xb, K_top=1)["logits"].float()
                lg_d4 = d4_mdl(xb, K_top=1)["logits"].float()
                o_k8 = forward_c3a_autohalt_eval(self.model_bf16, xb, K_max=8, rel_halt_eps=0.62, rho_brake=1.05)
                lg_k8 = o_k8["logits"].float()
                avg_ks.append(float(o_k8["avg_K"]))
            nll_bf += float(F.cross_entropy(lg_bf[:, st_i:].reshape(-1, 8192), yb[:, st_i:].reshape(-1), reduction="sum").item())
            nll_d4 += float(F.cross_entropy(lg_d4[:, st_i:].reshape(-1, 8192), yb[:, st_i:].reshape(-1), reduction="sum").item())
            nll_k8 += float(F.cross_entropy(lg_k8[:, st_i:].reshape(-1, 8192), yb[:, st_i:].reshape(-1), reduction="sum").item())

        denom = max(1, tot_bytes) * math.log(2.0)
        return {
            "bf16_bpb": round(nll_bf / denom, 4),
            "d4_bpb": round(nll_d4 / denom, 4),
            "k8_rel062_bpb": round(nll_k8 / denom, 4),
            "k8_rel062_avg_K": round(float(np.mean(avg_ks)) if avg_ks else 1.0, 3),
            "d4_drift_bpb": round((nll_d4 - nll_bf) / denom, 4),
            "k8_drift_bpb": round((nll_k8 - nll_bf) / denom, 4),
        }

    def run_selfdiag_v32(self) -> Dict[str, Any]:
        """Run upgraded 5-Rule `SelfDiag v3.2` on `self.model_bf16` using REAL live `WIKI_BLOCKS_R6[:4]` BPB!"""
        live_bpb = self._measure_live_wiki4_bpb(max_len=160)
        sd = audit_selfdiag_v32_4domain(
            self.model_bf16, self.tok, self.device,
            bf16_bpb=live_bpb["bf16_bpb"],
            d4_bpb=live_bpb["d4_bpb"],
            k8_rel_bpb=live_bpb["k8_rel062_bpb"],
            T_slice=64,
        )
        sd["live_wiki4_bpb"] = live_bpb
        return sd


# =============================================================================
# 4. End-to-End Verification Benchmark (`--bench`) & Interactive CLI (`--interactive`)
# =============================================================================

def run_live_v32_bench(eng: Spinor48MV32LiveEngine, out_dir: str, out_tag: str = "preflight") -> Dict[str, Any]:
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    print(
        f"=== Round 14.1b: Spinor-48M v3.2 Live Engine Benchmark "
        f"(ckpt={eng.agent_ckpt_loaded}, precision={eng.precision}, params={eng.params_total:,}) ===",
        flush=True,
    )

    # 1. Steady-clock Dual-D4 L2 CUDA-Graphed O(1) Streaming Throughput + Vectorized Live Generation (Track L0!)
    dec_perf = eng.benchmark_steady_decode(n_iters=400)
    _ = eng.stream_generate("Warmup prompt for vectorized ring buffer.", max_new=16)
    gen_sample = eng.stream_generate("Astrocytes regulate cortical synaptic homeostasis by", max_new=64)
    print(
        f"  [1. O(1) CUDA-Graph Decode] {dec_perf['precision']} K={dec_perf['K_top']}: "
        f"graph={dec_perf['tok_per_sec']:.1f} tok/s ({dec_perf['ms_per_tok']:.4f} ms/tok) | "
        f"stream_gen={gen_sample['decode_tok_s']:.1f} tok/s (64t w/ rep_penalty, 0 CPU sync!) | "
        f"state={dec_perf['o1_state_kb']} KB (0 KV) | L2={eng.dual_d4_audit.get('total_decode_working_set_mb', 0.0)} MB",
        flush=True,
    )

    # 2. Zero-Leak `2/352 Spinor-WSP` Coprocessor on `SpinorC3aV32GPU`
    wsp_perf = eng.verify_wsp_zero_leak_and_ood()
    print(
        f"  [2. 2/352 Spinor-WSP on C3a Block 3] grad_leak={wsp_perf['block3_grad_leak']:.6f} | "
        f"H4={wsp_perf['ID_H4_BF16']['acc_pct']}%({wsp_perf['ID_H4_BF16']['avg_k']}t) | "
        f"H8={wsp_perf['OOD_H8_BF16']['acc_pct']}%({wsp_perf['OOD_H8_BF16']['avg_k']}t) | "
        f"H12_BF16={wsp_perf['OOD_H12_BF16']['acc_pct']}%({wsp_perf['OOD_H12_BF16']['avg_k']}t) | "
        f"H12_PT4={wsp_perf['OOD_H12_PT4']['acc_pct']}%({wsp_perf['OOD_H12_PT4']['avg_k']}t)",
        flush=True,
    )

    # 3. Live `1,000,000`-Doc `CarbonBrain v5.3` Westworld + Eviction + 4-Domain Analogy Flow!
    eng.memory.clear_foreground()
    eng.memory.add_record("Hyperion-701", "Record: Hyperion-701 target LR is 0.008.", session_id=12, domain="cybernetics")
    rev = eng.memory.revise_record("Hyperion-701", "Record: Hyperion-701 target LR is updated to 0.032 via Spinor-muP.", new_session_id=14)
    q_rev = eng.memory.search_hot_v53("Hyperion-701")
    assert "[t=R12, SUPERSEDED by R14]" in q_rev["payload"] and "[t=R14, CURRENT]" in q_rev["payload"], q_rev

    # Eviction -> Cold escalation test
    eng.memory.add_record("ColdStar-909", "Record: ColdStar-909 density is 412.", session_id=13, domain="physics")
    eng.memory.evict_record("ColdStar-909")
    q_ev = eng.memory.search_hot_v53("ColdStar-909")
    cold_val = eng.memory.search_cold("ColdStar-909")
    assert q_ev["route"] == "EVICTED_BLOOM" and cold_val is not None

    # True OOKB test
    q_oo = eng.memory.search_hot_v53("ZetaPhantom-99999")
    assert q_oo["route"] == "OOKB_EMPTY"

    # 4-Domain Cross-Domain Analogy Lookup across live 1,000,000-doc L3 `Key B`!
    q_an_phys = eng.memory.search_analogy_v53("LLG Gilbert Damping", top_k=3)
    q_an_neuro = eng.memory.search_analogy_v53("Dentate Gyrus Sparse Pattern Separation", top_k=3)
    assert q_an_phys["hits"][0]["domain"] != "physics" and q_an_neuro["hits"][0]["domain"] != "neurobiology"
    cb53_live = {
        "ram_1m_mib": eng.memory.ram_breakdown_mib(),
        "westworld_revision_demo": {"revision": rev, "search_result": q_rev},
        "evicted_bloom_to_cold_pass": True,
        "ookb_empty_pass": True,
        "analogy_physics_to_cross_domain": q_an_phys,
        "analogy_neuro_to_cross_domain": q_an_neuro,
    }
    print(
        f"  [3. Live 1M CarbonBrain v5.3] core={cb53_live['ram_1m_mib']['core_180B_mib']} MiB "
        f"(KeyB_L3={cb53_live['ram_1m_mib']['key_B_32B_L3_mib']} MiB) | "
        f"Westworld={q_rev['route']} ({q_rev['ddr5_ms']} ms) | "
        f"Analogy(LLG)->[{q_an_phys['hits'][0]['domain']}] {q_an_phys['hits'][0]['title']} ({q_an_phys['lat_ms']} ms)",
        flush=True,
    )

    # 4. Live 5-Rule `SelfDiag v3.2` Telemetry
    sd = eng.run_selfdiag_v32()
    print(
        f"  [4. SelfDiag v3.2] s2_err={sd['s2_norm_max_err']:.2e} | "
        f"worst_fix={sd['worst_fixed_s0_4domain']:+.4f} | worst_prt={sd['worst_perturbed_s0_4domain']:+.4f} | "
        f"pur_med={sd['purity_medians_b0_b3']} | defects={sd['n_defects']}/5",
        flush=True,
    )

    wall_s = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    summary = {
        "experiment": f"round14_1b_demo_spinor48m_v32_live_{out_tag}",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9) + Ryzen 7600X / 32 GB DDR5",
        "agent_ckpt": eng.agent_ckpt_loaded,
        "params_base": eng.params_base,
        "params_wsp": eng.params_wsp,
        "params_total": eng.params_total,
        "dual_d4_l2_audit": eng.dual_d4_audit,
        "o1_cuda_graph_decode": dec_perf,
        "stream_generate_smoke": gen_sample,
        "wsp_2of352_zero_leak": wsp_perf,
        "carbonbrain_v53_live_1m": cb53_live,
        "selfdiag_v32": sd,
        "peak_vram_mb": peak_vram_mb,
        "wall_s": wall_s,
    }
    stem = f"demo_spinor48m_v32_live_{out_tag}"
    out_json = os.path.join(out_dir, f"{stem}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round14_phase14_1b",
        experiment=summary["experiment"],
        env="local_pc_rtx4060_sm89_ryzen7600x_32gb",
        model=f"spinor_48m_v32_{eng.precision}_wsp_cbv53",
        seed=42,
        params_neural=eng.params_total,
        train_seq_len=1024,
        K_train=2,
        steps=0,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        tokens_per_sec_eval=dec_perf["tok_per_sec"],
        peak_vram_mb=peak_vram_mb,
        external_ram_mb=cb53_live["ram_1m_mib"]["total_ddr5_mib"],
        metrics={
            "o1_decode_tok_s": dec_perf["tok_per_sec"],
            "stream_generate_tok_s": gen_sample["decode_tok_s"],
            "o1_decode_ms_per_tok": dec_perf["ms_per_tok"],
            "o1_state_kb": dec_perf["o1_state_kb"],
            "dual_d4_l2_mb": float(eng.dual_d4_audit.get("total_decode_working_set_mb", 0.0)),
            "live_wiki4_bf16_bpb": sd["live_wiki4_bpb"]["bf16_bpb"],
            "live_wiki4_d4_bpb": sd["live_wiki4_bpb"]["d4_bpb"],
            "live_wiki4_k8_rel062_bpb": sd["live_wiki4_bpb"]["k8_rel062_bpb"],
            "wsp_block3_grad_leak": wsp_perf["block3_grad_leak"],
            "wsp_ood_h12_bf16_acc_pct": wsp_perf["OOD_H12_BF16"]["acc_pct"],
            "wsp_ood_h12_pt4_acc_pct": wsp_perf["OOD_H12_PT4"]["acc_pct"],
            "wsp_ood_h12_avg_k": wsp_perf["OOD_H12_BF16"]["avg_k"],
            "cbv53_core_180B_1m_mib": cb53_live["ram_1m_mib"]["core_180B_mib"],
            "cbv53_westworld_search_ms": q_rev["ddr5_ms"],
            "cbv53_analogy_1m_ms": q_an_phys["lat_ms"],
        },
        physics_audit={
            "s2_norm_max_err": sd["s2_norm_max_err"],
            "worst_fixed_s0_4domain": sd["worst_fixed_s0_4domain"],
            "worst_perturbed_s0_4domain": sd["worst_perturbed_s0_4domain"],
            "wsp_zero_grad_leak": (wsp_perf["block3_grad_leak"] == 0.0),
        },
        extra={"summary_json": f"results/gpu/round14_local/{stem}.json"},
    )
    rp = os.path.join(out_dir, f"{stem}.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt invalid: {errs}"
    print(f"=== [Spinor-48M v3.2 Live Bench DONE in {wall_s}s] Validated Receipt -> {rp} ===", flush=True)
    return summary


def run_interactive_cli(eng: Spinor48MV32LiveEngine) -> None:
    print(
        f"\n========================================================================\n"
        f" Spinor-48M v3.2 Live Engine ({eng.precision}, {eng.params_total:,} params)\n"
        f" Checkpoint : {eng.agent_ckpt_loaded}\n"
        f" O(1) State : {eng.decoder.state_bytes()/1024.0:.1f} KB (ZERO KV cache!)\n"
        f" DDR5+L3    : {eng.memory.ram_breakdown_mib()['core_180B_mib']} MiB / 1M docs (CarbonBrain v5.3 Westworld)\n"
        f" Commands   : /chat <txt>, /add <key>::<txt>, /revise <key>::<txt>, /session <N>,\n"
        f"              /evict <key>, /search <q>, /analogy <concept>, /algo <hops>, /diag, /stats, /quit\n"
        f"========================================================================\n",
        flush=True,
    )
    while True:
        try:
            line = input(f"[R{eng.memory.current_session}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Spinor-48M v3.2 CLI.")
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/help":
            print("  /chat <prompt>         : O(1) CUDA-Graphed Dual-D4 streaming completion")
            print("  /add <key>::<text>     : Add [t=R<cur>, CURRENT] record into 1M DDR5")
            print("  /revise <key>::<text>  : Supersede prior belief -> [t=R<old>, SUPERSEDED by R<new>] + CURRENT")
            print("  /session <N>           : Set monotonic session counter (e.g. /session 15)")
            print("  /evict <key>           : Move record to Cold Archive + register in 1 MiB Bloom")
            print("  /search <query>        : Run Westworld-safe tiered search across 1M DDR5")
            print("  /analogy <concept>     : Run L3-resident 32B Key B 4-domain cross-domain analogy lookup")
            print("  /algo <hops>           : Run 2/352 Spinor-WSP coprocessor on an H-hop modular chain")
            print("  /diag                  : Run live 5-rule SelfDiag v3.2 telemetry")
            print("  /stats                 : Print VRAM, DDR5+L3 RAM, and query counters")
            continue
        if line.startswith("/session "):
            eng.memory.current_session = int(line[len("/session "):].strip())
            print(f"  Session set to R{eng.memory.current_session}")
        elif line.startswith("/add ") and "::" in line:
            k, v = line[len("/add "):].split("::", 1)
            sl = eng.memory.add_record(k.strip(), v.strip())
            print(f"  Added slot={sl} {render_episodic_tag(eng.memory.current_session, int(eng.memory.ep_flags[sl]))}")
        elif line.startswith("/revise ") and "::" in line:
            k, v = line[len("/revise "):].split("::", 1)
            r = eng.memory.revise_record(k.strip(), v.strip())
            print(f"  Revised '{r['key']}': {r['old_tag']} -> {r['new_tag']}")
        elif line.startswith("/evict "):
            ok = eng.memory.evict_record(line[len("/evict "):].strip())
            print(f"  Evicted to Cold SSD + Bloom: {ok}")
        elif line.startswith("/search "):
            r = eng.memory.search_hot_v53(line[len("/search "):].strip())
            print(f"  [{r['route']} | {r['ddr5_ms']} ms | sc={r['score']}] {r['payload']}")
        elif line.startswith("/analogy "):
            r = eng.memory.search_analogy_v53(line[len("/analogy "):].strip(), top_k=4)
            if not r["found_query"]:
                print(f"  {r['error']}")
            else:
                print(f"  Cross-domain analogies for {r['query']} ({r['lat_ms']} ms across 1M L3 Key B):")
                for h in r["hits"]:
                    print(f"    -> [{h['domain']:12s}] {h['title']} (sim={h['sim_B_32B']}, {h['tag']})")
        elif line.startswith("/algo "):
            hops = max(1, min(14, int(line[len("/algo "):].strip())))
            b = eng._make_wsp_batch(8, hops, hops, seed=1414 + hops, device=eng.device)
            with torch.no_grad():
                o = eng.wsp.forward_algo(eng.model_bf16, b, n_loops=hops + 6, halt_eps=0.02)
            acc = float((o["logits"].argmax(-1) == b["target"]).float().mean().item()) * 100.0
            print(f"  2/352 Spinor-WSP (H={hops}): acc={acc:.1f}% | auto-halt avg_K={o['avg_k']:.2f} (expected {hops+2})")
        elif line.startswith("/chat "):
            r = eng.stream_generate(line[len("/chat "):].strip(), max_new=64)
            print(f"  [{r['decode_tok_s']:.1f} tok/s | prefill {r['prefill_ms']} ms] {r['generated_text']}")
        elif line == "/diag":
            print(json.dumps(eng.run_selfdiag_v32(), indent=2))
        elif line == "/stats":
            print(json.dumps({"ram_1m": eng.memory.ram_breakdown_mib(), "stats": eng.memory.stats}, indent=2))
        else:
            r = eng.stream_generate(line, max_new=48)
            print(f"  [{r['decode_tok_s']:.1f} tok/s] {r['generated_text']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true", help="Run verified RTX 4060 + 1M DDR5 v5.3 benchmark")
    ap.add_argument("--interactive", action="store_true", help="Launch live interactive CLI")
    ap.add_argument("--base-ckpt", type=str, default="", help="Path to trotter_4x1_v32_bpe_48m_base_s42.pt")
    ap.add_argument("--agent-ckpt", type=str, default="", help="Path to trotter_4x1_v32_bpe_48m_agent_s42.pt")
    ap.add_argument("--wsp-ckpt", type=str, default="", help="Optional path to trained 2/352 Spinor-WSP weights")
    ap.add_argument("--precision", type=str, default="dual_d4", choices=["dual_d4", "bf16"])
    ap.add_argument("--k-decode", type=int, default=1)
    ap.add_argument("--n-docs", type=int, default=1_000_000)
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round14_local"))
    ap.add_argument("--out-tag", type=str, default="preflight")
    args = ap.parse_args()

    eng = Spinor48MV32LiveEngine(
        base_ckpt=args.base_ckpt or None,
        agent_ckpt=args.agent_ckpt or None,
        wsp_ckpt=args.wsp_ckpt or None,
        precision=args.precision,
        K_decode=args.k_decode,
        n_bg_docs=args.n_docs,
    )
    if args.interactive:
        run_interactive_cli(eng)
    else:
        run_live_v32_bench(eng, out_dir=args.out_dir, out_tag=args.out_tag)


if __name__ == "__main__":
    main()
