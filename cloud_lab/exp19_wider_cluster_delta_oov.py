"""
Round 7 Phase 7.0 (Exp 19 — Track 7A / Gate 7A):
Wider Spinor-Cluster Delta (`g = 4 / 8 / 16` -> `16x12`, `32x24`, `64x48` at ZERO extra `qkv_proj` params!)
+ Learnable Readout Temperature `tau_out` + Per-Head Geodesic Tether + Geodesic Identity-Transport Skip.

Faithful 1:1 Miniature Replica of Local PC's Track 6A -> Track 6B Pipeline at Exact `260K` Param Parity & `~1.0x` FLOPs:
  - Stage 19A (Subword BPE Prose Pretraining, `V = 1,024`, Tied Embeddings):
      Pretrains ALL 8 architectures identically on deterministic `V = 1,024` Byte-Level BPE TinyShakespeare
      (reserving tokens 0..15 for canonical tool control tags so Stage 19B transfers weights `strict=True`!).
      Directly tests Bottleneck B7-2 (`V` tied-readout dynamic-range starvation + wider cluster expressivity)
      under `FP32`, `T5E-PT-W4A4` (1-scalar 4-bit), `T5E-PC-W4A4`, and `Full-PT-W4A4`.
  - Stage 19B (Live Closed-Loop Tool-Agent Fine-Tuning & Zero-Shot OOV Copy Showdown):
      Warm-starts directly from Stage 19A weights and fine-tunes on `50%` BPE Prose + `50%` Multi-Step Tool Traces
      (`lookup_1tool`, `chain_2tool` through real BPE distractor prose, `retry_err_empty` alias recovery) using
      STRICTLY `80%` disjoint `train_words` (`~600` words), holding out `20%` `test_words` (`~150` words) NEVER
      seen inside `<CALL_SEARCH>`!
      Evaluates BOTH:
        * Regime B (In-Vocab `train_words`, brand-new unseen random DBs & links, `1x` & `2x` OOD prose)
        * Regime A (Zero-Shot OOV `test_words` NEVER seen inside `<CALL_SEARCH>`, full live closed-loop + 1st-call copy!)
      under `FP32`, `T5E-PT-W4A4` (1-scalar 4-bit!), and `T5E-PC-W4A4`.

8 Parameter- & FLOP-Matched Models (`~260K` params, `V = 1,024` tied embeddings):
  1. `trotter_g4_base`     : Exact Round 6 baseline (`g=4, d_k=16, d_v=12`, no `tau_out`, global scalar `ext_sp/loc`)
  2. `trotter_g4_tau`      : `g=4 (16x12)` + 1-param `tau_out` (`init = sqrt(3)`, zero WD)
  3. `trotter_g8_tau`      : `g=8 (32x24, 4x rank, 0 extra qkv params)` + `tau_out`
  4. `trotter_g16_tau`     : `g=16 (64x48, 16x rank, 0 extra qkv params)` + `tau_out`
  5. `trotter_g8_v2_copy`  : `g=8 (32x24)` + `tau_out` + Per-Head Tether + Geodesic Identity-Transport Skip
  6. `trotter_g16_v2_copy` : `g=16 (64x48)` + `tau_out` + Per-Head Tether + Geodesic Identity-Transport Skip
  7. `flat_deltanet_4x1`   : Exact param-matched `4L` Tied `Flat-Gated-DeltaNet` (`d=80, H=2, d_k=40, d_v=40`, RMSNorm+SwiGLU)
  8. `alibi_gpt_4x1`       : Exact param-matched `4L` Tied `ALiBi-GPT` (`d=80, H=4, d_k=20`, full O(T) KV, RMSNorm+SwiGLU)

Outputs:
  `cloud_lab/results/round7/exp19_*_s42.json` (Schema v2.0) + `exp19_summary.json`
"""

from __future__ import annotations
import copy
import json
import math
import os
import re
import sys
import time
from collections import Counter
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

from models import (  # noqa: E402
    bound_field_so3,
    cayley_rotate_s2,
    count_params,
    llg_angular_velocity,
    normalize_s2,
)
from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from cloud_lab.baselines_spec import ALiBiNoPETransformerModel, FlatGatedDeltaNetModel  # noqa: E402
from cloud_lab.exp8_sprint3_upgrades import AnalyticF0Conv1d  # noqa: E402
from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField  # noqa: E402
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import _solve_dff, profile_flops_per_token  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402


# =============================================================================
# 1. Shared V = 1,024 Subword BPE + Canonical Control Tags (0..15)
# =============================================================================

VOCAB_SIZE = 1024
# 0..15: Reserved canonical tool-agent control tags
PAD_ID = 0
Q_OPEN = 1
Q_CLOSE = 2
CALL_OPEN = 3
CALL_CLOSE = 4
RES_OPEN = 5
RES_CLOSE = 6
ERR_EMPTY = 7
ANS_OPEN = 8
ANS_CLOSE = 9
END_ID = 10
TOK_FIND = 11
TOK_LINK = 12
TOK_BACKUP = 13
TOK_VAL = 14
TOK_DASH = 15
BPE_OFFSET = 16  # Raw bytes map to 16..271, learned BPE merges map to 272..1023!


def build_or_load_bpe1024_with_tags(cache_path: str) -> Dict[str, Any]:
    """Build deterministic V=1,024 BPE strictly on TinyShakespeare train split, leaving IDs 0..15 for tool tags."""
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return {
            "train_tokens": z["train_tokens"].astype(np.int64),
            "val_tokens": z["val_tokens"].astype(np.int64),
            "train_bytes_per_tok": float(z["train_bytes_per_tok"]),
            "val_bytes_per_tok": float(z["val_bytes_per_tok"]),
            "train_words": z["train_words"].astype(np.int64).tolist(),
            "test_words": z["test_words"].astype(np.int64).tolist(),
            "val_pool": z["val_pool"].astype(np.int64).tolist(),
        }

    t0 = time.perf_counter()
    with open("/home/antigravity/spinor-lab/data/tinyshakespeare.txt", "rb") as f:
        raw = f.read()
    split = int(0.9 * len(raw))
    tr_raw, va_raw = raw[:split], raw[split:]

    pat = re.compile(rb" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")
    tr_chunks = pat.findall(tr_raw)
    va_chunks = pat.findall(va_raw)

    word_freq = Counter(tuple(c) for c in tr_chunks)
    vocab_words: Dict[Tuple[int, ...], int] = dict(word_freq)
    merges: List[Tuple[int, int, int]] = []
    n_merges = VOCAB_SIZE - BPE_OFFSET - 256  # 752 merges -> IDs 272..1023

    for m_i in range(n_merges):
        pair_counts: Dict[Tuple[int, int], int] = Counter()
        for w, freq in vocab_words.items():
            for i in range(len(w) - 1):
                pair_counts[(w[i], w[i + 1])] += freq
        if not pair_counts:
            break
        best, cnt = max(pair_counts.items(), key=lambda kv: kv[1])
        if cnt < 4:
            break
        nid = 256 + m_i
        a, b = best
        merges.append((a, b, nid))
        new_vw: Dict[Tuple[int, ...], int] = {}
        for w, freq in vocab_words.items():
            if len(w) < 2:
                new_vw[w] = freq
                continue
            out = []
            i, nw = 0, len(w)
            while i < nw:
                if i + 1 < nw and w[i] == a and w[i + 1] == b:
                    out.append(nid)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            new_vw[tuple(out)] = freq
        vocab_words = new_vw

    rank_map = {(a, b): (r, nid) for r, (a, b, nid) in enumerate(merges)}
    word_cache: Dict[bytes, List[int]] = {}

    def _encode_word(wb: bytes) -> List[int]:
        cached = word_cache.get(wb)
        if cached is not None:
            return cached
        toks = list(wb)
        while len(toks) >= 2:
            best_r = 10**9
            best_p = None
            for i in range(len(toks) - 1):
                hit = rank_map.get((toks[i], toks[i + 1]))
                if hit is not None and hit[0] < best_r:
                    best_r = hit[0]
                    best_p = (toks[i], toks[i + 1], hit[1])
            if best_p is None:
                break
            a, b, nid = best_p
            out = []
            i, n = 0, len(toks)
            while i < n:
                if i + 1 < n and toks[i] == a and toks[i + 1] == b:
                    out.append(nid)
                    i += 2
                else:
                    out.append(toks[i])
                    i += 1
            toks = out
        shifted = [t + BPE_OFFSET for t in toks]
        word_cache[wb] = shifted
        return shifted

    tr_toks = np.array([t for c in tr_chunks for t in _encode_word(c)], dtype=np.int32)
    va_toks = np.array([t for c in va_chunks for t in _encode_word(c)], dtype=np.int32)
    tr_bpt = len(tr_raw) / float(len(tr_toks))
    va_bpt = len(va_raw) / float(len(va_toks))

    # Identify all learned subword tokens (IDs 272..1023) that appear >= 30 times in prose so every
    # word has a real, semantically structured pretrained embedding from Stage 19A!
    counts = Counter(tr_toks.tolist())
    subwords = sorted([tid for tid in range(BPE_OFFSET + 256, VOCAB_SIZE) if counts[tid] >= 30])
    # Reserve 32 common ASCII-digit/letter tokens (IDs 64..95 -> BPE shifted 80..111) as shared numeric/value IDs
    val_pool = list(range(BPE_OFFSET + 48, BPE_OFFSET + 80))  # 32 distinct shared value IDs!
    rng = np.random.default_rng(7019)
    perm = rng.permutation(len(subwords))
    split_w = int(0.80 * len(subwords))
    train_words = sorted([subwords[int(i)] for i in perm[:split_w]])
    test_words = sorted([subwords[int(i)] for i in perm[split_w:]])

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        train_tokens=tr_toks,
        val_tokens=va_toks,
        train_bytes_per_tok=tr_bpt,
        val_bytes_per_tok=va_bpt,
        train_words=np.array(train_words, dtype=np.int32),
        test_words=np.array(test_words, dtype=np.int32),
        val_pool=np.array(val_pool, dtype=np.int32),
    )
    print(
        f"[BPE V={VOCAB_SIZE}] built in {time.perf_counter()-t0:.1f}s | train={len(tr_toks):,} ({tr_bpt:.3f} B/tok) "
        f"| val={len(va_toks):,} ({va_bpt:.3f} B/tok) | train_words={len(train_words)} | test_OOV_words={len(test_words)}",
        flush=True,
    )
    return {
        "train_tokens": tr_toks.astype(np.int64),
        "val_tokens": va_toks.astype(np.int64),
        "train_bytes_per_tok": tr_bpt,
        "val_bytes_per_tok": va_bpt,
        "train_words": train_words,
        "test_words": test_words,
        "val_pool": val_pool,
    }


# =============================================================================
# 2. TrotterSpinor v2 Architecture (Wider Cluster-Delta + tau_out + Geodesic Copy!)
# =============================================================================

class TrotterGlialFieldV2(nn.Module):
    """Multi-physics glial medium supporting `g = 4 / 8 / 16` (`16x12`, `32x24`, `64x48`) + optional Geodesic Copy Skip."""

    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta_spinors: int,
        n_gauge: int,
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.05,
        spatial_bound: float = 2.0,
        v2_copy: bool = False,
    ):
        super().__init__()
        assert n_ewald + n_delta_spinors + n_gauge == n_heads
        assert n_delta_spinors % cluster_g == 0
        self.n_heads = n_heads
        self.n_ewald = n_ewald
        self.n_delta_spinors = n_delta_spinors
        self.n_gauge = n_gauge
        self.cluster_g = cluster_g
        self.n_clusters = n_delta_spinors // cluster_g
        self.d_v = 3 * cluster_g
        self.d_k = d_k
        self.lam_min = float(lam_min)
        self.spatial_bound = float(spatial_bound)
        self.v2_copy = bool(v2_copy)
        d = 3 * n_heads

        self.k_short = 4
        self.short_conv = AnalyticF0Conv1d(d)
        self.alpha_short = nn.Parameter(torch.tensor(0.4))

        if n_ewald > 0:
            self.ewald_j_proj = nn.Linear(d, 3 * n_ewald, bias=False)
            self.ewald_emit_gate = nn.Linear(d, n_ewald, bias=True)
            nn.init.zeros_(self.ewald_emit_gate.bias)
            init_lam = torch.logspace(math.log10(max(0.01, lam_min * 1.25)), math.log10(2.5), n_ewald)
            self.raw_lambda_fwd = nn.Parameter(torch.log(torch.expm1(init_lam).clamp_min(1e-4)))
            self.alpha_ewald = nn.Parameter(torch.tensor(0.8))
        else:
            self.ewald_j_proj = self.ewald_emit_gate = self.raw_lambda_fwd = self.alpha_ewald = None

        if self.n_clusters > 0:
            Nc = self.n_clusters
            qkv_dim = Nc * (2 * d_k + self.d_v)
            self.qkv_proj = nn.Linear(d, qkv_dim, bias=False)
            self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=True)
            self.gate_proj = nn.Linear(d, Nc * 2, bias=True)
            with torch.no_grad():
                self.gate_proj.bias[:Nc].fill_(-0.5)
                self.gate_proj.bias[Nc:].fill_(3.8)
            self.o_gate = nn.Linear(d, n_delta_spinors * 3, bias=True)
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            self.alpha_delta = nn.Parameter(torch.tensor(1.0))
            if self.v2_copy:
                # 1-scalar identity-transport skip into v on (S^2)^{n_delta}: preserves exact unseen OOV spinor!
                self.v_id_skip = nn.Parameter(torch.tensor(0.5))
            else:
                self.v_id_skip = None
        else:
            self.qkv_proj = self.qkv_conv = self.gate_proj = self.o_gate = self.alpha_delta = self.v_id_skip = None

        if n_gauge > 0:
            self.gauge_proj = nn.Linear(d, 5 * n_gauge, bias=True)
            with torch.no_grad():
                self.gauge_proj.bias.zero_()
                if n_gauge == 1:
                    self.gauge_proj.bias[4 * n_gauge : 5 * n_gauge].fill_(2.5)
                else:
                    self.gauge_proj.bias[4 * n_gauge : 5 * n_gauge] = torch.linspace(-0.5, 3.0, n_gauge)
            self.gauge_j_proj = nn.Linear(d, 3 * n_gauge, bias=False)
            self.a_init = nn.Parameter(torch.randn(1, 1, n_gauge, 3) * 0.5)
            self.alpha_gauge = nn.Parameter(torch.tensor(0.8))
        else:
            self.gauge_proj = self.gauge_j_proj = self.a_init = self.alpha_gauge = None

        self.spatial_out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.spatial_out.weight, std=0.05)
        if self.v2_copy:
            # 1-scalar bounded spatial identity residual around spatial_out (0 extra weight matrices!)
            self.alpha_sp_res = nn.Parameter(torch.tensor(0.5))
        else:
            self.alpha_sp_res = None

    @staticmethod
    def _cluster_delta_scan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        B, T, Nc, dk = q.shape
        dv = v.shape[-1]
        M = torch.zeros(B, Nc, dk, dv, device=q.device, dtype=q.dtype)
        ks = k.unbind(1)
        vs = v.unbind(1)
        qs = q.unbind(1)
        bs = beta.unsqueeze(-1).unsqueeze(-1).unbind(1)
        gs = gamma.unsqueeze(-1).unsqueeze(-1).unbind(1)
        outs = []
        for t in range(T):
            kt = ks[t]
            pred_v = torch.matmul(kt.unsqueeze(-2), M).squeeze(-2)
            M = gs[t] * M + bs[t] * (kt.unsqueeze(-1) * (vs[t] - pred_v).unsqueeze(-2))
            outs.append(torch.matmul(qs[t].unsqueeze(-2), M).squeeze(-2))
        return torch.stack(outs, dim=1)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_flat = s.reshape(B, T, 3 * H)
        x_c = F.pad(s_flat.transpose(1, 2), (self.k_short - 1, 0))
        short_flat = self.short_conv(x_c).transpose(1, 2)
        short = short_flat.reshape(B, T, H, 3)

        parts = []
        if self.n_ewald > 0:
            gate = torch.sigmoid(self.ewald_emit_gate(s_flat)).unsqueeze(-1)
            j_e = self.ewald_j_proj(s_flat).reshape(B, T, self.n_ewald, 3) * gate
            lam = F.softplus(self.raw_lambda_fwd).clamp(self.lam_min, 5.0)
            parts.append(self.alpha_ewald * FastHybridGlialField._causal_ewald_conv(j_e, lam))

        if self.n_clusters > 0:
            Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
            qkv_pre = self.qkv_proj(s_flat).transpose(1, 2)
            qkv_c = self.qkv_conv(F.pad(qkv_pre, (3, 0))).transpose(1, 2)
            if self.v2_copy:
                # Non-saturating SiLU on q/k (before L2 norm) + un-squashed v + geodesic identity skip s_delta -> normalize_s2!
                q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
                q = F.normalize(F.silu(q_raw).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k = F.normalize(F.silu(k_raw).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                s_delta = s[:, :, self.n_ewald : self.n_ewald + self.n_delta_spinors, :]
                v_3d = v_raw.reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip * s_delta
                v = normalize_s2(v_3d).reshape(B, T, Nc, dv)
                og = torch.sigmoid(self.o_gate(s_flat))
            else:
                qkv = torch.tanh(qkv_c)
                q_raw, k_raw, v_raw = torch.split(qkv, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
                q = F.normalize(q_raw.reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k = F.normalize(k_raw.reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                v = normalize_s2(v_raw.reshape(B, T, Nc, self.cluster_g, 3)).reshape(B, T, Nc, dv)
                og = torch.tanh(self.o_gate(s_flat))

            gates = self.gate_proj(s_flat)
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            mem = self._cluster_delta_scan(q, k, v, beta, gamma).reshape(B, T, self.n_delta_spinors * 3)
            parts.append(self.alpha_delta * (mem * og).reshape(B, T, self.n_delta_spinors, 3))

        if self.n_gauge > 0:
            Hg = self.n_gauge
            p = self.gauge_proj(s_flat)
            omega = 3.0 * torch.tanh(p[..., : 3 * Hg].reshape(B, T, Hg, 3))
            emit = torch.sigmoid(p[..., 3 * Hg : 4 * Hg]).unsqueeze(-1)
            decay = torch.sigmoid(p[..., 4 * Hg : 5 * Hg]).unsqueeze(-1)
            j_g = normalize_s2(self.gauge_j_proj(s_flat).reshape(B, T, Hg, 3)) * emit
            parts.append(self.alpha_gauge * FastHybridGlialField._su2_gauge_scan(j_g, omega, decay, self.a_init))

        a_h3 = self.alpha_short * short + torch.cat(parts, dim=2)
        if self.spatial_bound > 0.0:
            a_h3 = bound_field_so3(a_h3, self.spatial_bound)
        a_flat = a_h3.reshape(B, T, 3 * H)
        out = self.spatial_out(a_flat)
        if self.alpha_sp_res is not None:
            out = out + self.alpha_sp_res * a_flat
        return out.reshape(B, T, H, 3)


class TrotterSpinorBlockV2(nn.Module):
    def __init__(
        self,
        n_heads: int,
        d_ff: int,
        layer_split: Tuple[int, int, int],
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.05,
        dt: float = 0.55,
        h_max: float = 4.0,
        spatial_bound: float = 2.0,
        v2_copy: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.dt = float(dt)
        self.h_max = float(h_max)
        self.v2_copy = bool(v2_copy)
        ne, nd, ng = layer_split

        self.glial = TrotterGlialFieldV2(
            n_heads, ne, nd, ng, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min,
            spatial_bound=spatial_bound, v2_copy=v2_copy,
        )
        self.raw_alpha_sp = nn.Parameter(torch.full((n_heads,), 0.6))
        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        self.raw_alpha_loc = nn.Parameter(torch.full((n_heads,), 0.6))

        if v2_copy:
            # Per-head geodesic residual tether: allows copy heads to bypass FFN distortion cleanly on (S^2)^H!
            self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
            self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.2))
        else:
            self.ext_sp = nn.Parameter(torch.tensor(0.4))
            self.ext_loc = nn.Parameter(torch.tensor(0.4))

    def _cayley_overdamped(self, s: torch.Tensor, h_raw: torch.Tensor, raw_alpha: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = bound_field_so3(h_raw, self.h_max)
        alpha = F.softplus(raw_alpha).clamp(0.05, 4.0)[None, None, :, None]
        gamma = torch.zeros_like(alpha)
        om0 = llg_angular_velocity(s, h, gamma, alpha, torque_gated=False)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * self.dt)
        om_mid = llg_angular_velocity(s_mid, h, gamma, alpha, torque_gated=False)
        return cayley_rotate_s2(s, om_mid, dt=self.dt), h

    def step_tick(self, s: torch.Tensor, h_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        a_sp = self.glial(s)
        s_half, _ = self._cayley_overdamped(s, a_sp + self.ext_sp * h_anchor, self.raw_alpha_sp)
        ug = self.in_fuse(s_half.reshape(B, T, 3 * H))
        u, g = ug.chunk(2, dim=-1)
        h_nl = self.out_field(torch.tanh(g) * torch.tanh(u)).reshape(B, T, H, 3)
        s_next, h_loc = self._cayley_overdamped(s_half, h_nl + self.ext_loc * s_half, self.raw_alpha_loc)
        return s_next, h_loc


class TiedTrotterSpinorV2(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_heads: int,
        d_ff: int,
        layer_splits: List[Tuple[int, int, int]],
        cluster_g: int = 4,
        d_k: int = 16,
        use_tau_out: bool = False,
        v2_copy: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.n_layers = len(layer_splits)
        self.K_per_layer = 1
        self.use_tau_out = bool(use_tau_out)
        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.04)
        self.blocks = nn.ModuleList([
            TrotterSpinorBlockV2(
                n_heads, d_ff, sp, cluster_g=cluster_g, d_k=d_k, lam_min=0.05,
                dt=0.55, h_max=4.0, spatial_bound=2.0, v2_copy=v2_copy,
            )
            for sp in layer_splits
        ])
        self.readout = nn.Linear(self.d_model, vocab_size)
        nn.init.zeros_(self.readout.bias)
        self.readout.weight = self.embed.weight
        if self.use_tau_out:
            # 1-param learnable readout temperature (init sqrt(3) matching RMSNorm rms=1.0 vs spinor rms=1/sqrt(3)!)
            self.tau_out = nn.Parameter(torch.tensor(math.sqrt(3.0)))
        else:
            self.tau_out = None

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None, return_state: bool = False) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        kt = self.K_per_layer if K is None else int(K)
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_emb)
        h_last = h_emb
        for idx, blk in enumerate(self.blocks):
            h_anc = normalize_s2(h_emb) if idx == 0 else s
            for _ in range(kt):
                s, h_last = blk.step_tick(s, h_anc)
        s_flat = s.reshape(B, T, self.d_model)
        if self.tau_out is not None:
            logits = self.tau_out.clamp(0.25, 10.0) * F.linear(s_flat, self.readout.weight) + self.readout.bias
        else:
            logits = self.readout(s_flat)
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_state:
            out["state"] = s
            out["h_last"] = h_last
        return out


class TiedFlatDeltaNetToy(FlatGatedDeltaNetModel):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, d_ff: int, K: int = 4):
        super().__init__(vocab_size, vocab_size, d_model=d_model, n_heads=n_heads, d_ff=d_ff, K=K, looped=False, causal=True, pool_mode="seq")
        nn.init.normal_(self.embed.weight, std=0.04)
        nn.init.zeros_(self.readout.bias)
        self.readout.weight = self.embed.weight

    def forward(self, x: torch.Tensor, mask=None, K=None, query_pos=None, return_state: bool = False, init_perturb=None) -> Dict[str, torch.Tensor]:
        h = self.embed(x)
        for lyr in self.layers:
            h = lyr(h, mask=mask)
        out: Dict[str, torch.Tensor] = {"logits": self.readout(self.final_norm(h))}
        if return_state:
            out["state"] = h
        return out


class TiedALiBiGPTToy(ALiBiNoPETransformerModel):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, d_ff: int, K: int = 4):
        super().__init__(vocab_size, vocab_size, d_model=d_model, n_heads=n_heads, d_ff=d_ff, K=K, pos_mode="alibi", looped=False, causal=True, pool_mode="seq")
        nn.init.normal_(self.embed.weight, std=0.04)
        nn.init.zeros_(self.readout.bias)
        self.readout.weight = self.embed.weight

    def forward(self, x: torch.Tensor, mask=None, K=None, query_pos=None, return_state: bool = False, init_perturb=None) -> Dict[str, torch.Tensor]:
        h = self.embed(x)
        for lyr in self.layers:
            h = lyr(h, mask=mask)
        out: Dict[str, torch.Tensor] = {"logits": self.readout(self.final_norm(h))}
        if return_state:
            out["state"] = h
        return out


def build_exp19_model(name: str, target_params: int = 260_000) -> nn.Module:
    splits = [(8, 16, 0), (8, 16, 0), (4, 16, 4), (8, 16, 0)]  # H=24, d=72, n_delta=16 (div by 4, 8, 16!)
    if name == "trotter_g4_base":
        return _solve_dff(lambda dff: TiedTrotterSpinorV2(VOCAB_SIZE, 24, dff, splits, cluster_g=4, d_k=16, use_tau_out=False, v2_copy=False), target_params, lo=24, hi=400)
    if name == "trotter_g4_tau":
        return _solve_dff(lambda dff: TiedTrotterSpinorV2(VOCAB_SIZE, 24, dff, splits, cluster_g=4, d_k=16, use_tau_out=True, v2_copy=False), target_params, lo=24, hi=400)
    if name == "trotter_g8_tau":
        return _solve_dff(lambda dff: TiedTrotterSpinorV2(VOCAB_SIZE, 24, dff, splits, cluster_g=8, d_k=32, use_tau_out=True, v2_copy=False), target_params, lo=24, hi=400)
    if name == "trotter_g16_tau":
        return _solve_dff(lambda dff: TiedTrotterSpinorV2(VOCAB_SIZE, 24, dff, splits, cluster_g=16, d_k=64, use_tau_out=True, v2_copy=False), target_params, lo=24, hi=400)
    if name == "trotter_g8_v2_copy":
        return _solve_dff(lambda dff: TiedTrotterSpinorV2(VOCAB_SIZE, 24, dff, splits, cluster_g=8, d_k=32, use_tau_out=True, v2_copy=True), target_params, lo=24, hi=400)
    if name == "trotter_g16_v2_copy":
        return _solve_dff(lambda dff: TiedTrotterSpinorV2(VOCAB_SIZE, 24, dff, splits, cluster_g=16, d_k=64, use_tau_out=True, v2_copy=True), target_params, lo=24, hi=400)
    if name == "flat_deltanet_4x1":
        return _solve_dff(lambda dff: TiedFlatDeltaNetToy(VOCAB_SIZE, d_model=80, n_heads=2, d_ff=dff, K=4), target_params, lo=24, hi=400)
    if name == "alibi_gpt_4x1":
        return _solve_dff(lambda dff: TiedALiBiGPTToy(VOCAB_SIZE, d_model=80, n_heads=4, d_ff=dff, K=4), target_params, lo=24, hi=400)
    raise ValueError(name)


# =============================================================================
# 3. Linear-Only Quantizer Helper (Untied Readout Clone, True bits=4!)
# =============================================================================

def make_linear_quant_model(model: nn.Module, mode: str, skip_readout: bool) -> Tuple[nn.Module, list]:
    """Return deep-copied quantized model + forward pre-hooks (symmetric Linear-Only, untied readout clone!)."""
    m = copy.deepcopy(model).eval()
    hooks = []
    if mode == "fp32":
        return m, hooks
    for name, mod in m.named_modules():
        if isinstance(mod, nn.Linear):
            is_boundary = (name == "readout" or name.endswith(".readout"))
            if skip_readout and is_boundary:
                continue
            if mode == "pt_w4a4":
                mod.weight = nn.Parameter(sym_quant_per_tensor(mod.weight.detach(), bits=4), requires_grad=False)
                hooks.append(mod.register_forward_pre_hook(lambda _m, inp: (sym_quant_per_tensor(inp[0], bits=4),) + inp[1:]))
            elif mode == "pc_ptk_w4a4":
                mod.weight = nn.Parameter(sym_quant_per_out_channel(mod.weight.detach(), bits=4), requires_grad=False)
                hooks.append(mod.register_forward_pre_hook(lambda _m, inp: (sym_quant_per_token(inp[0], bits=4),) + inp[1:]))
            else:
                raise ValueError(mode)
    return m, hooks


@torch.no_grad()
def eval_bpe_prose(model: nn.Module, val_toks: np.ndarray, val_bpt: float, seq_len: int, n_seqs: int = 24, mode: str = "fp32", skip_readout: bool = True) -> Dict[str, float]:
    qm, hooks = make_linear_quant_model(model, mode, skip_readout)
    try:
        max_s = len(val_toks) - seq_len - 1
        starts = np.linspace(0, max_s, n_seqs, dtype=np.int64)
        half = seq_len // 2
        xs = np.stack([val_toks[s : s + seq_len] for s in starts], axis=0)
        ys = np.stack([val_toks[s + 1 : s + seq_len + 1] for s in starts], axis=0)
        tot_nll = 0.0
        tot_n = 0
        for i in range(0, n_seqs, 8):
            xb = torch.from_numpy(xs[i : i + 8])
            yb = torch.from_numpy(ys[i : i + 8])
            lg = qm(xb)["logits"][:, half:].reshape(-1, VOCAB_SIZE)
            yh = yb[:, half:].reshape(-1)
            tot_nll += F.cross_entropy(lg, yh, reduction="sum").item()
            tot_n += yh.numel()
        nll = tot_nll / max(1, tot_n)
        bpb = nll / (math.log(2.0) * val_bpt)
        ppl = math.exp(min(nll, 20.0))
        return {"nll": round(nll, 4), "ppl": round(ppl, 2), "bpb": round(bpb, 4)}
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def audit_kick_toy(model: TiedTrotterSpinorV2, x_sample: torch.Tensor, eps: float = 0.05) -> Dict[str, Any]:
    B, T = x_sample.shape
    h_emb = model.embed(x_sample).reshape(B, T, model.n_heads, 3)
    s0 = normalize_s2(h_emb)
    gen = torch.Generator().manual_seed(2026)
    s0_k = normalize_s2(s0 + torch.randn(s0.shape, generator=gen) * eps)
    d0 = float((s0_k - s0).norm(dim=-1).mean().item())
    s_a, s_b = s0.clone(), s0_k.clone()
    ratios = []
    drift = 0.0
    for idx, blk in enumerate(model.blocks):
        anc_a = s0 if idx == 0 else s_a
        anc_b = s0 if idx == 0 else s_b
        s_a, _ = blk.step_tick(s_a, anc_a)
        s_b, _ = blk.step_tick(s_b, anc_b)
        drift = max(drift, float((s_a.norm(dim=-1) - 1.0).abs().max().item()))
        ratios.append(round(float((s_b - s_a).norm(dim=-1).mean().item()) / max(d0, 1e-9), 4))
    lyap = math.log(max(ratios[-1], 1e-9)) / float(model.n_layers)
    return {"lyap_per_layer": round(lyap, 4), "kick_ratios": ratios, "sphere_norm_drift": float(f"{drift:.2e}")}


# =============================================================================
# 4. Stage 19B — Zero-Shot OOV Copy + Multi-Hop Tool-Agent Generator & Evaluator
# =============================================================================

def _sample_prose_noise(prose_toks: np.ndarray, rng: np.random.Generator, lo: int, hi: int) -> List[int]:
    n = int(rng.integers(lo, hi + 1))
    st = int(rng.integers(0, len(prose_toks) - n - 1))
    return prose_toks[st : st + n].tolist()


def sample_oov_tool_episode(
    word_pool: List[int],
    val_pool: List[int],
    prose_toks: np.ndarray,
    rng: np.random.Generator,
    noise_lo: int = 3,
    noise_hi: int = 5,
    forced_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate an unseen 1-2 hop / <ERR_EMPTY> retry tool episode with REAL BPE prose distractors!"""
    if forced_type is None:
        r = float(rng.random())
        qtype = "lookup_1tool" if r < 0.34 else ("chain_2tool" if r < 0.68 else "retry_err_empty")
    else:
        qtype = forced_type

    ws = [int(word_pool[int(i)]) for i in rng.choice(len(word_pool), size=3, replace=False)]
    ns = [int(val_pool[int(i)]) for i in rng.choice(len(val_pool), size=3, replace=False)]
    vs = [int(val_pool[int(i)]) for i in rng.choice(len(val_pool), size=2, replace=False)]

    e1 = (ws[0], TOK_DASH, ns[0])
    e2 = (ws[1], TOK_DASH, ns[1])
    v1, v2 = vs[0], vs[1]

    toks: List[int] = []
    mask: List[bool] = []
    tool_db: Dict[Tuple[int, int, int], Tuple[str, Any]] = {}

    def _add(seq: List[int], is_ag: bool):
        toks.extend(seq)
        mask.extend([is_ag] * len(seq))

    if qtype == "lookup_1tool":
        prompt = [Q_OPEN, TOK_FIND, *e1, Q_CLOSE]
        tool_db[e1] = ("VAL", v1)
        _add(prompt, False)
        _add([CALL_OPEN, *e1, CALL_CLOSE], True)
        _add([RES_OPEN] + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi) + [*e1, TOK_VAL, v1] + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi) + [RES_CLOSE], False)
        _add([ANS_OPEN, v1, ANS_CLOSE, END_ID], True)
        expected = v1
        first_word = ws[0]
        first_num = ns[0]

    elif qtype == "chain_2tool":
        prompt = [Q_OPEN, TOK_LINK, *e1, Q_CLOSE]
        tool_db[e1] = ("LINK", e2)
        tool_db[e2] = ("VAL", v2)
        _add(prompt, False)
        _add([CALL_OPEN, *e1, CALL_CLOSE], True)
        _add([RES_OPEN] + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi) + [TOK_LINK, *e2] + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi) + [RES_CLOSE], False)
        _add([CALL_OPEN, *e2, CALL_CLOSE], True)
        _add([RES_OPEN] + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi) + [*e2, TOK_VAL, v2] + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi) + [RES_CLOSE], False)
        _add([ANS_OPEN, v2, ANS_CLOSE, END_ID], True)
        expected = v2
        first_word = ws[0]
        first_num = ns[0]

    else:  # retry_err_empty
        prompt = [Q_OPEN, TOK_BACKUP, *e1, *e2, Q_CLOSE]
        tool_db[e1] = ("ERR_EMPTY", None)
        tool_db[e2] = ("VAL", v2)
        _add(prompt, False)
        _add([CALL_OPEN, *e1, CALL_CLOSE], True)
        _add([RES_OPEN, ERR_EMPTY, RES_CLOSE], False)
        _add([CALL_OPEN, *e2, CALL_CLOSE], True)
        _add([RES_OPEN] + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi) + [*e2, TOK_VAL, v2] + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi) + [RES_CLOSE], False)
        _add([ANS_OPEN, v2, ANS_CLOSE, END_ID], True)
        expected = v2
        first_word = ws[0]
        first_num = ns[0]

    return {
        "qtype": qtype,
        "prompt": prompt,
        "tool_db": tool_db,
        "expected": expected,
        "first_word": first_word,
        "first_num": first_num,
        "tokens": toks,
        "agent_mask": mask,
    }


@torch.no_grad()
def eval_live_oov_agent(
    model: nn.Module,
    word_pool: List[int],
    val_pool: List[int],
    prose_toks: np.ndarray,
    mode: str = "fp32",
    skip_readout: bool = True,
    n_eps: int = 48,
    noise_lo: int = 3,
    noise_hi: int = 5,
    seed: int = 7901,
) -> Dict[str, float]:
    """TRUE live closed-loop autoregressive evaluation (word copy, num copy, & full multi-step episode accuracy!)."""
    qm, hooks = make_linear_quant_model(model, mode, skip_readout)
    rng = np.random.default_rng(seed)
    fams = ["lookup_1tool", "chain_2tool", "retry_err_empty"]
    eps = [sample_oov_tool_episode(word_pool, val_pool, prose_toks, rng, noise_lo, noise_hi, fams[i % 3]) for i in range(n_eps)]

    ok_ep = 0
    ok_word1 = 0
    ok_num1 = 0
    by_fam = {f: [0, 0] for f in fams}

    try:
        # Batched greedy closed-loop execution (batch=16 -> fast CPU eval!)
        for st in range(0, n_eps, 16):
            batch = eps[st : st + 16]
            seqs = [list(ep["prompt"]) for ep in batch]
            done = [False] * len(batch)
            success = [False] * len(batch)
            checked_first = [False] * len(batch)
            w1_hit = [False] * len(batch)
            n1_hit = [False] * len(batch)
            hops = [0] * len(batch)

            for _step in range(24):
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
                logits = qm(x)["logits"]
                for bi, idx in enumerate(active):
                    nxt = int(logits[bi, lens[bi]].argmax().item())
                    seqs[idx].append(nxt)
                    seq = seqs[idx]

                    # Check first call word/num exact copy right after CALL_CLOSE
                    if nxt == CALL_CLOSE:
                        if len(seq) >= 5 and seq[-5] == CALL_OPEN:
                            q_key = (seq[-4], seq[-3], seq[-2])
                            if not checked_first[idx]:
                                checked_first[idx] = True
                                w1_hit[idx] = (q_key[0] == batch[idx]["first_word"])
                                n1_hit[idx] = (q_key[2] == batch[idx]["first_num"])
                            hops[idx] += 1
                            if hops[idx] > 4:
                                done[idx] = True
                                continue
                            hit = batch[idx]["tool_db"].get(q_key)
                            if hit is None or hit[0] == "ERR_EMPTY":
                                seq.extend([RES_OPEN, ERR_EMPTY, RES_CLOSE])
                            elif hit[0] == "LINK":
                                e_nxt = hit[1]
                                seq.extend(
                                    [RES_OPEN]
                                    + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi)
                                    + [TOK_LINK, *e_nxt]
                                    + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi)
                                    + [RES_CLOSE]
                                )
                            else:  # VAL
                                seq.extend(
                                    [RES_OPEN]
                                    + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi)
                                    + [*q_key, TOK_VAL, hit[1]]
                                    + _sample_prose_noise(prose_toks, rng, noise_lo, noise_hi)
                                    + [RES_CLOSE]
                                )
                        else:
                            done[idx] = True
                    elif nxt == END_ID:
                        if len(seq) >= 4 and seq[-4] == ANS_OPEN and seq[-2] == ANS_CLOSE:
                            success[idx] = (seq[-3] == batch[idx]["expected"])
                        done[idx] = True

            for i, ep in enumerate(batch):
                ok_ep += int(success[i])
                ok_word1 += int(w1_hit[i])
                ok_num1 += int(n1_hit[i])
                by_fam[ep["qtype"]][0] += int(success[i])
                by_fam[ep["qtype"]][1] += 1
    finally:
        for h in hooks:
            h.remove()

    return {
        "all_acc": round(ok_ep / n_eps, 4),
        "word1_copy_acc": round(ok_word1 / n_eps, 4),
        "num1_copy_acc": round(ok_num1 / n_eps, 4),
        "lookup_1tool": round(by_fam["lookup_1tool"][0] / max(1, by_fam["lookup_1tool"][1]), 4),
        "chain_2tool": round(by_fam["chain_2tool"][0] / max(1, by_fam["chain_2tool"][1]), 4),
        "retry_err_empty": round(by_fam["retry_err_empty"][0] / max(1, by_fam["retry_err_empty"][1]), 4),
    }


# =============================================================================
# 5. Unified Stage 19A (Prose) -> Stage 19B (OOV Tool-Agent) Trainer & Runner
# =============================================================================

def make_optimizer(model: nn.Module, lr: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in n or "tau_out" in n or "norm" in n or "ext_" in n or "alpha" in n or "raw_" in n or "skip" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


def run_single_model(mname: str, data: Dict[str, Any], seed: int = 42, steps_19a: int = 420, steps_19b: int = 420) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 1900)

    model = build_exp19_model(mname, target_params=260_000)
    is_trotter = mname.startswith("trotter_")
    n_params, _ = count_params(model)
    tr_toks = data["train_tokens"]
    va_toks = data["val_tokens"]
    va_bpt = data["val_bytes_per_tok"]
    train_words = data["train_words"]
    test_words = data["test_words"]
    val_pool = data["val_pool"]

    x_prof = torch.from_numpy(va_toks[:64].copy()).unsqueeze(0)
    fl = profile_flops_per_token(model, x_prof, K=1 if is_trotter else None)

    # ---------------- Stage 19A: V=1,024 Tied BPE Prose Pretraining ----------------
    t0 = time.perf_counter()
    model.train()
    opt = make_optimizer(model, lr=3.5e-3)
    B, T = 12, 48
    max_s = len(tr_toks) - T - 1
    for step in range(steps_19a):
        frac = step / max(1, steps_19a - 1)
        lr = 3.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        starts = rng.integers(0, max_s, size=B)
        xb = torch.from_numpy(np.stack([tr_toks[s : s + T] for s in starts], axis=0))
        yb = torch.from_numpy(np.stack([tr_toks[s + 1 : s + T + 1] for s in starts], axis=0))
        opt.zero_grad(set_to_none=True)
        logits = model(xb)["logits"]
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    wall_19a = round(time.perf_counter() - t0, 1)

    model.eval()
    p19a_1x = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="fp32")
    p19a_2x = eval_bpe_prose(model, va_toks, va_bpt, seq_len=96, n_seqs=16, mode="fp32")
    p19a_t5e_pt = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pt_w4a4", skip_readout=True)
    p19a_t5e_pc = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pc_ptk_w4a4", skip_readout=True)
    p19a_full_pt = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="pt_w4a4", skip_readout=False)

    x_g = torch.from_numpy(np.stack([va_toks[i * 48 : (i + 1) * 48] for i in range(4)], axis=0))
    geom_19a = analyze_activation_geometry(model, x_g, K=1)
    kick_19a = audit_kick_toy(model, x_g[:2], eps=0.05) if is_trotter else None
    tau_val_19a = round(float(model.tau_out.item()), 4) if (is_trotter and model.tau_out is not None) else 1.0

    # ---------------- Stage 19B: Live Tool-Agent Fine-Tuning (train_words ONLY!) ----------------
    t1 = time.perf_counter()
    model.train()
    opt_ft = make_optimizer(model, lr=3.0e-3)
    B_ft, T_ft = 12, 48
    n_prose_ft = 3  # 25% prose retention + 75% multi-step tool traces on train_words ONLY
    max_s_ft = len(tr_toks) - T_ft - 1
    for step in range(steps_19b):
        frac = step / max(1, steps_19b - 1)
        lr = 3.0e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt_ft.param_groups:
            pg["lr"] = lr

        x_np = np.full((B_ft, T_ft), PAD_ID, dtype=np.int64)
        y_np = np.full((B_ft, T_ft), -100, dtype=np.int64)
        p_starts = rng.integers(0, max_s_ft, size=n_prose_ft)
        for bi, s in enumerate(p_starts):
            x_np[bi] = tr_toks[s : s + T_ft]
            y_np[bi] = tr_toks[s + 1 : s + T_ft + 1]
        for bi in range(n_prose_ft, B_ft):
            ep = sample_oov_tool_episode(train_words, val_pool, tr_toks, rng, noise_lo=2, noise_hi=3)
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
    wall_19b = round(time.perf_counter() - t1, 1)

    model.eval()
    # Evaluate Regime B (In-Vocab train_words) & Regime A (Zero-Shot OOV test_words!)
    regB_1x = eval_live_oov_agent(model, train_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=2, noise_hi=3, seed=7901)
    regB_2x = eval_live_oov_agent(model, train_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=5, noise_hi=8, seed=7902)
    regB_pt4 = eval_live_oov_agent(model, train_words, val_pool, va_toks, "pt_w4a4", True, n_eps=32, noise_lo=2, noise_hi=3, seed=7901)

    regA_1x = eval_live_oov_agent(model, test_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=2, noise_hi=3, seed=7911)
    regA_2x = eval_live_oov_agent(model, test_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=5, noise_hi=8, seed=7912)
    regA_pt4 = eval_live_oov_agent(model, test_words, val_pool, va_toks, "pt_w4a4", True, n_eps=32, noise_lo=2, noise_hi=3, seed=7911)
    regA_pc4 = eval_live_oov_agent(model, test_words, val_pool, va_toks, "pc_ptk_w4a4", True, n_eps=32, noise_lo=2, noise_hi=3, seed=7911)

    prose_ret = eval_bpe_prose(model, va_toks, va_bpt, seq_len=48, n_seqs=24, mode="fp32")
    geom_19b = analyze_activation_geometry(model, x_g, K=1)
    kick_19b = audit_kick_toy(model, x_g[:2], eps=0.05) if is_trotter else None
    tau_val_19b = round(float(model.tau_out.item()), 4) if (is_trotter and model.tau_out is not None) else 1.0

    row = {
        "model": mname,
        "params": int(n_params),
        "flops_per_tok_k": round(fl["flops_per_tok_k"], 2),
        "effective_reuse": round(fl["effective_reuse"], 2),
        "stage_19a_prose": {
            "wall_s": wall_19a,
            "tau_out": tau_val_19a,
            "fp32_1x": p19a_1x,
            "fp32_2x_ood": p19a_2x,
            "t5e_pt_w4a4": p19a_t5e_pt,
            "t5e_pc_w4a4": p19a_t5e_pc,
            "full_pt_w4a4": p19a_full_pt,
            "delta_t5e_pt_w4": round(p19a_t5e_pt["bpb"] - p19a_1x["bpb"], 4),
            "peak_s_act": round(float(geom_19a["peak_s_act"]["s_act"]), 2),
            "peak_s_resid": round(float(geom_19a["peak_s_resid_lower_bound"]["s_resid_sq_lower_bound"]), 2),
            "peak_kappa4": round(float(geom_19a["peak_excess_kurtosis"]["excess_kurtosis"]), 2),
            "so3_kick": kick_19a,
        },
        "stage_19b_agent": {
            "wall_s": wall_19b,
            "tau_out": tau_val_19b,
            "prose_retention_bpb": prose_ret["bpb"],
            "regime_b_1x_fp32": regB_1x,
            "regime_b_2x_fp32": regB_2x,
            "regime_b_1x_t5e_pt_w4": regB_pt4,
            "regime_a_oov_1x_fp32": regA_1x,
            "regime_a_oov_2x_fp32": regA_2x,
            "regime_a_oov_1x_t5e_pt_w4": regA_pt4,
            "regime_a_oov_1x_t5e_pc_w4": regA_pc4,
            "peak_s_act": round(float(geom_19b["peak_s_act"]["s_act"]), 2),
            "peak_s_resid": round(float(geom_19b["peak_s_resid_lower_bound"]["s_resid_sq_lower_bound"]), 2),
            "peak_kappa4": round(float(geom_19b["peak_excess_kurtosis"]["excess_kurtosis"]), 2),
            "so3_kick": kick_19b,
        },
    }

    print(
        f"[{mname:20s} | {n_params:,}p | {fl['flops_per_tok_k']:5.0f}kF ({fl['effective_reuse']:.2f}x)] "
        f"19A Prose BPB: FP32={p19a_1x['bpb']:.4f} (2x={p19a_2x['bpb']:.4f}) | T5E-PT4={p19a_t5e_pt['bpb']:.4f} ({p19a_t5e_pt['bpb']-p19a_1x['bpb']:+.4f}) "
        f"| tau={tau_val_19a:.2f} | S_act={row['stage_19a_prose']['peak_s_act']:.1f} k4={row['stage_19a_prose']['peak_kappa4']:+.1f}\n"
        f"    19B Agent | RegB(1x/2x/PT4)={100*regB_1x['all_acc']:5.1f}%/{100*regB_2x['all_acc']:5.1f}%/{100*regB_pt4['all_acc']:5.1f}% "
        f"| RegA-OOV(1x/2x/PT4/PC4)={100*regA_1x['all_acc']:5.1f}%/{100*regA_2x['all_acc']:5.1f}%/{100*regA_pt4['all_acc']:5.1f}%/{100*regA_pc4['all_acc']:5.1f}% "
        f"| OOV_word1={100*regA_1x['word1_copy_acc']:5.1f}% num1={100*regA_1x['num1_copy_acc']:5.1f}% "
        f"| S_act={row['stage_19b_agent']['peak_s_act']:.1f} k4={row['stage_19b_agent']['peak_kappa4']:+.1f} ({wall_19a+wall_19b:.1f}s)",
        flush=True,
    )
    return row


def _worker_run(args: Tuple[str, str, int, int, int]) -> Dict[str, Any]:
    mname, cache_path, seed, s19a, s19b = args
    torch.set_num_threads(1)
    data = build_or_load_bpe1024_with_tags(cache_path)
    return run_single_model(mname, data, seed=seed, steps_19a=s19a, steps_19b=s19b)


def main():
    import concurrent.futures
    import multiprocessing as mp

    t_all = time.perf_counter()
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round7")
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, "bpe1024_tags_cache.npz")
    data = build_or_load_bpe1024_with_tags(cache_path)

    models = [
        "trotter_g16_v2_copy",
        "trotter_g8_v2_copy",
        "trotter_g16_tau",
        "trotter_g8_tau",
        "trotter_g4_tau",
        "trotter_g4_base",
        "flat_deltanet_4x1",
        "alibi_gpt_4x1",
    ]
    s19a, s19b = 220, 260
    results: Dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        futs = [ex.submit(_worker_run, (mname, cache_path, 42, s19a, s19b)) for mname in models]
        for fut in concurrent.futures.as_completed(futs):
            row = fut.result()
            mname = row["model"]
            results[mname] = row

    # Preserve canonical reporting order and emit Schema v2.0 receipts
    canonical = [
        "trotter_g4_base",
        "trotter_g4_tau",
        "trotter_g8_tau",
        "trotter_g16_tau",
        "trotter_g8_v2_copy",
        "trotter_g16_v2_copy",
        "flat_deltanet_4x1",
        "alibi_gpt_4x1",
    ]
    ordered_results = {k: results[k] for k in canonical}
    for mname, row in ordered_results.items():
        rec = make_receipt_v2(
            sprint="round7_phase70_track7a",
            experiment="exp19_wider_cluster_delta_and_oov_copy",
            env="cloud_cpu_4core",
            model=mname,
            seed=42,
            params_neural=row["params"],
            train_seq_len=48,
            K_train=1 if mname.startswith("trotter_") else 4,
            steps=s19a + s19b,
            wall_clock_s=round(row["stage_19a_prose"]["wall_s"] + row["stage_19b_agent"]["wall_s"], 1),
            tokens_per_sec_train=round((s19a * 12 * 48) / max(1.0, row["stage_19a_prose"]["wall_s"]), 1),
            metrics={
                "val_metric_name": "regime_a_oov_live_acc",
                "val_1x": row["stage_19b_agent"]["regime_a_oov_1x_fp32"]["all_acc"],
                "val_2x": row["stage_19b_agent"]["regime_a_oov_2x_fp32"]["all_acc"],
                "val_4x": None,
                "val_8x": None,
                "ood_drop_4x": None,
                "q15_metric": None,
                "w8a8_metric": None,
                "w4a4_metric": row["stage_19b_agent"]["regime_a_oov_1x_t5e_pt_w4"]["all_acc"],
                "oov_word1_fp32": row["stage_19b_agent"]["regime_a_oov_1x_fp32"]["word1_copy_acc"],
                "oov_pc_w4a4": row["stage_19b_agent"]["regime_a_oov_1x_t5e_pc_w4"]["all_acc"],
                "regime_b_1x_fp32": row["stage_19b_agent"]["regime_b_1x_fp32"]["all_acc"],
                "regime_b_1x_pt_w4": row["stage_19b_agent"]["regime_b_1x_t5e_pt_w4"]["all_acc"],
                "prose_19a_fp32_bpb": row["stage_19a_prose"]["fp32_1x"]["bpb"],
                "prose_19a_t5e_pt_w4_bpb": row["stage_19a_prose"]["t5e_pt_w4a4"]["bpb"],
                "prose_19a_full_pt_w4_bpb": row["stage_19a_prose"]["full_pt_w4a4"]["bpb"],
            },
            physics_audit={
                "flops_per_tok_k": row["flops_per_tok_k"],
                "effective_reuse": row["effective_reuse"],
                "peak_s_act_prose": row["stage_19a_prose"]["peak_s_act"],
                "peak_kappa4_prose": row["stage_19a_prose"]["peak_kappa4"],
                "peak_s_act_agent": row["stage_19b_agent"]["peak_s_act"],
                "peak_kappa4_agent": row["stage_19b_agent"]["peak_kappa4"],
                "tau_out_prose": row["stage_19a_prose"]["tau_out"],
                "tau_out_agent": row["stage_19b_agent"]["tau_out"],
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp19_{mname}_s42.json"))

    summary = {
        "experiment": "exp19_wider_cluster_delta_and_oov_copy",
        "vocab_size": VOCAB_SIZE,
        "n_train_words": len(data["train_words"]),
        "n_test_oov_words": len(data["test_words"]),
        "val_bytes_per_tok": round(data["val_bytes_per_tok"], 4),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "models": ordered_results,
    }
    sp = os.path.join(out_dir, "exp19_summary.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Exp 19 summary -> {sp} in {summary['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
