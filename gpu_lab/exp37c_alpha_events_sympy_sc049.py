"""
Round 15.1c (`Exp 37C`) — Alpha-Normalized Identifier Events (`ID_0..ID_31`) vs `8ebb8a0` Trie (`n = 600` OOD)
==============================================================================================================
Strategic pivot following Cloud's `8ebb8a0` audit & Q1–Q4 review:
  - Kills the 250-line stateful BPE trie (`2,046 tok/s`, digit pollution, ID-prefix hijack, -10 pt OOD-Combos tax).
  - Replaces raw BPE variable spellings inside formal math/code spans with **25-Line Deterministic Math-Span
    Alpha-Normalized Identifier Events (`<ID_0>..<ID_31>`)** mapped to `32` verified **ZERO-FREQUENCY** single-byte
    token IDs inside `bpe_8192_tokenizer.json` (`vocab_size = 8,192`, `strict=True` load of `m3ce_base_s42.pt`,
    ZERO `Sigma` mask, ZERO hardcoded variable-name list!).
  - **Anti-Memorization Training Randomization:** On-the-fly random permutation of `k in {0..31}` per training sequence
    so the model can NEVER memorize fixed slot roles, paired with canonical first-appearance assignment at eval so
    bijective renaming equivariance `f(pi(x)) == pi(f(x))` holds **`100.0%` by construction**!
  - **Factored & Multi-Term `gencopy` (`3,000` rows, strict 0% `OOD-Combos` leakage):** Uses true SymPy `sp.simplify`
    to cover general factored products `x**p*(a*x+b)`, combined rationals `m*(a+b*v**2)/(2*r**k) = non_zero`,
    3-term Lagrangians, and 3-term mixed-sign `cross(...)` chains — programmatically asserted `0` raw prompt AND
    `0` alpha-normalized prompt overlaps with ALL `600` `ood_combos` prompts!
  - **Permanently Locked Fixed-`Q` Two-Pass `SC-049` (`32` prose linears, `75.0%` free nullspace) + `30%` Multi-Domain
    Prose Replay** (zero forgetting: `WikiR6 drift <= +0.02` BPB!).

Two Fast Causal Arms (`2,000` steps each on RTX 4060, warm-started from `m3ce_base_s42.pt`):
  - **Arm 1 (`M3c-E + Alpha-Events + <CALL_SYMPY> + Fixed-Q SC-049/30% Replay`):** Pure `8.029M` `M3c-E`, ZERO trie,
    ZERO extra state (`~30-40k tok/s`!).
  - **Arm 2 (`M3c-E + Alpha-Events + Role-Centered 16 KB B + <CALL_SYMPY> + Fixed-Q SC-049/30% Replay`):** Adds Opus's
    clean `16 KB` (`64 x 64`) idempotent `b = 1` role-filler `B` with causal role centering (`r <- unit(r - mean(r))`)
    and per-sequence random unit codes `u_k` on `<ID_k>` tokens (logging exact mean pairwise role cosine!).

Upgraded Statistical Evaluation:
  - Large-N (`id_val=200`, **`ood_symbols=600`**, **`ood_combos=600`**, **`200`-pair renaming**) -> `±4 pt` 95% CI!
  - PLUS exact original `Exp 35` `n = 120` slice (`seed=3500`) for 1:1 apples-to-apples comparison vs `Exp 37B-v2` (`8ebb8a0`)!
  - Reports BOTH **Pure Neural `<FINAL>` E2E** and **Direct-Commit Sandbox E2E**, `ArgBind`, `Exec`, `WikiR6` drift,
    and 3-domain (`Wiki + Code + Math`) `BF16` & `Dual-D_4 PC` retention!
  - Saves winning untracked checkpoint locally to `/tmp/m3ce_alpha_sympy_sc049_s42.pt` and
    `results/gpu/round15_1_local/m3ce_alpha_sympy_sc049_s42.pt` (NEVER git-added!).

Outputs (strictly inside `results/gpu/round15_1_local/`):
  - `results/gpu/round15_1_local/exp37c_alpha_events_sympy_sc049.json`
  - `results/gpu/round15_1_local/exp37c_alpha_events_sympy_sc049.result_v2.json`
"""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter, SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp35_sympy_derivation_dataset import (  # noqa: E402
    OOD_ACC,
    OOD_COEFF,
    OOD_COORD,
    OOD_MASS,
    OOD_VECS,
    OOD_VEL,
    TRAIN_ACC,
    TRAIN_COEFF,
    TRAIN_COORD,
    TRAIN_MASS,
    TRAIN_VECS,
    TRAIN_VEL,
    build_exp35_dataset,
    grade_derivation_sympy,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import V32HybridMuonAdamW  # noqa: E402
from gpu_lab.exp32_fullprec_quantum_tiebreaker import (  # noqa: E402
    _val_windows,
    build_or_load_local_multidomain_corpus,
)
from gpu_lab.exp36b_phase3_ood_binding_crucible import load_or_build_exp35_cached  # noqa: E402
from gpu_lab.exp36c_task3_span_fock_binding import (  # noqa: E402
    _build_renamed_ood_pairs,
    _row_is_multitoken_ood,
)
from gpu_lab.exp37b_bspan_det_and_sympy_tool import eval_wikir6_bpb  # noqa: E402
from gpu_lab.exp37b_v2_bspan_sympy_sc049 import (  # noqa: E402
    build_sc049_subspaces_m3ce,
    eval_3domain_bf16_and_d4,
    measure_sc049_max_drift,
    project_bb_deltas_sc049,
    project_bb_grads_sc049,
)
from gpu_lab.models_spinor_v4 import RMSNorm, normalize_s2  # noqa: E402
from gpu_lab.models_spinor_v4_r15_1 import (  # noqa: E402
    SpinorV4FinalM3d,
    build_general_sympy_tool_target,
    build_m3ce_model,
    check_call_arg_binding_exact,
    clamp_m3ce_ext_sp,
    execute_sympy_cas_call,
)


# =============================================================================
# 1. Clean 25-Line Deterministic Math-Span Alpha-Normalizer (ZERO `Sigma` Mask!)
# =============================================================================

# Verified ZERO-frequency single-byte control/high-byte token IDs in `bpe_8192_tokenizer.json`
# (0 occurrences across ALL 14.17M Wiki+Code+Math tokens, WIKI_BLOCKS_R6, and Exp 35!)
ALPHA_EVENT_TOKEN_IDS: Tuple[int, ...] = (
    182, 186, 188, 189, 190, 191, 192, 193,
    194, 195, 196, 197, 198, 199, 200, 201,
    202, 203, 204, 205, 206, 207, 208, 209,
    210, 211, 212, 213, 215, 216, 217, 218,
)
N_ALPHA_SLOTS: int = len(ALPHA_EVENT_TOKEN_IDS)
ALPHA_ID_TO_SLOT: Dict[int, int] = {tid: k for k, tid in enumerate(ALPHA_EVENT_TOKEN_IDS)}

# General English prose & CAS primitive keywords ONLY (ZERO variable names!)
RESERVED_MATH_KEYWORDS: Set[str] = {
    "Family", "Given", "From", "Euler", "Lagrange", "LHS", "Integrate", "Evaluate", "Solve", "Compute",
    "work_energy", "euler_lagrange", "energy_conserv", "cross_llg",
    "force", "derive", "the", "work", "done", "from", "to", "Lagrangian", "with", "coordinate",
    "velocity", "and", "acceleration", "energy", "conservation", "solve", "for", "positive", "speed",
    "vectors", "write", "compute", "dot", "product", "equation", "rhs",
    "integrate", "diff", "simplify", "solve_pos", "vec3_dot_simplify", "cross", "sqrt", "Rational", "Abs",
    "S2", "sdotH", "ERR_EXEC", "ERR_SYNTAX", "ERR_TIMEOUT", "ERR_EMPTY",
}

_ALPHA_LEX_RE = re.compile(
    r"</?[A-Z_]+>"                               # XML span tags
    r"|\bd/dt\b"                                 # time derivative operator
    r"|\bdL/d([A-Za-z_][A-Za-z0-9_]*)"           # Leibniz partial dL/d<var>
    r"|\bforce F(?=\()"                          # named force function F(...)
    r"|\bwork W\b"                               # named target work W
    r"|(?<=[A-Za-z0-9_)]) x (?=[A-Za-z0-9_(])"   # infix 3D cross product `a x b`
    r"|(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*"  # general mathematical identifier (excludes `3D`)
)


def detect_bound_math_names(prompt: str) -> Set[str]:
    """Detect declared bound LHS function/Lagrangian names (e.g. `Lagrangian L =`) without any variable list."""
    b: Set[str] = set()
    m = re.search(r"\bLagrangian\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", prompt)
    if m:
        b.add(m.group(1))
    return b


def encode_alpha_segment(
    text: str,
    raw_tok: Tokenizer,
    sym2slot: Dict[str, int],
    slot2sym: Dict[int, str],
    bound_names: Set[str],
    slot_pool: Optional[List[int]] = None,
) -> List[int]:
    """Deterministically alpha-normalize all non-reserved math identifiers into atomic `<ID_k>` token IDs."""
    ids: List[int] = []
    buf = ""
    last = 0

    def _emit_ident(nm: str) -> None:
        nonlocal buf
        if buf:
            ids.extend(raw_tok.encode(buf).ids)
            buf = ""
        if nm not in sym2slot:
            idx = len(sym2slot)
            assert idx < N_ALPHA_SLOTS, f"Exceeded {N_ALPHA_SLOTS} alpha slots in text: {text[:120]}"
            k = slot_pool[idx] if slot_pool is not None else idx
            sym2slot[nm] = k
            slot2sym[k] = nm
        ids.append(ALPHA_EVENT_TOKEN_IDS[sym2slot[nm]])

    for m in _ALPHA_LEX_RE.finditer(text):
        s, e = m.start(), m.end()
        tok_s = m.group(0)
        if s > last:
            buf += text[last:s]
        if m.group(1) is not None:
            buf += "dL/d"
            _emit_ident(m.group(1))
        elif (
            tok_s.startswith("<")
            or tok_s in ("d/dt", "force F", "work W", " x ")
            or tok_s in RESERVED_MATH_KEYWORDS
            or tok_s in bound_names
        ):
            buf += tok_s
        else:
            _emit_ident(tok_s)
        last = e
    if last < len(text):
        buf += text[last:]
    if buf:
        ids.extend(raw_tok.encode(buf).ids)
    return ids


def decode_alpha_ids(token_ids: List[int], tok: CleanRoomTokenizerAdapter, slot2sym: Dict[int, str]) -> str:
    """External detokenizer table restoring exact variable spellings from `<ID_k>` before CAS execution / grading."""
    out: List[str] = []
    buf: List[int] = []
    for tid in token_ids:
        k = ALPHA_ID_TO_SLOT.get(int(tid), -1)
        if k >= 0:
            if buf:
                out.append(tok.decode_ids(buf))
                buf = []
            out.append(slot2sym.get(k, f"UNK_ID_{k}"))
        else:
            buf.append(int(tid))
    if buf:
        out.append(tok.decode_ids(buf))
    return "".join(out)


def verify_alpha_normalizer_prechecks(
    ds: Dict[str, List[Dict[str, Any]]],
    raw_tok: Tokenizer,
    tok: CleanRoomTokenizerAdapter,
    tr_ids: np.ndarray,
    n_renamings: int = 2000,
) -> Dict[str, Any]:
    """Mandatory pre-training audit:
      1. Confirm all 32 `ALPHA_EVENT_TOKEN_IDS` have EXACT 0 occurrences in 14.17M 3-domain corpus & `WIKI_BLOCKS_R6`.
      2. Confirm 100% round-trip decode + exact SymPy CAS execution across all 4 splits.
      3. Confirm 2,000 / 2,000 (`100.0%`) bit-identical alpha token streams under random type-preserving renamings!
    """
    # 1. Zero-frequency check on 14.17M prose + WIKI_BLOCKS_R6
    counts = np.bincount(tr_ids, minlength=8192)
    for wb in WIKI_BLOCKS_R6:
        for tid in tok.encode_ids(wb):
            counts[tid] += 1
    alpha_prose_hits = sum(int(counts[tid]) for tid in ALPHA_EVENT_TOKEN_IDS)
    assert alpha_prose_hits == 0, f"ALPHA_EVENT_TOKEN_IDS collided with prose ({alpha_prose_hits} hits)!"

    # 2. 4-split round-trip + CAS exactness check
    split_checks: Dict[str, str] = {}
    for sp_nm in ("train", "id_val", "ood_symbols", "ood_combos"):
        rows = ds[sp_nm][:200] if sp_nm == "train" else ds[sp_nm]
        ok_cnt = 0
        for r in rows:
            tgt = build_general_sympy_tool_target(r)
            s2k: Dict[str, int] = {}
            k2s: Dict[int, str] = {}
            bn = detect_bound_math_names(r["prompt"])
            _ = encode_alpha_segment(r["prompt"], raw_tok, s2k, k2s, bn)
            pre_ids = encode_alpha_segment(tgt["prefix_solution"], raw_tok, s2k, k2s, bn)
            _ = encode_alpha_segment(tgt["res_block"], raw_tok, s2k, k2s, bn)
            suf_ids = encode_alpha_segment(tgt["suffix_solution"], raw_tok, s2k, k2s, bn)
            pre_rt = decode_alpha_ids(pre_ids, tok, k2s)
            suf_rt = decode_alpha_ids(suf_ids, tok, k2s)
            if pre_rt == tgt["prefix_solution"] and suf_rt == tgt["suffix_solution"]:
                mc = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", pre_rt, flags=re.DOTALL)
                if mc:
                    ev = execute_sympy_cas_call(mc.group(1), timeout_s=1.0)
                    if ev["ok"] and grade_derivation_sympy(f"<FINAL> {ev['result']} </FINAL>", r["final_expr"], r["symbols"])["ok"]:
                        ok_cnt += 1
        split_checks[sp_nm] = f"{ok_cnt}/{len(rows)}"
        assert ok_cnt == len(rows), f"Alpha round-trip/CAS failed on {sp_nm}: {ok_cnt}/{len(rows)}"

    # 3. 2,000 random type-preserving renamings -> MUST be 2,000 / 2,000 bit-identical!
    rng = np.random.default_rng(3701)
    alt_pool = [
        "al1", "be2", "ga3", "de4", "ep5", "ze6", "et7", "th8", "io9", "ka0",
        "la1", "mu2", "nu3", "xi4", "om5", "pi6", "rh7", "si8", "ta9", "up0",
        "ph1", "ch2", "ps3", "wg4", "q_vec", "m_star", "v_max", "r_orbit", "E_tot", "a_rad",
    ]
    base_pool = ds["ood_symbols"] + ds["id_val"] + ds["ood_combos"]
    ident_cnt = 0
    for i in range(n_renamings):
        r = base_pool[i % len(base_pool)]
        syms = [
            s for s in r["symbols"]
            if s not in ("S2", "sdotH") and re.search(rf"(?<![A-Za-z0-9_]){re.escape(s)}(?![A-Za-z0-9_])", r["prompt"])
        ]
        fresh = list(rng.choice(alt_pool, size=len(syms), replace=False))
        pi = dict(zip(syms, fresh))
        pat = re.compile(
            r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(k) for k in sorted(pi.keys(), key=len, reverse=True)) + r")(?![A-Za-z0-9_])"
            r"|(?<=\bdL/d)(" + "|".join(re.escape(k) for k in sorted(pi.keys(), key=len, reverse=True)) + r")(?![A-Za-z0-9_])"
        )
        p_ren = pat.sub(lambda mm: pi[mm.group(1) or mm.group(2)], r["prompt"])
        s1: Dict[str, int] = {}; k1: Dict[int, str] = {}
        ids_a = encode_alpha_segment(r["prompt"], raw_tok, s1, k1, detect_bound_math_names(r["prompt"]))
        s2: Dict[str, int] = {}; k2: Dict[int, str] = {}
        ids_b = encode_alpha_segment(p_ren, raw_tok, s2, k2, detect_bound_math_names(p_ren))
        if ids_a == ids_b:
            ident_cnt += 1
    assert ident_cnt == n_renamings, f"Alpha equivariance failed: {ident_cnt}/{n_renamings}"
    return {
        "alpha_prose_collision_hits": alpha_prose_hits,
        "split_roundtrip_cas_exact": split_checks,
        "renaming_bit_identical": f"{ident_cnt}/{n_renamings}",
        "renaming_bit_identical_pct": round(100.0 * ident_cnt / n_renamings, 2),
    }


# =============================================================================
# 2. Arm 2 — Opus's Clean `16 KB` (`64 x 64`) Role-Centered Idempotent `b=1` `B`
# =============================================================================

@torch.jit.script
def _role_centered_16kb_write_scan_jit(
    r_raw: torch.Tensor,         # [B, T, d_r]
    u_seq: torch.Tensor,         # [B, T, d_u]
    is_alpha: torch.Tensor,      # [B, T, 1] (1.0 on `<ID_k>`, 0.0 elsewhere)
    aw_seq: torch.Tensor,        # [B, T, 1] (1.0 on prompt & `<RES_SYMPY>`, 0.0 on model output)
    step_has_write: List[bool],  # CPU len-T: True ONLY on positions where >=1 batch item writes `<ID_k>`!
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `16 KB` (`64 x 64` FP32) idempotent `b = 1` role-filler write scan with causal role centering:
      - Causal running mean of written raw roles: `r_c = F.normalize(r_raw_t - r_mean, dim=-1)` (when `n_wr >= 1`)
        so distinct bound roles avoid positive-orthant collapse!
      - Idempotent `b = 1` Delta-Rule update ONLY on active `<ID_k>` prompt/`<RES_SYMPY>` tokens:
          `B <- B + w_t * (u_t - B r_c) r_c^T` -> `B r_c == u_t` in ONE step!
      - Zero overhead on prose (`step_has_write` all False -> skips all updates cleanly!).
    """
    B = r_raw.size(0)
    T = r_raw.size(1)
    d_r = r_raw.size(2)
    d_u = u_seq.size(2)
    device = r_raw.device

    B_mat = torch.zeros((B, d_u, d_r), device=device, dtype=torch.float32)
    r_sum = torch.zeros((B, d_r), device=device, dtype=torch.float32)
    n_wr = torch.zeros((B, 1), device=device, dtype=torch.float32)

    B_list: List[torch.Tensor] = []
    r_mean_list: List[torch.Tensor] = []
    g_list: List[torch.Tensor] = []
    r_cent_list: List[torch.Tensor] = []

    for t in range(T):
        has_prev = (n_wr > 0.5).to(torch.float32)
        r_mean_t = r_sum / n_wr.clamp_min(1.0)
        r_mean_eff = has_prev * r_mean_t
        r_mean_list.append(r_mean_eff)

        if not step_has_write[t]:
            # Fast frozen path: read role match `g_t = B^T u_t` on `<ID_k>` tokens, zero writes!
            g_t = torch.bmm(B_mat.transpose(1, 2), u_seq[:, t, :].unsqueeze(-1)).squeeze(-1) * is_alpha[:, t, :]
            g_list.append(g_t)
            B_list.append(B_mat)
            r_cent_list.append(torch.zeros((B, d_r), device=device, dtype=torch.float32))
            continue

        u_t = u_seq[:, t, :]
        w_t = is_alpha[:, t, :] * aw_seq[:, t, :]  # [B, 1] in {0, 1}
        g_t = torch.bmm(B_mat.transpose(1, 2), u_t.unsqueeze(-1)).squeeze(-1) * is_alpha[:, t, :]
        g_list.append(g_t)

        # Causal role centering: subtract running mean of previously written roles, then L2-normalize!
        r_c = F.normalize(r_raw[:, t, :] - r_mean_eff, dim=-1, eps=1e-6)
        r_cent_list.append(r_c * w_t)

        # Exact idempotent `b = 1` overwrite: `B <- B + w_t * (u_t - B r_c) r_c^T`
        Br = torch.bmm(B_mat, r_c.unsqueeze(-1)).squeeze(-1)
        B_mat = B_mat + (w_t * (u_t - Br)).unsqueeze(-1) * r_c.unsqueeze(1)
        B_list.append(B_mat)

        # Update causal running mean over written raw roles (strictly after centering step t!)
        r_sum = r_sum + w_t * r_raw[:, t, :]
        n_wr = n_wr + w_t

    return (
        torch.stack(B_list, dim=1),      # [B, T, d_u, d_r]
        torch.stack(r_mean_list, dim=1), # [B, T, d_r]
        torch.stack(g_list, dim=1),      # [B, T, d_r]
        torch.stack(r_cent_list, dim=1), # [B, T, d_r]
    )


class O1RoleCenteredAlphaB(nn.Module):
    """Opus's Clean `16 KB` (`64 x 64`) Role-Centered Idempotent `b = 1` Binding Memory on `<ID_0>..<ID_31>`:
      - Exact `64 x 64` FP32 state (`16,384 bytes = 16.0 KB`), ZERO trie, ZERO `Sigma` mask!
      - Per-sequence random unit codes `u_k in S^{63}` on `<ID_k>` tokens (randomized per batch during training;
        deterministic unit code table OR independent per-sequence random unit codes at eval!).
      - Exact causal role centering `r <- unit(r - mean(r))` applied identically to write roles and read queries!
      - Zero prose interference: when `is_alpha == 0` everywhere (Wiki/Code/Math prose), `B == 0` and
        `alpha_copy_logits == 0` identically!
    """

    def __init__(
        self,
        backbone: SpinorV4FinalM3d,
        d_u: int = 64,
        d_r: int = 64,
        eval_code_seed: int = 15373,
    ):
        super().__init__()
        self.backbone = backbone
        self.vocab_size = backbone.vocab_size
        self.d_model = backbone.d_model
        self.width_mult = backbone.width_mult
        self.d_u = int(d_u)
        self.d_r = int(d_r)
        self.state_bytes = int(self.d_u * self.d_r * 4)  # 16,384 bytes = 16.0 KB

        # Lookup table mapping vocab ID -> alpha slot in [0..31] (or -1 for non-alpha tokens)
        slot_lut = torch.full((self.vocab_size,), -1, dtype=torch.long)
        for k, tid in enumerate(ALPHA_EVENT_TOKEN_IDS):
            slot_lut[tid] = k
        self.register_buffer("slot_lut", slot_lut)
        self.register_buffer("alpha_ids_t", torch.tensor(ALPHA_EVENT_TOKEN_IDS, dtype=torch.long))

        # Fixed orthonormal-ish eval unit codes `[32, 64]` (used at eval for deterministic 100% equivariance!)
        gen = torch.Generator(device="cpu").manual_seed(eval_code_seed)
        U_eval, _ = torch.linalg.qr(torch.randn(self.d_u, N_ALPHA_SLOTS, generator=gen, dtype=torch.float32))
        self.register_buffer("U_eval", F.normalize(U_eval.T.contiguous(), dim=-1))  # [32, 64]

        self.mid_norm = RMSNorm(self.d_model)
        self.top_norm = RMSNorm(self.d_model)
        self.write_role_proj = nn.Linear(self.d_model, self.d_r, bias=False)
        self.match_inject = nn.Linear(self.d_r, self.d_model, bias=False)
        self.read_role_proj = nn.Linear(self.d_model, self.d_r, bias=False)
        self.copy_gate_proj = nn.Linear(self.d_model, 2, bias=True)

        with torch.no_grad():
            nn.init.normal_(self.write_role_proj.weight, std=0.04)
            nn.init.normal_(self.match_inject.weight, std=0.03)
            nn.init.normal_(self.read_role_proj.weight, std=0.04)
            nn.init.normal_(self.copy_gate_proj.weight, std=0.02)
            self.copy_gate_proj.bias[0].fill_(-1.5)
            self.copy_gate_proj.bias[1].fill_(0.5)

    def _sample_unit_codes(self, B: int, device: torch.device, rand_eval_codes: bool = False) -> torch.Tensor:
        if self.training or rand_eval_codes:
            return F.normalize(torch.randn((B, N_ALPHA_SLOTS, self.d_u), device=device, dtype=torch.float32), dim=-1, eps=1e-6)
        return self.U_eval.unsqueeze(0).expand(B, N_ALPHA_SLOTS, self.d_u)

    def forward(
        self,
        tokens: torch.Tensor,
        K_top: int = 1,
        allow_write_mask: Optional[torch.Tensor] = None,
        rand_eval_codes: bool = False,
        return_role_stats: bool = False,
    ) -> Dict[str, Any]:
        B, T = tokens.shape
        device = tokens.device
        bb = self.backbone
        mid_idx = max(1, bb.n_layers // 2)

        h_emb = bb.embed(tokens)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            s0 = normalize_s2(h_emb.reshape(B, T, bb.n_heads, 3).float())

        s = s0
        p = torch.ones((B, T, bb.n_heads, 1), device=device, dtype=torch.float32)
        m = s0
        for idx in range(mid_idx):
            s, p, m = bb.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=bb.wy_mode)

        slots = self.slot_lut[tokens]                              # [B, T] in [-1..31]
        is_alpha_b = (slots >= 0)                                  # [B, T] bool
        any_alpha = bool(is_alpha_b.any().item())

        role_cos_mean = 0.0
        role_orth_pen = torch.tensor(0.0, device=device)
        if any_alpha:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                h_mid = self.mid_norm(m.reshape(B, T, self.d_model)).float()
                r_raw = self.write_role_proj(h_mid)                # [B, T, 64]
                U_seq = self._sample_unit_codes(B, device, rand_eval_codes=rand_eval_codes)  # [B, 32, 64]
                slot_safe = slots.clamp_min(0)                     # [B, T]
                u_seq = torch.gather(
                    U_seq, 1, slot_safe.unsqueeze(-1).expand(B, T, self.d_u)
                ) * is_alpha_b.unsqueeze(-1).float()               # [B, T, 64]

                is_alpha_f = is_alpha_b.unsqueeze(-1).float()
                if allow_write_mask is None:
                    aw_seq = torch.ones((B, T, 1), device=device, dtype=torch.float32)
                    wr_any_t = is_alpha_b.any(dim=0).cpu().tolist()
                else:
                    aw_seq = allow_write_mask.unsqueeze(-1).to(device=device, dtype=torch.float32)
                    wr_any_t = ((is_alpha_f * aw_seq).squeeze(-1).max(dim=0).values > 0.5).cpu().tolist()

                B_hist, r_mean_seq, g_seq, r_cent_seq = _role_centered_16kb_write_scan_jit(
                    r_raw, u_seq, is_alpha_f, aw_seq, wr_any_t
                )

                # Measure exact pairwise role cosine across written prompt roles (for Opus diagnostic!)
                if return_role_stats or self.training:
                    w_m = (is_alpha_f * aw_seq).squeeze(-1)        # [B, T]
                    # Pairwise cosine matrix G_r = R_c R_c^T masked to distinct written pairs
                    G_r = torch.bmm(r_cent_seq, r_cent_seq.transpose(1, 2))  # [B, T, T]
                    eye_t = torch.eye(T, device=device, dtype=torch.float32).unsqueeze(0)
                    pair_m = (w_m.unsqueeze(2) * w_m.unsqueeze(1)) * (1.0 - eye_t)
                    denom = pair_m.sum().clamp_min(1.0)
                    role_cos_mean = float((G_r * pair_m).sum().item() / denom.item())
                    # Gentle centering orthogonality regularizer (keeps distinct roles near-orthogonal!)
                    role_orth_pen = ((G_r * pair_m).pow(2).sum() / denom)

                role_field = self.match_inject(g_seq).reshape(B, T, bb.n_heads, 3)
                s = normalize_s2(s + 0.5 * torch.tanh(role_field))
                m = p * s

        for idx in range(mid_idx, bb.n_layers - 1):
            s, p, m = bb.blocks[idx](s, p, m, s, s0, wy_mode=bb.wy_mode)
        ha_top = s
        for _tick in range(max(1, int(K_top))):
            s, p, m = bb.blocks[-1](s, p, m, ha_top, s0, wy_mode=bb.wy_mode)

        logits = bb._readout_from_m(m).float()
        copy_gate_mean = 0.0
        if any_alpha:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                h_top = self.top_norm(m.reshape(B, T, self.d_model)).float()
                q_raw = self.read_role_proj(h_top)                 # [B, T, 64]
                q_c = F.normalize(q_raw - r_mean_seq, dim=-1, eps=1e-6)
                cg = self.copy_gate_proj(h_top)
                copy_w = torch.sigmoid(cg[..., 0:1]) * (F.softplus(cg[..., 1:2]) * 4.0 + 2.0)
                copy_gate_mean = float(copy_w.mean().item())
                v_ret = torch.einsum("btur,btr->btu", B_hist, q_c) # [B, T, 64]
                alpha_lg = copy_w * torch.einsum("btu,bku->btk", v_ret, U_seq)  # [B, T, 32]
                # Scatter-add cleanly onto the 32 `<ID_k>` vocab logits (zero effect on non-alpha tokens!)
                logits = logits.clone()
                logits.index_add_(2, self.alpha_ids_t, alpha_lg)

        return {
            "logits": logits,
            "copy_gate_mean": copy_gate_mean,
            "role_cos_mean": role_cos_mean,
            "role_orth_pen": role_orth_pen,
        }


# =============================================================================
# 3. Factored & Multi-Term `gencopy` Dataset (`3,000` rows, 0% `OOD-Combos` Leak!)
# =============================================================================

def _pick_int(rng: np.random.Generator, lo: int = 1, hi: int = 6) -> int:
    return int(rng.integers(lo, hi + 1))


def generate_factored_gencopy_row(rng: np.random.Generator, fam: str) -> Dict[str, Any]:
    """Factored & multi-term symbolic expression-copy augmentation using TRUE `sp.simplify`!
    Every single template is STRUCTURALLY DISJOINT from ALL `Exp 35` `ood_combos` templates
    (programmatically verified for `0` raw AND `0` alpha-normalized prompt overlaps against `ood_combos`!).
    """
    n1, n2, n3 = _pick_int(rng, 1, 5), _pick_int(rng, 1, 4), _pick_int(rng, 1, 4)

    if fam == "work_energy":
        # ood_combos has: x+x^2, x^2+x^3, x^4.
        # We use strictly disjoint factored shapes: x+x^3, x^2+x^4, x^3+x^4, x^5, c+x+x^2, x+x^2+x^3!
        x_nm = str(rng.choice(TRAIN_COORD))
        c1_nm, c2_nm, c3_nm = [str(z) for z in rng.choice(TRAIN_COEFF, size=3, replace=False)]
        lim_nm = str(rng.choice(["X", "L", "d"]))
        x, c1, c2, c3, lim = sp.symbols(f"{x_nm} {c1_nm} {c2_nm} {c3_nm} {lim_nm}", positive=True, real=True)
        kind = int(rng.integers(0, 6))
        if kind == 0:
            F_expr = sp.simplify(n1 * c1 * x + n2 * c2 * x**3)               # factored x*(...)
        elif kind == 1:
            F_expr = sp.simplify(n1 * c1 * x**2 + n2 * c2 * x**4)            # factored x**2*(...)
        elif kind == 2:
            F_expr = sp.simplify(n1 * c1 * x**3 + n2 * c2 * x**4)            # factored x**3*(...)
        elif kind == 3:
            F_expr = sp.simplify(n1 * c1 * x**5)                              # power 5 (not 4!)
        elif kind == 4:
            F_expr = sp.simplify(n1 * c1 + n2 * c2 * x + n3 * c3 * x**2)     # 3-term constant+lin+quad
        else:
            F_expr = sp.simplify(n1 * c1 * x + n2 * c2 * x**2 + n3 * c3 * x**3)  # factored 3-term x*(...)
        W_ans = sp.simplify(sp.integrate(F_expr, (x, 0, lim)))
        prompt = (
            f"<DERIVE> Family: work_energy. Given force F({x_nm}) = {F_expr}, "
            f"derive the work W done from {x_nm} = 0 to {x_nm} = {lim_nm}. </DERIVE>"
        )
        return {"family": fam, "split_mode": "gencopy_factored", "prompt": prompt, "final_expr": str(W_ans), "symbols": [x_nm, c1_nm, c2_nm, c3_nm, lim_nm]}

    if fam == "euler_lagrange":
        # ood_combos has: q^2+q^4, q+q^3, q^2 - c/q.
        # We use strictly disjoint 3-term potentials: q^3+q^4, q+q^4, q - c/q, q^3 - c/q, q^2+q^3, c+q+q^2!
        q_nm, v_nm, a_nm = [("x", "xdot", "xdd"), ("q", "qdot", "qdd"), ("r", "v", "a"), ("z", "v", "a")][int(rng.integers(0, 4))]
        m_nm = str(rng.choice(TRAIN_MASS))
        c1_nm, c2_nm, c3_nm = [str(z) for z in rng.choice(TRAIN_COEFF, size=3, replace=False)]
        q, m, v, a, c1, c2, c3 = sp.symbols(f"{q_nm} {m_nm} {v_nm} {a_nm} {c1_nm} {c2_nm} {c3_nm}", positive=True, real=True)
        T_expr = sp.Rational(int(rng.choice([1, 2])), 2) * m * v**2
        kind = int(rng.integers(0, 6))
        if kind == 0:
            V_expr = sp.Rational(n1, 3) * c1 * q**3 + sp.Rational(n2, 4) * c2 * q**4
        elif kind == 1:
            V_expr = n1 * c1 * q + sp.Rational(n2, 4) * c2 * q**4
        elif kind == 2:
            V_expr = n1 * c1 * q - n2 * c2 / q
        elif kind == 3:
            V_expr = sp.Rational(n1, 3) * c1 * q**3 - n2 * c2 / q
        elif kind == 4:
            V_expr = sp.Rational(n1, 2) * c1 * q**2 + sp.Rational(n2, 3) * c2 * q**3
        else:
            V_expr = n1 * c1 + n2 * c2 * q + sp.Rational(n3, 2) * c3 * q**2
        L_expr = sp.simplify(T_expr - V_expr)
        el_lhs = sp.simplify(sp.diff(L_expr, v, 2) * a - sp.diff(L_expr, q))
        prompt = (
            f"<DERIVE> Family: euler_lagrange. Given Lagrangian L = {L_expr} with coordinate {q_nm}, "
            f"velocity {v_nm}, and acceleration {a_nm}, derive the Euler-Lagrange LHS d/dt(dL/d{v_nm}) - dL/d{q_nm}. </DERIVE>"
        )
        return {"family": fam, "split_mode": "gencopy_factored", "prompt": prompt, "final_expr": str(el_lhs), "symbols": [q_nm, m_nm, v_nm, a_nm, c1_nm, c2_nm, c3_nm]}

    if fam == "energy_conserv":
        # ood_combos has: -c1*m/r = E, = c1*m*r + c2*r^2/2, = c1*r^4/2.
        # We cover general combined rationals `m*(...)/(2*r^k) = E`, factored `r*(...)`, `r^2*(...)`, powers r^3/r^5!
        m_nm = str(rng.choice(TRAIN_MASS))
        v_nm = str(rng.choice(["v", "v_e"]))
        r_nm = str(rng.choice(["R", "h", "x"]))
        c1_nm, c2_nm = [str(z) for z in rng.choice(TRAIN_COEFF, size=2, replace=False)]
        E_nm = str(rng.choice(["E", "U0"]))
        m, v, r, c1, c2, E = sp.symbols(f"{m_nm} {v_nm} {r_nm} {c1_nm} {c2_nm} {E_nm}", positive=True, real=True)
        kind = int(rng.integers(0, 7))
        if kind == 0:
            # Combined rational LHS = non-zero E (1/r^2, NOT 1/r!)
            eq_lhs = sp.simplify(sp.Rational(1, 2) * m * v**2 - n1 * c1 * m / r**2)
            eq_rhs = sp.simplify(E if n2 == 1 else n2 * E)
        elif kind == 1:
            # Factored linear LHS = non-zero E (`m*(-2*n1*c1*r + v**2)/2 = E`)
            eq_lhs = sp.simplify(sp.Rational(1, 2) * m * v**2 - n1 * c1 * m * r)
            eq_rhs = sp.simplify(E if n2 == 1 else n2 * E)
        elif kind == 2:
            # Two-sided quadratic + non-zero E
            eq_lhs = sp.simplify(sp.Rational(1, 2) * m * v**2 - sp.Rational(n1, 2) * c1 * r**2)
            eq_rhs = sp.simplify(E if n2 == 1 else n2 * E)
        elif kind == 3:
            # Factored `r*(...)` 2-term RHS (linear + cubic, NOT linear + quadratic!)
            eq_lhs = sp.Rational(1, 2) * m * v**2
            eq_rhs = sp.simplify(n1 * c1 * m * r + sp.Rational(n2, 3) * c2 * r**3)
        elif kind == 4:
            # Factored `r**2*(...)` 2-term RHS (quadratic + cubic!)
            eq_lhs = sp.Rational(1, 2) * m * v**2
            eq_rhs = sp.simplify(sp.Rational(n1, 2) * c1 * r**2 + sp.Rational(n2, 2) * c2 * r**3)
        elif kind == 5:
            # Pure cubic potential RHS (`r**3`, NOT `r**4`!)
            eq_lhs = sp.Rational(1, 2) * m * v**2
            eq_rhs = sp.simplify(sp.Rational(n1, 2) * c1 * r**3)
        else:
            # Pure quintic potential RHS (`r**5`, NOT `r**4`!)
            eq_lhs = sp.Rational(1, 2) * m * v**2
            eq_rhs = sp.simplify(sp.Rational(n1, 2) * c1 * r**5)
        v2_expr = sp.cancel(2 * (eq_rhs - (eq_lhs - sp.Rational(1, 2) * m * v**2)) / m)
        v_ans = sp.simplify(sp.sqrt(v2_expr))
        prompt = (
            f"<DERIVE> Family: energy_conserv. From energy conservation {eq_lhs} = {eq_rhs}, "
            f"solve for the positive speed {v_nm}. </DERIVE>"
        )
        return {"family": fam, "split_mode": "gencopy_factored", "prompt": prompt, "final_expr": str(v_ans), "symbols": [m_nm, v_nm, r_nm, c1_nm, c2_nm, E_nm]}

    # cross_llg: 3-term mixed-sign chains STRICTLY disjoint from ood_combos's 3 templates!
    s_nm, h_nm = TRAIN_VECS[int(rng.integers(0, len(TRAIN_VECS)))]
    c1_nm, c2_nm, c3_nm = [str(z) for z in rng.choice(TRAIN_COEFF, size=3, replace=False)]
    c1, c2, c3, S2, sdotH = sp.symbols(f"{c1_nm} {c2_nm} {c3_nm} S2 sdotH", real=True)
    kind = int(rng.integers(0, 6))
    if kind == 0:
        rhs_txt = f"{n1}*{c1_nm}*({s_nm} x {h_nm}) + {n2}*{c2_nm}*({s_nm} x ({s_nm} x {h_nm})) + {n3}*{c3_nm}*{s_nm}"
        ans_expr = n3 * c3 * S2
    elif kind == 1:
        rhs_txt = f"-{n1}*{c1_nm}*({h_nm} x {s_nm}) - {n2}*{c2_nm}*({s_nm} x ({s_nm} x {h_nm})) + {n3}*{c3_nm}*{h_nm}"
        ans_expr = n3 * c3 * sdotH
    elif kind == 2:
        rhs_txt = f"-{n1}*{c1_nm}*({s_nm} x {h_nm}) + {n2}*{c2_nm}*{s_nm} + {n3}*{c3_nm}*{h_nm}"
        ans_expr = n2 * c2 * S2 + n3 * c3 * sdotH
    elif kind == 3:
        rhs_txt = f"{n1}*{c1_nm}*({s_nm} x ({s_nm} x {h_nm})) - {n2}*{c2_nm}*{h_nm} + {n3}*{c3_nm}*{s_nm}"
        ans_expr = n3 * c3 * S2 - n2 * c2 * sdotH
    elif kind == 4:
        rhs_txt = f"{n1}*{c1_nm}*({s_nm} x {h_nm}) + {n2}*{c2_nm}*({s_nm} x ({s_nm} x {h_nm})) - {n3}*{c3_nm}*({h_nm} x {s_nm})"
        ans_expr = sp.Integer(0)
    else:
        rhs_txt = f"{n1}*{c1_nm}*({h_nm} x {s_nm}) + {n2}*{c2_nm}*({s_nm} x {h_nm}) + {n3}*{c3_nm}*({s_nm} x ({s_nm} x {h_nm}))"
        ans_expr = sp.Integer(0)
    prompt = (
        f"<DERIVE> Family: cross_llg. Given 3D vectors {s_nm}, {h_nm} (write S2 for |{s_nm}|^2 and sdotH for {s_nm}.{h_nm}), "
        f"compute the dot product {s_nm} . ({rhs_txt}). </DERIVE>"
    )
    return {"family": fam, "split_mode": "gencopy_factored", "prompt": prompt, "final_expr": str(sp.simplify(ans_expr)), "symbols": [s_nm, h_nm, c1_nm, c2_nm, c3_nm, "S2", "sdotH"]}


def load_or_build_exp37c_datasets(
    cache_root: str,
    raw_tok: Tokenizer,
    seed: int = 3730,
    n_gencopy: int = 3000,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build or load persistent cached datasets:
      - `ds_120`: Exact unmodified `Exp 35` (`4,000` train + `120` id_val / `120` ood_symbols / `120` ood_combos, seed 3500)
      - `ds_600`: Upgraded large-N eval (`200` id_val / **`600` ood_symbols** / **`600` ood_combos**, seed 37000)
      - `train_rows`: `4,000` standard `Exp 35` train + `3,000` factored `gencopy` rows (`7,000` total)
      - Programmatically asserts **`0` raw prompt overlap** AND **`0` alpha-normalized prompt overlap** vs ALL `ood_combos`!
    """
    os.makedirs(cache_root, exist_ok=True)
    ds_120 = load_or_build_exp35_cached(os.path.join(cache_root, "exp35_dataset_4000.json"))

    ds600_path = os.path.join(cache_root, "exp35_eval_n600_s37000.json")
    if os.path.exists(ds600_path):
        with open(ds600_path, "r", encoding="utf-8") as f:
            ds_600 = json.load(f)
    else:
        raw600 = build_exp35_dataset(n_train=40, n_id_val=200, n_ood_sym=600, n_ood_combo=600, seed=37000)
        ds_600 = {
            k: [{fk: ([str(x) for x in fv] if fk == "symbols" else fv) for fk, fv in r.items()} for r in rows]
            for k, rows in raw600.items()
            if k != "train"
        }
        with open(ds600_path, "w", encoding="utf-8") as f:
            json.dump(ds_600, f)

    # Filter out any accidental raw prompt collision between ds_120["train"] and ds_600["id_val"]
    std_train = list(ds_120["train"])
    eval_prompts: Set[str] = set()
    for d_s in (ds_120, ds_600):
        for k in ("id_val", "ood_symbols", "ood_combos"):
            for r in d_s[k]:
                eval_prompts.add(r["prompt"])
    std_train = [r for r in std_train if r["prompt"] not in eval_prompts]

    # Collect alpha-normalized signatures of ALL ood_combos prompts (both n=120 and n=600!)
    def _alpha_sig(prompt: str) -> Tuple[int, ...]:
        s2k: Dict[str, int] = {}; k2s: Dict[int, str] = {}
        return tuple(encode_alpha_segment(prompt, raw_tok, s2k, k2s, detect_bound_math_names(prompt)))

    combo_alpha_sigs: Set[Tuple[int, ...]] = set()
    for d_s in (ds_120, ds_600):
        for r in d_s["ood_combos"]:
            combo_alpha_sigs.add(_alpha_sig(r["prompt"]))

    gencopy_path = os.path.join(cache_root, f"exp37c_factored_gencopy_{n_gencopy}_s{seed}.json")
    if os.path.exists(gencopy_path):
        with open(gencopy_path, "r", encoding="utf-8") as f:
            gencopy_rows = json.load(f)
    else:
        rng = np.random.default_rng(seed)
        fams = ("work_energy", "euler_lagrange", "energy_conserv", "cross_llg")
        seen_p = {r["prompt"] for r in std_train} | eval_prompts
        gencopy_rows = []
        tries = 0
        while len(gencopy_rows) < n_gencopy and tries < n_gencopy * 15:
            tries += 1
            fam = fams[len(gencopy_rows) % 4]
            row = generate_factored_gencopy_row(rng, fam)
            if row["prompt"] in seen_p:
                continue
            if _alpha_sig(row["prompt"]) in combo_alpha_sigs:
                continue
            seen_p.add(row["prompt"])
            gencopy_rows.append(row)
        assert len(gencopy_rows) == n_gencopy, f"Only generated {len(gencopy_rows)}/{n_gencopy} gencopy rows"
        with open(gencopy_path, "w", encoding="utf-8") as f:
            json.dump(gencopy_rows, f)

    train_rows = std_train + gencopy_rows

    # STRICT programmatic leakage assertions (raw prompt + alpha-normalized ood_combos!)
    tr_p_set = {r["prompt"] for r in train_rows}
    raw_ov = len(tr_p_set & eval_prompts)
    tr_alpha_sigs = {_alpha_sig(r["prompt"]) for r in train_rows}
    combo_alpha_ov = len(tr_alpha_sigs & combo_alpha_sigs)
    assert raw_ov == 0, f"Raw prompt leakage: {raw_ov}"
    assert combo_alpha_ov == 0, f"Alpha-normalized OOD-Combos leakage: {combo_alpha_ov}"

    # Verify 100% CAS exactness on 120 sampled factored gencopy rows
    cas_ok = 0
    for r in gencopy_rows[:120]:
        tgt = build_general_sympy_tool_target(r)
        ev = execute_sympy_cas_call(tgt["call_str"], timeout_s=1.0)
        if ev["ok"] and grade_derivation_sympy(f"<FINAL> {ev['result']} </FINAL>", r["final_expr"], r["symbols"])["ok"]:
            cas_ok += 1
    assert cas_ok == 120, f"Factored gencopy CAS failed: {cas_ok}/120"

    audit = {
        "n_std_train": len(std_train),
        "n_gencopy_factored": len(gencopy_rows),
        "total_train_rows": len(train_rows),
        "eval_n600_counts": {k: len(v) for k, v in ds_600.items()},
        "raw_eval_prompt_overlap": raw_ov,
        "alpha_ood_combos_overlap": combo_alpha_ov,
        "gencopy_cas_exact_check": f"{cas_ok}/120",
    }
    return ds_120, ds_600, train_rows, audit


def encode_alpha_training_rows(
    rows: List[Dict[str, Any]],
    raw_tok: Tokenizer,
    max_len: int = 320,
) -> List[Tuple[List[int], List[int]]]:
    """Pre-encode all training rows in canonical `<ID_0>..<ID_5>` order (on-the-fly random permutation in `{0..31}`
    happens inside each training batch for anti-memorization across ALL 32 alpha slots!).
    """
    encoded: List[Tuple[List[int], List[int]]] = []
    for r in rows:
        tgt = build_general_sympy_tool_target(r)
        s2k: Dict[str, int] = {}
        k2s: Dict[int, str] = {}
        bn = detect_bound_math_names(r["prompt"])
        full_ids: List[int] = []
        sol_mask: List[int] = []
        for txt, sm in (
            (r["prompt"], 0),
            (tgt["prefix_solution"], 1),
            (tgt["res_block"], 0),
            (tgt["suffix_solution"], 1),
        ):
            ids = encode_alpha_segment(txt, raw_tok, s2k, k2s, bn)
            full_ids.extend(ids)
            sol_mask.extend([sm] * len(ids))
        full_ids = full_ids[:max_len]
        sol_mask = sol_mask[:max_len]
        if sum(sol_mask[1:]) > 0:
            encoded.append((full_ids, sol_mask))
    return encoded


def permute_alpha_sequence_onthefly(seq: List[int], rng: np.random.Generator) -> List[int]:
    """Randomly permute `<ID_k>` slots into `{0..31}` on the fly so the model NEVER memorizes slot indices!"""
    perm = rng.permutation(N_ALPHA_SLOTS)
    out = []
    for tid in seq:
        k = ALPHA_ID_TO_SLOT.get(tid, -1)
        out.append(ALPHA_EVENT_TOKEN_IDS[int(perm[k])] if k >= 0 else tid)
    return out


# =============================================================================
# 4. Fast Batched Live Alpha-Event Closed-Loop Evaluator (`Pure Neural` & `Direct-Commit`!)
# =============================================================================

@torch.no_grad()
def _generate_alpha_batch(
    model: nn.Module,
    seqs: List[List[int]],
    allow_write_masks: Optional[List[List[float]]],
    tok: CleanRoomTokenizerAdapter,
    slot2syms: List[Dict[int, str]],
    device: torch.device,
    stop_substrs: Tuple[str, ...],
    id_pad: int,
    id_end: int,
    max_new: int,
    rand_eval_codes: bool = False,
) -> Tuple[List[List[int]], List[float]]:
    """Fast batched greedy generation for Arm 1 (`M3c-E`) and Arm 2 (`O1RoleCenteredAlphaB`).
    Groups equal-or-close lengths and tracks Arm 2's prompt pairwise role cosine on step 0!
    """
    n = len(seqs)
    gen_only: List[List[int]] = [[] for _ in range(n)]
    done = [False] * n
    role_cos_vals: List[float] = []
    is_b = isinstance(model, O1RoleCenteredAlphaB)

    for step_i in range(max_new):
        act = [i for i, d in enumerate(done) if not d]
        if not act:
            break
        ml = max(len(seqs[i]) for i in act)
        x_np = np.full((len(act), ml), id_pad, dtype=np.int64)
        aw_np = np.zeros((len(act), ml), dtype=np.float32) if (is_b and allow_write_masks is not None) else None
        lens = []
        for ri, idx in enumerate(act):
            L = len(seqs[idx])
            x_np[ri, :L] = seqs[idx]
            lens.append(L - 1)
            if aw_np is not None:
                aw_i = allow_write_masks[idx]
                aw_np[ri, : len(aw_i)] = aw_i
        xb = torch.from_numpy(x_np).to(device)
        aw_t = torch.from_numpy(aw_np).to(device) if aw_np is not None else None

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_b:
                out = model(
                    xb, K_top=1, allow_write_mask=aw_t,
                    rand_eval_codes=rand_eval_codes,
                    return_role_stats=(step_i == 0),
                )
                if step_i == 0:
                    role_cos_vals.append(float(out["role_cos_mean"]))
                lg = out["logits"]
            else:
                lg = model(xb, K_top=1)["logits"]

        nts = lg[torch.arange(len(act), device=device), torch.tensor(lens, device=device)].argmax(dim=-1).cpu().tolist()
        for ri, idx in enumerate(act):
            nt = int(nts[ri])
            seqs[idx].append(nt)
            gen_only[idx].append(nt)
            if nt == id_end:
                done[idx] = True
            elif stop_substrs and len(gen_only[idx]) >= 5:
                tail_txt = decode_alpha_ids(gen_only[idx][-14:], tok, slot2syms[idx])
                for ss in stop_substrs:
                    if ss in tail_txt:
                        done[idx] = True
                        break
    return gen_only, role_cos_vals


@torch.no_grad()
def evaluate_alpha_split(
    model: nn.Module,
    rows: List[Dict[str, Any]],
    raw_tok: Tokenizer,
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    batch_size: int = 64,
    max_new_pre: int = 128,
    max_new_post: int = 80,
    track_ood_breakdowns: bool = False,
    rand_eval_codes: bool = False,
) -> Dict[str, Any]:
    """Full live closed-loop Alpha-Event `<CALL_SYMPY>` evaluation:
      1. Prompt -> deterministic canonical Alpha-Event encoding (`<ID_0>, <ID_1>, ...`) + external detokenizer table `slot2sym`
      2. Model generates `<STEP>...</STEP><CALL_SYMPY>...</CALL_SYMPY>` in Alpha-Event space
      3. External detokenizer restores exact spellings -> AST-sandboxed SymPy executes general CAS call!
      4. `<RES_SYMPY> {result} </RES_SYMPY>` re-encoded via same `sym2slot` -> model generates `<FINAL>...</FINAL><END>`
      5. Reports BOTH Pure Neural `<FINAL>` E2E (`sympy_acc`) AND Direct-Commit Sandbox E2E (`direct_commit_e2e_acc`)!
    """
    model.eval()
    id_pad = tok.token_to_id("<|pad|>")
    id_end = tok.token_to_id("<END>")

    raw_outputs: List[str] = [""] * len(rows)
    call_records: List[Dict[str, Any]] = [{} for _ in range(len(rows))]
    all_role_cos: List[float] = []

    # Sort indices by encoded prompt length so batching has minimal padding overhead!
    enc_prompts: List[Tuple[List[int], Dict[str, int], Dict[int, str], Set[str]]] = []
    for r in rows:
        s2k: Dict[str, int] = {}; k2s: Dict[int, str] = {}
        bn = detect_bound_math_names(r["prompt"])
        p_ids = encode_alpha_segment(r["prompt"], raw_tok, s2k, k2s, bn)
        enc_prompts.append((p_ids, s2k, k2s, bn))

    order = sorted(range(len(rows)), key=lambda i: len(enc_prompts[i][0]))
    for st in range(0, len(order), batch_size):
        b_idxs = order[st : st + batch_size]
        seqs1 = [list(enc_prompts[i][0]) for i in b_idxs]
        aw1 = [[1.0] * len(s) for s in seqs1]
        k2s_list = [enc_prompts[i][2] for i in b_idxs]

        gen1, rc1 = _generate_alpha_batch(
            model, seqs1, aw1, tok, k2s_list, device, ("</CALL_SYMPY>",), id_pad, id_end,
            max_new=max_new_pre, rand_eval_codes=rand_eval_codes,
        )
        all_role_cos.extend(rc1)

        p2_orig_idxs: List[int] = []
        p2_seqs: List[List[int]] = []
        p2_aws: List[List[float]] = []
        p2_k2s: List[Dict[int, str]] = []
        p2_pre_txt: List[str] = []
        p2_res_txt: List[str] = []

        for bi, orig_i in enumerate(b_idxs):
            r = rows[orig_i]
            p_ids, s2k, k2s, bn = enc_prompts[orig_i]
            t1 = decode_alpha_ids(gen1[bi], tok, k2s)
            m_call = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", t1, flags=re.DOTALL)
            gt_tgt = build_general_sympy_tool_target(r)
            if m_call:
                c_str = m_call.group(1).strip()
                chk = check_call_arg_binding_exact(c_str, gt_tgt["call_str"], r["symbols"])
                res_block = f"<RES_SYMPY> {chk['result']} </RES_SYMPY>"
                call_records[orig_i] = {
                    "has_call_tag": True,
                    "pred_call": c_str,
                    "gt_call": gt_tgt["call_str"],
                    **chk,
                }
                cut_pos = t1.find("</CALL_SYMPY>") + len("</CALL_SYMPY>")
                clean_pre = t1[:cut_pos]
                # Re-encode clean_pre + res_block using EXACT same sym2slot/slot2sym mapping!
                s2k_copy = dict(s2k); k2s_copy = dict(k2s)
                c_ids = encode_alpha_segment(clean_pre, raw_tok, s2k_copy, k2s_copy, bn)
                r_ids = encode_alpha_segment(res_block, raw_tok, s2k_copy, k2s_copy, bn)
                p2_orig_idxs.append(orig_i)
                p2_seqs.append(list(p_ids) + c_ids + r_ids)
                p2_aws.append([1.0] * len(p_ids) + [0.0] * len(c_ids) + [1.0] * len(r_ids))
                p2_k2s.append(k2s_copy)
                p2_pre_txt.append(clean_pre)
                p2_res_txt.append(res_block)
            else:
                call_records[orig_i] = {
                    "has_call_tag": False,
                    "pred_call": "",
                    "gt_call": gt_tgt["call_str"],
                    "arg_bind_ok": False,
                    "syms_present_ok": False,
                    "exec_ok": False,
                    "result": "",
                    "error": "no_call_tag",
                }
                raw_outputs[orig_i] = t1

        if p2_orig_idxs:
            gen2, _ = _generate_alpha_batch(
                model, p2_seqs, p2_aws, tok, p2_k2s, device, (), id_pad, id_end,
                max_new=max_new_post, rand_eval_codes=rand_eval_codes,
            )
            for ki, orig_i in enumerate(p2_orig_idxs):
                t2 = decode_alpha_ids(gen2[ki], tok, p2_k2s[ki])
                raw_outputs[orig_i] = p2_pre_txt[ki] + p2_res_txt[ki] + t2

    # Grade all rows with exact unmodified SymPy equivalence
    n_ok = n_dc_ok = n_parsed = 0
    fam_ok: Dict[str, int] = {}; fam_dc_ok: Dict[str, int] = {}; fam_tot: Dict[str, int] = {}
    ok_samples: List[Dict[str, Any]] = []
    fail_samples: List[Dict[str, Any]] = []
    sub_stats = {
        "1tok": {"n": 0, "ok": 0, "dc_ok": 0, "arg_ok": 0},
        "multitok": {"n": 0, "ok": 0, "dc_ok": 0, "arg_ok": 0},
        "non_zero": {"n": 0, "ok": 0, "dc_ok": 0, "arg_ok": 0},
        "zero_ans": {"n": 0, "ok": 0, "dc_ok": 0, "arg_ok": 0},
    }
    n_call_tag = n_exec_ok = n_syms_ok = n_arg_ok = 0

    for i, r in enumerate(rows):
        raw = raw_outputs[i]
        gr = grade_derivation_sympy(raw, r["final_expr"], r["symbols"])
        cr = call_records[i]
        dc_ok_i = False
        if cr.get("exec_ok", False) and cr.get("result", ""):
            gr_dc = grade_derivation_sympy(f"<FINAL> {cr['result']} </FINAL>", r["final_expr"], r["symbols"])
            dc_ok_i = bool(gr_dc["ok"])

        fam = r["family"]
        fam_tot[fam] = fam_tot.get(fam, 0) + 1
        if gr["ok"]:
            n_ok += 1; fam_ok[fam] = fam_ok.get(fam, 0) + 1
        if dc_ok_i:
            n_dc_ok += 1; fam_dc_ok[fam] = fam_dc_ok.get(fam, 0) + 1
        if gr["parsed"]:
            n_parsed += 1

        arg_ok_i = bool(cr.get("arg_bind_ok", False))
        n_call_tag += int(bool(cr.get("has_call_tag", False)))
        n_exec_ok += int(bool(cr.get("exec_ok", False)))
        n_syms_ok += int(bool(cr.get("syms_present_ok", False)))
        n_arg_ok += int(arg_ok_i)

        if track_ood_breakdowns:
            is_m, _ = _row_is_multitoken_ood(r, tok)
            k_tok = "multitok" if is_m else "1tok"
            sub_stats[k_tok]["n"] += 1
            sub_stats[k_tok]["ok"] += int(gr["ok"])
            sub_stats[k_tok]["dc_ok"] += int(dc_ok_i)
            sub_stats[k_tok]["arg_ok"] += int(arg_ok_i)

            k_nz = "zero_ans" if str(r["final_expr"]).strip() == "0" else "non_zero"
            sub_stats[k_nz]["n"] += 1
            sub_stats[k_nz]["ok"] += int(gr["ok"])
            sub_stats[k_nz]["dc_ok"] += int(dc_ok_i)
            sub_stats[k_nz]["arg_ok"] += int(arg_ok_i)

        rec_s = {
            "family": fam,
            "prompt": r["prompt"],
            "expected": r["final_expr"],
            "pred": gr["pred_str"],
            "reason": gr["reason"],
            "pred_call": cr.get("pred_call", ""),
            "gt_call": cr.get("gt_call", ""),
            "arg_bind_ok": arg_ok_i,
            "exec_ok": bool(cr.get("exec_ok", False)),
            "sandbox_result": cr.get("result", ""),
            "direct_commit_ok": dc_ok_i,
            "raw_gen": raw,
        }
        if gr["ok"] and len(ok_samples) < 4:
            ok_samples.append(rec_s)
        elif (not gr["ok"]) and len(fail_samples) < 10:
            fail_samples.append(rec_s)

    n = max(1, len(rows))
    out: Dict[str, Any] = {
        "n": len(rows),
        "sympy_acc": round(100.0 * n_ok / n, 1),
        "direct_commit_e2e_acc": round(100.0 * n_dc_ok / n, 1),
        "parse_rate": round(100.0 * n_parsed / n, 1),
        "by_family_pct": {f: round(100.0 * fam_ok.get(f, 0) / max(1, fam_tot[f]), 1) for f in fam_tot},
        "by_family_direct_commit_pct": {f: round(100.0 * fam_dc_ok.get(f, 0) / max(1, fam_tot[f]), 1) for f in fam_tot},
        "tool_metrics": {
            "call_tag_rate_pct": round(100.0 * n_call_tag / n, 1),
            "sandbox_exec_ok_pct": round(100.0 * n_exec_ok / n, 1),
            "syms_present_ok_pct": round(100.0 * n_syms_ok / n, 1),
            "arg_bind_exact_pct": round(100.0 * n_arg_ok / n, 1),
        },
        "mean_pairwise_role_cos": round(float(np.mean(all_role_cos)), 4) if all_role_cos else None,
        "samples_ok": ok_samples,
        "samples_fail": fail_samples,
    }
    if track_ood_breakdowns:
        out["breakdowns"] = {
            k: {
                "n": v["n"],
                "sympy_acc": round(100.0 * v["ok"] / max(1, v["n"]), 1),
                "direct_commit_e2e_acc": round(100.0 * v["dc_ok"] / max(1, v["n"]), 1),
                "arg_bind_exact_pct": round(100.0 * v["arg_ok"] / max(1, v["n"]), 1),
            }
            for k, v in sub_stats.items()
        }
    return out


@torch.no_grad()
def evaluate_renaming_alpha(
    model: nn.Module,
    ood_rows: List[Dict[str, Any]],
    raw_tok: Tokenizer,
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    n_pairs: int = 200,
    rand_eval_codes: bool = False,
) -> Dict[str, Any]:
    """Live end-to-end `200`-pair bijective renaming equivariance `f(pi(x)) == pi(f(x))`!"""
    pairs = _build_renamed_ood_pairs(ood_rows, n_pairs=n_pairs)
    rows_a = [p[0] for p in pairs]
    rows_b = [p[1] for p in pairs]

    def _run_side(rows: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
        id_pad = tok.token_to_id("<|pad|>")
        id_end = tok.token_to_id("<END>")
        outs_n = [""] * len(rows)
        outs_dc = [""] * len(rows)
        enc = []
        for r in rows:
            s2k: Dict[str, int] = {}; k2s: Dict[int, str] = {}
            bn = detect_bound_math_names(r["prompt"])
            enc.append((encode_alpha_segment(r["prompt"], raw_tok, s2k, k2s, bn), s2k, k2s, bn))
        order = sorted(range(len(rows)), key=lambda i: len(enc[i][0]))
        for st in range(0, len(order), 64):
            b_idxs = order[st : st + 64]
            seqs1 = [list(enc[i][0]) for i in b_idxs]
            aw1 = [[1.0] * len(s) for s in seqs1]
            k2s_l = [enc[i][2] for i in b_idxs]
            gen1, _ = _generate_alpha_batch(
                model, seqs1, aw1, tok, k2s_l, device, ("</CALL_SYMPY>",), id_pad, id_end,
                max_new=128, rand_eval_codes=rand_eval_codes,
            )
            p2_o, p2_s, p2_a, p2_k, p2_pre, p2_res = [], [], [], [], [], []
            for bi, oi in enumerate(b_idxs):
                p_ids, s2k, k2s, bn = enc[oi]
                t1 = decode_alpha_ids(gen1[bi], tok, k2s)
                m = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", t1, flags=re.DOTALL)
                if m:
                    ev = execute_sympy_cas_call(m.group(1).strip(), timeout_s=1.0)
                    if ev["ok"]:
                        outs_dc[oi] = f"<FINAL> {ev['result']} </FINAL>"
                    rb = f"<RES_SYMPY> {ev['result']} </RES_SYMPY>"
                    cut = t1.find("</CALL_SYMPY>") + len("</CALL_SYMPY>")
                    cp = t1[:cut]
                    s2k_c = dict(s2k); k2s_c = dict(k2s)
                    c_ids = encode_alpha_segment(cp, raw_tok, s2k_c, k2s_c, bn)
                    r_ids = encode_alpha_segment(rb, raw_tok, s2k_c, k2s_c, bn)
                    p2_o.append(oi); p2_s.append(list(p_ids) + c_ids + r_ids)
                    p2_a.append([1.0] * len(p_ids) + [0.0] * len(c_ids) + [1.0] * len(r_ids))
                    p2_k.append(k2s_c); p2_pre.append(cp); p2_res.append(rb)
                else:
                    outs_n[oi] = t1
            if p2_o:
                gen2, _ = _generate_alpha_batch(
                    model, p2_s, p2_a, tok, p2_k, device, (), id_pad, id_end,
                    max_new=80, rand_eval_codes=rand_eval_codes,
                )
                for ki, oi in enumerate(p2_o):
                    outs_n[oi] = p2_pre[ki] + p2_res[ki] + decode_alpha_ids(gen2[ki], tok, p2_k[ki])
        return outs_n, outs_dc

    def _score(pa: List[str], pb: List[str]) -> Dict[str, float]:
        eq_ok = both_ok = n_pb = 0
        for (ra, rb, pi_map), ga, gb in zip(pairs, pa, pb):
            gra = grade_derivation_sympy(ga, ra["final_expr"], ra["symbols"])
            grb = grade_derivation_sympy(gb, rb["final_expr"], rb["symbols"])
            if gra["ok"] and grb["ok"]:
                both_ok += 1
            if gra["parsed"] and grb["parsed"] and gra["pred_str"] and grb["pred_str"]:
                n_pb += 1
                try:
                    all_syms = set(ra["symbols"]) | set(rb["symbols"]) | {"S2", "sdotH"}
                    loc = {s: sp.Symbol(s, positive=True, real=True) for s in all_syms}
                    loc["sqrt"] = sp.sqrt
                    ea = sp.sympify(gra["pred_str"].replace("^", "**"), locals=loc)
                    eb = sp.sympify(grb["pred_str"].replace("^", "**"), locals=loc)
                    sub_d = {loc[k]: loc[v] for k, v in pi_map.items() if k in loc and v in loc}
                    ea_pi = ea.xreplace(sub_d)
                    ok_eq = bool(sp.simplify(sp.expand(ea_pi - eb)) == 0)
                    if not ok_eq and (ea_pi.has(sp.sqrt) or eb.has(sp.sqrt)):
                        ok_eq = bool(sp.simplify(sp.expand(ea_pi**2 - eb**2)) == 0)
                    if ok_eq:
                        eq_ok += 1
                except Exception:
                    pass
            elif (not gra["parsed"]) and (not grb["parsed"]) and ga == gb:
                # Exact bit-identical failure is also equivariant, though we only credit parsed equivariance cleanly
                pass
        n_tot = max(1, len(pairs))
        return {
            "parsed_both_pct": round(100.0 * n_pb / n_tot, 1),
            "equivariant_f_pi_eq_pi_f_pct": round(100.0 * eq_ok / n_tot, 1),
            "both_sympy_correct_pct": round(100.0 * both_ok / n_tot, 1),
        }

    model.eval()
    na, da = _run_side(rows_a)
    nb, db = _run_side(rows_b)
    sc_n = _score(na, nb)
    sc_d = _score(da, db)
    return {
        "n_pairs": len(pairs),
        **sc_n,
        "direct_commit_equivariant_pct": sc_d["equivariant_f_pi_eq_pi_f_pct"],
        "direct_commit_both_correct_pct": sc_d["both_sympy_correct_pct"],
    }


# =============================================================================
# 5. Arm Training (`2,000` Steps, Anti-Memorization Random `<ID_k>`, Fixed-Q `SC-049` + `30%` Replay)
# =============================================================================

def train_and_eval_alpha_arm(
    arm_id: str,
    use_role_b: bool,
    base_state: Dict[str, torch.Tensor],
    Q_by_param: Dict[str, torch.Tensor],
    train_enc: List[Tuple[List[int], List[int]]],
    tr_ids: np.ndarray,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    ds_120: Dict[str, List[Dict[str, Any]]],
    ds_600: Dict[str, List[Dict[str, Any]]],
    raw_tok: Tokenizer,
    tok: CleanRoomTokenizerAdapter,
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    steps: int = 2000,
    batch_size: int = 16,
    prose_seq_len: int = 128,
    seed: int = 3730,
    save_ckpt_paths: Optional[List[str]] = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    bb = build_m3ce_model(8192, algo_small=False)
    bb.load_state_dict(base_state, strict=True)
    bb.wy_mode = "seq"
    bb = bb.to(device)
    base_weights = {nm: p.detach().clone().float() for nm, p in bb.named_parameters() if nm in Q_by_param}

    if use_role_b:
        mdl: nn.Module = O1RoleCenteredAlphaB(bb, d_u=64, d_r=64, eval_code_seed=15373).to(device)
    else:
        mdl = bb
    n_p, _ = count_params(mdl)

    opt = V32HybridMuonAdamW(mdl, base_lr=0.005, muon_lr=0.015, wd=0.015)
    opt.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt.muon_params]
    swa = SWAAccumulator()

    sorted_idx = np.argsort([len(x[0]) for x in train_enc])
    buckets = np.array_split(sorted_idx, 4)
    max_prose_s = len(tr_ids) - prose_seq_len - 1

    t0 = time.perf_counter()
    tot_toks = 0
    tool_losses: List[float] = []
    prose_losses: List[float] = []
    role_cos_hist: List[float] = []
    n_prose_steps = 0

    print(
        f"\n--- [{arm_id}] params={n_p/1e6:.3f}M | RoleCentered16KB_B={use_role_b} | "
        f"SC-049={len(Q_by_param)}L (fixed-Q) | prose_replay=30% | steps={steps} ---",
        flush=True,
    )
    mdl.train()
    for step in range(1, steps + 1):
        opt.set_lr_factor(wsd_lr_factor(step - 1, steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
        is_prose = ((step % 10) in (3, 6, 9))

        opt.zero_grad(set_to_none=True)
        if is_prose:
            n_prose_steps += 1
            starts = rng.integers(0, max_prose_s, size=batch_size)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + prose_seq_len].astype(np.int64) for s in starts])).to(device)
            yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + prose_seq_len + 1].astype(np.int64) for s in starts])).to(device)
            tot_toks += batch_size * prose_seq_len
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = mdl(xb, K_top=1)
                ce = F.cross_entropy(out["logits"].float().reshape(-1, 8192), yb.reshape(-1))
                loss = ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            project_bb_deltas_sc049(bb, base_weights, Q_by_param)
            clamp_m3ce_ext_sp(bb, max_ext_sp=1.0)
            prose_losses.append(float(ce.item()))
        else:
            bkt = buckets[int(rng.integers(0, len(buckets)))]
            idxs = bkt[rng.integers(0, len(bkt), size=batch_size)]
            # Anti-memorization: fresh random permutation of `k in {0..31}` per training sequence!
            b_seqs = [permute_alpha_sequence_onthefly(train_enc[int(i)][0], rng) for i in idxs]
            b_msks = [train_enc[int(i)][1] for i in idxs]
            Lmax = max(len(s) for s in b_seqs)

            xb = torch.zeros((batch_size, Lmax - 1), dtype=torch.long, device=device)
            yb = torch.full((batch_size, Lmax - 1), -100, dtype=torch.long, device=device)
            aw_in = torch.zeros((batch_size, Lmax - 1), dtype=torch.float32, device=device)

            for bi, (seq, msk) in enumerate(zip(b_seqs, b_msks)):
                L = len(seq) - 1
                xb[bi, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
                tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
                am = torch.tensor(msk[1:], dtype=torch.bool, device=device)
                yb[bi, :L] = torch.where(am, tgt, torch.full_like(tgt, -100))
                aw_in[bi, :L] = 1.0 - torch.tensor(msk[:-1], dtype=torch.float32, device=device)
                tot_toks += L

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_role_b:
                    out = mdl(xb, K_top=1, allow_write_mask=aw_in, return_role_stats=True)
                    ce = F.cross_entropy(out["logits"].float().reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                    loss = ce + 0.05 * out["role_orth_pen"]
                    role_cos_hist.append(float(out["role_cos_mean"]))
                else:
                    out = mdl(xb, K_top=1)
                    ce = F.cross_entropy(out["logits"].float().reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                    loss = ce
            loss.backward()
            project_bb_grads_sc049(bb, Q_by_param)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            project_bb_deltas_sc049(bb, base_weights, Q_by_param)
            clamp_m3ce_ext_sp(bb, max_ext_sp=1.0)
            tool_losses.append(float(ce.item()))

        if step >= int(0.85 * steps) and (step % 10 == 0 or step == steps):
            swa.update(mdl)

        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            el = time.perf_counter() - t0
            t_ce = float(np.mean(tool_losses[-20:])) if tool_losses else 0.0
            p_ce = float(np.mean(prose_losses[-10:])) if prose_losses else 0.0
            ex_s = f" rcos={float(np.mean(role_cos_hist[-20:])):.3f} cg={out.get('copy_gate_mean', 0.0):.2f}" if (use_role_b and role_cos_hist and not is_prose) else ""
            print(
                f"    [{arm_id:28s} step {step:4d}/{steps}] tool_ce={t_ce:.4f} prose_ce={p_ce:.4f}{ex_s} "
                f"tok/s={tot_toks/max(el,1e-3):.0f} ({el:.1f}s)",
                flush=True,
            )

    # Safe SWA apply + re-project SC-049 + re-tie readout + clamp ext_sp
    if swa.n > 0:
        with torch.no_grad():
            for nm, p in mdl.named_parameters():
                if nm in swa.acc:
                    p.data.copy_((swa.acc[nm] / float(swa.n)).to(device=p.device, dtype=p.dtype))
        project_bb_deltas_sc049(bb, base_weights, Q_by_param)
    clamp_m3ce_ext_sp(bb, max_ext_sp=1.0)
    sc049_max_drift = measure_sc049_max_drift(bb, base_weights, Q_by_param)
    train_wall = round(time.perf_counter() - t0, 1)

    if save_ckpt_paths:
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in mdl.state_dict().items()},
            "params": int(n_p),
            "arm_id": arm_id,
            "seed": seed,
            "alpha_event_token_ids": list(ALPHA_EVENT_TOKEN_IDS),
            "sc049_max_drift": sc049_max_drift,
        }
        for cp in save_ckpt_paths:
            os.makedirs(os.path.dirname(os.path.abspath(cp)), exist_ok=True)
            torch.save(payload, cp)
            print(f"  [Saved untracked checkpoint -> {cp}]", flush=True)

    # Full Statistical Eval: BOTH upgraded n=200/600/600 (+ 200-pair rename) AND original Exp 35 n=120 slice!
    mdl.eval()
    t_ev = time.perf_counter()
    ev600_id = evaluate_alpha_split(mdl, ds_600["id_val"], raw_tok, tok, device, batch_size=64, track_ood_breakdowns=False)
    ev600_ood_sym = evaluate_alpha_split(mdl, ds_600["ood_symbols"], raw_tok, tok, device, batch_size=64, track_ood_breakdowns=True)
    ev600_ood_cmb = evaluate_alpha_split(mdl, ds_600["ood_combos"], raw_tok, tok, device, batch_size=64, track_ood_breakdowns=False)
    ev200_rename = evaluate_renaming_alpha(mdl, ds_600["ood_symbols"], raw_tok, tok, device, n_pairs=200, rand_eval_codes=False)
    ev64_rename_randU = (
        evaluate_renaming_alpha(mdl, ds_600["ood_symbols"], raw_tok, tok, device, n_pairs=64, rand_eval_codes=True)
        if use_role_b
        else None
    )

    # Exact original Exp 35 n=120 slice (apples-to-apples vs 8ebb8a0!)
    ev120_id = evaluate_alpha_split(mdl, ds_120["id_val"], raw_tok, tok, device, batch_size=64, track_ood_breakdowns=False)
    ev120_ood_sym = evaluate_alpha_split(mdl, ds_120["ood_symbols"], raw_tok, tok, device, batch_size=64, track_ood_breakdowns=True)
    ev120_ood_cmb = evaluate_alpha_split(mdl, ds_120["ood_combos"], raw_tok, tok, device, batch_size=64, track_ood_breakdowns=False)

    wikir6_after = eval_wikir6_bpb(mdl, tok_pure, device, T_seq=256)
    dom3_after = eval_3domain_bf16_and_d4(mdl, use_role_b, val_sets, device)
    eval_wall = round(time.perf_counter() - t_ev, 1)

    bd = ev600_ood_sym["breakdowns"]
    tm_o = ev600_ood_sym["tool_metrics"]
    tm_c = ev600_ood_cmb["tool_metrics"]
    rc_s = f" | role_cos={ev600_ood_sym['mean_pairwise_role_cos']:.4f}" if use_role_b else ""
    print(
        f"  ==> [{arm_id}] (n=600) ID(200)={ev600_id['sympy_acc']:.1f}% (DC={ev600_id['direct_commit_e2e_acc']:.1f}%) | "
        f"OOD-Sym(600)={ev600_ood_sym['sympy_acc']:.1f}% (DC={ev600_ood_sym['direct_commit_e2e_acc']:.1f}%, "
        f"1t={bd['1tok']['sympy_acc']:.1f}%, mt={bd['multitok']['sympy_acc']:.1f}%, nz={bd['non_zero']['sympy_acc']:.1f}%, "
        f"ArgBind={tm_o['arg_bind_exact_pct']:.1f}%, Exec={tm_o['sandbox_exec_ok_pct']:.1f}%) | "
        f"OOD-Combos(600)={ev600_ood_cmb['sympy_acc']:.1f}% (DC={ev600_ood_cmb['direct_commit_e2e_acc']:.1f}%, "
        f"EC={ev600_ood_cmb['by_family_direct_commit_pct'].get('energy_conserv', 0.0):.1f}%DC, ArgBind={tm_c['arg_bind_exact_pct']:.1f}%) | "
        f"Rename(200)={ev200_rename['equivariant_f_pi_eq_pi_f_pct']:.1f}% (DC={ev200_rename['direct_commit_equivariant_pct']:.1f}%) | "
        f"WikiR6={wikir6_after:.4f} | 3Dom BF16={dom3_after['bf16_full_mean_bpb']:.4f} D4={dom3_after['d4_pc_backbone_mean_bpb']:.4f}{rc_s} "
        f"| SC049={sc049_max_drift:.2e} (eval {eval_wall}s)",
        flush=True,
    )
    print(
        f"      [Exact Exp35 n=120 slice vs 8ebb8a0] ID={ev120_id['sympy_acc']:.1f}% ({ev120_id['direct_commit_e2e_acc']:.1f}%DC) | "
        f"OOD-Sym={ev120_ood_sym['sympy_acc']:.1f}% ({ev120_ood_sym['direct_commit_e2e_acc']:.1f}%DC, ArgBind={ev120_ood_sym['tool_metrics']['arg_bind_exact_pct']:.1f}%) | "
        f"OOD-Combos={ev120_ood_cmb['sympy_acc']:.1f}% ({ev120_ood_cmb['direct_commit_e2e_acc']:.1f}%DC)",
        flush=True,
    )

    del mdl, bb, opt, base_weights
    torch.cuda.empty_cache()

    return {
        "arm_id": arm_id,
        "use_role_centered_16kb_b": use_role_b,
        "params": int(n_p),
        "readout_tied": True,
        "binding_state_bytes": 16384 if use_role_b else 0,
        "steps": steps,
        "prose_replay_steps": n_prose_steps,
        "train_wall_s": train_wall,
        "eval_wall_s": eval_wall,
        "train_tok_s": round(tot_toks / max(train_wall, 0.1), 1),
        "final_tool_ce_avg20": round(float(np.mean(tool_losses[-20:])), 4),
        "final_prose_ce_avg10": round(float(np.mean(prose_losses[-10:])), 4) if prose_losses else None,
        "sc049_max_drift": float(f"{sc049_max_drift:.2e}"),
        "wikir6_bpb_after": wikir6_after,
        "domain3_after": dom3_after,
        "mean_pairwise_role_cos_eval": ev600_ood_sym["mean_pairwise_role_cos"],
        "eval_n600": {
            "id_val_200": ev600_id,
            "ood_symbols_600": ev600_ood_sym,
            "ood_combos_600": ev600_ood_cmb,
            "renaming_200pairs": ev200_rename,
            "renaming_64pairs_independent_random_U": ev64_rename_randU,
        },
        "eval_n120_orig_slice": {
            "id_val_120": ev120_id,
            "ood_symbols_120": ev120_ood_sym,
            "ood_combos_120": ev120_ood_cmb,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, default="")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--prose-seq-len", type=int, default=128)
    ap.add_argument("--n-gencopy", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=3730)
    ap.add_argument("--dry-check", action="store_true")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round15_1_local"))
    args = ap.parse_args()

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.perf_counter()

    ckpt_candidates = [
        args.base_ckpt,
        os.path.join(args.out_dir, "m3ce_base_s42.pt"),
        "/tmp/m3ce_base_s42.pt",
    ]
    ckpt_path = next((p for p in ckpt_candidates if p and os.path.exists(p)), "")
    assert ckpt_path, f"Missing M3c-E seed-42 base checkpoint! Checked: {ckpt_candidates}"
    base_payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base_state = base_payload["state_dict"]
    print(f"=== Exp 37C: Alpha-Normalized Identifier Events (`ID_0..ID_31`) vs 8ebb8a0 Trie | Base: {ckpt_path} ===", flush=True)

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    raw_tok = Tokenizer.from_file(tok_path)
    tok = CleanRoomTokenizerAdapter(tok_path)
    tok_pure = PureByteLevelBPE(tok_path)
    cache_root = os.path.expanduser("~/spinor_cache")

    # 1. Multi-domain corpus (Wiki + Python + Math)
    corpus_dir = os.path.join(cache_root, "spinor_r15_v4_multidomain")
    meta = build_or_load_local_multidomain_corpus(corpus_dir, tok_path, seed=14599)
    tr_ids = np.memmap(os.path.join(corpus_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    val_wiki = np.memmap(os.path.join(corpus_dir, "val_wiki_ids.bin"), dtype=np.uint16, mode="r")
    val_code = np.memmap(os.path.join(corpus_dir, "val_code_ids.bin"), dtype=np.uint16, mode="r")
    val_math = np.memmap(os.path.join(corpus_dir, "val_math_ids.bin"), dtype=np.uint16, mode="r")
    val_sets = {
        "wiki": (*_val_windows(val_wiki, device, n_win=16, T_v=256), float(meta["wiki"]["val_bpt"])),
        "code": (*_val_windows(val_code, device, n_win=16, T_v=256), float(meta["code"]["val_bpt"])),
        "math": (*_val_windows(val_math, device, n_win=16, T_v=256), float(meta["math"]["val_bpt"])),
    }

    # 2. Build/load datasets (`ds_120`, `ds_600`, `7,000` train rows with factored `gencopy`) & verify 0% leakage!
    ds_120, ds_600, train_rows, data_audit = load_or_build_exp37c_datasets(
        cache_root, raw_tok, seed=args.seed, n_gencopy=args.n_gencopy
    )
    print(
        f"  [Data Audit] train={data_audit['total_train_rows']} (std={data_audit['n_std_train']}, "
        f"factored_gencopy={data_audit['n_gencopy_factored']}) | eval_n600={data_audit['eval_n600_counts']} | "
        f"raw_ov={data_audit['raw_eval_prompt_overlap']} | alpha_combo_ov={data_audit['alpha_ood_combos_overlap']} | "
        f"gencopy_CAS={data_audit['gencopy_cas_exact_check']}",
        flush=True,
    )

    # 3. MANDATORY PRE-CHECK: 2,000/2,000 bit-identical renamings + 0 prose hits + 100% 4-split CAS roundtrip!
    alpha_audit = verify_alpha_normalizer_prechecks(ds_120, raw_tok, tok, tr_ids, n_renamings=2000)
    print(
        f"  [Alpha Audit] prose_hits={alpha_audit['alpha_prose_collision_hits']} | "
        f"2000_renamings_bit_identical={alpha_audit['renaming_bit_identical']} ({alpha_audit['renaming_bit_identical_pct']}%) | "
        f"4split_CAS={alpha_audit['split_roundtrip_cas_exact']}",
        flush=True,
    )

    # 4. Pre-FT Baseline retention + Fixed-Q Two-Pass SC-049 extraction on M3c-E!
    bb_base = build_m3ce_model(8192, algo_small=False).to(device)
    bb_base.load_state_dict(base_state, strict=True)
    bb_base.wy_mode = "wy_ieee"
    wikir6_before = eval_wikir6_bpb(bb_base, tok_pure, device, T_seq=256)
    dom3_before = eval_3domain_bf16_and_d4(bb_base, False, val_sets, device)
    Q_by_param, sc049_audit = build_sc049_subspaces_m3ce(
        bb_base, tr_ids, device, seed=4901, energy_thresh=0.85, max_rank_frac=0.25, n_seqs=64, seq_len=256
    )
    del bb_base
    torch.cuda.empty_cache()
    print(
        f"  [Baseline] Pre-FT M3c-E: WikiR6={wikir6_before:.4f} | 3-Dom BF16={dom3_before['bf16_backbone_mean_bpb']:.4f} | "
        f"Dual-D4 PC={dom3_before['d4_pc_backbone_mean_bpb']:.4f} | SC-049={sc049_audit['n_linear_layers_protected']}L "
        f"(free={sc049_audit['mean_free_nullspace_pct']:.1f}%)",
        flush=True,
    )

    # 5. Encode 7,000 Alpha-Event training rows
    train_enc = encode_alpha_training_rows(train_rows, raw_tok, max_len=320)
    print(
        f"  Encoded Alpha-Event train rows = {len(train_enc)} "
        f"(mean_len={np.mean([len(x[0]) for x in train_enc]):.1f}, max_len={max(len(x[0]) for x in train_enc)})",
        flush=True,
    )

    # Quick forward/backward unit check on Arm 2 (`O1RoleCenteredAlphaB`)
    bb_t = build_m3ce_model(8192, algo_small=False).to(device)
    b16_t = O1RoleCenteredAlphaB(bb_t).to(device)
    x_t = torch.tensor([train_enc[0][0][:96], train_enc[1][0][:96]], dtype=torch.long, device=device)
    o_t = b16_t(x_t, return_role_stats=True)
    assert o_t["logits"].shape == (2, 96, 8192) and torch.isfinite(o_t["logits"]).all() and b16_t.state_bytes == 16384
    # Verify exact ZERO prose interference on Arm 2!
    x_pr = torch.from_numpy(tr_ids[:128].astype(np.int64)).unsqueeze(0).to(device)
    b16_t.eval()
    with torch.no_grad():
        d_pr = float((b16_t(x_pr)["logits"] - bb_t(x_pr)["logits"].float()).abs().max().item())
    assert d_pr == 0.0, f"Arm 2 prose interference must be exact 0.0, got {d_pr}"
    print(f"  [Arm 2 Unit Check] O1RoleCenteredAlphaB (16 KB, tied readout) finite=True | prose_interference={d_pr:.1e} -> PASS!", flush=True)
    del bb_t, b16_t
    torch.cuda.empty_cache()

    if args.dry_check:
        print("EXP 37C DRY CHECK PASSED 100%!", flush=True)
        return

    # 6. Run Arm 1 (Pure M3c-E + Alpha-Events) & Arm 2 (M3c-E + Alpha-Events + Role-Centered 16 KB B)!
    arm1_tmp_ckpts = ["/tmp/m3ce_alpha_arm1_s42.pt"]
    arm1 = train_and_eval_alpha_arm(
        "Arm1_M3cE_AlphaEvents_SC049", use_role_b=False,
        base_state=base_state, Q_by_param=Q_by_param, train_enc=train_enc,
        tr_ids=tr_ids, val_sets=val_sets, ds_120=ds_120, ds_600=ds_600,
        raw_tok=raw_tok, tok=tok, tok_pure=tok_pure, device=device,
        steps=args.steps, batch_size=args.batch_size, prose_seq_len=args.prose_seq_len,
        seed=args.seed + 1, save_ckpt_paths=arm1_tmp_ckpts,
    )
    arm2_tmp_ckpts = ["/tmp/m3ce_alpha_arm2_roleB_s42.pt"]
    arm2 = train_and_eval_alpha_arm(
        "Arm2_M3cE_AlphaEvents_RoleB16KB", use_role_b=True,
        base_state=base_state, Q_by_param=Q_by_param, train_enc=train_enc,
        tr_ids=tr_ids, val_sets=val_sets, ds_120=ds_120, ds_600=ds_600,
        raw_tok=raw_tok, tok=tok, tok_pure=tok_pure, device=device,
        steps=args.steps, batch_size=args.batch_size, prose_seq_len=args.prose_seq_len,
        seed=args.seed + 2, save_ckpt_paths=arm2_tmp_ckpts,
    )

    # Pick winner by combined OOD-Sym(600) + OOD-Combos(600) Direct-Commit E2E (tiebreak: simpler Arm 1!)
    sc1 = arm1["eval_n600"]["ood_symbols_600"]["direct_commit_e2e_acc"] + arm1["eval_n600"]["ood_combos_600"]["direct_commit_e2e_acc"]
    sc2 = arm2["eval_n600"]["ood_symbols_600"]["direct_commit_e2e_acc"] + arm2["eval_n600"]["ood_combos_600"]["direct_commit_e2e_acc"]
    winner = arm2 if (sc2 > sc1 + 0.5) else arm1
    win_src = arm2_tmp_ckpts[0] if winner is arm2 else arm1_tmp_ckpts[0]
    import shutil
    for dst in (
        "/tmp/m3ce_alpha_sympy_sc049_s42.pt",
        os.path.join(args.out_dir, "m3ce_alpha_sympy_sc049_s42.pt"),
    ):
        shutil.copy2(win_src, dst)
        print(f"  [Copied winning {winner['arm_id']} checkpoint -> {dst}]", flush=True)

    # Evaluate Opus Q1 + Idea #4 Pass Bars on Winner (and Arm 1)
    w600 = winner["eval_n600"]
    w_wiki_drift = round(winner["wikir6_bpb_after"] - wikir6_before, 4)
    a1_wiki_drift = round(arm1["wikir6_bpb_after"] - wikir6_before, 4)
    a2_wiki_drift = round(arm2["wikir6_bpb_after"] - wikir6_before, 4)
    pass_bars = {
        "rename_200_eq_100": bool(w600["renaming_200pairs"]["direct_commit_equivariant_pct"] >= 99.9 or w600["renaming_200pairs"]["equivariant_f_pi_eq_pi_f_pct"] >= 99.9),
        "ood_sym_600_argbind_ge_95": bool(w600["ood_symbols_600"]["tool_metrics"]["arg_bind_exact_pct"] >= 95.0),
        "ood_sym_600_e2e_ge_90": bool(w600["ood_symbols_600"]["direct_commit_e2e_acc"] >= 90.0),
        "ood_sym_600_neural_e2e_ge_90": bool(w600["ood_symbols_600"]["sympy_acc"] >= 90.0),
        "ood_combos_600_dc_ge_85": bool(w600["ood_combos_600"]["direct_commit_e2e_acc"] >= 85.0),
        "ood_combos_600_dc_ge_90": bool(w600["ood_combos_600"]["direct_commit_e2e_acc"] >= 90.0),
        "wikir6_drift_le_002": bool(w_wiki_drift <= 0.02),
        "sc049_drift_lt_1e5": bool(winner["sc049_max_drift"] < 1e-5),
    }
    core_pass = (
        pass_bars["rename_200_eq_100"]
        and pass_bars["ood_sym_600_argbind_ge_95"]
        and pass_bars["ood_sym_600_e2e_ge_90"]
        and pass_bars["ood_combos_600_dc_ge_85"]
        and pass_bars["wikir6_drift_le_002"]
        and pass_bars["sc049_drift_lt_1e5"]
    )
    verdict = "PASS_UNLOCK_ROUND15_1D" if core_pass else "PARTIAL_OR_INSPECT_TRACES"

    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)

    print("\n================ EXP 37C ALPHA-EVENTS VS 8ebb8a0 TRIE SUMMARY ================", flush=True)
    for a in (arm1, arm2):
        e6 = a["eval_n600"]
        wd = a["wikir6_bpb_after"] - wikir6_before
        print(
            f"  {a['arm_id']:31s} | {a['train_tok_s']:7.0f} tok/s | "
            f"ID(200)={e6['id_val_200']['sympy_acc']:5.1f}%/{e6['id_val_200']['direct_commit_e2e_acc']:5.1f}%DC | "
            f"OOD-Sym(600)={e6['ood_symbols_600']['sympy_acc']:5.1f}%/{e6['ood_symbols_600']['direct_commit_e2e_acc']:5.1f}%DC "
            f"(ArgBind={e6['ood_symbols_600']['tool_metrics']['arg_bind_exact_pct']:5.1f}%) | "
            f"Combos(600)={e6['ood_combos_600']['sympy_acc']:5.1f}%/{e6['ood_combos_600']['direct_commit_e2e_acc']:5.1f}%DC | "
            f"Rename(200)={e6['renaming_200pairs']['equivariant_f_pi_eq_pi_f_pct']:5.1f}%/{e6['renaming_200pairs']['direct_commit_equivariant_pct']:5.1f}%DC | "
            f"WikiR6={wikir6_before:.4f}->{a['wikir6_bpb_after']:.4f} ({wd:+.4f})",
            flush=True,
        )
    print(f"  Winner: {winner['arm_id']} | Pass Bars: {pass_bars} -> {verdict}", flush=True)

    summary = {
        "experiment": "round15_1c_exp37c_alpha_events_sympy_sc049",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "base_ckpt_used": os.path.basename(ckpt_path),
        "alpha_event_token_ids": list(ALPHA_EVENT_TOKEN_IDS),
        "alpha_precheck_audit": alpha_audit,
        "data_audit": data_audit,
        "sc049_audit": sc049_audit,
        "retention_baseline": {"wikir6_bpb_before": wikir6_before, **dom3_before},
        "arms": {
            "arm1_alpha_events_pure": arm1,
            "arm2_alpha_events_role_centered_16kb_b": arm2,
        },
        "winner_arm": winner["arm_id"],
        "causal_deltas_vs_8ebb8a0_trie": {
            "arm1_vs_trie_ood_sym_120_e2e_pts": round(arm1["eval_n120_orig_slice"]["ood_symbols_120"]["sympy_acc"] - 44.2, 1),
            "arm1_vs_trie_ood_sym_120_dc_pts": round(arm1["eval_n120_orig_slice"]["ood_symbols_120"]["direct_commit_e2e_acc"] - 47.5, 1),
            "arm1_vs_trie_ood_sym_120_argbind_pts": round(arm1["eval_n120_orig_slice"]["ood_symbols_120"]["tool_metrics"]["arg_bind_exact_pct"] - 37.5, 1),
            "arm1_vs_trie_ood_combos_120_dc_pts": round(arm1["eval_n120_orig_slice"]["ood_combos_120"]["direct_commit_e2e_acc"] - 49.2, 1),
            "arm1_vs_trie_speedup_x": round(arm1["train_tok_s"] / 2046.2, 2),
            "arm2_minus_arm1_ood_sym_600_dc_pts": round(
                arm2["eval_n600"]["ood_symbols_600"]["direct_commit_e2e_acc"] - arm1["eval_n600"]["ood_symbols_600"]["direct_commit_e2e_acc"], 1
            ),
            "arm2_minus_arm1_ood_combos_600_dc_pts": round(
                arm2["eval_n600"]["ood_combos_600"]["direct_commit_e2e_acc"] - arm1["eval_n600"]["ood_combos_600"]["direct_commit_e2e_acc"], 1
            ),
        },
        "pass_bars": pass_bars,
        "verdict": verdict,
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp37c_alpha_events_sympy_sc049.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_1_v4_lock_and_sympy_cas",
        experiment="round15_1c_exp37c_alpha_events_sympy_sc049",
        env="local_pc_rtx4060_sm89_8m_alpha_events_sympy_sc049_n600",
        model="M3c-E_AlphaEvents_ID0_31_SymPyCAS_FixedQ_SC049",
        seed=args.seed,
        params_neural=winner["params"],
        train_seq_len=320,
        K_train=1,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=arm1["train_tok_s"],
        peak_vram_mb=peak_vram,
        metrics={
            "wikir6_bpb_before": wikir6_before,
            "dom3_bf16_before": dom3_before["bf16_backbone_mean_bpb"],
            "dom3_d4_before": dom3_before["d4_pc_backbone_mean_bpb"],
            "arm1_train_tok_s": arm1["train_tok_s"],
            "arm1_id200_acc": arm1["eval_n600"]["id_val_200"]["sympy_acc"],
            "arm1_id200_dc_acc": arm1["eval_n600"]["id_val_200"]["direct_commit_e2e_acc"],
            "arm1_ood_sym600_acc": arm1["eval_n600"]["ood_symbols_600"]["sympy_acc"],
            "arm1_ood_sym600_dc_acc": arm1["eval_n600"]["ood_symbols_600"]["direct_commit_e2e_acc"],
            "arm1_ood_sym600_argbind_pct": arm1["eval_n600"]["ood_symbols_600"]["tool_metrics"]["arg_bind_exact_pct"],
            "arm1_ood_sym600_exec_ok_pct": arm1["eval_n600"]["ood_symbols_600"]["tool_metrics"]["sandbox_exec_ok_pct"],
            "arm1_ood_sym600_multitok_dc_acc": arm1["eval_n600"]["ood_symbols_600"]["breakdowns"]["multitok"]["direct_commit_e2e_acc"],
            "arm1_ood_combos600_acc": arm1["eval_n600"]["ood_combos_600"]["sympy_acc"],
            "arm1_ood_combos600_dc_acc": arm1["eval_n600"]["ood_combos_600"]["direct_commit_e2e_acc"],
            "arm1_ood_combos600_ec_dc_acc": arm1["eval_n600"]["ood_combos_600"]["by_family_direct_commit_pct"].get("energy_conserv", 0.0),
            "arm1_rename200_equiv_pct": arm1["eval_n600"]["renaming_200pairs"]["equivariant_f_pi_eq_pi_f_pct"],
            "arm1_rename200_dc_equiv_pct": arm1["eval_n600"]["renaming_200pairs"]["direct_commit_equivariant_pct"],
            "arm1_orig120_ood_sym_dc_acc": arm1["eval_n120_orig_slice"]["ood_symbols_120"]["direct_commit_e2e_acc"],
            "arm1_orig120_ood_combos_dc_acc": arm1["eval_n120_orig_slice"]["ood_combos_120"]["direct_commit_e2e_acc"],
            "arm1_wikir6_after": arm1["wikir6_bpb_after"],
            "arm1_wikir6_drift": a1_wiki_drift,
            "arm1_dom3_bf16_after": arm1["domain3_after"]["bf16_full_mean_bpb"],
            "arm1_dom3_d4_after": arm1["domain3_after"]["d4_pc_backbone_mean_bpb"],
            "arm1_sc049_max_drift": arm1["sc049_max_drift"],
            "arm2_train_tok_s": arm2["train_tok_s"],
            "arm2_ood_sym600_acc": arm2["eval_n600"]["ood_symbols_600"]["sympy_acc"],
            "arm2_ood_sym600_dc_acc": arm2["eval_n600"]["ood_symbols_600"]["direct_commit_e2e_acc"],
            "arm2_ood_sym600_argbind_pct": arm2["eval_n600"]["ood_symbols_600"]["tool_metrics"]["arg_bind_exact_pct"],
            "arm2_ood_combos600_acc": arm2["eval_n600"]["ood_combos_600"]["sympy_acc"],
            "arm2_ood_combos600_dc_acc": arm2["eval_n600"]["ood_combos_600"]["direct_commit_e2e_acc"],
            "arm2_rename200_dc_equiv_pct": arm2["eval_n600"]["renaming_200pairs"]["direct_commit_equivariant_pct"],
            "arm2_mean_pairwise_role_cos": arm2["mean_pairwise_role_cos_eval"],
            "arm2_wikir6_after": arm2["wikir6_bpb_after"],
            "arm2_wikir6_drift": a2_wiki_drift,
            "arm2_dom3_bf16_after": arm2["domain3_after"]["bf16_full_mean_bpb"],
            "arm2_dom3_d4_after": arm2["domain3_after"]["d4_pc_backbone_mean_bpb"],
            "arm2_sc049_max_drift": arm2["sc049_max_drift"],
        },
        physics_audit={
            "binding_state_bytes_arm1": 0,
            "binding_state_bytes_arm2": 16384,
            "readout_tied": True,
            "zero_sigma_mask_at_inference": True,
            "alpha_prose_collision_hits": alpha_audit["alpha_prose_collision_hits"],
            "alpha_2000_renamings_bit_identical": alpha_audit["renaming_bit_identical"],
            "raw_eval_prompt_overlap": data_audit["raw_eval_prompt_overlap"],
            "alpha_ood_combos_overlap": data_audit["alpha_ood_combos_overlap"],
            "sc049_free_nullspace_pct": sc049_audit["mean_free_nullspace_pct"],
            "winner_arm": winner["arm_id"],
            "verdict": verdict,
        },
        extra={"summary_json": "results/gpu/round15_1_local/exp37c_alpha_events_sympy_sc049.json"},
    )
    rp = os.path.join(args.out_dir, "exp37c_alpha_events_sympy_sc049.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Exp 37C receipt invalid: {errs}"
    print(f"\n=== [Exp 37C DONE in {wall_s}s] Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
