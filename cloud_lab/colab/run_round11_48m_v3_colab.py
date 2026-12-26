"""
Round 11 (Stateless Colab A100/L4 Ready) — `48.0M` `TrotterSpinor v3`
(`~254M` Mixed-Domain Tokens + Exp 24D `arm2`/`arm4` Fixed-Point Idempotence + `6.01x` Fused DM-Cayley Triton + Stage-2 Live Tool-Agent FT).

Locked from Cloud Phase 8.4 (`82ad5e0`), Round 10 (`c54e0c8`), & Local PC Co-Theory Gate `Exp 24D` (`f35bc73`):
  - Exact Zero-Extra-Param Architecture (`47,996,126` params, `91.62 MB` dedup FP16 < 100 MB GitHub cap):
      * 4x1 `TrotterSpinor v2.2/v3` (`H=352, d=1,056 = 33x32`, `d_ff=1315`, FULL `(16,16,16,16)` clusters)
      * RG log-spaced `gamma [16..4096t]`, sparse `beta [-0.5..-2.0]`, Ewald `lam_min=0.002`, `tau_out`, `v2_copy=True`
      * Cirno Dzyaloshinskii-Moriya chiral coupling fused into `triton_cayley_llg_dm_tick` (`6.01x` fwd+bwd speedup on CUDA!)
      * 100% `strict=True` state_dict identity with pure-PyTorch CPU `TiedTrotterSpinorV22` (`max|diff|=3.81e-6`)!
  - Four Mandatory Physics Upgrades Locked by `Phase 8.4` + `Exp 24D` (`f35bc73`):
      1. Pretraining Contraction Guard: clamp `v_id_skip, alpha_sp_res` to `[0.0, 1.35]` every step (fixes B3 `1.75` drift!)
      2. Stage-1 `arm2` Prose Champion (`+0` extra params): final 25% of Stage 1 samples `K_top in {1, 2, 3}` with
         `0.25 * CE(tick_1)` + `lambda_fp=0.05` strictly on `k >= 2` (+ detached 1-step contraction) — won #1 prose (`2.612` @ K=2)!
      3. Stage-2 `arm4` Detached Fixed-Point Agent Champion (`+0` extra params): samples `K_top in {1, 2}` (NO `K=3` unrolled
         backprop!) + 1 detached extra top-block step `s_ex = blk3(sg(s_K), sg(s_in))` with
         `0.35 * CE(s_ex) + 0.30 * MSE(s_ex, sg(s_K))` + WSD + SWA + Guard `<= 1.25` — restored `100% math_1x` across `K=1..8`
         and lifted `RegB 4x OOD` from `0.0% -> 78.1%` in `Exp 24D`!
      4. WSD (`5%` warmup -> `75%` plateau -> `20%` `1 - sqrt(q)` quench) + SWA tail averaging (100% AdamW — NO Kronecker-Polar!)
  - Crash-Safe Colab Design:
      * Supports `--init-ckpt` (warm-start from Track 8C `49.15M`-tok Drive checkpoint!) & `--resume` (auto-skips Stage 1 if done!)
      * Self-audits `strict=True` CPU reload, `K_top = 1, 2, 4, 8` anti-overthinking BPB, `Full-PT-W4 + DoubleHad32`,
        closed-loop `Regime A (OOV)` / `Regime B` / `<ERR_EVICTED>` accuracy, and STEM/Code/Math completions BEFORE shutdown!

Usage:
  # Full Colab A100 run warm-starting from Track 8C (total ~254M tokens + Stage-2 Agent, ~50-60 min on A100):
  python cloud_lab/colab/run_round11_48m_v3_colab.py \\
      --init-ckpt /content/drive/MyDrive/Spinor-LLG-Lab/track8c_48m_v22/trotter_4x1_v22_bpe_48m_s42.pt \\
      --resume \\
      --out-dir /content/drive/MyDrive/Spinor-LLG-Lab/round11_48m_v3 \\
      --data-dir /content/data_round11_250m \\
      --corpus-mb 850.0 --steps 12500 --agent-steps 1200

  # Fast pure-CPU end-to-end verification (~35s):
  python cloud_lab/colab/run_round11_48m_v3_colab.py --smoke-test
"""

from __future__ import annotations
import argparse
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE, build_disjoint_entity_pools_pure  # noqa: E402
from cloud_lab.colab.run_track8c_48m_v22_colab import (  # noqa: E402
    TiedTrotterSpinorV22,
    build_48m_v22_model,
    make_v22_adamw,
    save_dedup_fp16_checkpoint,
)
from cloud_lab.exp14_stacked_loop_flop_parity import _solve_dff  # noqa: E402
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation, make_full_quant_with_rotated_readout  # noqa: E402
from cloud_lab.exp23b_v22_surgical_cirno_showdown import SWAAccumulator, _apply_contraction_guard  # noqa: E402
from cloud_lab.exp23c_slop_filter_and_carbonbrain_v5 import filter_track8c_doc  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402

try:
    from gpu_lab.exp24d_trotter_v3_rapid_gate import TiedTrotterSpinorV3GPU  # noqa: E402
    _HAS_FUSED_V3_GPU = True
except Exception:
    _HAS_FUSED_V3_GPU = False


# Exact reserved special tokens inside `bpe_8192_tokenizer.json` (Track 6B/7C/8B exact parity!)
TOK_ERR_EVICTED = "<STEP>"    # id = 15
TOK_CALL_COLD = "<|bos|>"     # id = 1
TOK_END_COLD = "<|eos|>"      # id = 2


# =============================================================================
# 1. Exact `TrotterSpinor v3` Builder + Forward (`6.01x` Fused DM-Cayley + `arm2`/`arm4`!)
# =============================================================================

def build_48m_v3_model(target_params: int = 48_000_000, use_triton: bool = True) -> nn.Module:
    """Build exact `47,996,126`-param `TrotterSpinor v3` (`H=352, d=1056=33x32, d_ff=1315`).
    On CUDA with Triton, uses `TiedTrotterSpinorV3GPU` (`triton_cayley_llg_dm_tick` = `6.01x` faster DM+Cayley
    training + automatic WY `C=32` Triton prefill on eval!). Falls back cleanly to pure CPU `TiedTrotterSpinorV22`.
    """
    splits = [(64, 288, 0), (64, 288, 0), (48, 256, 48), (64, 288, 0)]
    sched = [(16, 64)] * 4
    if use_triton and torch.cuda.is_available() and _HAS_FUSED_V3_GPU:
        m = _solve_dff(
            lambda dff: TiedTrotterSpinorV3GPU(
                vocab_size=8192,
                n_heads=352,
                d_ff=dff,
                layer_splits=splits,
                K_per_layer=1,
                cluster_g=16,
                d_k=64,
                cluster_schedule=sched,
                lam_min=0.002,
                dt=0.55,
                h_max=4.0,
                spatial_bound=2.0,
                use_tau_out=True,
                v2_copy=True,
                rg_gamma_init=True,
                gamma_hl_range=(16.0, 4096.0),
                beta_bias_range=(-0.5, -2.0),
                embed_init_std=0.010,
                use_triton=True,
                dm_chiral=True,
            ),
            target_params,
            lo=512,
            hi=2400,
        )
        print("[Model] Built CUDA `TiedTrotterSpinorV3GPU` with 6.01x fused DM-Cayley Triton kernel + WY C=32 eval!", flush=True)
        return m
    return build_48m_v22_model(target_params=target_params, asym=False, use_triton=use_triton)


def step_block_v3(model: nn.Module, blk: nn.Module, s: torch.Tensor, h_anc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dispatch single block tick cleanly through fused DM-Cayley (`TiedTrotterSpinorV3GPU`) or pure CPU (`TiedTrotterSpinorV22`)."""
    if hasattr(model, "_step_block_v22"):
        return model._step_block_v22(blk, s, h_anc)
    return blk.step_tick(s, h_anc)


def forward_v3_ktop(
    model: nn.Module,
    tokens: torch.Tensor,
    K_top: int = 1,
    return_state: bool = False,
) -> Dict[str, torch.Tensor]:
    """Unified `TrotterSpinor v3` forward pass working identically on BOTH CUDA fused-DM `TiedTrotterSpinorV3GPU`
    and pure-PyTorch CPU `TiedTrotterSpinorV22` with ZERO extra parameters!

    - Blocks 0..L-2 run 1 tick each.
    - Top Block (L-1) runs `K_top` ticks with fixed Layer-(L-2) anchor `h_anc_top = s_before_top`.
    - Returns `top_ticks` and `s_before_top` when `return_state=True` for exact Exp 24D `arm2` (Stage 1)
      and `arm4` detached 1-step CE + state idempotence (Stage 2)!
    """
    B, T = tokens.shape
    kt = max(1, int(K_top))
    h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
    with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
        s0 = normalize_s2(h_emb.float())
        s = s0
        rho_sum = torch.tensor(0.0, device=s.device, dtype=torch.float32)
        fp_delta_last = torch.tensor(0.0, device=s.device, dtype=torch.float32)

    h_last = h_emb.float()
    n_layers = len(model.blocks)
    s_before_top = s0
    top_ticks: List[torch.Tensor] = []

    for idx, blk in enumerate(model.blocks):
        is_top = (idx == n_layers - 1)
        h_anc = s0 if idx == 0 else s
        if not is_top:
            s, h_last = step_block_v3(model, blk, s, h_anc)
            with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
                rho_sum = rho_sum + (cross3(s.float(), h_last.float()) ** 2).mean()
        else:
            s_before_top = s
            s_prev_tick = s
            for k_idx in range(1, kt + 1):
                s_next, h_last = step_block_v3(model, blk, s_prev_tick, h_anc)
                if return_state:
                    top_ticks.append(s_next)
                with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
                    if k_idx == 1:
                        rho_sum = rho_sum + (cross3(s_next.float(), h_last.float()) ** 2).mean()
                    else:
                        fp_delta_last = (s_next.float() - s_prev_tick.float()).norm(dim=-1).mean()
                s_prev_tick = s_next
            s = s_prev_tick

    s_flat = s.reshape(B, T, model.d_model)
    tau = model.tau_out.clamp(0.25, 10.0)
    pre = tau * s_flat.to(model.readout.weight.dtype)
    logits = model.readout(pre)

    out: Dict[str, torch.Tensor] = {
        "logits": logits,
        "rho_term": rho_sum / float(n_layers),
        "fp_delta_last": fp_delta_last,
    }
    if return_state:
        out["state"] = s
        out["s_before_top"] = s_before_top
        out["top_ticks"] = top_ticks
        out["h_last"] = h_last
        out["pre_readout"] = pre
    return out


def load_dedup_into_model(model: nn.Module, ckpt_path: str) -> Dict[str, Any]:
    """Load any Track 8C / Round 11 deduplicated FP16 `.pt` into GPU or CPU `TrotterSpinor v2.2/v3` (`strict=True`)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    if "readout.weight" not in sd:
        sd["readout.weight"] = sd["embed.weight"]
    model.load_state_dict(sd, strict=True)
    model.readout.weight = model.embed.weight
    assert model.readout.weight.data_ptr() == model.embed.weight.data_ptr()
    return ck


# =============================================================================
# 2. Expanded `~850 MB` (`~255M` Tokens) Clean-Room Mixed Corpus Builder
# =============================================================================

def build_round11_mixed_corpus(
    data_dir: str,
    tok_path: str,
    target_mb: float = 850.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stream & slop-filter ~850 MB (~255M unique BPE-8192 tokens):
      - English STEM / Edu (55%): FineWeb-Edu (`sample-10BT`) + WikiText-103 fallback
      - Code (25%): Python/JSON instructions & clean functions across resilient HF mirrors
      - Math (20%): GSM8K + MetaMathQA + NuminaMath-CoT + OpenMathInstruct fallback
    """
    os.makedirs(data_dir, exist_ok=True)
    meta_p = os.path.join(data_dir, "meta.json")
    if os.path.exists(meta_p):
        print(f"[Corpus] Reusing existing filtered corpus in {data_dir}", flush=True)
        with open(meta_p, "r", encoding="utf-8") as f:
            return json.load(f)

    from datasets import load_dataset
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    eos_id = tok.token_to_id("<END>") or 12
    target_bytes = int(target_mb * 1024 * 1024)
    budgets = {
        "english": int(0.55 * target_bytes),
        "code": int(0.25 * target_bytes),
        "math": int(0.20 * target_bytes),
    }

    def _collect(
        name: str,
        sources: List[Tuple[str, Optional[str], str, List[str]]],
        byte_budget: int,
    ) -> Tuple[List[int], List[int], List[str], Dict[str, Any]]:
        tr_ids: List[int] = []
        va_ids: List[int] = []
        prose_sents: List[str] = []
        tr_bytes = va_bytes = kept = purged = 0
        val_budget = max(1024 * 1024, int(0.015 * byte_budget))
        t_c = time.perf_counter()

        for ds_name, cfg, split, cols in sources:
            if tr_bytes >= byte_budget and va_bytes >= val_budget:
                break
            try:
                ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
                for row in ds:
                    parts = [str(row[c]).strip() for c in cols if c in row and row[c]]
                    txt = "\n".join(parts).strip()
                    if not txt:
                        continue
                    ok, _ = filter_track8c_doc(txt)
                    if not ok:
                        purged += 1
                        continue
                    kept += 1
                    b_len = len(txt.encode("utf-8"))
                    ids = tok.encode(txt).ids + [eos_id]
                    if va_bytes < val_budget and (kept % 30 == 0):
                        va_ids.extend(ids)
                        va_bytes += b_len
                        if name == "english" and len(prose_sents) < 4000:
                            for s_raw in re.split(r"(?<=[.!?])\s+", txt):
                                s_c = s_raw.strip()
                                if 45 <= len(s_c) <= 180 and s_c.isascii() and "<" not in s_c and ">" not in s_c:
                                    prose_sents.append(s_c)
                                    if len(prose_sents) >= 4000:
                                        break
                    elif tr_bytes < byte_budget:
                        tr_ids.extend(ids)
                        tr_bytes += b_len
                    if kept % 25000 == 0:
                        print(
                            f"  [Corpus:{name}] kept={kept:,} purged={purged:,} "
                            f"train={tr_bytes/1e6:.1f}/{byte_budget/1e6:.1f} MB ({time.perf_counter()-t_c:.0f}s)",
                            flush=True,
                        )
                    if tr_bytes >= byte_budget and va_bytes >= val_budget:
                        break
            except Exception as e:
                print(f"  [Corpus:{name}] Skipping {ds_name} ({e})", flush=True)

        return tr_ids, va_ids, prose_sents, {
            "train_mb": round(tr_bytes / 1e6, 2),
            "val_mb": round(va_bytes / 1e6, 2),
            "train_tokens": len(tr_ids),
            "val_tokens": len(va_ids),
            "val_bpt": round(va_bytes / max(1, len(va_ids)), 4),
            "docs_kept": kept,
            "docs_purged_slop": purged,
        }

    eng_tr, eng_va, eng_sents, eng_m = _collect(
        "english",
        [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", ["text"]),
            ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", ["text"]),
        ],
        budgets["english"],
    )
    code_tr, code_va, _, code_m = _collect(
        "code",
        [
            ("iamtarun/python_code_instructions_18k_alpaca", None, "train", ["instruction", "output"]),
            ("flytech/python-codes-25k", None, "train", ["instruction", "output"]),
            ("nickrosh/Evol-Instruct-Code-80k-v1", None, "train", ["instruction", "output"]),
            ("sahil2801/CodeAlpaca-20k", None, "train", ["instruction", "output"]),
            ("HuggingFaceTB/smollm-corpus", "python-edu", "train", ["text"]),
            ("code_search_net", "python", "train", ["whole_func_string"]),
        ],
        budgets["code"],
    )
    math_tr, math_va, _, math_m = _collect(
        "math",
        [
            ("openai/gsm8k", "main", "train", ["question", "answer"]),
            ("meta-math/MetaMathQA", None, "train", ["query", "response"]),
            ("AI-MO/NuminaMath-CoT", None, "train", ["problem", "solution"]),
            ("TIGER-Lab/MathInstruct", None, "train", ["instruction", "output"]),
        ],
        budgets["math"],
    )

    # Interleave 1,024-token chunks uniformly across all 3 domains!
    rng = random.Random(seed)
    chunks = []
    for arr in (eng_tr, code_tr, math_tr):
        for i in range(0, len(arr) - 1024, 1024):
            chunks.append(arr[i : i + 1024])
    rng.shuffle(chunks)
    all_tr = np.array([t for c in chunks for t in c], dtype=np.uint16)
    all_tr.tofile(os.path.join(data_dir, "train_mixed_ids.bin"))
    np.array(eng_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_english_ids.bin"))
    np.array(code_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_code_ids.bin"))
    np.array(math_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_math_ids.bin"))
    with open(os.path.join(data_dir, "agent_prose_pool.json"), "w", encoding="utf-8") as f:
        json.dump(eng_sents, f)

    meta = {
        "target_mb": target_mb,
        "total_train_tokens": int(len(all_tr)),
        "english": eng_m,
        "code": code_m,
        "math": math_m,
        "n_agent_prose_sents": len(eng_sents),
    }
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Corpus] Built Round 11 filtered corpus: {meta['total_train_tokens']:,} train tokens!", flush=True)
    return meta


# =============================================================================
# 3. Clean-Room 5-Family Stage-2 Tool-Agent Generator & Live Closed-Loop Eval
#    (100% Track 6B/7C/8B Prompt Parity, Zero `numba` Dependency on Colab!)
# =============================================================================

class CleanRoomTokenizerAdapter:
    """Wraps either fast Rust `tokenizers.Tokenizer` (Colab) or pure-Python `PureByteLevelBPE` (CPU smoke)."""

    def __init__(self, tok_path: str):
        self._pure = PureByteLevelBPE(tok_path)
        self._fast = None
        try:
            from tokenizers import Tokenizer
            self._fast = Tokenizer.from_file(tok_path)
        except Exception:
            self._fast = None

    def encode_ids(self, text: str) -> List[int]:
        if self._fast is not None:
            return list(self._fast.encode(text).ids)
        return self._pure.encode_ids(text)

    def decode_ids(self, ids: List[int]) -> str:
        if self._fast is not None:
            return self._fast.decode(ids, skip_special_tokens=False)
        return self._pure.decode_ids(ids)

    def token_to_id(self, tok_str: str) -> int:
        if self._fast is not None:
            tid = self._fast.token_to_id(tok_str)
            assert tid is not None, f"Missing token {tok_str}"
            return int(tid)
        return int(self._pure.token_to_id(tok_str))

    def build_disjoint_pools(self) -> Tuple[List[str], List[str]]:
        return build_disjoint_entity_pools_pure(self._pure)


_FALLBACK_PROSE_SENTS = [
    "Stars form inside cold molecular clouds when dense regions exceed the Jeans mass and collapse under gravity.",
    "Modern operating systems isolate processes using virtual memory page tables and hardware translation buffers.",
    "Ocean currents transport thermal energy from equatorial latitudes toward polar basins across deep thermohaline loops.",
    "Magnetic fields on compact manifolds evolve smoothly under overdamped precession without unbounded amplitude drift.",
    "Compilers translate abstract syntax trees into intermediate representations before scheduling machine registers.",
    "Seismic waves refract at mantle boundaries, allowing geophysicists to infer planetary interior density profiles.",
    "Distributed databases replicate write-ahead logs across quorum nodes to survive abrupt network partitions.",
    "Photosynthetic pigments capture red and blue photons to drive electron transport chains inside chloroplasts.",
]


def _make_entity_name(prefixes: List[str], num_lo: int, num_hi: int, rng: np.random.Generator, used: set) -> str:
    for _ in range(128):
        name = f"{prefixes[int(rng.integers(0, len(prefixes)))]}-{int(rng.integers(num_lo, num_hi))}"
        if name not in used:
            used.add(name)
            return name
    raise RuntimeError("Failed to sample unique entity name")


def _sample_distractor(prose_pool: List[str], rng: np.random.Generator, n_lo: int, n_hi: int) -> str:
    k = int(rng.integers(n_lo, n_hi + 1))
    idxs = rng.integers(0, len(prose_pool), size=k)
    return " ".join(prose_pool[int(i)] for i in idxs)


def sample_round11_tool_episode(
    tok: CleanRoomTokenizerAdapter,
    prefixes: List[str],
    num_lo: int,
    num_hi: int,
    prose_pool: List[str],
    rng: np.random.Generator,
    n_sents_lo: int = 1,
    n_sents_hi: int = 1,
    forced_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Exact Track 8B 5-family live tool-calling episode generator (`evicted_escalate` shares IDENTICAL `<Q>` with `retry_4tool`!)."""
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

    used: set = set()
    records: Dict[str, str] = {}
    cold_records: Dict[str, str] = {}
    segments: List[Tuple[str, bool]] = []
    expected_branch = "none"

    def _wrap_res(core_fact: str) -> str:
        pre = _sample_distractor(prose_pool, rng, n_sents_lo, n_sents_hi)
        post = _sample_distractor(prose_pool, rng, n_sents_lo, n_sents_hi)
        body = f" {pre} {core_fact} {post} ".replace("  ", " ")
        return f"<RES>{body}</RES>"

    if qtype == "lookup_1tool":
        e1 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        v1 = int(rng.integers(100, 999))
        records[e1] = f"Record: {e1} metric is {v1}."
        prompt_txt = f"<Q> Find the metric of {e1}. </Q>"
        segments = [
            (prompt_txt, False),
            (f"<CALL_SEARCH> {e1} </CALL_SEARCH>", True),
            (_wrap_res(records[e1]), False),
            (f"<ANS> {v1} </ANS><END>", True),
        ]
        expected = str(v1)

    elif qtype == "chain_2tool":
        e1 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        e2 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        v2 = int(rng.integers(100, 999))
        records[e1] = f"Record: {e1} links to {e2}."
        records[e2] = f"Record: {e2} metric is {v2}."
        prompt_txt = f"<Q> Follow the link from {e1} and find its metric. </Q>"
        segments = [
            (prompt_txt, False),
            (f"<CALL_SEARCH> {e1} </CALL_SEARCH>", True),
            (_wrap_res(records[e1]), False),
            (f"<CALL_SEARCH> {e2} </CALL_SEARCH>", True),
            (_wrap_res(records[e2]), False),
            (f"<ANS> {v2} </ANS><END>", True),
        ]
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
        segments = [
            (prompt_txt, False),
            (f"<CALL_SEARCH> {e1} </CALL_SEARCH>", True),
            (_wrap_res(records[e1]), False),
            (f"<CALL_SEARCH> {e2} </CALL_SEARCH>", True),
            (_wrap_res(records[e2]), False),
            (f"<CALL_CALC> {v1} {op_sym} {v2} </CALL_CALC>", True),
            (f"<RES> {ans_v} </RES>", False),
            (f"<ANS> {ans_v} </ANS><END>", True),
        ]
        expected = str(ans_v)

    elif qtype == "retry_4tool":
        e1_miss = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        e1_alias = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        e2 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        v1 = int(rng.integers(100, 899))
        v2 = int(rng.integers(100, 899))
        ans_v = v1 + v2
        records[e1_alias] = f"Record: {e1_alias} metric is {v1}."
        records[e2] = f"Record: {e2} metric is {v2}."
        prompt_txt = f"<Q> Sum the metrics of {e1_miss} (backup {e1_alias}) and {e2}. </Q>"
        segments = [
            (prompt_txt, False),
            (f"<CALL_SEARCH> {e1_miss} </CALL_SEARCH>", True),
            ("<RES><ERR_EMPTY></RES>", False),
            (f"<CALL_SEARCH> {e1_alias} </CALL_SEARCH>", True),
            (_wrap_res(records[e1_alias]), False),
            (f"<CALL_SEARCH> {e2} </CALL_SEARCH>", True),
            (_wrap_res(records[e2]), False),
            (f"<CALL_CALC> {v1} + {v2} </CALL_CALC>", True),
            (f"<RES> {ans_v} </RES>", False),
            (f"<ANS> {ans_v} </ANS><END>", True),
        ]
        expected = str(ans_v)
        expected_branch = "alias_retry"

    else:  # evicted_escalate: IDENTICAL `<Q>` prompt structure as `retry_4tool`!
        e1_evicted = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        e1_alias = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        e2 = _make_entity_name(prefixes, num_lo, num_hi, rng, used)
        v1 = int(rng.integers(100, 899))
        v2 = int(rng.integers(100, 899))
        ans_v = v1 + v2
        records[e2] = f"Record: {e2} metric is {v2}."
        cold_records[e1_evicted] = f"Record: {e1_evicted} metric is {v1}."
        prompt_txt = f"<Q> Sum the metrics of {e1_evicted} (backup {e1_alias}) and {e2}. </Q>"
        segments = [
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
        expected = str(ans_v)
        expected_branch = "cold_escalate"

    tok_ids: List[int] = []
    agent_mask: List[bool] = []
    for txt, is_ag in segments:
        ids = tok.encode_ids(txt)
        tok_ids.extend(ids)
        agent_mask.extend([is_ag] * len(ids))

    return {
        "qtype": qtype,
        "prompt_txt": prompt_txt,
        "prompt_ids": tok.encode_ids(prompt_txt),
        "records": records,
        "cold_records": cold_records,
        "expected": expected,
        "expected_branch": expected_branch,
        "tok_ids": tok_ids,
        "agent_mask": agent_mask,
    }


@torch.no_grad()
def evaluate_closed_loop_agent(
    model: nn.Module,
    tok: CleanRoomTokenizerAdapter,
    episodes: List[Dict[str, Any]],
    prose_pool: List[str],
    n_sents_lo: int,
    n_sents_hi: int,
    device: torch.device,
    K_top: int = 1,
    seed: int = 8900,
    batch_size: int = 16,
    max_seq_cap: int = 2200,
) -> Dict[str, Any]:
    """TRUE closed-loop batched autoregressive tool-calling evaluator supporting `K_top` & `<ERR_EVICTED> -> <CALL_COLD>`."""
    model.eval()
    rng = np.random.default_rng(seed)
    id_pad = tok.token_to_id("<|pad|>")
    id_end_search = tok.token_to_id("</CALL_SEARCH>")
    id_end_cold = tok.token_to_id(TOK_END_COLD)
    id_end_calc = tok.token_to_id("</CALL_CALC>")
    id_end = tok.token_to_id("<END>")

    ok_all = 0
    ok_by_type = {k: [0, 0] for k in ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")}
    branch_ok = {"retry_4tool": [0, 0], "evicted_escalate": [0, 0]}
    final_lens: List[int] = []

    for start in range(0, len(episodes), batch_size):
        b_eps = episodes[start : start + batch_size]
        seqs = [list(ep["prompt_ids"]) for ep in b_eps]
        gen_buf: List[List[int]] = [[] for _ in b_eps]
        done = [False] * len(b_eps)
        success = [False] * len(b_eps)
        hops = [0] * len(b_eps)
        saw_err: List[Optional[str]] = [None] * len(b_eps)
        branch_rec = [False] * len(b_eps)

        for _ in range(88):
            active = [i for i, d_f in enumerate(done) if not d_f]
            if not active:
                break
            max_l = max(len(seqs[i]) for i in active)
            if max_l > max_seq_cap:
                break
            x_np = np.full((len(active), max_l), id_pad, dtype=np.int64)
            lens = []
            for r, idx in enumerate(active):
                s = seqs[idx]
                x_np[r, : len(s)] = s
                lens.append(len(s) - 1)
            xb = torch.from_numpy(x_np).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = forward_v3_ktop(model, xb, K_top=K_top)["logits"]
            row_idx = torch.arange(len(active), device=device)
            pos_idx = torch.tensor(lens, device=device, dtype=torch.long)
            next_toks = logits[row_idx, pos_idx].argmax(dim=-1).cpu().tolist()

            for r, idx in enumerate(active):
                nt = int(next_toks[r])
                seqs[idx].append(nt)
                gen_buf[idx].append(nt)
                ep = b_eps[idx]

                if nt == id_end_search:
                    cmd_txt = tok.decode_ids(gen_buf[idx])
                    gen_buf[idx] = []
                    m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd_txt)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    q_str = m.group(1).strip()
                    if saw_err[idx] is not None and not branch_rec[idx]:
                        branch_rec[idx] = True
                        if ep["qtype"] == "retry_4tool":
                            branch_ok["retry_4tool"][1] += 1
                            if saw_err[idx] == "ERR_EMPTY":
                                branch_ok["retry_4tool"][0] += 1
                        elif ep["qtype"] == "evicted_escalate":
                            branch_ok["evicted_escalate"][1] += 1
                    if q_str in ep["records"]:
                        pre = _sample_distractor(prose_pool, rng, n_sents_lo, n_sents_hi)
                        post = _sample_distractor(prose_pool, rng, n_sents_lo, n_sents_hi)
                        ret_txt = f"<RES> {pre} {ep['records'][q_str]} {post} </RES>".replace("  ", " ")
                    elif q_str in ep["cold_records"]:
                        saw_err[idx] = "ERR_EVICTED"
                        ret_txt = f"<RES>{TOK_ERR_EVICTED}</RES>"
                    else:
                        saw_err[idx] = "ERR_EMPTY"
                        ret_txt = "<RES><ERR_EMPTY></RES>"
                    seqs[idx].extend(tok.encode_ids(ret_txt))

                elif nt == id_end_cold:
                    cmd_txt = tok.decode_ids(gen_buf[idx])
                    gen_buf[idx] = []
                    m = re.search(re.escape(TOK_CALL_COLD) + r"\s*(.*?)\s*" + re.escape(TOK_END_COLD), cmd_txt)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    q_str = m.group(1).strip()
                    if saw_err[idx] is not None and not branch_rec[idx]:
                        branch_rec[idx] = True
                        if ep["qtype"] == "evicted_escalate":
                            branch_ok["evicted_escalate"][1] += 1
                            if saw_err[idx] == "ERR_EVICTED":
                                branch_ok["evicted_escalate"][0] += 1
                        elif ep["qtype"] == "retry_4tool":
                            branch_ok["retry_4tool"][1] += 1
                    payload = ep["cold_records"].get(q_str) or ep["records"].get(q_str)
                    if payload is None:
                        ret_txt = "<RES><ERR_EMPTY></RES>"
                    else:
                        pre = _sample_distractor(prose_pool, rng, n_sents_lo, n_sents_hi)
                        post = _sample_distractor(prose_pool, rng, n_sents_lo, n_sents_hi)
                        ret_txt = f"<RES> {pre} {payload} {post} </RES>".replace("  ", " ")
                    seqs[idx].extend(tok.encode_ids(ret_txt))

                elif nt == id_end_calc:
                    cmd_txt = tok.decode_ids(gen_buf[idx])
                    gen_buf[idx] = []
                    m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd_txt)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    a, op, b_val = int(m.group(1)), m.group(2), int(m.group(3))
                    ans_v = (a + b_val) if op == "+" else (a - b_val)
                    seqs[idx].extend(tok.encode_ids(f"<RES> {ans_v} </RES>"))

                elif nt == id_end:
                    cmd_txt = tok.decode_ids(gen_buf[idx])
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

    res: Dict[str, Any] = {
        "K_top": int(K_top),
        "all_acc": round(ok_all / max(1, len(episodes)), 4),
        "mean_tok": round(float(np.mean(final_lens)) if final_lens else 0.0, 1),
        "max_tok": int(max(final_lens)) if final_lens else 0,
        "by_type": {k: round(v[0] / max(1, v[1]), 4) for k, v in ok_by_type.items() if v[1] > 0},
        "branch_routing": {k: round(v[0] / max(1, v[1]), 4) for k, v in branch_ok.items() if v[1] > 0},
    }
    return res


# =============================================================================
# 4. Domain-Split `K_top` Anti-Overthinking Eval + Qualitative Eye-Test
# =============================================================================

@torch.no_grad()
def eval_domain_bpb_v3(
    model: nn.Module,
    val_ids: np.ndarray,
    bpt: float,
    seq_len: int,
    n_seqs: int,
    device: torch.device,
    K_top: int = 1,
) -> Dict[str, float]:
    model.eval()
    nlls = []
    fp_deltas = []
    max_seqs = min(n_seqs, (len(val_ids) - 1) // seq_len)
    for i in range(max_seqs):
        sl = val_ids[i * seq_len : (i + 1) * seq_len + 1].astype(np.int64)
        xb = torch.from_numpy(sl[:-1]).unsqueeze(0).to(device)
        yb = torch.from_numpy(sl[1:]).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = forward_v3_ktop(model, xb, K_top=K_top)
            lg = out["logits"].float()
        half = seq_len // 2
        nlls.append(float(F.cross_entropy(lg[:, half:].reshape(-1, lg.size(-1)), yb[:, half:].reshape(-1)).item()))
        fp_deltas.append(float(out["fp_delta_last"].item()))
    return {
        "bpb": round(float(np.mean(nlls)) / (bpt * math.log(2.0)), 4),
        "fp_delta_last": round(float(np.mean(fp_deltas)), 4),
    }


@torch.no_grad()
def greedy_complete(model: nn.Module, tok: CleanRoomTokenizerAdapter, prompt: str, device: torch.device, max_new: int = 40, K_top: int = 1) -> str:
    model.eval()
    ids = tok.encode_ids(prompt)
    for _ in range(max_new):
        xb = torch.tensor([ids[-512:]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg = forward_v3_ktop(model, xb, K_top=K_top)["logits"][0, -1]
        ids.append(int(torch.argmax(lg).item()))
    return tok.decode_ids(ids)


def verify_strict_cpu_reload(ckpt_path: str) -> Dict[str, Any]:
    """Independently reload deduplicated FP16 `.pt` into pure-PyTorch CPU `TiedTrotterSpinorV22` (`strict=True`)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    sd["readout.weight"] = sd["embed.weight"]
    m_cpu = TiedTrotterSpinorV22(
        vocab_size=int(ck["vocab_size"]),
        n_heads=int(ck["n_heads"]),
        d_ff=int(ck["d_ff"]),
        layer_splits=[tuple(s) for s in ck["layer_splits"]],
        cluster_schedule=[tuple(c) for c in ck["cluster_schedule"]],
        lam_min=float(ck["lam_min"]),
        dm_chiral=bool(ck["dm_chiral"]),
    ).eval()
    m_cpu.load_state_dict(sd, strict=True)
    m_cpu.readout.weight = m_cpu.embed.weight
    assert m_cpu.readout.weight.data_ptr() == m_cpu.embed.weight.data_ptr()
    n_nan = sum(int(torch.isnan(p).sum().item() + torch.isinf(p).sum().item()) for p in m_cpu.parameters())
    assert n_nan == 0, f"Found {n_nan} NaN/Inf weights!"
    with torch.no_grad():
        x_t = torch.randint(16, 8192, (1, 16), dtype=torch.long)
        out = forward_v3_ktop(m_cpu, x_t, K_top=2, return_state=True)
        norm_drift = float((out["state"].norm(dim=-1) - 1.0).abs().max().item())
    max_skip = max(float(b.glial.v_id_skip.item()) for b in m_cpu.blocks)
    max_sp = max(float(b.glial.alpha_sp_res.item()) for b in m_cpu.blocks)
    size_mb = round(os.path.getsize(ckpt_path) / (1024.0 * 1024.0), 2)
    return {
        "strict_reload_pass": True,
        "size_mb": size_mb,
        "under_100mb": bool(size_mb < 100.0),
        "nan_inf": n_nan,
        "norm_drift_k2": float(f"{norm_drift:.2e}"),
        "max_v_id_skip": round(max_skip, 4),
        "max_alpha_sp_res": round(max_sp, 4),
    }


# =============================================================================
# 5. Full Pure-CPU End-to-End Smoke Test (Verifies Stage 1 + Stage 2 + Save/Reload!)
# =============================================================================

def run_smoke_test():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    print("=== Round 11 48.0M TrotterSpinor v3 (Exp 24D arm2/arm4) End-to-End CPU Smoke Test ===", flush=True)
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = CleanRoomTokenizerAdapter(tok_path)
    tr_pref, te_pref = tok.build_disjoint_pools()
    print(f"  [Tokenizer] Disjoint entity pools ready: train={len(tr_pref)}, unseen_OOV={len(te_pref)}", flush=True)

    # 1. Build exact 48.0M model (pure CPU) & test Stage-1 `arm2` (`0.25*CE(tick1) + 0.05*fp_kge2`) + Guard `<= 1.35`
    m = build_48m_v3_model(target_params=48_000_000, use_triton=False)
    n_p, _ = count_params(m)
    opt = make_v22_adamw(m, lr=1e-3, wd=0.01)
    swa = SWAAccumulator()

    # Deliberately push `v_id_skip` above 1.35 to prove the Pretraining Contraction Guard catches it!
    with torch.no_grad():
        m.blocks[-1].glial.v_id_skip.fill_(1.85)
    for k_top in (1, 2):
        opt.zero_grad(set_to_none=True)
        xb = torch.randint(16, 8192, (1, 24), dtype=torch.long)
        yb = torch.randint(16, 8192, (1, 24), dtype=torch.long)
        out = forward_v3_ktop(m, xb, K_top=k_top, return_state=(k_top >= 2))
        loss = F.cross_entropy(out["logits"].reshape(-1, 8192), yb.reshape(-1))
        if k_top >= 2:
            ticks = out["top_ticks"]
            tau = m.tau_out.clamp(0.25, 10.0)
            pre_1 = tau * ticks[0].reshape(xb.size(0), xb.size(1), m.d_model).to(m.readout.weight.dtype)
            ce_1 = F.cross_entropy(m.readout(pre_1).reshape(-1, 8192), yb.reshape(-1))
            s_det = ticks[-1].detach()
            s_ex, _ = step_block_v3(m, m.blocks[-1], s_det, out["s_before_top"].detach())
            fp_terms = [(ticks[i].float() - ticks[i - 1].float().detach()).pow(2).mean() for i in range(1, len(ticks))]
            fp_terms.append((s_ex.float() - s_det.float()).pow(2).mean())
            loss = loss + 0.25 * ce_1 + 0.05 * (sum(fp_terms) / float(len(fp_terms)))
        loss.backward()
        opt.step()
        _apply_contraction_guard(m, max_skip=1.35)
    swa.update(m)
    swa.apply_to(m)
    assert float(m.blocks[-1].glial.v_id_skip.item()) <= 1.3501, "Pretraining Contraction Guard failed!"

    # 2. Test Stage-2 `arm4` Detached Fixed-Point Agent (`K in {1,2}` + `0.35*CE(s_ex) + 0.30*MSE(s_ex, sg(s_K))`) + Guard `<= 1.25`!
    rng = np.random.default_rng(42)
    eps = [sample_round11_tool_episode(tok, tr_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng, forced_type=ft)
           for ft in ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")]
    assert len(eps) == 5 and eps[-1]["expected_branch"] == "cold_escalate"
    assert "<Q> Sum the metrics of " in eps[3]["prompt_txt"] and "(backup " in eps[4]["prompt_txt"]
    assert TOK_ERR_EVICTED in tok.decode_ids(eps[4]["tok_ids"]) and TOK_CALL_COLD in tok.decode_ids(eps[4]["tok_ids"])

    opt.zero_grad(set_to_none=True)
    tids = eps[4]["tok_ids"][:64]
    xb_a = torch.tensor([tids[:-1]], dtype=torch.long)
    yb_a = torch.tensor([tids[1:]], dtype=torch.long)
    out_a = forward_v3_ktop(m, xb_a, K_top=2, return_state=True)
    s_det_a = out_a["state"].detach()
    s_ex_a, _ = step_block_v3(m, m.blocks[-1], s_det_a, out_a["s_before_top"].detach())
    tau_a = m.tau_out.clamp(0.25, 10.0)
    lg_ex_a = m.readout(tau_a * s_ex_a.reshape(1, xb_a.size(1), m.d_model).to(m.readout.weight.dtype))
    l_fp_ce = F.cross_entropy(lg_ex_a.reshape(-1, 8192), yb_a.reshape(-1))
    l_fp_s = (s_ex_a.float() - s_det_a.float()).pow(2).mean()
    loss_a = F.cross_entropy(out_a["logits"].reshape(-1, 8192), yb_a.reshape(-1)) + 0.02 * out_a["rho_term"] + 0.35 * l_fp_ce + 0.30 * l_fp_s
    loss_a.backward()
    opt.step()
    _apply_contraction_guard(m, max_skip=1.25)
    assert float(m.blocks[-1].glial.v_id_skip.item()) <= 1.2501, "Stage-2 Contraction Guard failed!"

    # 3. Test deduplicated FP16 save (< 100 MB), `strict=True` pure-CPU reload, Schema v2.0 receipt, & closed-loop eval
    tmp_pt = "/tmp/smoke_round11_48m_v3.pt"
    size_mb = save_dedup_fp16_checkpoint(m, tmp_pt, {"model_name": "trotter_4x1_v3_bpe_48m", "smoke": True})
    chk = verify_strict_cpu_reload(tmp_pt)
    os.remove(tmp_pt)

    rec = make_receipt_v2(
        sprint="round11_48m_v3_colab_smoke",
        experiment="round11_48m_v3_smoke",
        env="cloud_cpu_4core",
        model="trotter_4x1_v3_bpe_48m",
        seed=42,
        params_neural=int(n_p),
        train_seq_len=1024,
        K_train=2,
        steps=2,
        wall_clock_s=round(time.perf_counter() - t0, 1),
        tokens_per_sec_train=10.0,
        metrics={"val_metric_name": "smoke_bpb", "val_1x": 1.0, "val_2x": 1.0, "val_4x": None, "val_8x": None,
                 "ood_drop_4x": None, "q15_metric": None, "w8a8_metric": None, "w4a4_metric": None},
        physics_audit={"v3_arm2_s1_arm4_s2": True, "max_v_id_skip": chk["max_v_id_skip"]},
    )
    ok_r, errs_r = validate_receipt_v2(rec)
    assert ok_r, f"Schema v2.0 failed: {errs_r}"

    oov_eps = [sample_round11_tool_episode(tok, te_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng, forced_type="evicted_escalate")]
    ev = evaluate_closed_loop_agent(m, tok, oov_eps, _FALLBACK_PROSE_SENTS, 1, 1, torch.device("cpu"), K_top=1, batch_size=1, max_seq_cap=120)

    print(
        f"ROUND 11 (arm2+arm4) SMOKE PASS ({time.perf_counter()-t0:.1f}s) | params={n_p:,} | dedup_fp16={size_mb} MB (<100MB={chk['under_100mb']}) "
        f"| strict=True OK | norm_drift(K=2)={chk['norm_drift_k2']:.2e} | max_skip={chk['max_v_id_skip']}<=1.25 "
        f"| Schema v2.0 PASS | closed_loop_eval OK (mean_tok={ev['mean_tok']})",
        flush=True,
    )


# =============================================================================
# 6. Main Colab A100/L4 Production Runner (Stage 1 `arm2` + Stage 2 `arm4` + Self-Audit!)
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--init-ckpt", type=str, default="", help="Optional Track 8C / prior FP16 checkpoint to warm-start from")
    ap.add_argument("--resume", action="store_true", help="Resume Stage 1/Stage 2 automatically from `<out-dir>` if present")
    ap.add_argument("--skip-stage1", action="store_true", help="Skip Stage 1 and run Stage-2 Agent FT directly from `--init-ckpt`")
    ap.add_argument("--skip-stage2", action="store_true", help="Run Stage 1 pretraining only")
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/Spinor-LLG-Lab/round11_48m_v3")
    ap.add_argument("--data-dir", type=str, default="/content/data_round11_250m")
    ap.add_argument("--corpus-mb", type=float, default=850.0)
    ap.add_argument("--steps", type=int, default=12500, help="Stage-1 steps (12,500 x 16 x 1,024 = 204.8M new tokens; +49M Track 8C = 254M!)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=8.0e-4, help="Stage-1 peak LR (8e-4 warm-start / 1e-3 fresh)")
    ap.add_argument("--v3-loop-start", type=float, default=0.75, help="Fraction of Stage 1 where arm2 K_top in {1,2,3} activates")
    ap.add_argument("--lambda-fp-stage1", type=float, default=0.05, help="Exp 24D arm2 Stage-1 fixed-point MSE weight (strictly k >= 2!)")
    ap.add_argument("--max-skip-pretrain", type=float, default=1.35, help="Pretraining Contraction Guard cap on v_id_skip & alpha_sp_res")
    ap.add_argument("--save-every", type=int, default=2500, help="Periodic crash-safe Drive save cadence during Stage 1")
    ap.add_argument("--agent-steps", type=int, default=1200, help="Stage-2 live tool-agent steps (1,200 x 16 x 512)")
    ap.add_argument("--agent-batch-size", type=int, default=16)
    ap.add_argument("--agent-grad-accum", type=int, default=1)
    ap.add_argument("--agent-seq-len", type=int, default=512)
    ap.add_argument("--agent-lr", type=float, default=7.5e-4)
    ap.add_argument("--lambda-fp-ce-stage2", type=float, default=0.35, help="Exp 24D arm4 Stage-2 detached 1-step CE weight")
    ap.add_argument("--lambda-fp-stage2", type=float, default=0.30, help="Exp 24D arm4 Stage-2 detached 1-step state MSE weight (0.25-0.35)")
    ap.add_argument("--max-skip-agent", type=float, default=1.25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_name = f"colab_{torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}"
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = CleanRoomTokenizerAdapter(tok_path)
    train_prefixes, test_prefixes = tok.build_disjoint_pools()

    meta = build_round11_mixed_corpus(args.data_dir, tok_path, target_mb=args.corpus_mb, seed=args.seed)
    tr_ids = np.memmap(os.path.join(args.data_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    val_eng = np.fromfile(os.path.join(args.data_dir, "val_english_ids.bin"), dtype=np.uint16)
    val_code = np.fromfile(os.path.join(args.data_dir, "val_code_ids.bin"), dtype=np.uint16)
    val_math = np.fromfile(os.path.join(args.data_dir, "val_math_ids.bin"), dtype=np.uint16)
    prose_pool_path = os.path.join(args.data_dir, "agent_prose_pool.json")
    prose_pool = json.load(open(prose_pool_path, "r", encoding="utf-8")) if os.path.exists(prose_pool_path) else list(_FALLBACK_PROSE_SENTS)
    if len(prose_pool) < 64:
        prose_pool.extend(_FALLBACK_PROSE_SENTS)

    model = build_48m_v3_model(target_params=48_000_000, use_triton=True).to(device)
    n_params, _ = count_params(model)
    summary: Dict[str, Any] = {
        "round": "round11_48m_v3",
        "recipe": "exp24d_arm2_stage1_plus_arm4_detached_stage2_fused_dm",
        "env": env_name,
        "params": int(n_params),
        "args": vars(args),
        "corpus_meta": meta,
    }

    # Optional warm-start or crash-safe Stage-1/Stage-2 resume!
    base_ckpt_path = os.path.join(args.out_dir, "trotter_4x1_v3_bpe_48m_base_s42.pt")
    latest_s1_path = os.path.join(args.out_dir, "ckpt_stage1_latest.pt")
    start_step = 0
    if args.resume and os.path.exists(base_ckpt_path) and not args.skip_stage1:
        load_dedup_into_model(model, base_ckpt_path)
        args.skip_stage1 = True
        print(f"[Resume] Stage-1 base checkpoint already exists ({base_ckpt_path}) -> skipping Stage 1, resuming into Stage 2!", flush=True)
    elif args.resume and os.path.exists(latest_s1_path) and not args.skip_stage1:
        ck_r = load_dedup_into_model(model, latest_s1_path)
        start_step = int(ck_r.get("step", 0))
        print(f"[Resume] Loaded crash-safe Stage-1 checkpoint at step {start_step}/{args.steps}!", flush=True)
    elif args.init_ckpt and os.path.exists(args.init_ckpt):
        load_dedup_into_model(model, args.init_ckpt)
        _apply_contraction_guard(model, max_skip=args.max_skip_pretrain)
        print(f"[WarmStart] Loaded initial checkpoint: {args.init_ckpt}", flush=True)

    # -------------------------------------------------------------------------
    # STAGE 1: Scaled Mixed-Domain Pretraining + Exp 24D `arm2` Prose Champion
    # -------------------------------------------------------------------------
    if not args.skip_stage1:
        opt = make_v22_adamw(model, lr=args.lr, wd=0.01)
        swa = SWAAccumulator()
        rng = np.random.default_rng(args.seed + 1101)
        max_s = len(tr_ids) - args.seq_len - 1
        loop_step = int(args.v3_loop_start * args.steps)
        quench_step = int(0.80 * args.steps)

        print(
            f"=== Round 11 Stage 1 (Exp 24D arm2): 48.0M TrotterSpinor v3 ({n_params:,}p, {env_name}, "
            f"steps={start_step}->{args.steps}, B={args.batch_size}x{args.grad_accum}, T={args.seq_len}, "
            f"v3_loop@{loop_step}, lam_fp={args.lambda_fp_stage1}, guard<={args.max_skip_pretrain}) ===",
            flush=True,
        )
        t0 = time.perf_counter()
        model.train()
        for step in range(start_step, args.steps):
            lr = args.lr * wsd_lr_factor(step, args.steps, warmup_frac=0.05, quench_start=0.80, min_ratio=0.03)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)

            # Sample `K_top` in final 25% of Stage 1 (`50% K=1, 35% K=2, 15% K=3`, exact `arm2`!)
            if step >= loop_step:
                r_k = float(rng.random())
                k_top = 1 if r_k < 0.50 else (2 if r_k < 0.85 else 3)
            else:
                k_top = 1

            ce_acc = 0.0
            fp_acc = 0.0
            for _ in range(args.grad_accum):
                starts = rng.integers(0, max_s, size=args.batch_size)
                xb = torch.from_numpy(np.stack([tr_ids[s : s + args.seq_len].astype(np.int64) for s in starts], axis=0)).to(device)
                yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + args.seq_len + 1].astype(np.int64) for s in starts], axis=0)).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = forward_v3_ktop(model, xb, K_top=k_top, return_state=(k_top >= 2))
                    ce = F.cross_entropy(out["logits"].reshape(-1, 8192), yb.reshape(-1))
                    loss = ce
                    fp_val = 0.0
                    if k_top >= 2:
                        # Exact Exp 24D `arm2` (#1 prose winner): supervise tick-1 CE + strictly k>=2 contraction!
                        ticks = out["top_ticks"]
                        tau = model.tau_out.clamp(0.25, 10.0)
                        pre_1 = tau * ticks[0].reshape(xb.size(0), xb.size(1), model.d_model).to(model.readout.weight.dtype)
                        ce_1 = F.cross_entropy(model.readout(pre_1).reshape(-1, 8192), yb.reshape(-1))
                        s_det = ticks[-1].detach()
                        s_ex, _ = step_block_v3(model, model.blocks[-1], s_det, out["s_before_top"].detach())
                        fp_terms = [(ticks[i].float() - ticks[i - 1].float().detach()).pow(2).mean() for i in range(1, len(ticks))]
                        fp_terms.append((s_ex.float() - s_det.float()).pow(2).mean())
                        l_fp = sum(fp_terms) / float(len(fp_terms))
                        loss = loss + 0.25 * ce_1 + args.lambda_fp_stage1 * l_fp
                        fp_val = float(l_fp.item())
                    loss = loss / float(args.grad_accum)
                loss.backward()
                ce_acc += float(ce.item()) / float(args.grad_accum)
                fp_acc += fp_val / float(args.grad_accum)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            _apply_contraction_guard(model, max_skip=args.max_skip_pretrain)

            if step >= quench_step and (step % 20 == 0 or step == args.steps - 1):
                swa.update(model)

            if (step + 1) % 250 == 0 or step == start_step:
                el = time.perf_counter() - t0
                toks_done = (step - start_step + 1) * args.batch_size * args.grad_accum * args.seq_len
                vram = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device.type == "cuda" else 0.0
                print(
                    f"  [S1] step {step+1:5d}/{args.steps} | K={k_top} | lr={lr:.2e} | ce={ce_acc:.4f} | fp={fp_acc:.4f} "
                    f"| {toks_done/max(1e-3,el)/1e3:.1f}k tok/s | VRAM={vram:.0f} MB",
                    flush=True,
                )

            if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
                save_dedup_fp16_checkpoint(model, latest_s1_path, {"model_name": "trotter_4x1_v3_bpe_48m_base", "step": step + 1})
                print(f"  [S1] Crash-safe checkpoint updated -> {latest_s1_path} (step {step+1})", flush=True)

        swa.apply_to(model)
        _apply_contraction_guard(model, max_skip=args.max_skip_pretrain)
        s1_wall = round(time.perf_counter() - t0, 1)

        # Stage-1 Anti-Overthinking Domain-Split Eval across `K_top = 1, 2, 4, 8`!
        s1_eval: Dict[str, Any] = {}
        for kt in (1, 2, 4, 8):
            s1_eval[f"K{kt}"] = {
                "english_1x": eval_domain_bpb_v3(model, val_eng, meta["english"]["val_bpt"], 1024, 16, device, K_top=kt),
                "english_2x": eval_domain_bpb_v3(model, val_eng, meta["english"]["val_bpt"], 2048, 8, device, K_top=kt),
                "code_1x": eval_domain_bpb_v3(model, val_code, meta["code"]["val_bpt"], 1024, 12, device, K_top=kt),
                "math_1x": eval_domain_bpb_v3(model, val_math, meta["math"]["val_bpt"], 1024, 12, device, K_top=kt),
            }
            print(
                f"  [S1 Eval K_top={kt}] Eng 1x/2x={s1_eval[f'K{kt}']['english_1x']['bpb']}/{s1_eval[f'K{kt}']['english_2x']['bpb']} "
                f"| Code={s1_eval[f'K{kt}']['code_1x']['bpb']} | Math={s1_eval[f'K{kt}']['math_1x']['bpb']} "
                f"| fp_delta={s1_eval[f'K{kt}']['english_1x']['fp_delta_last']}",
                flush=True,
            )

        # Qualitative eye-test (verify repetition loops are gone!)
        s1_completions = {
            "english_stem": greedy_complete(model, tok, "The Chandrasekhar limit is the maximum mass of a stable white dwarf star, ", device, max_new=44, K_top=2),
            "python_code": greedy_complete(model, tok, "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n", device, max_new=44, K_top=2),
            "symbolic_math": greedy_complete(model, tok, "Problem: A train travels 180 km in 3 hours. Find its average speed.\nSolution: ", device, max_new=44, K_top=2),
        }
        for k_c, v_c in s1_completions.items():
            print(f"  [S1 Gen K=2 | {k_c}] {v_c!r}", flush=True)

        size_s1_mb = save_dedup_fp16_checkpoint(model, base_ckpt_path, {
            "model_name": "trotter_4x1_v3_bpe_48m_base",
            "seed": args.seed,
            "params": int(n_params),
            "v3_recipe": "exp24d_arm2_kge2",
            "stage1_steps": args.steps,
            "warm_start_ckpt": args.init_ckpt or None,
            "corpus_meta": meta,
            "val_bpb_by_ktop": s1_eval,
        })
        reload_s1 = verify_strict_cpu_reload(base_ckpt_path)

        # Zero-shot Full-PT-W4 + DoubleHad32 check on English val (512t)
        m_cpu_base = TiedTrotterSpinorV22(vocab_size=8192, n_heads=352, d_ff=int(model.blocks[0].out_field.in_features),
                                          layer_splits=[tuple(s) for s in model.layer_splits],
                                          cluster_schedule=[tuple(c) for c in model.cluster_schedule],
                                          lam_min=0.002, dm_chiral=True).eval()
        load_dedup_into_model(m_cpu_base, base_ckpt_path)
        U_dh = build_orthogonal_rotation(m_cpu_base.d_model, "double_hadamard_32", seed=2301)
        mq_pt4, hks_pt4 = make_full_quant_with_rotated_readout(m_cpu_base, U_dh, quant_mode="pt_w4a4")
        mq_pt4 = mq_pt4.to(device)
        mq_pt4.readout.U_T = mq_pt4.readout.U_T.to(device)
        mq_pt4.readout.W_q = mq_pt4.readout.W_q.to(device)
        if mq_pt4.readout.bias is not None:
            mq_pt4.readout.bias = mq_pt4.readout.bias.to(device)
        try:
            full_pt4_dh_bpb = eval_domain_bpb_v3(mq_pt4, val_eng, meta["english"]["val_bpt"], 512, 8, device, K_top=1)["bpb"]
        finally:
            for h in hks_pt4:
                h.remove()
            del mq_pt4, m_cpu_base
            if device.type == "cuda":
                torch.cuda.empty_cache()

        rec_s1 = make_receipt_v2(
            sprint="round11_48m_v3_colab",
            experiment="round11_stage1_48m_v3_mixed_pretrain",
            env=env_name,
            model="trotter_4x1_v3_bpe_48m_base",
            seed=args.seed,
            params_neural=int(n_params),
            train_seq_len=args.seq_len,
            K_train=3,
            steps=args.steps,
            wall_clock_s=s1_wall,
            tokens_per_sec_train=round(((args.steps - start_step) * args.batch_size * args.grad_accum * args.seq_len) / max(1.0, s1_wall), 1),
            metrics={
                "val_metric_name": "mixed_domain_bpb_v3_ktop_english_code_math",
                "val_1x": s1_eval["K1"]["english_1x"]["bpb"],
                "val_2x": s1_eval["K1"]["english_2x"]["bpb"],
                "val_4x": None,
                "val_8x": None,
                "ood_drop_4x": None,
                "q15_metric": None,
                "w8a8_metric": None,
                "w4a4_metric": full_pt4_dh_bpb,
                "val_k2_eng_1x_bpb": s1_eval["K2"]["english_1x"]["bpb"],
                "val_k4_eng_1x_bpb": s1_eval["K4"]["english_1x"]["bpb"],
                "val_k8_eng_1x_bpb": s1_eval["K8"]["english_1x"]["bpb"],
                "val_code_1x_bpb": s1_eval["K1"]["code_1x"]["bpb"],
                "val_math_1x_bpb": s1_eval["K1"]["math_1x"]["bpb"],
                "ckpt_dedup_fp16_mb": size_s1_mb,
            },
            physics_audit={
                "dm_chiral": True,
                "fused_dm_cayley_triton": bool(_HAS_FUSED_V3_GPU and device.type == "cuda"),
                "wsd_swa": True,
                "v3_recipe": "exp24d_arm2_kge2",
                "tau_out": round(float(model.tau_out.item()), 4),
                "strict_cpu_reload": reload_s1,
            },
        )
        ok_1, err_1 = validate_receipt_v2(rec_s1)
        assert ok_1, f"Stage-1 receipt invalid: {err_1}"
        save_receipt_v2(rec_s1, os.path.join(args.out_dir, "trotter_4x1_v3_bpe_48m_base_s42.result_v2.json"))
        summary["stage1"] = {
            "wall_s": s1_wall,
            "ckpt_mb": size_s1_mb,
            "strict_cpu_reload": reload_s1,
            "full_pt4_dh32_eng_512_bpb": full_pt4_dh_bpb,
            "eval_by_ktop": s1_eval,
            "qualitative_completions_k2": s1_completions,
        }

    # -------------------------------------------------------------------------
    # STAGE 2: Live 5-Family Tool-Agent + Exp 24D `arm4` Detached Fixed-Point FT
    # -------------------------------------------------------------------------
    if not args.skip_stage2:
        opt_a = make_v22_adamw(model, lr=args.agent_lr, wd=0.01)
        swa_a = SWAAccumulator()
        rng_a = np.random.default_rng(args.seed + 2202)
        pad_id = tok.token_to_id("<|pad|>")
        max_s_a = len(tr_ids) - args.agent_seq_len - 1
        n_prose = max(1, int(round(0.20 * args.agent_batch_size)))  # 20% mixed prose/code/math replay!
        n_tool = args.agent_batch_size - n_prose

        print(
            f"=== Round 11 Stage 2 (Exp 24D arm4 detached FP): 48.0M TrotterSpinor v3 Live Tool-Agent FT "
            f"(steps={args.agent_steps}, B={args.agent_batch_size}x{args.agent_grad_accum}, T={args.agent_seq_len}, "
            f"K in {{1,2}}, fp_ce={args.lambda_fp_ce_stage2}, fp_s={args.lambda_fp_stage2}, guard<={args.max_skip_agent}) ===",
            flush=True,
        )
        t1 = time.perf_counter()
        model.train()
        for step in range(args.agent_steps):
            lr = args.agent_lr * wsd_lr_factor(step, args.agent_steps, warmup_frac=0.05, quench_start=0.80, min_ratio=0.04)
            for pg in opt_a.param_groups:
                pg["lr"] = lr
            opt_a.zero_grad(set_to_none=True)

            # Exp 24D `arm4` lock: sample strictly `K_top in {1, 2}` (NO K=3 unrolled backprop!)
            k_top = 1 if float(rng_a.random()) < 0.50 else 2
            ce_tool_acc = ce_prose_acc = fp_s_acc = 0.0
            for _ in range(args.agent_grad_accum):
                x_np = np.full((args.agent_batch_size, args.agent_seq_len), pad_id, dtype=np.int64)
                y_np = np.full((args.agent_batch_size, args.agent_seq_len), -100, dtype=np.int64)

                p_starts = rng_a.integers(0, max_s_a, size=n_prose)
                for b_i, st in enumerate(p_starts):
                    x_np[b_i] = tr_ids[st : st + args.agent_seq_len].astype(np.int64)
                    y_np[b_i] = tr_ids[st + 1 : st + args.agent_seq_len + 1].astype(np.int64)

                for i_t in range(n_tool):
                    b_i = n_prose + i_t
                    ep = sample_round11_tool_episode(tok, train_prefixes, 100, 999, prose_pool, rng_a, n_sents_lo=1, n_sents_hi=2)
                    tids, am = ep["tok_ids"], ep["agent_mask"]
                    L = min(args.agent_seq_len, len(tids) - 1)
                    x_np[b_i, :L] = tids[:L]
                    for ti in range(L):
                        if am[ti + 1]:
                            y_np[b_i, ti] = tids[ti + 1]

                xb = torch.from_numpy(x_np).to(device)
                yb = torch.from_numpy(y_np).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = forward_v3_ktop(model, xb, K_top=k_top, return_state=True)
                    lg = out["logits"]
                    ce_p = F.cross_entropy(lg[:n_prose].reshape(-1, 8192), yb[:n_prose].reshape(-1), ignore_index=-100)
                    ce_t = F.cross_entropy(lg[n_prose:].reshape(-1, 8192), yb[n_prose:].reshape(-1), ignore_index=-100)

                    # Exact Exp 24D `arm4` detached 1-step fixed-point readout CE + state contraction!
                    s_det = out["state"].detach()
                    anc_det = out["s_before_top"].detach()
                    s_ex, _ = step_block_v3(model, model.blocks[-1], s_det, anc_det)
                    tau = model.tau_out.clamp(0.25, 10.0)
                    lg_ex = model.readout(tau * s_ex.reshape(xb.size(0), xb.size(1), model.d_model).to(model.readout.weight.dtype))
                    ce_p_ex = F.cross_entropy(lg_ex[:n_prose].reshape(-1, 8192), yb[:n_prose].reshape(-1), ignore_index=-100)
                    ce_t_ex = F.cross_entropy(lg_ex[n_prose:].reshape(-1, 8192), yb[n_prose:].reshape(-1), ignore_index=-100)
                    l_fp_ce = 0.90 * ce_t_ex + 0.10 * ce_p_ex
                    l_fp_s = (s_ex.float() - s_det.float()).pow(2).mean()

                    loss = (
                        0.90 * ce_t
                        + 0.10 * ce_p
                        + 0.02 * out["rho_term"]
                        + args.lambda_fp_ce_stage2 * l_fp_ce
                        + args.lambda_fp_stage2 * l_fp_s
                    ) / float(args.agent_grad_accum)
                loss.backward()
                ce_tool_acc += float(ce_t.item()) / float(args.agent_grad_accum)
                ce_prose_acc += float(ce_p.item()) / float(args.agent_grad_accum)
                fp_s_acc += float(l_fp_s.item()) / float(args.agent_grad_accum)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_a.step()
            _apply_contraction_guard(model, max_skip=args.max_skip_agent)
            if step >= int(0.82 * args.agent_steps) and (step % 10 == 0 or step == args.agent_steps - 1):
                swa_a.update(model)

            if (step + 1) % 200 == 0 or step == 0:
                print(
                    f"  [S2-Agent] step {step+1:4d}/{args.agent_steps} | K={k_top} | lr={lr:.2e} "
                    f"| ce_tool={ce_tool_acc:.4f} | ce_prose={ce_prose_acc:.4f} | fp_s={fp_s_acc:.4f} ({time.perf_counter()-t1:.0f}s)",
                    flush=True,
                )

        swa_a.apply_to(model)
        _apply_contraction_guard(model, max_skip=args.max_skip_agent)
        s2_wall = round(time.perf_counter() - t1, 1)

        # Closed-Loop Live Evaluation: Regime A (Zero-Shot OOV `575` unseen words!) & Regime B across `1x / 2x / 4x OOD` & `K_top = 1, 2, 4`!
        eval_agent: Dict[str, Any] = {}
        for reg_name, pref_pool, base_seed in [("regime_a_oov", test_prefixes, 6777), ("regime_b_id", train_prefixes, 7777)]:
            eval_agent[reg_name] = {}
            for sc_name, (ns_lo, ns_hi), n_ep in [("1x", (1, 1), 64), ("2x", (2, 3), 64), ("4x", (5, 7), 64)]:
                ep_rng = np.random.default_rng(base_seed + ns_lo * 100)
                fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
                eps_eval = [
                    sample_round11_tool_episode(tok, pref_pool, 100, 999, prose_pool, ep_rng, ns_lo, ns_hi, forced_type=fams[i % len(fams)])
                    for i in range(n_ep)
                ]
                eval_agent[reg_name][sc_name] = {}
                for kt in (1, 2, 4):
                    r_ev = evaluate_closed_loop_agent(model, tok, eps_eval, prose_pool, ns_lo, ns_hi, device, K_top=kt, seed=8900 + ns_lo)
                    eval_agent[reg_name][sc_name][f"K{kt}"] = r_ev
                    print(
                        f"  [S2 Eval | {reg_name:12s} | {sc_name} | K={kt}] all={100*r_ev['all_acc']:5.1f}% "
                        f"| mean_tok={r_ev['mean_tok']:5.1f} | branch={r_ev['branch_routing']} | by_type={r_ev['by_type']}",
                        flush=True,
                    )

        prose_ret = eval_domain_bpb_v3(model, val_eng, meta["english"]["val_bpt"], 1024, 16, device, K_top=1)["bpb"]
        agent_ckpt_path = os.path.join(args.out_dir, "trotter_4x1_v3_bpe_48m_agent_s42.pt")
        size_s2_mb = save_dedup_fp16_checkpoint(model, agent_ckpt_path, {
            "model_name": "trotter_4x1_v3_bpe_48m_agent",
            "seed": args.seed,
            "params": int(n_params),
            "v3_fp_k_ge_2": True,
            "agent_steps": args.agent_steps,
            "prose_retention_eng_1x_bpb": prose_ret,
            "eval_agent": eval_agent,
        })
        reload_s2 = verify_strict_cpu_reload(agent_ckpt_path)

        rec_s2 = make_receipt_v2(
            sprint="round11_48m_v3_colab",
            experiment="round11_stage2_48m_v3_tool_agent",
            env=env_name,
            model="trotter_4x1_v3_bpe_48m_agent",
            seed=args.seed,
            params_neural=int(n_params),
            train_seq_len=args.agent_seq_len,
            K_train=2,
            steps=args.agent_steps,
            wall_clock_s=s2_wall,
            tokens_per_sec_train=round((args.agent_steps * args.agent_batch_size * args.agent_grad_accum * args.agent_seq_len) / max(1.0, s2_wall), 1),
            metrics={
                "val_metric_name": "regime_a_oov_5family_1x_2x_4x_acc",
                "val_1x": eval_agent["regime_a_oov"]["1x"]["K1"]["all_acc"],
                "val_2x": eval_agent["regime_a_oov"]["2x"]["K1"]["all_acc"],
                "val_4x": eval_agent["regime_a_oov"]["4x"]["K1"]["all_acc"],
                "val_8x": None,
                "ood_drop_4x": round(eval_agent["regime_a_oov"]["1x"]["K1"]["all_acc"] - eval_agent["regime_a_oov"]["4x"]["K1"]["all_acc"], 4),
                "q15_metric": None,
                "w8a8_metric": None,
                "w4a4_metric": None,
                "regA_4x_K2_acc": eval_agent["regime_a_oov"]["4x"]["K2"]["all_acc"],
                "regB_1x_K1_acc": eval_agent["regime_b_id"]["1x"]["K1"]["all_acc"],
                "regB_4x_K1_acc": eval_agent["regime_b_id"]["4x"]["K1"]["all_acc"],
                "regB_4x_K2_acc": eval_agent["regime_b_id"]["4x"]["K2"]["all_acc"],
                "prose_retention_eng_1x_bpb": prose_ret,
                "ckpt_dedup_fp16_mb": size_s2_mb,
            },
            physics_audit={
                "dm_chiral": True,
                "v3_fp_k_ge_2": True,
                "tau_out": round(float(model.tau_out.item()), 4),
                "strict_cpu_reload": reload_s2,
            },
        )
        ok_2, err_2 = validate_receipt_v2(rec_s2)
        assert ok_2, f"Stage-2 receipt invalid: {err_2}"
        save_receipt_v2(rec_s2, os.path.join(args.out_dir, "trotter_4x1_v3_bpe_48m_agent_s42.result_v2.json"))
        summary["stage2"] = {
            "wall_s": s2_wall,
            "ckpt_mb": size_s2_mb,
            "strict_cpu_reload": reload_s2,
            "prose_retention_eng_1x_bpb": prose_ret,
            "eval_agent": eval_agent,
        }

    sum_path = os.path.join(args.out_dir, "round11_48m_v3_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== ROUND 11 COMPLETE! Summary saved -> {sum_path} ===", flush=True)


if __name__ == "__main__":
    main()
