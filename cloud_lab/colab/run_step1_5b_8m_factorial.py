"""
Step 1.5b — Turnkey `8M` Non-Embedding-Matched `2^3` Factorial Screen (`Spinor v4` / `M3c` + Opus R17 Adoptions)
================================================================================================================
Portable across Local PC RTX 4060 and Colab T4 / L4 / A100 / H100 (and CPU `--smoke-test`).
Strictly inside `cloud_lab/colab/` (ZERO edits to `gpu_lab/`, ZERO `.pt` files committed to Git).

Fixed Upgrades Across ALL 8 Cells (Opus R17 Q2 & Q3):
  1. Smooth rapidity cap in frame-free 3D `SL(2, C)` + Gibbs purity tick:
       `u = softplus(raw_a) * |H|`,  `a = a_max * tanh(u / a_max)`  (`a_max = 1.2`, `da/du = 1 - (a/1.2)^2`)
     (Custom SM 8.0+ Triton fwd/bwd kernel with auto-verified parity `< 1e-5` & safe PyTorch fallback!)
  2. `V32HybridMuonAdamW` (`base_lr=0.020, muon_lr=0.032, wd=0.05`, `sqrt(d_out/d_in)`) **UNCHANGED**
     (`b_g, b_u` biases routed to AdamW `wd=0.0`; WSD + SWA + compute-matched `10%`-tail `Dual-D4 PC` STE QAT).

Exact `2^3 = 8` Non-Embedding-Matched Cells (`4.867M - 4.888M` non-embed params, `<= 0.45%` spread):
  - Factor A (`depth`):
      * `L4`  : `L=4,  H=128 (d=384), n_ewald=48, n_delta=80 (Nc=5, g=16), d_k=48, d_ff=376` (`4.883M`)
      * `L12` : `L=12, H=72  (d=216), n_ewald=24, n_delta=48 (Nc=3, g=16), d_k=48, d_ff=224` (`4.867M`)
  - Factor B (`ffn`):
      * `bglu`  : `W_down(tanh(W_g m) * tanh(W_u m))` (`bias=False`)
      * `cbglu` : `W_down(tanh(W_g m + b_g) * tanh(W_u m + b_u) - tanh(b_g) * tanh(b_u))` (0-init biases!)
  - Factor C (`window`):
      * `win0` : all `L` blocks use `Ewald + DeltaProduct-2`
      * `win1` : block `L // 2` uses `SharedKVWindowGlialField(W=512, n_qh=8, n_kvh=4, d_hd=32)` (`256 KB` BF16
                 strict `O(1)` ring buffer!) with exact iso-param `d_ff` (`712` at `L=4`, `280` at `L=12`).

Evaluations & Probes Logged Per `(cell, seed)`:
  - `3-Domain` (`Wiki`, `Code`, `Math`) BF16, `0-QAT Dual-D4 PC`, and compute-matched `10%-QAT Dual-D4 PC` BPB
  - Matched `4x OOD Non-Abelian S_3` (`% seeds >= 90%`, median, range, mean) + `4x OOD KV Overwrite`
  - In-Window `256`-Token Multi-Span Copy (`T_seq=512`, distance `128..384 <= 512`)
  - All 5 Opus R17 Diagnostic Probes (`chi_per_tick`, `a/c/p` quantiles, `const_heads_gt_070`,
    `ffn_sat_gt2_pct`, `wdown_dead_10pct`)

Outputs (strictly inside `--out-dir`):
  - `step1_5b_8m_factorial.json` (with full `2^3` main effects, interactions, Opus Q1/Q2 verdicts & winner)
  - `step1_5b_8m_factorial.result_v2.json` (validated Schema v2.0 receipt)
"""

from __future__ import annotations
import argparse
import copy
import glob
import hashlib
import json
import math
import os
import random
import shutil
import sys
import sysconfig
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CLOUD_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_CLOUD_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.colab.run_round15_1d_exp37c_fix_and_37d_colab import (  # noqa: E402
    ALPHA_ID_TO_SLOT,
    CleanRoomTokenizerAdapter,
    get_amp_ctx_and_scaler,
)
from cloud_lab.exp23c_slop_filter_and_carbonbrain_v5 import filter_track8c_doc  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import quantize_dual_shell_d4_tensor  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import sample_kv_recall_batch, sample_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from models import bound_field_so3, normalize_s2  # noqa: E402

# Optional read-only GPU Triton fast paths (never modifies gpu_lab/)
_HAS_TRITON = False
_gpu_dp2_wy_scan = None
_gpu_ewald_scan = None
_gpu_cluster_delta_scan = None
_gpu_wy_cluster_delta_train = None
try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    libdevice = None

if torch.cuda.is_available() and _HAS_TRITON:
    try:
        from gpu_lab.kernels.triton_spinor_ops import triton_cluster_delta_scan as _gpu_cluster_delta_scan  # noqa: E402
        from gpu_lab.kernels.triton_spinor_ops import triton_ewald_scan as _gpu_ewald_scan  # noqa: E402
        from gpu_lab.kernels.triton_spinor_v4 import deltaproduct2_wy_scan as _gpu_dp2_wy_scan  # noqa: E402
        from gpu_lab.kernels.triton_wy_prefill import triton_wy_cluster_delta_train as _gpu_wy_cluster_delta_train  # noqa: E402
    except Exception as _exc:
        print(f"[Warn] Using pure-PyTorch temporal scans on CUDA ({type(_exc).__name__}: {_exc})", flush=True)


# =============================================================================
# 0. VM Max-Power Config, Atomic Mirroring & Fast 3-Domain Corpus Builder
# =============================================================================

_CUDA_MAJOR = 0
if torch.cuda.is_available():
    _CUDA_MAJOR = int(torch.cuda.get_device_capability(0)[0])


def configure_vm_max_power(device: torch.device) -> Dict[str, Any]:
    """Unlock all Tensor-Core, TF32, cuDNN, tokenizer, and CPU threads on the VM."""
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    n_cpu = max(2, os.cpu_count() or 4)
    torch.set_num_threads(n_cpu)
    info: Dict[str, Any] = {
        "gpu_name": "CPU (smoke-test)",
        "cc": "cpu",
        "vram_gib": 0.0,
        "sm_count": 0,
        "l2_mib": 0.0,
        "tf32_enabled": False,
        "cpu_count": int(n_cpu),
        "torch_version": str(torch.__version__),
        "triton_enabled": bool(_HAS_TRITON),
    }
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        props = torch.cuda.get_device_properties(device)
        l2_bytes = getattr(props, "L2_cache_size", 0)
        info.update({
            "gpu_name": str(props.name),
            "cc": f"{props.major}.{props.minor}",
            "vram_gib": round(props.total_memory / (1024.0 ** 3), 2),
            "sm_count": int(props.multi_processor_count),
            "l2_mib": round(l2_bytes / (1024.0 ** 2), 2),
            "tf32_enabled": True,
        })
    return info


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def _atomic_write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    clean = _sanitize_json_obj(obj)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _mirror_file(src: str, mirror_dir: str, subdir: str = "") -> None:
    if not mirror_dir or not os.path.exists(src):
        return
    dst_dir = os.path.join(mirror_dir, subdir) if subdir else mirror_dir
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, os.path.basename(src))
    tmp = f"{dst}.tmp.{os.getpid()}"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _resolve_token_id_from_json(tok_path: str, token_str: str, default: int = 12) -> int:
    try:
        with open(tok_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            for entry in raw.get("added_tokens", []):
                if entry.get("content") == token_str and "id" in entry:
                    return int(entry["id"])
            vocab = raw.get("model", {}).get("vocab", raw.get("vocab", {}))
            if isinstance(vocab, dict) and token_str in vocab:
                return int(vocab[token_str])
    except Exception:
        pass
    return int(default)


class _FastEncItem:
    __slots__ = ("ids",)

    def __init__(self, ids: List[int]):
        self.ids = ids


class _FastTokWrapper:
    """Uses multi-threaded Rust `tokenizers.Tokenizer` when available, avoiding Python 3.13 `token_to_id` quirks."""

    def __init__(self, tok_path: str):
        self.eos_id = _resolve_token_id_from_json(tok_path, "<END>", default=12)
        self._rust_tok = None
        self._fallback = None
        try:
            from tokenizers import Tokenizer
            t = Tokenizer.from_file(tok_path)
            if hasattr(t, "compile") and not hasattr(t, "encode"):
                t = t.compile()
            if hasattr(t, "encode") and hasattr(t, "encode_batch"):
                self._rust_tok = t
        except Exception:
            self._rust_tok = None
        if self._rust_tok is None:
            self._fallback = CleanRoomTokenizerAdapter(tok_path)
            try:
                self.eos_id = self._fallback.token_to_id("<END>") or self.eos_id
            except Exception:
                pass

    def encode_ids(self, txt: str) -> List[int]:
        if self._rust_tok is not None:
            return list(self._rust_tok.encode(txt).ids)
        return self._fallback.encode_ids(txt)

    def encode_batch_ids(self, txts: List[str]) -> List[List[int]]:
        if self._rust_tok is not None:
            return [list(e.ids) for e in self._rust_tok.encode_batch(txts)]
        return [self._fallback.encode_ids(t) for t in txts]


def _gen_sympy_math_docs_fast(
    rng: random.Random,
    target_bytes: int,
    var_names: Tuple[str, ...],
    val_mode: bool = False,
) -> Tuple[List[str], int]:
    """Identical output distribution to `_gen_sympy_math_docs`, canonically memoized over `(a, b, c)`."""
    canon_x = sp.Symbol("x")
    poly_cache: Dict[Tuple[int, int, int], Tuple[str, str, str]] = {}
    docs: List[str] = []
    tot_b = 0
    primes = [17, 19, 23, 29, 31, 37] if not val_mode else [53, 59, 61, 67, 71]
    idx = 0
    n_v = len(var_names)
    while tot_b < target_bytes:
        fam = idx % 3
        idx += 1
        xv, yv = var_names[idx % n_v], var_names[(idx + 1) % n_v]
        if fam == 0:
            a, b, c = rng.randint(1, 7), rng.randint(-7, 7), rng.randint(-7, 7)
            key = (a, b, c)
            cached = poly_cache.get(key)
            if cached is None:
                expr = a * canon_x**3 + b * canon_x**2 + c * canon_x
                cached = (str(expr), str(sp.diff(expr, canon_x)), str(sp.integrate(expr, canon_x)))
                poly_cache[key] = cached
            e_s = cached[0].replace("x", xv)
            d_s = cached[1].replace("x", xv)
            i_s = cached[2].replace("x", xv)
            txt = f"Problem: Differentiate and integrate f({xv}) = {e_s}.\nStep 1: f'({xv}) = {d_s}.\nStep 2: F({xv}) = {i_s} + C.\nFinal: {d_s}."
        elif fam == 1:
            p = rng.choice(primes)
            a = rng.randint(2, p - 1)
            e = rng.randint(3, 12)
            pe = pow(a, e, p)
            inv = pow(a, -1, p)
            txt = f"Problem: Compute {a}^{e} mod {p} and inverse.\nStep 1: {pe}.\nStep 2: {inv}.\nFinal: {pe}."
        else:
            sx, sy = rng.randint(-9, 9), rng.randint(-9, 9)
            txt = f"Problem: Solve 2*{xv} + {yv} = {2*sx+sy}, {xv} + 3*{yv} = {sx+3*sy}.\nFinal: {xv} = {sx}, {yv} = {sy}."
        docs.append(txt)
        tot_b += len(txt.encode("utf-8"))
    return docs, tot_b


def build_or_load_fast_3domain_corpus(
    data_dir: str,
    tok_path: str,
    mirror_dir: str = "",
    smoke_test: bool = False,
    seed: int = 14599,
) -> Dict[str, Any]:
    os.makedirs(data_dir, exist_ok=True)
    meta_p = os.path.join(data_dir, "meta.json")
    bin_names = (
        "train_mixed_ids.bin",
        "val_wiki_ids.bin",
        "val_code_ids.bin",
        "val_math_ids.bin",
    )

    if os.path.exists(meta_p) and all(os.path.exists(os.path.join(data_dir, fn)) for fn in bin_names):
        with open(meta_p, "r", encoding="utf-8") as f:
            return json.load(f)

    # Restore cached corpus from mirror/Drive in < 1s if already built on an earlier VM!
    if mirror_dir and (not smoke_test):
        mc_dir = os.path.join(mirror_dir, "corpus_cache")
        mc_meta = os.path.join(mc_dir, "meta.json")
        if os.path.exists(mc_meta) and all(os.path.exists(os.path.join(mc_dir, fn)) for fn in bin_names):
            print(f"[Corpus] Restoring cached 3-domain corpus from {mc_dir}...", flush=True)
            for fn in ("meta.json",) + bin_names:
                shutil.copy2(os.path.join(mc_dir, fn), os.path.join(data_dir, fn))
            with open(meta_p, "r", encoding="utf-8") as f:
                return json.load(f)

    t_c = time.perf_counter()
    tok = _FastTokWrapper(tok_path)
    eos_id = tok.eos_id
    alpha_set = set(ALPHA_ID_TO_SLOT.keys())

    if smoke_test:
        wiki_txt = "\n\n".join(list(WIKI_BLOCKS_R6) + list(ENGLISH_STEM_BLOCKS))
        wiki_tr = np.array((tok.encode_ids(wiki_txt) + [eos_id]) * 10, dtype=np.uint16)
        wiki_va = np.array((tok.encode_ids(wiki_txt) + [eos_id]) * 4, dtype=np.uint16)
        code_tr, code_va = wiki_tr[:16000].copy(), wiki_va[:4000].copy()
        math_docs, _ = _gen_sympy_math_docs_fast(random.Random(seed), 12000, ("x", "y", "z"), val_mode=False)
        m_ids: List[int] = []
        for ids in tok.encode_batch_ids(math_docs):
            m_ids.extend(ids + [eos_id])
        math_tr = np.array(m_ids * 4, dtype=np.uint16)
        math_va = np.array(m_ids[:4000] * 2, dtype=np.uint16)
        wiki_bpt = code_bpt = math_bpt = 4.0
    else:
        # 1. WikiText-103 via HuggingFace streaming (clean offline fallback if unavailable)
        wiki_tr_ids: List[int] = []
        wiki_va_ids: List[int] = []
        wiki_tr_b = wiki_va_b = 0
        try:
            from datasets import load_dataset
            ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
            batch: List[str] = []
            for row in ds_tr:
                t = str(row.get("text", "")).strip()
                if len(t) < 60:
                    continue
                ok, _ = filter_track8c_doc(t)
                if not ok:
                    continue
                batch.append(t)
                if len(batch) >= 512:
                    for tx, ids in zip(batch, tok.encode_batch_ids(batch)):
                        wiki_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
                        wiki_tr_b += len(tx.encode("utf-8"))
                    batch.clear()
                if wiki_tr_b >= 24_000_000:
                    break
            if batch:
                for tx, ids in zip(batch, tok.encode_batch_ids(batch)):
                    wiki_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
                    wiki_tr_b += len(tx.encode("utf-8"))
            ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
            vbatch: List[str] = []
            for row in ds_va:
                t = str(row.get("text", "")).strip()
                if len(t) < 60:
                    continue
                vbatch.append(t)
                wiki_va_b += len(t.encode("utf-8"))
                if wiki_va_b >= 500_000:
                    break
            for ids in tok.encode_batch_ids(vbatch):
                wiki_va_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        except Exception as exc:
            print(f"[Corpus] HF WikiText streaming unavailable ({exc}); using curated offline blocks.", flush=True)
            base_w = "\n\n".join(list(WIKI_BLOCKS_R6) + list(ENGLISH_STEM_BLOCKS))
            base_ids = [tid for tid in tok.encode_ids(base_w) if tid not in alpha_set] + [eos_id]
            wiki_tr_ids = base_ids * 400
            wiki_va_ids = base_ids * 25
            wiki_tr_b = len(base_w.encode("utf-8")) * 400
            wiki_va_b = len(base_w.encode("utf-8")) * 25
        wiki_bpt = round(wiki_va_b / max(1, len(wiki_va_ids)), 6)
        wiki_tr = np.array(wiki_tr_ids, dtype=np.uint16)
        wiki_va = np.array(wiki_va_ids, dtype=np.uint16)

        # 2. Real Python stdlib + purelib `.py` files (batched multi-threaded tokenization)
        paths = sysconfig.get_paths()
        py_roots = [
            paths.get("stdlib", ""),
            os.path.join(paths.get("purelib", ""), "torch"),
            os.path.join(paths.get("purelib", ""), "numpy"),
            os.path.join(paths.get("purelib", ""), "sympy"),
        ]
        py_files: List[str] = []
        for rt in py_roots:
            if rt and os.path.isdir(rt):
                py_files.extend(sorted(glob.glob(os.path.join(rt, "**", "*.py"), recursive=True)))
        rng_py = random.Random(seed)
        rng_py.shuffle(py_files)
        code_tr_texts: List[str] = []
        code_va_texts: List[str] = []
        code_tr_b = code_va_b = 0
        for fp in py_files:
            if code_tr_b >= 12_000_000 and code_va_b >= 500_000:
                break
            try:
                txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            if not (200 <= len(txt) <= 120_000):
                continue
            ok, _ = filter_track8c_doc(txt[:8000])
            if not ok:
                continue
            is_va = (int(hashlib.sha256(fp.encode()).hexdigest()[:8], 16) % 12 == 0)
            bl = len(txt.encode("utf-8"))
            if is_va and code_va_b < 500_000:
                code_va_texts.append(txt); code_va_b += bl
            elif (not is_va) and code_tr_b < 12_000_000:
                code_tr_texts.append(txt); code_tr_b += bl
        code_tr_ids: List[int] = []
        code_va_ids: List[int] = []
        for i in range(0, len(code_tr_texts), 128):
            for ids in tok.encode_batch_ids(code_tr_texts[i : i + 128]):
                code_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        for i in range(0, len(code_va_texts), 128):
            for ids in tok.encode_batch_ids(code_va_texts[i : i + 128]):
                code_va_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        if len(code_va_ids) < 4096:
            code_va_ids = list(code_tr_ids[:8192])
            code_va_b = int(round(code_tr_b * (len(code_va_ids) / max(1, len(code_tr_ids)))))
        code_bpt = round(code_va_b / max(1, len(code_va_ids)), 6)
        code_tr = np.array(code_tr_ids, dtype=np.uint16)
        code_va = np.array(code_va_ids, dtype=np.uint16)

        # 3. Disjoint SymPy Math derivations (memoized -> < 2s instead of ~146s!)
        mtr_d, _ = _gen_sympy_math_docs_fast(random.Random(seed + 1), 10_000_000, ("x", "y", "z", "a", "b", "c"), False)
        mva_d, mva_b = _gen_sympy_math_docs_fast(random.Random(seed + 999), 480_000, ("p", "q", "r", "u", "v", "w"), True)
        math_tr_ids: List[int] = []
        math_va_ids: List[int] = []
        for i in range(0, len(mtr_d), 512):
            for ids in tok.encode_batch_ids(mtr_d[i : i + 512]):
                math_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        for i in range(0, len(mva_d), 512):
            for ids in tok.encode_batch_ids(mva_d[i : i + 512]):
                math_va_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        math_bpt = round(mva_b / max(1, len(math_va_ids)), 6)
        math_tr = np.array(math_tr_ids, dtype=np.uint16)
        math_va = np.array(math_va_ids, dtype=np.uint16)

    # Interleave 50/25/25 chunks of 2,048 tokens
    rng_m = np.random.default_rng(seed + 7)
    chunks = []
    for arr, wt in ((wiki_tr, 2), (code_tr, 1), (math_tr, 1)):
        nc = len(arr) // 2048
        for i in range(nc):
            seg = arr[i * 2048 : (i + 1) * 2048]
            chunks.append(seg)
            if wt == 2 and i < nc // 2:
                chunks.append(seg)
    perm = rng_m.permutation(len(chunks))
    mixed = np.concatenate([chunks[i] for i in perm]).astype(np.uint16)

    mixed.tofile(os.path.join(data_dir, "train_mixed_ids.bin"))
    wiki_va.tofile(os.path.join(data_dir, "val_wiki_ids.bin"))
    code_va.tofile(os.path.join(data_dir, "val_code_ids.bin"))
    math_va.tofile(os.path.join(data_dir, "val_math_ids.bin"))
    meta = {
        "n_train_mixed_tokens": int(len(mixed)),
        "wiki": {"val_bpt": float(wiki_bpt), "n_val": int(len(wiki_va))},
        "code": {"val_bpt": float(code_bpt), "n_val": int(len(code_va))},
        "math": {"val_bpt": float(math_bpt), "n_val": int(len(math_va))},
        "build_time_s": round(time.perf_counter() - t_c, 2),
        "fast_rust_tokenizer": bool(tok._rust_tok is not None),
    }
    _atomic_write_json(meta_p, meta)
    if mirror_dir and (not smoke_test):
        for fn in ("meta.json",) + bin_names:
            _mirror_file(os.path.join(data_dir, fn), mirror_dir, subdir="corpus_cache")
        print(f"[Corpus] Mirrored corpus_cache to {os.path.join(mirror_dir, 'corpus_cache')}", flush=True)
    print(f"[Corpus] Built {len(mixed):,} train tokens in {meta['build_time_s']}s (rust_tok={meta['fast_rust_tokenizer']}) -> {data_dir}", flush=True)
    return meta


# =============================================================================
# 1. Smooth-Cap Frame-Free 3D `SL(2, C)` + Gibbs Purity (`a = a_max * tanh(u/a_max)`)
# =============================================================================

def eager_smooth_sl2c_gibbs_tick(
    s: torch.Tensor,
    p: torch.Tensor,
    f_in: torch.Tensor,
    h_anc: torch.Tensor,
    s0_bnd: torch.Tensor,
    ext: torch.Tensor,
    raw_a: torch.Tensor,
    raw_b: torch.Tensor,
    raw_zeta: torch.Tensor,
    raw_lam: torch.Tensor,
    h_max: float = 4.0,
    a_max: float = 1.2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact overflow-free frame-free 3D SL(2,C) + Gibbs purity tick with smooth rapidity cap."""
    sf = s.float()
    pf = p.float()
    if pf.ndim == 3:
        pf = pf.unsqueeze(-1)
    H = sf.shape[-2]
    ext_s = ext.float().view(1, 1, -1, 1)
    a_rate = F.softplus(raw_a.float()).view(1, 1, H, 1)
    b_rate = raw_b.float().view(1, 1, H, 1)
    zeta = F.softplus(raw_zeta.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
    lam = F.softplus(raw_lam.float()).clamp(0.01, 4.0).view(1, 1, H, 1)

    h_raw = f_in.float() + zeta * s0_bnd.float() + ext_s * h_anc.float()
    r = h_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    h_eff = h_raw * (float(h_max) * torch.tanh(r / float(h_max)) / r)
    hn = h_eff.norm(dim=-1, keepdim=True)
    h_hat = torch.where(hn > 1e-8, h_eff / hn.clamp_min(1e-8), torch.zeros_like(h_eff))

    u = a_rate * hn
    a_val = float(a_max) * torch.tanh(u / float(a_max))
    b_val = b_rate * hn

    c = (sf * h_hat).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    s_perp = sf - c * h_hat
    u_vec = torch.cross(h_hat, s_perp, dim=-1)
    rot_perp = s_perp * torch.cos(b_val) + u_vec * torch.sin(b_val)

    e_a = torch.exp(-a_val)
    e2_a = e_a * e_a
    inv_1pe2 = 1.0 / (1.0 + e2_a)
    sech = (2.0 * e_a) * inv_1pe2
    one_m_th = (2.0 * e2_a) * inv_1pe2
    den = ((1.0 + c) - c * one_m_th).clamp_min(1e-5)
    cth = (1.0 + c) - one_m_th

    s_new = normalize_s2((sech * rot_perp + cth * h_hat) / den)
    tau = torch.tanh(hn)
    p_new = (tau + (pf - tau) * torch.exp(-lam)).clamp(0.02, 1.0)
    m_new = p_new * s_new
    if p.ndim == 3:
        p_new = p_new.squeeze(-1)
    return s_new, p_new, m_new


if _HAS_TRITON:
    @triton.jit
    def _smooth_sl2c_fwd_kernel(
        s_ptr, p_ptr, f_ptr, hanc_ptr, s0_ptr,
        ext_ptr, arate_ptr, brate_ptr, zeta_ptr, lam_ptr,
        sn_ptr, pn_ptr, mn_ptr,
        N_total, H,
        h_max: tl.constexpr, a_max: tl.constexpr,
        PER_HEAD_EXT: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = idx < N_total
        h_idx = idx % H
        off3 = idx * 3

        sx = tl.load(s_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        sy = tl.load(s_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        sz = tl.load(s_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)
        p_prev = tl.load(p_ptr + idx, mask=mask, other=1.0).to(tl.float32)

        fx = tl.load(f_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        fy = tl.load(f_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        fz = tl.load(f_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

        hax = tl.load(hanc_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        hay = tl.load(hanc_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        haz = tl.load(hanc_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

        s0x = tl.load(s0_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        s0y = tl.load(s0_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        s0z = tl.load(s0_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)

        ext_s = tl.load(ext_ptr + h_idx, mask=mask, other=0.4).to(tl.float32) if PER_HEAD_EXT else tl.load(ext_ptr).to(tl.float32)
        a_rate = tl.load(arate_ptr + h_idx, mask=mask, other=0.5).to(tl.float32)
        b_rate = tl.load(brate_ptr + h_idx, mask=mask, other=0.2).to(tl.float32)
        zeta = tl.load(zeta_ptr + h_idx, mask=mask, other=0.15).to(tl.float32)
        lam = tl.load(lam_ptr + h_idx, mask=mask, other=0.3).to(tl.float32)

        hrx = fx + zeta * s0x + ext_s * hax
        hry = fy + zeta * s0y + ext_s * hay
        hrz = fz + zeta * s0z + ext_s * haz
        r = tl.sqrt(hrx * hrx + hry * hry + hrz * hrz)
        r_safe = tl.maximum(r, 1e-8)
        s_rad = h_max * libdevice.tanh(r / h_max) / r_safe
        hx, hy, hz = hrx * s_rad, hry * s_rad, hrz * s_rad

        hn = tl.sqrt(hx * hx + hy * hy + hz * hz)
        inv_hn = tl.where(hn > 1e-8, 1.0 / tl.maximum(hn, 1e-8), 0.0)
        hhx, hhy, hhz = hx * inv_hn, hy * inv_hn, hz * inv_hn

        # Smooth rapidity cap a = a_max * tanh(u / a_max)
        u_rap = a_rate * hn
        t_cap = libdevice.tanh(u_rap / a_max)
        a_val = a_max * t_cap
        b_val = b_rate * hn

        c = tl.minimum(tl.maximum(sx * hhx + sy * hhy + sz * hhz, -1.0), 1.0)
        spx, spy, spz = sx - c * hhx, sy - c * hhy, sz - c * hhz
        ux = hhy * spz - hhz * spy
        uy = hhz * spx - hhx * spz
        uz = hhx * spy - hhy * spx
        cb, sb = tl.cos(b_val), tl.sin(b_val)
        rx, ry, rz = spx * cb + ux * sb, spy * cb + uy * sb, spz * cb + uz * sb

        ea = tl.exp(-a_val)
        e2 = ea * ea
        inv_d = 1.0 / (1.0 + e2)
        sech = (2.0 * ea) * inv_d
        omth = (2.0 * e2) * inv_d
        den = tl.maximum((1.0 + c) - c * omth, 1e-5)
        cth = (1.0 + c) - omth
        vx = (sech * rx + cth * hhx) / den
        vy = (sech * ry + cth * hhy) / den
        vz = (sech * rz + cth * hhz) / den
        inv_vn = 1.0 / tl.maximum(tl.sqrt(vx * vx + vy * vy + vz * vz), 1e-8)
        snx, sny, snz = vx * inv_vn, vy * inv_vn, vz * inv_vn

        tau = libdevice.tanh(hn)
        pn = tl.minimum(tl.maximum(tau + (p_prev - tau) * tl.exp(-lam), 0.02), 1.0)

        tl.store(sn_ptr + off3 + 0, snx, mask=mask)
        tl.store(sn_ptr + off3 + 1, sny, mask=mask)
        tl.store(sn_ptr + off3 + 2, snz, mask=mask)
        tl.store(pn_ptr + idx, pn, mask=mask)
        tl.store(mn_ptr + off3 + 0, pn * snx, mask=mask)
        tl.store(mn_ptr + off3 + 1, pn * sny, mask=mask)
        tl.store(mn_ptr + off3 + 2, pn * snz, mask=mask)

    @triton.jit
    def _smooth_sl2c_bwd_kernel(
        s_ptr, p_ptr, f_ptr, hanc_ptr, s0_ptr,
        ext_ptr, arate_ptr, brate_ptr, zeta_ptr, lam_ptr,
        gsn_ptr, gpn_ptr, gmn_ptr,
        gs_ptr, gp_ptr, gf_ptr, ghanc_ptr, gs0_ptr,
        gext_ptr, garate_ptr, gbrate_ptr, gzeta_ptr, glam_ptr,
        N_total, H,
        h_max: tl.constexpr, a_max: tl.constexpr,
        PER_HEAD_EXT: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = idx < N_total
        h_idx = idx % H
        off3 = idx * 3

        sx = tl.load(s_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        sy = tl.load(s_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        sz = tl.load(s_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)
        p_prev = tl.load(p_ptr + idx, mask=mask, other=1.0).to(tl.float32)
        fx = tl.load(f_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        fy = tl.load(f_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        fz = tl.load(f_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
        hax = tl.load(hanc_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        hay = tl.load(hanc_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        haz = tl.load(hanc_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
        s0x = tl.load(s0_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        s0y = tl.load(s0_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        s0z = tl.load(s0_ptr + off3 + 2, mask=mask, other=1.0).to(tl.float32)

        ext_s = tl.load(ext_ptr + h_idx, mask=mask, other=0.4).to(tl.float32) if PER_HEAD_EXT else tl.load(ext_ptr).to(tl.float32)
        a_rate = tl.load(arate_ptr + h_idx, mask=mask, other=0.5).to(tl.float32)
        b_rate = tl.load(brate_ptr + h_idx, mask=mask, other=0.2).to(tl.float32)
        zeta = tl.load(zeta_ptr + h_idx, mask=mask, other=0.15).to(tl.float32)
        lam = tl.load(lam_ptr + h_idx, mask=mask, other=0.3).to(tl.float32)

        gsnx_in = tl.load(gsn_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        gsny_in = tl.load(gsn_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        gsnz_in = tl.load(gsn_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)
        gpn_in = tl.load(gpn_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        gmnx = tl.load(gmn_ptr + off3 + 0, mask=mask, other=0.0).to(tl.float32)
        gmny = tl.load(gmn_ptr + off3 + 1, mask=mask, other=0.0).to(tl.float32)
        gmnz = tl.load(gmn_ptr + off3 + 2, mask=mask, other=0.0).to(tl.float32)

        # Recompute forward
        hrx = fx + zeta * s0x + ext_s * hax
        hry = fy + zeta * s0y + ext_s * hay
        hrz = fz + zeta * s0z + ext_s * haz
        r = tl.sqrt(hrx * hrx + hry * hry + hrz * hrz)
        r_safe = tl.maximum(r, 1e-8)
        t_r = libdevice.tanh(r / h_max)
        s_rad = h_max * t_r / r_safe
        hx, hy, hz = hrx * s_rad, hry * s_rad, hrz * s_rad
        hn = tl.sqrt(hx * hx + hy * hy + hz * hz)
        hn_safe = tl.maximum(hn, 1e-8)
        inv_hn = tl.where(hn > 1e-8, 1.0 / hn_safe, 0.0)
        hhx, hhy, hhz = hx * inv_hn, hy * inv_hn, hz * inv_hn

        u_rap = a_rate * hn
        t_cap = libdevice.tanh(u_rap / a_max)
        a_val = a_max * t_cap
        b_val = b_rate * hn

        c_raw = sx * hhx + sy * hhy + sz * hhz
        c = tl.minimum(tl.maximum(c_raw, -1.0), 1.0)
        spx, spy, spz = sx - c * hhx, sy - c * hhy, sz - c * hhz
        ux = hhy * spz - hhz * spy
        uy = hhz * spx - hhx * spz
        uz = hhx * spy - hhy * spx
        cb, sb = tl.cos(b_val), tl.sin(b_val)
        rx, ry, rz = spx * cb + ux * sb, spy * cb + uy * sb, spz * cb + uz * sb

        ea = tl.exp(-a_val)
        e2 = ea * ea
        inv_d = 1.0 / (1.0 + e2)
        sech = (2.0 * ea) * inv_d
        omth = (2.0 * e2) * inv_d
        th = 1.0 - omth
        den_raw = (1.0 + c) - c * omth
        den = tl.maximum(den_raw, 1e-5)
        inv_den = 1.0 / den
        cth = (1.0 + c) - omth
        vx = (sech * rx + cth * hhx) * inv_den
        vy = (sech * ry + cth * hhy) * inv_den
        vz = (sech * rz + cth * hhz) * inv_den
        vn_raw = tl.sqrt(vx * vx + vy * vy + vz * vz)
        vn_safe = tl.maximum(vn_raw, 1e-8)
        inv_vn = 1.0 / vn_safe
        snx, sny, snz = vx * inv_vn, vy * inv_vn, vz * inv_vn

        tau = libdevice.tanh(hn)
        el = tl.exp(-lam)
        pn_raw = tau + (p_prev - tau) * el
        pn = tl.minimum(tl.maximum(pn_raw, 0.02), 1.0)

        # Backprop m_new = pn * s_new
        gsnx = gsnx_in + gmnx * pn
        gsny = gsny_in + gmny * pn
        gsnz = gsnz_in + gmnz * pn
        gpn = gpn_in + (gmnx * snx + gmny * sny + gmnz * snz)

        # Backprop pn
        g_pn_raw = tl.where((pn_raw > 0.02) & (pn_raw < 1.0), gpn, 0.0)
        gp_prev = g_pn_raw * el
        g_lam = g_pn_raw * ((tau - p_prev) * el)
        g_tau = g_pn_raw * (1.0 - el)
        g_hn_acc = g_tau * (1.0 - tau * tau)
        tl.store(gp_ptr + idx, gp_prev, mask=mask)

        # Backprop s_new = v / max(||v||, 1e-8)
        gdot_sn = gsnx * snx + gsny * sny + gsnz * snz
        g_act_n = tl.where(vn_raw > 1e-8, 1.0, 0.0)
        gvx = (gsnx - g_act_n * gdot_sn * snx) * inv_vn
        gvy = (gsny - g_act_n * gdot_sn * sny) * inv_vn
        gvz = (gsnz - g_act_n * gdot_sn * snz) * inv_vn

        # Backprop v = (sech * r + cth * hhat) / den
        numx = sech * rx + cth * hhx
        numy = sech * ry + cth * hhy
        numz = sech * rz + cth * hhz
        g_numx, g_numy, g_numz = gvx * inv_den, gvy * inv_den, gvz * inv_den
        g_den = -(gvx * numx + gvy * numy + gvz * numz) * (inv_den * inv_den)
        g_den_raw = tl.where(den_raw > 1e-5, g_den, 0.0)

        g_sech = g_numx * rx + g_numy * ry + g_numz * rz
        g_cth = g_numx * hhx + g_numy * hhy + g_numz * hhz
        grx, gry, grz = g_numx * sech, g_numy * sech, g_numz * sech
        ghhat_x, ghhat_y, ghhat_z = g_numx * cth, g_numy * cth, g_numz * cth

        g_c = g_cth + g_den_raw * th
        g_th = g_cth + g_den_raw * c
        g_a = g_sech * (-sech * th) + g_th * (sech * sech)
        # Smooth rapidity cap derivative: a = a_max * tanh(u / a_max)
        g_u = g_a * (1.0 - t_cap * t_cap)

        # Backprop s_perp_rot = s_perp * cb + (hhat x s_perp) * sb
        g_b = grx * (-spx * sb + ux * cb) + gry * (-spy * sb + uy * cb) + grz * (-spz * sb + uz * cb)
        gspx = cb * grx + sb * (gry * hhz - grz * hhy)
        gspy = cb * gry + sb * (grz * hhx - grx * hhz)
        gspz = cb * grz + sb * (grx * hhy - gry * hhx)
        ghhat_x = ghhat_x + sb * (spy * grz - spz * gry)
        ghhat_y = ghhat_y + sb * (spz * grx - spx * grz)
        ghhat_z = ghhat_z + sb * (spx * gry - spy * grx)

        # Backprop s_perp = s - c * hhat
        gs_x, gs_y, gs_z = gspx, gspy, gspz
        g_c = g_c - (gspx * hhx + gspy * hhy + gspz * hhz)
        ghhat_x = ghhat_x - c * gspx
        ghhat_y = ghhat_y - c * gspy
        ghhat_z = ghhat_z - c * gspz

        g_c_raw = tl.where((c_raw > -1.0) & (c_raw < 1.0), g_c, 0.0)
        gs_x = gs_x + g_c_raw * hhx
        gs_y = gs_y + g_c_raw * hhy
        gs_z = gs_z + g_c_raw * hhz
        ghhat_x = ghhat_x + g_c_raw * sx
        ghhat_y = ghhat_y + g_c_raw * sy
        ghhat_z = ghhat_z + g_c_raw * sz
        tl.store(gs_ptr + off3 + 0, gs_x, mask=mask)
        tl.store(gs_ptr + off3 + 1, gs_y, mask=mask)
        tl.store(gs_ptr + off3 + 2, gs_z, mask=mask)

        g_arate = g_u * hn
        g_brate = g_b * hn
        g_hn_acc = g_hn_acc + g_u * a_rate + g_b * b_rate

        gdot_hh = ghhat_x * hhx + ghhat_y * hhy + ghhat_z * hhz
        ghx = tl.where(hn > 1e-8, (ghhat_x - gdot_hh * hhx) * inv_hn + g_hn_acc * hhx, 0.0)
        ghy = tl.where(hn > 1e-8, (ghhat_y - gdot_hh * hhy) * inv_hn + g_hn_acc * hhy, 0.0)
        ghz = tl.where(hn > 1e-8, (ghhat_z - gdot_hh * hhz) * inv_hn + g_hn_acc * hhz, 0.0)

        # Backprop h = h_raw * (h_max * tanh(r / h_max) / r_safe)
        g_dot_hraw = ghx * hrx + ghy * hry + ghz * hrz
        ds_dr = ((1.0 - t_r * t_r) - s_rad) / r_safe
        g_r_term = tl.where(r > 1e-8, ds_dr * g_dot_hraw / r_safe, 0.0)
        ghrx = ghx * s_rad + g_r_term * hrx
        ghry = ghy * s_rad + g_r_term * hry
        ghrz = ghz * s_rad + g_r_term * hrz

        tl.store(gf_ptr + off3 + 0, ghrx, mask=mask)
        tl.store(gf_ptr + off3 + 1, ghry, mask=mask)
        tl.store(gf_ptr + off3 + 2, ghrz, mask=mask)
        tl.store(gs0_ptr + off3 + 0, ghrx * zeta, mask=mask)
        tl.store(gs0_ptr + off3 + 1, ghry * zeta, mask=mask)
        tl.store(gs0_ptr + off3 + 2, ghrz * zeta, mask=mask)
        tl.store(ghanc_ptr + off3 + 0, ghrx * ext_s, mask=mask)
        tl.store(ghanc_ptr + off3 + 1, ghry * ext_s, mask=mask)
        tl.store(ghanc_ptr + off3 + 2, ghrz * ext_s, mask=mask)

        g_zeta = ghrx * s0x + ghry * s0y + ghrz * s0z
        g_ext = ghrx * hax + ghry * hay + ghrz * haz
        if PER_HEAD_EXT:
            tl.atomic_add(gext_ptr + h_idx, g_ext, mask=mask)
        else:
            tl.atomic_add(gext_ptr, g_ext, mask=mask)
        tl.atomic_add(garate_ptr + h_idx, g_arate, mask=mask)
        tl.atomic_add(gbrate_ptr + h_idx, g_brate, mask=mask)
        tl.atomic_add(gzeta_ptr + h_idx, g_zeta, mask=mask)
        tl.atomic_add(glam_ptr + h_idx, g_lam, mask=mask)

    class _TritonSmoothSL2CFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, s, p, f_in, h_anc, s0_bnd, ext, a_rate, b_rate, zeta, lam, h_max: float = 4.0, a_max: float = 1.2):
            B, T, H, _ = s.shape
            pshape = p.shape
            sc = s.float().contiguous()
            pc = p.float().contiguous().reshape(B, T, H)
            fc = f_in.float().contiguous()
            hac = h_anc.float().contiguous()
            s0c = s0_bnd.float().contiguous()
            extc, arc, brc, ztc, lmc = [x.float().contiguous().reshape(-1) for x in (ext, a_rate, b_rate, zeta, lam)]
            phe = (extc.numel() == H)
            sn = torch.empty((B, T, H, 3), device=s.device, dtype=torch.float32)
            pn = torch.empty((B, T, H), device=s.device, dtype=torch.float32)
            mn = torch.empty((B, T, H, 3), device=s.device, dtype=torch.float32)
            N_tot = B * T * H
            _smooth_sl2c_fwd_kernel[(triton.cdiv(N_tot, 256),)](
                sc, pc, fc, hac, s0c, extc, arc, brc, ztc, lmc, sn, pn, mn,
                N_tot, H, h_max=float(h_max), a_max=float(a_max), PER_HEAD_EXT=phe, BLOCK_N=256,
            )
            ctx.save_for_backward(sc, pc, fc, hac, s0c, extc, arc, brc, ztc, lmc)
            ctx.meta = (B, T, H, pshape, ext.shape, float(h_max), float(a_max), phe)
            return sn, pn.reshape(pshape), mn

        @staticmethod
        def backward(ctx, g_sn, g_pn, g_mn):
            sc, pc, fc, hac, s0c, extc, arc, brc, ztc, lmc = ctx.saved_tensors
            B, T, H, pshape, eshape, h_max, a_max, phe = ctx.meta
            gsnc = g_sn.float().contiguous() if g_sn is not None else torch.zeros_like(sc)
            gpnc = g_pn.float().contiguous().reshape(B, T, H) if g_pn is not None else torch.zeros_like(pc)
            gmnc = g_mn.float().contiguous() if g_mn is not None else torch.zeros_like(sc)
            gs = torch.empty_like(sc); gp = torch.empty_like(pc); gf = torch.empty_like(fc)
            gha = torch.empty_like(hac); gs0 = torch.empty_like(s0c)
            gext = torch.zeros_like(extc); gar = torch.zeros_like(arc); gbr = torch.zeros_like(brc)
            gzt = torch.zeros_like(ztc); glm = torch.zeros_like(lmc)
            N_tot = B * T * H
            _smooth_sl2c_bwd_kernel[(triton.cdiv(N_tot, 256),)](
                sc, pc, fc, hac, s0c, extc, arc, brc, ztc, lmc,
                gsnc, gpnc, gmnc,
                gs, gp, gf, gha, gs0,
                gext, gar, gbr, gzt, glm,
                N_tot, H, h_max=h_max, a_max=a_max, PER_HEAD_EXT=phe, BLOCK_N=256,
            )
            return gs, gp.reshape(pshape), gf, gha, gs0, gext.reshape(eshape), gar, gbr, gzt, glm, None, None


_USE_TRITON_SMOOTH_SL2C = False


def maybe_enable_triton_smooth_sl2c(device: torch.device) -> bool:
    global _USE_TRITON_SMOOTH_SL2C
    if device.type != "cuda" or not _HAS_TRITON:
        _USE_TRITON_SMOOTH_SL2C = False
        return False
    try:
        torch.manual_seed(77)
        B, T, H = 2, 16, 16
        s = normalize_s2(torch.randn(B, T, H, 3, device=device, requires_grad=True))
        s.retain_grad()
        p = torch.rand(B, T, H, 1, device=device) * 0.7 + 0.2
        f = torch.randn(B, T, H, 3, device=device, requires_grad=True)
        ha = normalize_s2(torch.randn(B, T, H, 3, device=device))
        s0 = normalize_s2(torch.randn(B, T, H, 3, device=device))
        ext = torch.full((1, 1, H, 1), 0.4, device=device, requires_grad=True)
        ra = torch.randn(H, device=device, requires_grad=True)
        rb = torch.randn(H, device=device, requires_grad=True)
        rz = torch.full((H,), -1.2, device=device, requires_grad=True)
        rl = torch.full((H,), -0.6, device=device, requires_grad=True)
        se, pe, me = eager_smooth_sl2c_gibbs_tick(s, p, f, ha, s0, ext, ra, rb, rz, rl, 4.0, 1.2)
        wt = torch.randn_like(me)
        ((se * wt).sum() + (me * wt).sum() + pe.sum()).backward()
        ge_f, ge_ra = f.grad.clone(), ra.grad.clone()
        f.grad = None; ra.grad = None; ext.grad = None; rb.grad = None; rz.grad = None; rl.grad = None
        ar = F.softplus(ra); zt = F.softplus(rz).clamp(0.0, 1.50); lm = F.softplus(rl).clamp(0.01, 4.0)
        st, pt, mt = _TritonSmoothSL2CFn.apply(s.detach(), p, f, ha, s0, ext, ar, rb, zt, lm, 4.0, 1.2)
        ((st * wt).sum() + (mt * wt).sum() + pt.sum()).backward()
        fwd_err = float((mt - me).abs().max().item())
        bwd_err = max(float((f.grad - ge_f).abs().max().item()), float((ra.grad - ge_ra).abs().max().item()))
        ok = (fwd_err < 1e-5) and (bwd_err < 1e-4)
        _USE_TRITON_SMOOTH_SL2C = ok
        print(f"[Smooth-SL2C Triton] enabled={ok} | fwd_err={fwd_err:.2e} | bwd_err={bwd_err:.2e}", flush=True)
        return ok
    except Exception as exc:
        _USE_TRITON_SMOOTH_SL2C = False
        print(f"[Smooth-SL2C Triton] disabled -> eager fallback ({type(exc).__name__}: {exc})", flush=True)
        return False


def smooth_sl2c_gibbs_tick(s, p, f_in, h_anc, s0_bnd, ext, raw_a, raw_b, raw_zeta, raw_lam, h_max: float = 4.0, a_max: float = 1.2):
    if _USE_TRITON_SMOOTH_SL2C and s.is_cuda:
        ar = F.softplus(raw_a.float())
        zt = F.softplus(raw_zeta.float()).clamp(0.0, 1.50)
        lm = F.softplus(raw_lam.float()).clamp(0.01, 4.0)
        return _TritonSmoothSL2CFn.apply(s.float(), p.float(), f_in.float(), h_anc.float(), s0_bnd.float(), ext.float(), ar, raw_b.float(), zt, lm, float(h_max), float(a_max))
    return eager_smooth_sl2c_gibbs_tick(s, p, f_in, h_anc, s0_bnd, ext, raw_a, raw_b, raw_zeta, raw_lam, h_max=h_max, a_max=a_max)


# =============================================================================
# 2. Temporal Mixers: `DP2EwaldGlialField` & `SharedKVWindowGlialField (W=512)`
# =============================================================================

def _eager_ewald_scan(j_e: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    B, T, Ne, _ = j_e.shape
    a = torch.exp(-lam).view(1, Ne, 1)
    b = (1.0 - a).clamp_min(0.05)
    st = torch.zeros((B, Ne, 3), device=j_e.device, dtype=j_e.dtype)
    outs = []
    for t in range(T):
        st = a * st + b * j_e[:, t]
        outs.append(st)
    return torch.stack(outs, dim=1)


def _eager_dp2_scan(q, k1, v1, b1, k2, v2, b2, gam) -> torch.Tensor:
    B, T, Nc, dk = q.shape
    dv = v1.shape[-1]
    M = torch.zeros((B, Nc, dk, dv), device=q.device, dtype=q.dtype)
    outs = []
    for t in range(T):
        kt1, vt1, bt1 = k1[:, t], v1[:, t], b1[:, t].unsqueeze(-1)
        kt2, vt2, bt2 = k2[:, t], v2[:, t], b2[:, t].unsqueeze(-1)
        gt = gam[:, t].unsqueeze(-1).unsqueeze(-1)
        u1 = bt1 * (vt1 - torch.einsum("bck,bckv->bcv", kt1, M))
        M1 = gt * M + torch.einsum("bck,bcv->bckv", kt1, u1)
        u2 = bt2 * (vt2 - torch.einsum("bck,bckv->bcv", kt2, M1))
        M = M1 + torch.einsum("bck,bcv->bckv", kt2, u2)
        outs.append(torch.einsum("bck,bckv->bcv", q[:, t], M))
    return torch.stack(outs, dim=1)


class DP2EwaldGlialField(nn.Module):
    def __init__(self, n_heads: int, n_ewald: int, n_delta: int, cluster_g: int = 16, d_k: int = 48, lam_min: float = 0.002, width_mult: float = 1.0):
        super().__init__()
        assert n_ewald + n_delta == n_heads and n_delta % cluster_g == 0
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.n_ewald = int(n_ewald)
        self.n_delta_spinors = int(n_delta)
        self.cluster_g = int(cluster_g)
        self.n_clusters = int(n_delta // cluster_g)
        self.d_k = int(d_k)
        self.d_v = 3 * self.cluster_g
        self.lam_min = float(lam_min)
        self.spatial_bound = 2.0

        self.short_conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, groups=self.d_model, bias=False)
        self.alpha_short = nn.Parameter(torch.tensor(0.30))

        self.ewald_j_proj = nn.Linear(self.d_model, 3 * self.n_ewald, bias=False)
        self.ewald_emit_gate = nn.Linear(self.d_model, self.n_ewald, bias=True)
        nn.init.constant_(self.ewald_emit_gate.bias, 0.0)
        lams = torch.logspace(math.log10(max(lam_min, 0.002)), math.log10(0.8), self.n_ewald)
        self.raw_lambda_fwd = nn.Parameter(torch.log(torch.expm1(lams).clamp_min(1e-4)))
        self.alpha_ewald = nn.Parameter(torch.tensor(0.35))

        Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
        qkv_dim = Nc * (3 * dk + 2 * dv)
        self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
        self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=False)
        self.gate_proj = nn.Linear(self.d_model, 3 * Nc, bias=True)
        self.o_gate = nn.Linear(self.d_model, 3 * self.n_delta_spinors, bias=True)
        self.v_id_skip = nn.Parameter(torch.tensor(0.5))
        self.alpha_delta = nn.Parameter(torch.tensor(0.45))
        with torch.no_grad():
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            hls = torch.logspace(math.log10(16.0), math.log10(4096.0), Nc)
            gam_t = torch.exp(-math.log(2.0) / hls).clamp(0.05, 0.9995)
            self.gate_proj.bias[:Nc].copy_(torch.linspace(-0.7, -2.0, Nc))
            self.gate_proj.bias[Nc : 2 * Nc].copy_(torch.linspace(-0.7, -2.0, Nc) - 0.3)
            self.gate_proj.bias[2 * Nc :].copy_(torch.log(gam_t / (1.0 - gam_t)))

        self.spatial_out = nn.Linear(self.d_model, self.d_model, bias=False)
        self.alpha_sp_res = nn.Parameter(torch.tensor(0.5))
        with torch.no_grad():
            nn.init.normal_(self.spatial_out.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))

    def forward(self, s_dir: torch.Tensor, m_obs: torch.Tensor, wy_mode: str = "wy_train") -> torch.Tensor:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        short = self.short_conv(F.pad(m_flat.transpose(1, 2), (2, 0))).transpose(1, 2).reshape(B, T, H, 3)

        j_gate = torch.sigmoid(self.ewald_emit_gate(m_flat)).unsqueeze(-1)
        j_e = self.ewald_j_proj(m_flat).reshape(B, T, self.n_ewald, 3) * j_gate
        lam = F.softplus(self.raw_lambda_fwd.float()).clamp(self.lam_min, 5.0)
        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            if s_dir.is_cuda and _gpu_ewald_scan is not None:
                ew = _gpu_ewald_scan(j_e.float(), lam, reverse=False)
            else:
                ew = _eager_ewald_scan(j_e.float(), lam)
        ew_part = (self.alpha_ewald.float() * ew).to(short.dtype)

        Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
        qkv_c = self.qkv_conv(F.pad(self.qkv_proj(m_flat).transpose(1, 2), (3, 0))).transpose(1, 2)
        og = torch.sigmoid(self.o_gate(m_flat).float())
        gates = self.gate_proj(m_flat).float()
        s_delta = normalize_s2(s_dir[:, :, self.n_ewald :, :].float())

        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            q_r, k1_r, k2_r, v1_r, v2_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1)
            q = F.normalize(F.silu(q_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k1 = F.normalize(F.silu(k1_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k2 = F.normalize(F.silu(k2_r.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            v1 = normalize_s2(v1_r.float().reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip.float() * s_delta).reshape(B, T, Nc, dv)
            v2 = normalize_s2(v2_r.float().reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip.float() * s_delta).reshape(B, T, Nc, dv)
            b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
            b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
            gam = torch.sigmoid(gates[..., 2 * Nc :])
            if s_dir.is_cuda and _gpu_wy_cluster_delta_train is not None and wy_mode in ("wy_train", "wy_ieee") and (2 * T) >= 64 and ((2 * T) % 32 == 0) and dk <= 64 and dv <= 64:
                T2 = 2 * T
                q_2 = torch.stack([q, q], dim=2).reshape(B, T2, Nc, dk)
                k_2 = torch.stack([k1, k2], dim=2).reshape(B, T2, Nc, dk)
                v_2 = torch.stack([v1, v2], dim=2).reshape(B, T2, Nc, dv)
                b_2 = torch.stack([b1, b2], dim=2).reshape(B, T2, Nc)
                g_2 = torch.stack([gam, torch.ones_like(gam)], dim=2).reshape(B, T2, Nc)
                dot_prec = "tf32" if (wy_mode == "wy_train" and _CUDA_MAJOR >= 8) else "ieee"
                mem = _gpu_wy_cluster_delta_train(q_2, k_2, v_2, b_2, g_2, chunk_size=32, input_precision=dot_prec)[:, 1::2].contiguous()
            elif s_dir.is_cuda and _gpu_cluster_delta_scan is not None:
                T2 = 2 * T
                q_2 = torch.stack([q, q], dim=2).reshape(B, T2, Nc, dk)
                k_2 = torch.stack([k1, k2], dim=2).reshape(B, T2, Nc, dk)
                v_2 = torch.stack([v1, v2], dim=2).reshape(B, T2, Nc, dv)
                b_2 = torch.stack([b1, b2], dim=2).reshape(B, T2, Nc)
                g_2 = torch.stack([gam, torch.ones_like(gam)], dim=2).reshape(B, T2, Nc)
                mem = _gpu_cluster_delta_scan(q_2, k_2, v_2, b_2, g_2)[:, 1::2].contiguous()
            elif s_dir.is_cuda and _gpu_dp2_wy_scan is not None:
                use_wy = bool(wy_mode in ("wy_train", "wy_ieee") and (2 * T) >= 64 and ((2 * T) % 32 == 0))
                mem = _gpu_dp2_wy_scan(q, k1, v1, b1, k2, v2, b2, gam, use_wy=use_wy)
            else:
                mem = _eager_dp2_scan(q, k1, v1, b1, k2, v2, b2, gam)

        mem_g = (mem.reshape(B, T, self.n_delta_spinors * 3) * og).to(short.dtype)
        dp_part = self.alpha_delta.to(short.dtype) * mem_g.reshape(B, T, self.n_delta_spinors, 3)

        a_h3 = self.alpha_short.to(short.dtype) * short + torch.cat([ew_part, dp_part], dim=2)
        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            a_h3 = bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)
        a_flat = a_h3.reshape(B, T, 3 * H)
        return (self.spatial_out(a_flat) + self.alpha_sp_res.to(short.dtype) * a_flat).reshape(B, T, H, 3)


class SharedKVWindowGlialField(nn.Module):
    """Strict `O(1)` Shared-KV Sliding-Window Overdamped-LLG / Modern-Hopfield Local Copy Layer.
    Default `W=512, n_qh=8, n_kvh=4, d_hd=32` -> `128D` shared KV = **`256.0 KiB` BF16 fixed ring buffer**!
    """

    def __init__(self, n_heads: int, window_size: int = 512, n_qh: int = 8, n_kvh: int = 4, d_hd: int = 32, width_mult: float = 1.0):
        super().__init__()
        assert n_qh % n_kvh == 0
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.window_size = int(window_size)
        self.n_qh = int(n_qh)
        self.n_kvh = int(n_kvh)
        self.d_hd = int(d_hd)
        self.gqa_rep = int(n_qh // n_kvh)
        self.d_q = self.n_qh * self.d_hd
        self.d_kv = self.n_kvh * self.d_hd
        self.ring_bytes_bf16 = int(2 * self.window_size * self.d_kv * 2)
        self.spatial_bound = 2.0
        self._mask_cache: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

        self.short_conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, groups=self.d_model, bias=False)
        self.alpha_short = nn.Parameter(torch.tensor(0.30))

        qkv_dim = self.d_q + 2 * self.d_kv
        self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
        self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=False)
        self.o_gate = nn.Linear(self.d_model, self.d_q, bias=True)
        self.raw_beta = nn.Parameter(torch.full((self.n_qh,), 3.0))      # softplus ~ 3.05
        # Mild log-spaced causal window decay (0..W stays sharp for exact copying!)
        lams = torch.logspace(-3.2, -1.6, self.n_qh)
        self.raw_decay = nn.Parameter(torch.log(torch.expm1(lams).clamp_min(1e-5)))
        self.alpha_win = nn.Parameter(torch.tensor(0.55))
        self.alpha_sp_res = nn.Parameter(torch.tensor(0.50))
        self.spatial_out = nn.Linear(self.d_q, self.d_model, bias=False)
        with torch.no_grad():
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            nn.init.normal_(self.spatial_out.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))

    def _get_window_masks(self, T: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (int(T), str(device))
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        idx = torch.arange(T, device=device)
        dist = idx.unsqueeze(1) - idx.unsqueeze(0)  # t - s
        invalid = ~((dist >= 0) & (dist < self.window_size))
        dist_f = dist.clamp_min(0).float().view(1, 1, T, T)
        inv_m = invalid.view(1, 1, T, T)
        if len(self._mask_cache) < 16:
            self._mask_cache[key] = (dist_f, inv_m)
        return dist_f, inv_m

    def forward(self, s_dir: torch.Tensor, m_obs: torch.Tensor, wy_mode: str = "wy_train") -> torch.Tensor:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        short = self.short_conv(F.pad(m_flat.transpose(1, 2), (2, 0))).transpose(1, 2).reshape(B, T, H, 3)

        qkv_c = self.qkv_conv(F.pad(self.qkv_proj(m_flat).transpose(1, 2), (3, 0))).transpose(1, 2)
        q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
        og = torch.sigmoid(self.o_gate(m_flat).float())

        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            q = F.normalize(q_r.float().reshape(B, T, self.n_qh, self.d_hd), dim=-1, eps=1e-6)
            k = F.normalize(k_r.float().reshape(B, T, self.n_kvh, self.d_hd), dim=-1, eps=1e-6)
            v = v_r.float().reshape(B, T, self.n_kvh, self.d_hd)
            k_rep = torch.repeat_interleave(k, repeats=self.gqa_rep, dim=2)  # [B, T, n_qh, d_hd]
            v_rep = torch.repeat_interleave(v, repeats=self.gqa_rep, dim=2)
            # Compute causal window attention in float32 [B, n_qh, T, T] (T <= 512 in 8M screen!)
            qf = q.transpose(1, 2)      # [B, n_qh, T, d_hd]
            kf = k_rep.transpose(1, 2)  # [B, n_qh, T, d_hd]
            vf = v_rep.transpose(1, 2)
            beta = F.softplus(self.raw_beta.float()).clamp(0.1, 25.0).view(1, self.n_qh, 1, 1)
            dec = F.softplus(self.raw_decay.float()).clamp(0.0, 1.0).view(1, self.n_qh, 1, 1)
            dist_f, inv_m = self._get_window_masks(T, s_dir.device)
            scores = torch.matmul(qf, kf.transpose(-2, -1)) * beta - dec * dist_f
            scores = scores.masked_fill(inv_m, -1e9)
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, vf).transpose(1, 2).reshape(B, T, self.d_q)
            ctx = ctx * og

        out_w = self.spatial_out(ctx.to(short.dtype)).reshape(B, T, H, 3)
        a_h3 = self.alpha_short.to(short.dtype) * short + self.alpha_win.to(short.dtype) * out_w
        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            return bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)

    def init_ring_cache(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        return {
            "short_buf": torch.zeros((B, self.d_model, 2), device=device, dtype=torch.float32),
            "qkv_buf": torch.zeros((B, self.d_q + 2 * self.d_kv, 3), device=device, dtype=torch.float32),
            "k_ring": torch.zeros((B, self.window_size, self.n_kvh, self.d_hd), device=device, dtype=torch.float32),
            "v_ring": torch.zeros((B, self.window_size, self.n_kvh, self.d_hd), device=device, dtype=torch.float32),
            "pos_ring": torch.full((B, self.window_size), -1, device=device, dtype=torch.long),
            "t_cur": torch.zeros((1,), device=device, dtype=torch.long),
        }

    @torch.no_grad()
    def step_ring_token(self, s_tok: torch.Tensor, m_tok: torch.Tensor, cache: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Exact `O(1)` sliding-window ring step (handles arbitrary wrap-around `T > W`!)."""
        B, _, H, _ = s_tok.shape
        mf = m_tok.reshape(B, 3 * H).float()
        win_s = torch.cat([cache["short_buf"], mf.unsqueeze(-1)], dim=-1)
        short = (win_s * self.short_conv.weight.float().squeeze(1).unsqueeze(0)).sum(dim=-1).reshape(B, 1, H, 3)
        cache["short_buf"] = win_s[:, :, 1:]

        qkv_p = F.linear(mf, self.qkv_proj.weight.float())
        win_q = torch.cat([cache["qkv_buf"], qkv_p.unsqueeze(-1)], dim=-1)
        qkv_c = (win_q * self.qkv_conv.weight.float().squeeze(1).unsqueeze(0)).sum(dim=-1)
        cache["qkv_buf"] = win_q[:, :, 1:]

        q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
        og = torch.sigmoid(F.linear(mf, self.o_gate.weight.float(), self.o_gate.bias.float()))
        q = F.normalize(q_r.reshape(B, self.n_qh, self.d_hd), dim=-1, eps=1e-6)
        k = F.normalize(k_r.reshape(B, self.n_kvh, self.d_hd), dim=-1, eps=1e-6)
        v = v_r.reshape(B, self.n_kvh, self.d_hd)

        t_val = int(cache["t_cur"].item())
        slot = t_val % self.window_size
        cache["k_ring"][:, slot] = k
        cache["v_ring"][:, slot] = v
        cache["pos_ring"][:, slot] = t_val
        cache["t_cur"].add_(1)

        k_rep = torch.repeat_interleave(cache["k_ring"], repeats=self.gqa_rep, dim=2)  # [B, W, n_qh, d_hd]
        v_rep = torch.repeat_interleave(cache["v_ring"], repeats=self.gqa_rep, dim=2)
        dist = (t_val - cache["pos_ring"]).float()  # [B, W]
        valid = cache["pos_ring"] >= 0
        beta = F.softplus(self.raw_beta.float()).clamp(0.1, 25.0).view(1, self.n_qh, 1)
        dec = F.softplus(self.raw_decay.float()).clamp(0.0, 1.0).view(1, self.n_qh, 1)
        scores = torch.einsum("bhd,bwhd->bhw", q, k_rep) * beta - dec * dist.clamp_min(0.0).unsqueeze(1)
        scores = scores.masked_fill(~valid.unsqueeze(1), -1e9)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.einsum("bhw,bwhd->bhd", attn, v_rep).reshape(B, 1, self.d_q) * og.unsqueeze(1)
        out_w = F.linear(ctx, self.spatial_out.weight.float()).reshape(B, 1, H, 3)
        return bound_field_so3(self.alpha_short.float() * short + self.alpha_win.float() * out_w, self.spatial_bound)


# =============================================================================
# 3. Factorial Block & Model (`bglu` vs `cbglu`, `win0` vs `win1`, `a_max = 1.2`)
# =============================================================================

class FactorialSpinorBlock(nn.Module):
    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta: int,
        cluster_g: int,
        d_k: int,
        d_ff: int,
        ffn_mode: str = "bglu",     # "bglu" | "cbglu"
        use_window: bool = False,
        window_size: int = 512,
        win_qh: int = 8,
        win_kvh: int = 4,
        win_d_hd: int = 32,
        width_mult: float = 1.0,
        a_max: float = 1.2,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.ffn_mode = str(ffn_mode)
        self.use_window = bool(use_window)
        self.h_max = 4.0
        self.a_max = float(a_max)

        if self.use_window:
            self.glial: nn.Module = SharedKVWindowGlialField(
                n_heads=n_heads, window_size=window_size, n_qh=win_qh, n_kvh=win_kvh, d_hd=win_d_hd, width_mult=width_mult
            )
        else:
            self.glial = DP2EwaldGlialField(
                n_heads=n_heads, n_ewald=n_ewald, n_delta=n_delta, cluster_g=cluster_g, d_k=d_k, width_mult=width_mult
            )

        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=False)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.out_field.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))
        if self.ffn_mode == "cbglu":
            self.bias_g = nn.Parameter(torch.zeros(d_ff))
            self.bias_u = nn.Parameter(torch.zeros(d_ff))
        else:
            self.register_parameter("bias_g", None)
            self.register_parameter("bias_u", None)

        self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
        self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.0))
        self.raw_a_sp = nn.Parameter(torch.full((n_heads,), -0.4))
        self.raw_b_sp = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_sp = nn.Parameter(torch.full((n_heads,), -1.8))
        self.raw_lam_sp = nn.Parameter(torch.full((n_heads,), -1.0))
        self.raw_a_loc = nn.Parameter(torch.full((n_heads,), -0.4))
        self.raw_b_loc = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_loc = nn.Parameter(torch.full((n_heads,), -2.0))
        self.raw_lam_loc = nn.Parameter(torch.full((n_heads,), -1.0))

    def _apply_ffn(self, m_half: torch.Tensor, ref_dtype: torch.dtype) -> torch.Tensor:
        B, T, H, _ = m_half.shape
        ug = self.in_fuse(m_half.reshape(B, T, 3 * H).to(ref_dtype))
        half = ug.shape[-1] // 2
        g_pre, u_pre = ug[..., :half], ug[..., half:]
        if self.ffn_mode == "cbglu":
            bg = self.bias_g.to(g_pre.dtype)
            bu = self.bias_u.to(u_pre.dtype)
            nl = torch.tanh(g_pre + bg) * torch.tanh(u_pre + bu) - torch.tanh(bg) * torch.tanh(bu)
        else:
            nl = torch.tanh(g_pre) * torch.tanh(u_pre)
        return self.out_field(nl).reshape(B, T, H, 3)

    def _tick(self, s, p, f_in, h_anc, s0_bnd, which: str):
        ext = self.ext_sp if which == "sp" else self.ext_loc
        ra = self.raw_a_sp if which == "sp" else self.raw_a_loc
        rb = self.raw_b_sp if which == "sp" else self.raw_b_loc
        rz = self.raw_zeta_sp if which == "sp" else self.raw_zeta_loc
        rl = self.raw_lam_sp if which == "sp" else self.raw_lam_loc
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            return smooth_sl2c_gibbs_tick(s, p, f_in, h_anc, s0_bnd, ext, ra, rb, rz, rl, h_max=self.h_max, a_max=self.a_max)

    def forward(self, s, p, m, h_anc, s0_bnd, wy_mode: str = "wy_train"):
        a_sp = self.glial(s, m, wy_mode=wy_mode)
        s_half, p_half, m_half = self._tick(s, p, a_sp, h_anc, s0_bnd, "sp")
        h_nl = self._apply_ffn(m_half, a_sp.dtype)
        return self._tick(s_half, p_half, h_nl, s_half, s0_bnd, "loc")


class FactorialSpinorLM(nn.Module):
    def __init__(self, cfg: Dict[str, Any], vocab_size: int = 8192, a_max: float = 1.2):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = int(vocab_size)
        self.n_heads = int(cfg["n_heads"])
        self.d_model = 3 * self.n_heads
        self.n_layers = int(cfg["n_layers"])
        self.width_mult = float(self.n_heads) / float(cfg["base_n_heads"])
        self.wy_mode = "wy_train"
        self.a_max = float(a_max)

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.04)
        self.readout = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.readout.weight = self.embed.weight  # Tied embed/readout!
        self.tau_out = nn.Parameter(torch.tensor(2.0))

        win_idx = (self.n_layers // 2) if cfg["window"] == "win1" else -1
        self.win_idx = win_idx
        self.blocks = nn.ModuleList([
            FactorialSpinorBlock(
                n_heads=self.n_heads,
                n_ewald=cfg["n_ewald"],
                n_delta=cfg["n_delta"],
                cluster_g=cfg["cluster_g"],
                d_k=cfg["d_k"],
                d_ff=(cfg["d_ff_win"] if i == win_idx else cfg["d_ff"]),
                ffn_mode=cfg["ffn"],
                use_window=(i == win_idx),
                window_size=cfg.get("window_size", 512),
                win_qh=cfg.get("win_qh", 8),
                win_kvh=cfg.get("win_kvh", 4),
                win_d_hd=cfg.get("win_d_hd", 32),
                width_mult=self.width_mult,
                a_max=self.a_max,
            )
            for i in range(self.n_layers)
        ])

    def _readout_from_m(self, m: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = m.shape
        scale_ro = self.tau_out.clamp_min(0.25) / float(self.width_mult)
        return self.readout((scale_ro * m.reshape(B, T, 3 * H)).to(self.embed.weight.dtype))

    def forward(self, tokens: torch.Tensor, K_top: int = 1, return_ticks_m: bool = False) -> Dict[str, Any]:
        B, T = tokens.shape
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
        s, p, m = s0, torch.ones((B, T, self.n_heads, 1), device=tokens.device, dtype=torch.float32), s0
        for idx in range(self.n_layers - 1):
            s, p, m = self.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=self.wy_mode)
        ha_top = s
        ticks_m = []
        for _k in range(max(1, int(K_top))):
            s, p, m = self.blocks[-1](s, p, m, ha_top, s0, wy_mode=self.wy_mode)
            if return_ticks_m:
                ticks_m.append(m)
        out: Dict[str, Any] = {"logits": self._readout_from_m(m)}
        if return_ticks_m:
            out["ticks_m"] = ticks_m
        return out


def build_factorial_cell_specs(smoke_test: bool = False) -> List[Dict[str, Any]]:
    """Exact 2^3 = 8 non-embedding-matched cell configurations (4.867M - 4.888M at full 8M)."""
    specs = []
    for depth in ("L4", "L12"):
        for ffn in ("bglu", "cbglu"):
            for win in ("win0", "win1"):
                if smoke_test:
                    if depth == "L4":
                        cfg = dict(
                            cell_id=f"{depth}_{ffn}_{win}", depth=depth, ffn=ffn, window=win,
                            n_layers=4, n_heads=24, n_ewald=8, n_delta=16, cluster_g=8, d_k=16,
                            d_ff=72, d_ff_win=88, base_n_heads=24, window_size=512, win_qh=4, win_kvh=2, win_d_hd=16,
                        )
                    else:
                        cfg = dict(
                            cell_id=f"{depth}_{ffn}_{win}", depth=depth, ffn=ffn, window=win,
                            n_layers=6, n_heads=16, n_ewald=8, n_delta=8, cluster_g=8, d_k=16,
                            d_ff=48, d_ff_win=56, base_n_heads=16, window_size=512, win_qh=4, win_kvh=2, win_d_hd=16,
                        )
                else:
                    if depth == "L4":
                        cfg = dict(
                            cell_id=f"{depth}_{ffn}_{win}", depth=depth, ffn=ffn, window=win,
                            n_layers=4, n_heads=128, n_ewald=48, n_delta=80, cluster_g=16, d_k=48,
                            d_ff=376, d_ff_win=712, base_n_heads=48, window_size=512, win_qh=8, win_kvh=4, win_d_hd=32,
                        )
                    else:
                        cfg = dict(
                            cell_id=f"{depth}_{ffn}_{win}", depth=depth, ffn=ffn, window=win,
                            n_layers=12, n_heads=72, n_ewald=24, n_delta=48, cluster_g=16, d_k=48,
                            d_ff=224, d_ff_win=280, base_n_heads=48, window_size=512, win_qh=8, win_kvh=4, win_d_hd=32,
                        )
                specs.append(cfg)
    return specs


def build_algo_cell_cfg(cell_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Matched compact algo config preserving depth/FFN/window factor levels."""
    if cell_cfg["depth"] == "L4":
        return dict(
            n_layers=4, n_heads=32, n_ewald=8, n_delta=24, cluster_g=8, d_k=16,
            d_ff=96, d_ff_win=120, base_n_heads=32, ffn=cell_cfg["ffn"], window=cell_cfg["window"],
            window_size=512, win_qh=4, win_kvh=2, win_d_hd=32,
        )
    return dict(
        n_layers=8, n_heads=24, n_ewald=8, n_delta=16, cluster_g=8, d_k=16,
        d_ff=72, d_ff_win=88, base_n_heads=24, ffn=cell_cfg["ffn"], window=cell_cfg["window"],
        window_size=512, win_qh=4, win_kvh=2, win_d_hd=32,
    )


def _count_params_split(model: nn.Module) -> Dict[str, int]:
    seen = set()
    tot = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            tot += int(p.numel())
    emb = int(model.embed.weight.numel())
    return {"total": tot, "embed": emb, "non_embed": tot - emb}


# =============================================================================
# 4. Unchanged `V32HybridMuonAdamW` + STE `Dual-Shell D4` PC QAT
# =============================================================================

def _fast_newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Exact quintic Newton-Schulz polar factor `U V^T`, using BF16 Tensor Cores on SM 8.0+ GPUs."""
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = bool(G.is_cuda and _CUDA_MAJOR >= 8)
    X = G.bfloat16() if use_bf16 else G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.float().norm().to(X.dtype) + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    out = X.T if transposed else X
    return out.float() if use_bf16 else out


class V32HybridMuonAdamWExact:
    """Exact copy of locked `V32HybridMuonAdamW` (Opus R17 Q3: zero change to Muon scaling!)."""

    def __init__(self, model: nn.Module, base_lr: float = 0.020, muon_lr: float = 0.032, wd: float = 0.05, momentum: float = 0.95):
        self.muon_params: List[Tuple[str, nn.Parameter, float]] = []
        self.muon_bufs: List[torch.Tensor] = []
        self.base_lr = float(base_lr)
        self.muon_lr_base = float(muon_lr)
        self.wd = float(wd)
        self.muon_momentum = float(momentum)
        self.cur_lr_scale = 1.0
        m = float(model.width_mult)

        adam_embed, adam_gate2d, adam_1d = [], [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_embed = ("embed" in name) or ("readout.weight" in name)
            is_gate = "gate_proj.weight" in name
            is_body_w = (p.ndim == 2) and ("weight" in name) and (min(p.shape) >= 16) and (not is_embed) and (not is_gate)
            if is_body_w:
                d_out, d_in = p.shape
                self.muon_params.append((name, p, math.sqrt(float(d_out) / float(d_in))))
                self.muon_bufs.append(torch.zeros_like(p.data, dtype=torch.float32))
            elif is_embed:
                adam_embed.append(p)
            elif is_gate:
                adam_gate2d.append(p)
            else:
                adam_1d.append(p)

        groups = []
        if adam_embed:
            groups.append({"params": adam_embed, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        if adam_gate2d:
            groups.append({"params": adam_gate2d, "lr": base_lr / m, "base_mult": 1.0 / m, "weight_decay": 0.01})
        if adam_1d:
            groups.append({"params": adam_1d, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        use_cuda_fused = any(p.is_cuda for g in groups for p in g["params"])
        if use_cuda_fused:
            try:
                self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)
            except (TypeError, RuntimeError):
                self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        else:
            self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95))

    def zero_grad(self, set_to_none: bool = True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for _, p, _ in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def set_lr_factor(self, factor: float):
        self.cur_lr_scale = float(factor)
        for pg in self.adam.param_groups:
            pg["lr"] = self.base_lr * pg["base_mult"] * self.cur_lr_scale

    @torch.no_grad()
    def step(self, scaler: Optional[torch.amp.GradScaler] = None):
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(self.adam)
            inv_s = 1.0 / max(float(scaler.get_scale()), 1e-12)
            for _n, p, _s in self.muon_params:
                if p.grad is not None:
                    p.grad.mul_(inv_s)
            scaler.step(self.adam)
            if all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for _n, p, _s in self.muon_params):
                self._muon_step()
            scaler.update()
        else:
            self.adam.step()
            self._muon_step()

    @torch.no_grad()
    def _muon_step(self):
        lr_m = self.muon_lr_base * self.cur_lr_scale
        mu = self.muon_momentum
        for idx, (_nm, p, spec_sc) in enumerate(self.muon_params):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            buf = self.muon_bufs[idx]
            buf.mul_(mu).add_(g)
            orth = _fast_newton_schulz5(g.add(buf, alpha=mu), steps=5)
            if self.wd > 0.0:
                p.data.mul_(1.0 - lr_m * self.wd)
            p.data.add_(orth.to(p.dtype), alpha=-(lr_m * spec_sc))


def fast_nearest_d4_i4_clamped(x4: torch.Tensor) -> torch.Tensor:
    """Zero-sync branchless Conway-Sloane D_4 nearest-lattice-point + clamp to [-8..+7]^4.
    Bit-exact match to `nearest_d4_i4_clamped` with ZERO `.any()`, `nonzero()`, or `.item()` syncs!
    """
    orig_shape = x4.shape
    xf = x4.reshape(-1, 4).float()
    r = torch.where(xf >= 0.0, torch.floor(xf + 0.5), torch.ceil(xf - 0.5)).to(torch.int32)
    gap = (xf - r.float()).abs()
    wi = gap.argmax(dim=-1, keepdim=True)  # [N, 1]
    odd = (r.sum(dim=-1, keepdim=True) & 1) != 0
    step = torch.where(xf.gather(1, wi) >= r.gather(1, wi).float(), 1, -1).to(torch.int32)
    step = torch.where(odd, step, torch.zeros_like(step))
    r = r.scatter_add(1, wi, step)

    q = r.clamp(-8, 7)
    odd_c = (q.sum(dim=-1, keepdim=True) & 1) != 0
    qf = q.float()
    e0 = (xf - qf).pow(2)
    d_plus = torch.where(q < 7, (xf - (qf + 1.0)).pow(2) - e0, torch.full_like(e0, 1e30))
    d_minus = torch.where(q > -8, (xf - (qf - 1.0)).pow(2) - e0, torch.full_like(e0, 1e30))
    all_d = torch.cat([d_plus, d_minus], dim=-1)  # [N, 8]: 0..3 -> +1, 4..7 -> -1
    best = all_d.argmin(dim=-1, keepdim=True)
    best_i = best % 4
    best_dir = torch.where(best < 4, 1, -1).to(torch.int32)
    best_dir = torch.where(odd_c, best_dir, torch.zeros_like(best_dir))
    q = q.scatter_add(1, best_i, best_dir)
    return q.reshape(orig_shape)


def fast_quantize_dual_shell_d4_pc(w: torch.Tensor, qmax: float = 7.0) -> torch.Tensor:
    """Zero-sync branchless per-output-channel Dual-Shell Conway-Sloane D_4 (`4.00 b/w`)."""
    tf = w.detach().float()
    assert tf.ndim == 2
    out_c, in_c = tf.shape
    scale = tf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / float(qmax)
    pad = (-in_c) % 4
    mat = F.pad(tf, (0, pad)) if pad else tf
    x4 = (mat / scale).reshape(-1, 4)
    a = fast_nearest_d4_i4_clamped(2.0 * x4)
    b = fast_nearest_d4_i4_clamped(x4)
    rec_a = 0.5 * a.float()
    rec_b = b.float()
    coarse = (x4 - rec_b).pow(2).sum(dim=-1) < (x4 - rec_a).pow(2).sum(dim=-1)
    x_hat = torch.where(coarse[:, None], rec_b, rec_a).reshape(out_c, in_c + pad)
    if pad:
        x_hat = x_hat[:, :in_c]
    return x_hat * scale


def _ste_d4_pc(w: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        wq = fast_quantize_dual_shell_d4_pc(w, qmax=7.0)
    return w + (wq.to(w.dtype) - w).detach()


class _STEDualD4Linear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.weight = lin.weight
        self.bias = lin.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, _ste_d4_pc(self.weight), self.bias)


def attach_ste_dual_d4_pc(model: nn.Module) -> nn.Module:
    m = copy.deepcopy(model)
    def _rep(parent: nn.Module):
        for nm, ch in list(parent.named_children()):
            if isinstance(ch, nn.Linear):
                setattr(parent, nm, _STEDualD4Linear(ch))
            else:
                _rep(ch)
    _rep(m)
    m.readout.weight = m.embed.weight
    return m


@torch.no_grad()
def eval_3dom_bf16_and_d4_pc(model: nn.Module, val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]], amp_ctx: Callable[[], Any]) -> Dict[str, float]:
    model.eval()
    bpbs_fp = []
    with amp_ctx():
        for _d, (xv, yv, bpt) in val_sets.items():
            lg = model(xv, K_top=1)["logits"].float()
            bpbs_fp.append(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item()) / (math.log(2.0) * bpt))
    # Branchless zero-sync exact Dual-Shell D4 PC weight eval (includes readout without mutating tied embed!)
    sd_orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
    orig_ro_param = model.readout.weight
    for nm, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, _STEDualD4Linear)):
            wq = fast_quantize_dual_shell_d4_pc(mod.weight.data, qmax=7.0).to(mod.weight.dtype)
            if nm == "readout":
                model.readout.weight = nn.Parameter(wq, requires_grad=False)
            else:
                mod.weight.data.copy_(wq)
    bpbs_d4 = []
    with amp_ctx():
        for _d, (xv, yv, bpt) in val_sets.items():
            lg = model(xv, K_top=1)["logits"].float()
            bpbs_d4.append(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item()) / (math.log(2.0) * bpt))
    model.readout.weight = orig_ro_param
    model.load_state_dict(sd_orig, strict=True)
    model.readout.weight = model.embed.weight
    return {"bf16_bpb": round(float(np.mean(bpbs_fp)), 4), "d4_pc_bpb": round(float(np.mean(bpbs_d4)), 4)}


# =============================================================================
# 5. All 5 Opus R17 Diagnostic Probes + In-Window 256-Tok Copy Benchmark
# =============================================================================

@torch.no_grad()
def run_opus_r17_probes(model: FactorialSpinorLM, x_probe: torch.Tensor) -> Dict[str, Any]:
    model.eval()
    B, T = x_probe.shape
    H = model.n_heads
    s0 = normalize_s2(model.embed(x_probe).reshape(B, T, H, 3).float())
    s, p, m = s0, torch.ones((B, T, H, 1), device=x_probe.device, dtype=torch.float32), s0
    a_all, c_all, p_all, sat2_list, dead10_list = [], [], [], [], []
    const_070 = 0
    for idx, blk in enumerate(model.blocks):
        ha = s0 if idx == 0 else s
        a_sp = blk.glial(s, m, wy_mode="seq")
        for s_in, f_in, h_a, wh in ((s, a_sp, ha, "sp"),):
            ext = blk.ext_sp.float().view(1, 1, -1, 1)
            ar = F.softplus(blk.raw_a_sp.float()).view(1, 1, H, 1)
            zt = F.softplus(blk.raw_zeta_sp.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
            he = bound_field_so3(f_in.float() + zt * s0 + ext * h_a, blk.h_max)
            hn = he.norm(dim=-1, keepdim=True)
            hh = he / hn.clamp_min(1e-8)
            a_all.append((blk.a_max * torch.tanh((ar * hn) / blk.a_max)).detach().cpu().reshape(-1))
            c_all.append((s_in * hh).sum(dim=-1).clamp(-1.0, 1.0).detach().cpu().reshape(-1))
        s_half, p_half, m_half = blk._tick(s, p, a_sp, ha, s0, "sp")
        p_all.append(p_half.detach().cpu().reshape(-1))
        res_len = s_half.mean(dim=(0, 1)).norm(dim=-1)
        const_070 += int((res_len > 0.70).sum().item())
        ug = blk.in_fuse(m_half.reshape(B, T, 3 * H).float())
        if blk.ffn_mode == "cbglu":
            half = ug.shape[-1] // 2
            z_all = torch.cat([ug[..., :half] + blk.bias_g.float(), ug[..., half:] + blk.bias_u.float()], dim=-1)
        else:
            z_all = ug
        sat2_list.append(float((z_all.abs() > 2.0).float().mean().item()) * 100.0)
        cn = blk.out_field.weight.float().norm(dim=0)
        med = float(cn.median().item())
        dead10_list.append(float((cn < 0.10 * med).float().mean().item()) * 100.0)
        h_nl = blk._apply_ffn(m_half, torch.float32)
        s, p, m = blk._tick(s_half, p_half, h_nl, s_half, s0, "loc")

    # Forward JVP gain chi = (1/(2L)) * log10(||dm_end / ds_0||)
    def _roll(s_st: torch.Tensor) -> torch.Tensor:
        sc, pc, mc = s_st, torch.ones((B, T, H, 1), device=x_probe.device, dtype=torch.float32), s_st
        for b_i, b in enumerate(model.blocks):
            sc, pc, mc = b(sc, pc, mc, (s0 if b_i == 0 else sc), s0, wy_mode="seq")
        return mc

    m_ref = _roll(s0)
    eps = 1e-3
    gains = []
    for k in range(2):
        gen = torch.Generator(device=x_probe.device).manual_seed(5500 + k)
        dv = torch.randn(s0.shape, device=x_probe.device, generator=gen)
        dv = dv - (dv * s0).sum(dim=-1, keepdim=True) * s0
        dv = dv / dv.norm().clamp_min(1e-8)
        gains.append(float(((_roll(normalize_s2(s0 + eps * dv)) - m_ref) / eps).norm().item()))
    mg = max(float(np.mean(gains)), 1e-12)
    chi = math.log10(mg) / float(2 * model.n_layers)

    a_cat = torch.cat(a_all).numpy()
    c_cat = torch.cat(c_all).numpy()
    p_cat = torch.cat(p_all).numpy()
    return {
        "chi_per_tick": round(chi, 4),
        "jvp_total_gain": round(mg, 4),
        "a_med": round(float(np.median(a_cat)), 4),
        "a_p95": round(float(np.percentile(a_cat, 95)), 4),
        "a_max": round(float(a_cat.max()), 4),
        "c_med": round(float(np.median(c_cat)), 4),
        "p_mean": round(float(p_cat.mean()), 4),
        "const_heads_gt_070": int(const_070),
        "ffn_sat_gt2_pct": round(float(max(sat2_list)), 3),
        "wdown_dead_10pct": round(float(max(dead10_list)), 3),
    }


def sample_window_copy_batch(B: int, T_seq: int, span_len: int, vocab_content: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Place a random 4-token key + `span_len`-token payload early in [0..64], fill distractors,
    then repeat the 4-token key at pos `q_pos in [T_seq - 64 .. T_seq - span_len - 5]` -> distance 128..448 <= 512!
    Special token `0` = pad/noise offset? Use vocab: 0..vocab_content-1 content, vocab_content = <CUE>.
    """
    CUE = vocab_content
    x = rng.integers(0, vocab_content, size=(B, T_seq), dtype=np.int64)
    y = np.full((B, T_seq), -100, dtype=np.int64)
    mask_pos = np.zeros((B, T_seq), dtype=bool)
    key_len = 4
    q_hi = T_seq - key_len - span_len - 2
    min_dist = min(128, max(32, q_hi - 16))
    p0_hi = max(5, min(64, q_hi - min_dist))
    for b in range(B):
        p0 = int(rng.integers(4, p0_hi))
        key = rng.integers(0, vocab_content, size=key_len)
        payload = rng.integers(0, vocab_content, size=span_len)
        x[b, p0] = CUE
        x[b, p0 + 1 : p0 + 1 + key_len] = key
        x[b, p0 + 1 + key_len : p0 + 1 + key_len + span_len] = payload
        # Query placed far away inside W=512 window (never exceeding q_hi)
        q_lo = max(p0 + min_dist, min(q_hi - 1, T_seq - 96))
        q_lo = min(q_lo, q_hi - 1)
        q0 = int(rng.integers(q_lo, q_hi))
        x[b, q0] = CUE
        x[b, q0 + 1 : q0 + 1 + key_len] = key
        x[b, q0 + 1 + key_len : q0 + 1 + key_len + span_len] = payload
        # Predict payload tokens immediately after key
        for j in range(span_len):
            tgt_i = q0 + key_len + j
            y[b, tgt_i] = payload[j]
            mask_pos[b, tgt_i] = True
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask_pos)


def _clip_grad_norm(params, max_norm: float, device: torch.device) -> None:
    if device.type == "cuda":
        try:
            torch.nn.utils.clip_grad_norm_(params, max_norm, foreach=True)
            return
        except TypeError:
            pass
    torch.nn.utils.clip_grad_norm_(params, max_norm)


def verify_unit_invariants(device: torch.device) -> Dict[str, Any]:
    """Mandatory smoke-test assertions: smooth-cap grad < 1e-12, D4 branchless exact 0.0, W=512 ring wrap < 1e-5, param spread <= 0.5%."""
    # 1. Smooth-cap derivative finite-diff check
    u = torch.tensor([0.2, 0.8, 1.5, 3.0], dtype=torch.float64, requires_grad=True)
    a = 1.2 * torch.tanh(u / 1.2)
    a.sum().backward()
    grad_err = float((u.grad - (1.0 - (a.detach() / 1.2).pow(2))).abs().max().item())
    assert grad_err < 1e-12, f"smooth-cap grad err {grad_err}"

    # 2. Zero-sync branchless Dual-Shell D_4 PC exact parity vs reference (divisible & non-divisible shapes)
    torch.manual_seed(92)
    d4_errs = []
    for shp in ((128, 384), (72, 218)):
        w_t = torch.randn(shp, device=device, dtype=torch.float32) * 0.25
        # Inject exact boundary half-integers & saturation outliers to stress parity clamp!
        w_t[0, :8] = torch.tensor([-2.5, -1.75, -0.5, -0.25, 0.25, 0.5, 1.75, 2.5], device=device)
        ref_q, _ = quantize_dual_shell_d4_tensor(w_t, mode="per_out_channel", qmax=7.0)
        fast_q = fast_quantize_dual_shell_d4_pc(w_t, qmax=7.0)
        d4_errs.append(float((ref_q - fast_q).abs().max().item()))
    d4_err = max(d4_errs)
    assert d4_err == 0.0, f"Branchless Dual-Shell D4 parity failed: {d4_err} (errs={d4_errs})"

    # 3. SharedKVWindowGlialField wrap-around parity (T=40 > W=16 -> verifies exact ring overwrite!)
    torch.manual_seed(91)
    W_t, T_t, B_t, H_t = 16, 40, 2, 16
    win_mod = SharedKVWindowGlialField(n_heads=H_t, window_size=W_t, n_qh=4, n_kvh=2, d_hd=8).to(device).eval()
    s_in = normalize_s2(torch.randn(B_t, T_t, H_t, 3, device=device))
    m_in = s_in * 0.7
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cd = torch.backends.cudnn.allow_tf32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            par_out = win_mod(s_in, m_in)
            rc = win_mod.init_ring_cache(B_t, device)
            inc_outs = [win_mod.step_ring_token(s_in[:, t : t + 1], m_in[:, t : t + 1], rc) for t in range(T_t)]
            inc_out = torch.cat(inc_outs, dim=1)
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cd
    ring_err = float((par_out - inc_out).abs().max().item())
    assert ring_err < 1e-5, f"Ring wrap-around parity failed: {ring_err}"

    # 4. Full 8M non-embedding param spread check across ALL 8 cells
    specs_8m = build_factorial_cell_specs(smoke_test=False)
    ne_counts = {}
    for sp_cfg in specs_8m:
        mdl = FactorialSpinorLM(sp_cfg, vocab_size=8192)
        ne_counts[sp_cfg["cell_id"]] = _count_params_split(mdl)["non_embed"]
        del mdl
    mn_p, mx_p = min(ne_counts.values()), max(ne_counts.values())
    spread_pct = round(100.0 * (mx_p - mn_p) / float(mn_p), 3)
    assert spread_pct <= 0.50, f"Non-embed param spread {spread_pct}% > 0.50%: {ne_counts}"
    return {
        "smooth_cap_grad_err": float(f"{grad_err:.2e}"),
        "d4_branchless_max_err": d4_err,
        "ring_wrap_around_parity_err": float(f"{ring_err:.2e}"),
        "non_embed_params_8m": ne_counts,
        "non_embed_spread_pct": spread_pct,
    }


# =============================================================================
# 6. Single `(cell, seed)` Runner, Summary Plot & Full `2^3` Factorial Analysis
# =============================================================================

def run_one_cell_seed(
    cfg: Dict[str, Any],
    seed: int,
    tr_gpu: torch.Tensor,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    x_probe: torch.Tensor,
    device: torch.device,
    amp_ctx: Callable[[], Any],
    scaler: torch.amp.GradScaler,
    steps: int,
    s3_steps: int,
    kv_steps: int,
    copy_steps: int,
    smoke_test: bool,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 1500)
    B_tr, T_tr = (4, 64) if smoke_test else (16, 256)
    mdl = FactorialSpinorLM(cfg, vocab_size=8192, a_max=1.2).to(device)
    mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
    ps = _count_params_split(mdl)

    opt = V32HybridMuonAdamWExact(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    swa = SWAAccumulator()
    qat_start = max(1, int(0.90 * steps))
    swa_start = max(0, int(0.78 * qat_start))
    max_ps = int(tr_gpu.numel()) - T_tr - 1
    # Pre-sample all start indices & upload once -> zero per-step CPU/PCIe stalls!
    all_starts = torch.from_numpy(np.stack([rng.integers(0, max_ps, size=B_tr) for _ in range(steps)], axis=0)).to(device)
    offs = torch.arange(T_tr + 1, device=device).unsqueeze(0)
    snap_90 = None

    t0 = time.perf_counter()
    mdl.train()
    for step in range(steps):
        if step == qat_start:
            # Snapshot 90% model for BF16 & 0-QAT eval, then fork final 10% into compute-matched STE Dual-D4 PC QAT!
            swa_eval_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            if swa.n > 0:
                swa.apply_to(mdl)
                swa_eval_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            snap_90 = swa_eval_sd
            mdl_q = attach_ste_dual_d4_pc(mdl).to(device).train()
            opt_q = V32HybridMuonAdamWExact(mdl_q, base_lr=0.004, muon_lr=0.008, wd=0.01)
            mdl = mdl_q
            opt = opt_q

        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.06, quench_start=0.72, min_ratio=0.05))
        seq = tr_gpu[all_starts[step].unsqueeze(1) + offs].long()
        xb, yb = seq[:, :-1], seq[:, 1:]
        opt.zero_grad(set_to_none=True)
        with amp_ctx():
            loss = F.cross_entropy(mdl(xb, K_top=1)["logits"].float().reshape(-1, 8192), yb.reshape(-1))
        scaler.scale(loss).backward()
        _clip_grad_norm(mdl.parameters(), 1.0, device)
        opt.step(scaler)

        if step < qat_start and step >= swa_start and (step % max(1, (qat_start - swa_start) // 10) == 0 or step == qat_start - 1):
            swa.update(mdl)

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = round(time.perf_counter() - t0, 2)
    tok_s = round((steps * B_tr * T_tr) / max(wall_s, 1e-6), 1)
    del all_starts, offs

    # Evaluate 90% BF16 / 0-QAT Dual-D4 PC AND 100% compute-matched 10%-QAT Dual-D4 PC!
    m_base_ev = FactorialSpinorLM(cfg, vocab_size=8192, a_max=1.2).to(device)
    m_base_ev.load_state_dict(snap_90 if snap_90 is not None else mdl.state_dict(), strict=True)
    m_base_ev.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
    ev_90 = eval_3dom_bf16_and_d4_pc(m_base_ev, val_sets, amp_ctx)
    probes = run_opus_r17_probes(m_base_ev, x_probe)
    del m_base_ev

    mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
    ev_qat = eval_3dom_bf16_and_d4_pc(mdl, val_sets, amp_ctx)
    del mdl, opt

    # Matched 4x OOD Non-Abelian S_3 (pre-generated & GPU-resident!)
    algo_cfg = build_algo_cell_cfg(cfg)
    torch.manual_seed(seed + 540); rng_s3 = np.random.default_rng(seed + 540)
    B_s3 = 16 if smoke_test else 32
    s3_x, s3_y = sample_s3_batch(s3_steps * B_s3, 16, rng_s3)
    s3_x = s3_x.view(s3_steps, B_s3, 16).to(device)
    s3_y = s3_y.view(s3_steps, B_s3, 16).to(device)
    m_s3 = FactorialSpinorLM(algo_cfg, vocab_size=16, a_max=1.2).to(device)
    m_s3.wy_mode = "seq"
    o_s3 = V32HybridMuonAdamWExact(m_s3, base_lr=0.018, muon_lr=0.034, wd=0.02)
    m_s3.train()
    for step in range(s3_steps):
        o_s3.set_lr_factor(wsd_lr_factor(step, s3_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        o_s3.zero_grad(set_to_none=True)
        with amp_ctx():
            loss = F.cross_entropy(m_s3(s3_x[step], K_top=1)["logits"][:, :, :6].float().reshape(-1, 6), s3_y[step].reshape(-1))
        scaler.scale(loss).backward(); _clip_grad_norm(m_s3.parameters(), 1.0, device); o_s3.step(scaler)
    m_s3.eval(); rng_ev = np.random.default_rng(99540 + seed)
    with torch.no_grad():
        x4, y4 = sample_s3_batch(32 if smoke_test else 128, 64, rng_ev)
        with amp_ctx():
            s3_4x = round(100.0 * (m_s3(x4.to(device), K_top=1)["logits"][:, :, :6].argmax(-1) == y4.to(device)).float().mean().item(), 2)
    del m_s3, o_s3, s3_x, s3_y

    # Matched 4x OOD KV Overwrite (8 -> 32 pairs, pre-generated & GPU-resident!)
    torch.manual_seed(seed + 541); rng_kv = np.random.default_rng(seed + 541)
    B_kv = 16 if smoke_test else 32
    kv_x, kv_y = sample_kv_recall_batch(kv_steps * B_kv, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kv)
    kv_x = kv_x.view(kv_steps, B_kv, -1).to(device)
    kv_y = kv_y.view(kv_steps, B_kv).to(device)
    m_kv = FactorialSpinorLM(algo_cfg, vocab_size=40, a_max=1.2).to(device)
    m_kv.wy_mode = "seq"
    o_kv = V32HybridMuonAdamWExact(m_kv, base_lr=0.015, muon_lr=0.030, wd=0.02)
    m_kv.train()
    for step in range(kv_steps):
        o_kv.set_lr_factor(wsd_lr_factor(step, kv_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        o_kv.zero_grad(set_to_none=True)
        with amp_ctx():
            loss = F.cross_entropy(m_kv(kv_x[step], K_top=1)["logits"][:, -1, :].float(), kv_y[step])
        scaler.scale(loss).backward(); _clip_grad_norm(m_kv.parameters(), 1.0, device); o_kv.step(scaler)
    m_kv.eval(); rng_kev = np.random.default_rng(99541 + seed)
    with torch.no_grad():
        xk4, yk4 = sample_kv_recall_batch(32 if smoke_test else 256, n_pairs=32, n_keys=16, n_vals=16, rng=rng_kev)
        with amp_ctx():
            kv_4x = round(100.0 * (m_kv(xk4.to(device), K_top=1)["logits"][:, -1, :].argmax(-1) == yk4.to(device)).float().mean().item(), 2)
    del m_kv, o_kv, kv_x, kv_y

    # In-Window 256-Tok Multi-Span Copy (T_seq=512 -> 2*T=1024 hits fast parallel WY on CUDA!)
    T_cp = 192 if smoke_test else 512
    span_cp = 4 if smoke_test else 8
    B_cp = 8 if smoke_test else 16
    torch.manual_seed(seed + 542); rng_cp = np.random.default_rng(seed + 542)
    cp_x, cp_y, _cp_mp = sample_window_copy_batch(copy_steps * B_cp, T_cp, span_cp, 64, rng_cp)
    cp_x = cp_x.view(copy_steps, B_cp, T_cp).to(device)
    cp_y = cp_y.view(copy_steps, B_cp, T_cp).to(device)
    m_cp = FactorialSpinorLM(algo_cfg, vocab_size=65, a_max=1.2).to(device)
    m_cp.wy_mode = "wy_train" if device.type == "cuda" else "seq"
    o_cp = V32HybridMuonAdamWExact(m_cp, base_lr=0.015, muon_lr=0.030, wd=0.01)
    m_cp.train()
    for step in range(copy_steps):
        o_cp.set_lr_factor(wsd_lr_factor(step, copy_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        o_cp.zero_grad(set_to_none=True)
        with amp_ctx():
            loss = F.cross_entropy(m_cp(cp_x[step], K_top=1)["logits"].float().reshape(-1, 65), cp_y[step].reshape(-1), ignore_index=-100)
        scaler.scale(loss).backward(); _clip_grad_norm(m_cp.parameters(), 1.0, device); o_cp.step(scaler)
    m_cp.eval(); rng_cev = np.random.default_rng(99542 + seed)
    m_cp.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
    with torch.no_grad():
        xc, yc, mc = sample_window_copy_batch(16 if smoke_test else 64, T_cp, span_cp, 64, rng_cev)
        xc, yc, mc = xc.to(device), yc.to(device), mc.to(device)
        with amp_ctx():
            preds = m_cp(xc, K_top=1)["logits"].argmax(-1)
            copy_acc = round(100.0 * (preds[mc] == yc[mc]).float().mean().item(), 2)
    del m_cp, o_cp, cp_x, cp_y
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rec = {
        "cell_id": cfg["cell_id"],
        "depth": cfg["depth"],
        "ffn": cfg["ffn"],
        "window": cfg["window"],
        "seed": int(seed),
        "params_total": ps["total"],
        "params_non_embed": ps["non_embed"],
        "train_wall_s": wall_s,
        "train_tok_s": tok_s,
        "bf16_bpb": ev_90["bf16_bpb"],
        "d4_pc_0qat_bpb": ev_90["d4_pc_bpb"],
        "d4_pc_10qat_bpb": ev_qat["d4_pc_bpb"],
        "s3_4x_pct": s3_4x,
        "kv_4x_pct": kv_4x,
        "copy_256_pct": copy_acc,
        "probes": probes,
    }
    print(
        f"  [{cfg['cell_id']:14s} s{seed}] ne={ps['non_embed']/1e6:.3f}M | {tok_s:6.0f} tok/s | "
        f"BF16={ev_90['bf16_bpb']:.4f} 0Q={ev_90['d4_pc_bpb']:.4f} QAT={ev_qat['d4_pc_bpb']:.4f} | "
        f"S3={s3_4x:.1f}% KV={kv_4x:.1f}% Copy={copy_acc:.1f}% | chi={probes['chi_per_tick']:+.3f} "
        f"ch={probes['const_heads_gt_070']} sat={probes['ffn_sat_gt2_pct']:.1f}% dead={probes['wdown_dead_10pct']:.1f}%",
        flush=True,
    )
    return rec


def _is_finite_num(v: Any) -> bool:
    if v is None or isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _safe_mean(vals: List[Any], ndigits: int = 4) -> Optional[float]:
    if not vals or any(not _is_finite_num(v) for v in vals):
        return None
    return round(float(np.mean([float(v) for v in vals])), ndigits)


def _safe_max(vals: List[Any], ndigits: int = 3) -> Optional[float]:
    fin = [float(v) for v in vals if _is_finite_num(v)]
    if not fin:
        return None
    return round(max(fin), ndigits)


def analyze_factorial(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_cell: Dict[str, List[Dict[str, Any]]] = {}
    for r in runs:
        by_cell.setdefault(r["cell_id"], []).append(r)

    cells: Dict[str, Dict[str, Any]] = {}
    diverged_cells: List[str] = []
    for cid, rs in sorted(by_cell.items()):
        s3s = [float(x["s3_4x_pct"]) for x in rs if _is_finite_num(x.get("s3_4x_pct"))]
        bf16_m = _safe_mean([x.get("bf16_bpb") for x in rs], 4)
        q0_m = _safe_mean([x.get("d4_pc_0qat_bpb") for x in rs], 4)
        q10_m = _safe_mean([x.get("d4_pc_10qat_bpb") for x in rs], 4)
        diverged = (bf16_m is None) or (q0_m is None) or (q10_m is None)
        if diverged:
            diverged_cells.append(cid)
        chi_m = _safe_mean([x["probes"].get("chi_per_tick") for x in rs], 4)
        gain_m = _safe_mean([x["probes"].get("jvp_total_gain") for x in rs], 4)
        cells[cid] = {
            "depth": rs[0]["depth"], "ffn": rs[0]["ffn"], "window": rs[0]["window"],
            "n_seeds": len(rs),
            "diverged": bool(diverged),
            "params_non_embed": rs[0]["params_non_embed"],
            "bf16_bpb_mean": bf16_m,
            "d4_0qat_mean": q0_m,
            "d4_10qat_mean": q10_m,
            "train_tok_s_mean": _safe_mean([x.get("train_tok_s") for x in rs], 1),
            "s3_4x_mean": round(float(np.mean(s3s)), 2) if s3s else None,
            "s3_4x_median": round(float(np.median(s3s)), 2) if s3s else None,
            "s3_4x_range": [round(min(s3s), 2), round(max(s3s), 2)] if s3s else None,
            "s3_pct_seeds_ge_90": round(100.0 * sum(1 for v in s3s if v >= 90.0) / max(1, len(s3s)), 1) if s3s else None,
            "kv_4x_mean": _safe_mean([x.get("kv_4x_pct") for x in rs], 2),
            "copy_256_mean": _safe_mean([x.get("copy_256_pct") for x in rs], 2),
            "chi_per_tick_mean": chi_m,
            "jvp_total_gain_mean": gain_m,
            "const_heads_gt_070_mean": _safe_mean([x["probes"].get("const_heads_gt_070") for x in rs], 1),
            "ffn_sat_gt2_pct_max": _safe_max([x["probes"].get("ffn_sat_gt2_pct") for x in rs], 3),
            "wdown_dead_10pct_max": _safe_max([x["probes"].get("wdown_dead_10pct") for x in rs], 3),
        }

    def _get(d: str, f: str, w: str, key: str = "d4_10qat_mean") -> Optional[float]:
        cid = f"{d}_{f}_{w}"
        return cells[cid][key] if cid in cells else None

    def _diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
        return (a - b) if (a is not None and b is not None) else None

    def _mean_finite(vals: List[Optional[float]], ndigits: int = 4) -> Optional[float]:
        fin = [v for v in vals if _is_finite_num(v)]
        return round(float(np.mean(fin)), ndigits) if fin else None

    # Full 2^3 Yates contrasts when all 8 cells finite; finite-strata contrasts otherwise
    all_8_finite = (len(diverged_cells) == 0) and (len(cells) == 8)
    eff_A = _mean_finite([_diff(_get("L12", f, w), _get("L4", f, w)) for f in ("bglu", "cbglu") for w in ("win0", "win1")])
    eff_B = _mean_finite([_diff(_get(d, "cbglu", w), _get(d, "bglu", w)) for d in ("L4", "L12") for w in ("win0", "win1")])
    eff_C = _mean_finite([_diff(_get(d, f, "win1"), _get(d, f, "win0")) for d in ("L4", "L12") for f in ("bglu", "cbglu")])
    ab_terms = [_diff(_diff(_get("L12", "cbglu", w), _get("L12", "bglu", w)), _diff(_get("L4", "cbglu", w), _get("L4", "bglu", w))) for w in ("win0", "win1")]
    ac_terms = [_diff(_diff(_get("L12", f, "win1"), _get("L12", f, "win0")), _diff(_get("L4", f, "win1"), _get("L4", f, "win0"))) for f in ("bglu", "cbglu")]
    bc_terms = [_diff(_diff(_get(d, "cbglu", "win1"), _get(d, "cbglu", "win0")), _diff(_get(d, "bglu", "win1"), _get(d, "bglu", "win0"))) for d in ("L4", "L12")]
    int_AB_m = _mean_finite(ab_terms, 6)
    int_AC_m = _mean_finite(ac_terms, 6)
    int_BC_m = _mean_finite(bc_terms, 6)
    int_AB = round(0.5 * int_AB_m, 4) if int_AB_m is not None else None
    int_AC = round(0.5 * int_AC_m, 4) if int_AC_m is not None else None
    int_BC = round(0.5 * int_BC_m, 4) if int_BC_m is not None else None

    # Exact L4 2^2 sub-factorial across all 3 BPB metrics
    l4_exact_2pow2: Dict[str, Dict[str, Optional[float]]] = {}
    for mk in ("bf16_bpb_mean", "d4_0qat_mean", "d4_10qat_mean"):
        b_w0 = _diff(_get("L4", "cbglu", "win0", mk), _get("L4", "bglu", "win0", mk))
        b_w1 = _diff(_get("L4", "cbglu", "win1", mk), _get("L4", "bglu", "win1", mk))
        c_b0 = _diff(_get("L4", "bglu", "win1", mk), _get("L4", "bglu", "win0", mk))
        c_b1 = _diff(_get("L4", "cbglu", "win1", mk), _get("L4", "cbglu", "win0", mk))
        l4_exact_2pow2[mk] = {
            "eff_B_cbglu_minus_bglu": _mean_finite([b_w0, b_w1]),
            "eff_C_win1_minus_win0": _mean_finite([c_b0, c_b1]),
            "int_BC_cbglu_x_win": round(0.5 * (c_b1 - c_b0), 4) if (c_b1 is not None and c_b0 is not None) else None,
            "simple_win1_at_bglu": round(c_b0, 4) if c_b0 is not None else None,
            "simple_cbglu_at_win0": round(b_w0, 4) if b_w0 is not None else None,
        }

    # Paired finite L12 - L4 contrasts across all 3 BPB metrics
    paired_l12_l4: Dict[str, Dict[str, Any]] = {}
    for mk in ("bf16_bpb_mean", "d4_0qat_mean", "d4_10qat_mean"):
        per_pair = {}
        for f in ("bglu", "cbglu"):
            for w in ("win0", "win1"):
                dv = _diff(_get("L12", f, w, mk), _get("L4", f, w, mk))
                if dv is not None:
                    per_pair[f"{f}_{w}"] = round(dv, 4)
        paired_l12_l4[mk] = {
            "mean": round(float(np.mean(list(per_pair.values()))), 4) if per_pair else None,
            "n_pairs": len(per_pair),
            "per_pair": per_pair,
        }

    l12_chis = [abs(c["chi_per_tick_mean"]) for c in cells.values() if c["depth"] == "L12" and c["chi_per_tick_mean"] is not None]
    l12_max_abs_chi = round(max(l12_chis), 4) if l12_chis else None
    l4_gains = [c["jvp_total_gain_mean"] for c in cells.values() if c["depth"] == "L4" and c["jvp_total_gain_mean"] is not None]
    l12_gains = [c["jvp_total_gain_mean"] for c in cells.values() if c["depth"] == "L12" and c["jvp_total_gain_mean"] is not None]
    chi_inc = (
        round(math.log10(float(np.mean(l12_gains)) / max(float(np.mean(l4_gains)), 1e-12)) / (2.0 * (12 - 4)), 4)
        if (l4_gains and l12_gains) else None
    )

    if l12_max_abs_chi is None:
        q2_status = "ALL_L12_DIVERGED"
    elif l12_max_abs_chi > 0.10:
        q2_status = "CONFOUNDED_FIX_PROPAGATION"
    elif l12_max_abs_chi <= 0.05:
        q2_status = "GENUINE_DEPTH_VERDICT"
    else:
        q2_status = "BORDERLINE_INSPECT"

    dead_vals = [c["wdown_dead_10pct_max"] for c in cells.values() if c["wdown_dead_10pct_max"] is not None]
    sat_vals = [c["ffn_sat_gt2_pct_max"] for c in cells.values() if c["ffn_sat_gt2_pct_max"] is not None]
    sat_l4_vals = [c["ffn_sat_gt2_pct_max"] for c in cells.values() if c["depth"] == "L4" and c["ffn_sat_gt2_pct_max"] is not None]
    sat_bglu_vals = [c["ffn_sat_gt2_pct_max"] for c in cells.values() if c["ffn"] == "bglu" and not c["diverged"] and c["ffn_sat_gt2_pct_max"] is not None]

    ranked = sorted(
        cells.keys(),
        key=lambda k: (cells[k]["diverged"], cells[k]["d4_10qat_mean"] if cells[k]["d4_10qat_mean"] is not None else float("inf")),
    )
    finite_ranked = [k for k in ranked if not cells[k]["diverged"]]
    winner_id = finite_ranked[0] if len(finite_ranked) >= 1 else ranked[0]
    runner_id = finite_ranked[1] if len(finite_ranked) >= 2 else winner_id

    return {
        "cells": cells,
        "diverged_cells": diverged_cells,
        "effects_estimation_mode": "full_2pow3" if all_8_finite else "partial_finite_strata",
        "effects_d4_10qat_bpb": {
            "main_A_L12_minus_L4": eff_A,
            "main_B_cbglu_minus_bglu": eff_B,
            "main_C_win1_minus_win0": eff_C,
            "int_AB_depth_x_cbglu": int_AB,
            "int_AC_depth_x_win": int_AC,
            "int_BC_cbglu_x_win": int_BC,
        },
        "l4_exact_2pow2": l4_exact_2pow2,
        "paired_finite_L12_minus_L4": paired_l12_l4,
        "opus_r17_verdicts": {
            "q1_keep_cbglu": bool((eff_B is not None and eff_B <= -0.012) or (int_AB is not None and abs(int_AB) >= 0.012)),
            "q2_l12_max_abs_chi": l12_max_abs_chi,
            "chi_incremental_L4_to_L12": chi_inc,
            "q2_depth_signal_status": q2_status,
            "q3_need_wdown_floor": bool(max(dead_vals) > 5.0) if dead_vals else False,
            "q1_trigger_f_eo_later": bool(max(sat_vals) > 10.0) if sat_vals else False,
            "f_eo_trigger_l4_max_sat_pct": round(max(sat_l4_vals), 3) if sat_l4_vals else None,
            "f_eo_trigger_bglu_max_sat_pct": round(max(sat_bglu_vals), 3) if sat_bglu_vals else None,
        },
        "winning_cell": winner_id,
        "runner_up_cell": runner_id,
    }


def render_factorial_summary_plot(analysis: Dict[str, Any], out_png: str, hw_info: Dict[str, Any]) -> bool:
    """Generate a clean NaN-safe 4-panel Step 1.5b summary figure with zero overlapping labels."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception as exc:
        print(f"[Plot] matplotlib unavailable ({exc}); skipping PNG.", flush=True)
        return False

    cells = analysis["cells"]
    ordered = sorted(
        cells.keys(),
        key=lambda k: (cells[k]["diverged"], cells[k]["d4_10qat_mean"] if cells[k]["d4_10qat_mean"] is not None else float("inf")),
    )
    winner = analysis["winning_cell"]
    effects = analysis["effects_d4_10qat_bpb"]
    verdicts = analysis["opus_r17_verdicts"]
    est_mode = analysis.get("effects_estimation_mode", "full_2pow3")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.4), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    short_labels = [cid.replace("_", "\n") for cid in ordered]
    xs = np.arange(len(ordered))

    # Panel A: 8-Cell 10%-QAT Dual-D4 PC vs BF16 BPB (finite cells ranked left-to-right, diverged right)
    ax = axes[0, 0]
    bf16_fin = [cells[c]["bf16_bpb_mean"] for c in ordered if not cells[c]["diverged"] and cells[c]["bf16_bpb_mean"] is not None]
    qat_fin = [cells[c]["d4_10qat_mean"] for c in ordered if not cells[c]["diverged"] and cells[c]["d4_10qat_mean"] is not None]
    all_fin = bf16_fin + qat_fin
    y_lo = max(0.0, min(all_fin) - 0.05) if all_fin else 1.4
    y_hi = (max(all_fin) + 0.08) if all_fin else 1.8
    w = 0.37
    for idx_c, cid in enumerate(ordered):
        c = cells[cid]
        if c["diverged"]:
            ax.axvspan(idx_c - 0.44, idx_c + 0.44, color="#fdecea", zorder=0)
            ax.text(
                idx_c, 0.5 * (y_lo + y_hi), "DIVERGED\n(NaN)",
                ha="center", va="center", fontsize=8.0, fontweight="bold", color="#b71c1c",
            )
            continue
        ax.bar(idx_c - w / 2, c["bf16_bpb_mean"], width=w, color="#4e79a7", zorder=2)
        q_col = "#2ca02c" if cid == winner else "#f28e2b"
        ax.bar(idx_c + w / 2, c["d4_10qat_mean"], width=w, color=q_col, zorder=2)
        ax.text(
            idx_c + w / 2, c["d4_10qat_mean"] + (y_hi - y_lo) * 0.015,
            f"{c['d4_10qat_mean']:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
        )
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks(xs)
    ax.set_xticklabels(short_labels, fontsize=7.5)
    ax.set_ylabel("3-Domain Mean BPB (lower is better)")
    ax.set_title("A. 8-Cell BPB Ranking (Winner in Green, Diverged Marked)", fontweight="bold", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax.legend(
        handles=[
            Patch(facecolor="#4e79a7", label="BF16 (90% SWA)"),
            Patch(facecolor="#2ca02c", label="10%-QAT Dual-D4 (Winner)"),
            Patch(facecolor="#f28e2b", label="10%-QAT Dual-D4 (Others)"),
            Patch(facecolor="#fdecea", edgecolor="#b71c1c", label="Diverged (NaN)"),
        ],
        loc="upper left", fontsize=7.6, frameon=True,
    )

    # Panel B: Yates Main Effects & 2-Way Interactions (finite strata when a cell diverged)
    ax = axes[0, 1]
    eff_items = [
        ("Main A: L12 − L4", effects.get("main_A_L12_minus_L4")),
        ("Main B: cbglu − bglu", effects.get("main_B_cbglu_minus_bglu")),
        ("Main C: win1 − win0", effects.get("main_C_win1_minus_win0")),
        ("Int A×B (Depth×cbglu)", effects.get("int_AB_depth_x_cbglu")),
        ("Int A×C (Depth×Win)", effects.get("int_AC_depth_x_win")),
        ("Int B×C (cbglu×Win)", effects.get("int_BC_cbglu_x_win")),
    ]
    elabs = [k for k, _ in eff_items][::-1]
    evals = [v for _, v in eff_items][::-1]
    fin_abs = [abs(v) for v in evals if _is_finite_num(v)]
    xlim = max(0.030, (max(fin_abs) * 1.32) if fin_abs else 0.030)
    ys = np.arange(len(elabs))
    for y_i, v in zip(ys, evals):
        if not _is_finite_num(v):
            ax.text(0.0, y_i, "N/A", va="center", ha="center", fontsize=8, color="#888888")
            continue
        col = "#2ca02c" if v < 0 else "#d62728"
        ax.barh(y_i, v, color=col, height=0.58)
        off = xlim * 0.025
        ha = "left" if v >= 0 else "right"
        ax.text(v + (off if v >= 0 else -off), y_i, f"{v:+.4f}", va="center", ha=ha, fontsize=8, fontweight="bold")
    ax.axvline(0.0, color="#333333", linewidth=1.0)
    ax.axvline(-0.012, color="#1f77b4", linestyle="--", linewidth=1.2, label="Opus Q1 Gate (±0.012)")
    ax.axvline(0.012, color="#1f77b4", linestyle="--", linewidth=1.2)
    ax.set_xlim(-xlim, xlim)
    ax.set_yticks(ys)
    ax.set_yticklabels(elabs, fontsize=8.5)
    ax.set_xlabel("ΔBPB on 10%-QAT Dual-D4 PC (negative = better)")
    b_tag = "Full 2³" if est_mode == "full_2pow3" else "Finite-Strata Estimates"
    ax.set_title(f"B. Main Effects & 2-Way Interactions ({b_tag})", fontweight="bold", fontsize=11)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel C: Algorithmic & In-Window Copy Benchmarks
    ax = axes[1, 0]
    bw = 0.26
    s3_m = [cells[c]["s3_4x_mean"] or 0.0 for c in ordered]
    kv_m = [cells[c]["kv_4x_mean"] or 0.0 for c in ordered]
    cp_m = [cells[c]["copy_256_mean"] or 0.0 for c in ordered]
    ax.bar(xs - bw, s3_m, width=bw, color="#59a14f", label="4× OOD S₃")
    ax.bar(xs, kv_m, width=bw, color="#4e79a7", label="4× OOD KV")
    ax.bar(xs + bw, cp_m, width=bw, color="#9c755f", label="256-tok Copy")
    for idx_c, c in enumerate(ordered):
        rng_s3 = cells[c]["s3_4x_range"]
        if rng_s3 and rng_s3[1] > rng_s3[0]:
            ax.plot([idx_c - bw, idx_c - bw], [rng_s3[0], rng_s3[1]], color="#111111", linewidth=1.2)
    ax.set_ylim(0, 114)
    ax.set_xticks(xs)
    ax.set_xticklabels(short_labels, fontsize=7.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("C. Algorithmic Extrapolation & In-Window Copy", fontweight="bold", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=3, fontsize=8, frameon=True)

    # Panel D: Opus R17 Diagnostic Probes
    ax = axes[1, 1]
    chis_fin = [abs(cells[c]["chi_per_tick_mean"]) for c in ordered if cells[c]["chi_per_tick_mean"] is not None]
    c_span = max(0.13, (max(chis_fin) * 1.48) if chis_fin else 0.18)
    for idx_c, cid in enumerate(ordered):
        cv = cells[cid]["chi_per_tick_mean"]
        if not _is_finite_num(cv):
            ax.axvspan(idx_c - 0.44, idx_c + 0.44, color="#fdecea", zorder=0)
            ax.text(idx_c, 0.0, "NaN", ha="center", va="center", fontsize=8, fontweight="bold", color="#b71c1c")
            continue
        col = "#2ca02c" if abs(cv) <= 0.05 else ("#ff7f0e" if abs(cv) <= 0.10 else "#d62728")
        ax.bar(idx_c, cv, color=col, width=0.55, zorder=2)
        y_txt = cv + c_span * 0.04 if cv >= 0 else cv - c_span * 0.04
        va = "bottom" if cv >= 0 else "top"
        ax.text(idx_c, y_txt, f"{cv:+.3f}", ha="center", va=va, fontsize=7.5, fontweight="bold")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.axhline(-0.05, color="#2ca02c", linestyle="--", linewidth=1.0, label="|χ| ≤ 0.05 genuine")
    ax.axhline(0.05, color="#2ca02c", linestyle="--", linewidth=1.0)
    ax.axhline(-0.10, color="#d62728", linestyle=":", linewidth=1.0, label="|χ| > 0.10 confounded")
    ax.axhline(0.10, color="#d62728", linestyle=":", linewidth=1.0)
    ax.set_ylim(-c_span * 0.72, c_span * 1.32)
    chi_inc_txt = f"{verdicts['chi_incremental_L4_to_L12']:+.4f}" if _is_finite_num(verdicts.get("chi_incremental_L4_to_L12")) else "N/A"
    summary_txt = (
        f"Winner: {winner}  |  Runner-up: {analysis['runner_up_cell']}\n"
        f"Q1 keep cbglu: {verdicts['q1_keep_cbglu']}  |  Q2: {verdicts['q2_depth_signal_status']} (inc χ={chi_inc_txt})\n"
        f"Q3 W_down floor: {verdicts['q3_need_wdown_floor']}  |  Trigger f_eo (all/bglu): {verdicts['q1_trigger_f_eo_later']} / {bool((verdicts.get('f_eo_trigger_bglu_max_sat_pct') or 0) > 10)}"
    )
    ax.text(0.5, 0.97, summary_txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#f5f7fa", edgecolor="#c5ced8"))
    ax.set_xticks(xs)
    ax.set_xticklabels(short_labels, fontsize=7.5)
    ax.set_ylabel("End-to-End JVP χ / tick  (log₁₀ gain / 2L)")
    ax.set_title("D. Opus R17 Depth Contraction & Trigger Gates", fontweight="bold", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)

    fig.suptitle(
        f"Step 1.5b — 8M Non-Embedding-Matched 2³ Factorial Screen  ({hw_info.get('gpu_name', 'Unknown')}, smooth a_max=1.2)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "colab", "step1_5b"))
    ap.add_argument("--mirror-dir", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="/tmp/spinor_step1_5b_data")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--s3-steps", type=int, default=420)
    ap.add_argument("--kv-steps", type=int, default=380)
    ap.add_argument("--copy-steps", type=int, default=350)
    ap.add_argument("--seeds", type=str, default="42,43")
    args = ap.parse_args()

    if args.smoke_test:
        args.steps = 10
        args.s3_steps = 4
        args.kv_steps = 4
        args.copy_steps = 4
        seeds = [42]
    else:
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    t_all = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    if args.mirror_dir:
        os.makedirs(args.mirror_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_info = configure_vm_max_power(device)
    amp_ctx, scaler, is_t4, _is_sm80 = get_amp_ctx_and_scaler(device)
    dev_name = hw_info["gpu_name"]
    print(
        f"=== Step 1.5b 8M 2^3 Factorial Screen on {dev_name} (CC={hw_info['cc']}, "
        f"VRAM={hw_info['vram_gib']} GiB, SMs={hw_info['sm_count']}, L2={hw_info['l2_mib']} MiB, "
        f"TF32={hw_info['tf32_enabled']}, CPUs={hw_info['cpu_count']}, smoke={args.smoke_test}, T4_fp16={is_t4}) ===",
        flush=True,
    )

    triton_ok = maybe_enable_triton_smooth_sl2c(device)
    hw_info["triton_smooth_sl2c_enabled"] = bool(triton_ok)
    hw_info["triton_wy_enabled"] = bool(device.type == "cuda" and _gpu_wy_cluster_delta_train is not None)
    unit_aud = verify_unit_invariants(device)
    print(
        f"[Precheck] Unit invariants PASS: smooth_cap_grad={unit_aud['smooth_cap_grad_err']:.2e} | "
        f"d4_branchless_err={unit_aud['d4_branchless_max_err']:.1f} | "
        f"ring_wrap={unit_aud['ring_wrap_around_parity_err']:.2e} | "
        f"non_embed_spread={unit_aud['non_embed_spread_pct']:.3f}% | "
        f"triton_wy={hw_info['triton_wy_enabled']}",
        flush=True,
    )

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    meta = build_or_load_fast_3domain_corpus(
        os.path.join(args.data_dir, "corpus"), tok_path, mirror_dir=args.mirror_dir, smoke_test=args.smoke_test
    )
    tr_ids = np.memmap(os.path.join(args.data_dir, "corpus", "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    tr_gpu = torch.from_numpy(np.asarray(tr_ids, dtype=np.int32)).to(device)
    print(f"[Data] Training corpus GPU-resident: {tr_gpu.numel():,} tokens ({tr_gpu.element_size()*tr_gpu.numel()/(1024**2):.1f} MiB)", flush=True)

    def _mk_val(fn: str, bpt: float):
        arr = np.memmap(os.path.join(args.data_dir, "corpus", fn), dtype=np.uint16, mode="r")
        nw, Tv = (2, 64) if args.smoke_test else (16, 256)
        xs, ys = [], []
        sv = max(1, (len(arr) - Tv - 1) // nw)
        for i in range(nw):
            s = min(i * sv, len(arr) - Tv - 1)
            xs.append(arr[s : s + Tv].astype(np.int64))
            ys.append(arr[s + 1 : s + Tv + 1].astype(np.int64))
        return (torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device), float(bpt))

    val_sets = {
        "wiki": _mk_val("val_wiki_ids.bin", meta["wiki"]["val_bpt"]),
        "code": _mk_val("val_code_ids.bin", meta["code"]["val_bpt"]),
        "math": _mk_val("val_math_ids.bin", meta["math"]["val_bpt"]),
    }
    tok_pure = PureByteLevelBPE(tok_path)
    p_seqs = [tok_pure.encode_ids(t)[:48] for t in (WIKI_BLOCKS_R6[0], ENGLISH_STEM_BLOCKS[0], PYTHON_CODE_BLOCKS[0], MATH_BLOCKS[0])]
    ml = min(len(s) for s in p_seqs)
    x_probe = torch.tensor([s[:ml] for s in p_seqs], dtype=torch.long, device=device)

    prog_p = os.path.join(args.out_dir, "step1_5b_progress.json")
    runs: List[Dict[str, Any]] = []
    if args.resume:
        mirror_prog = os.path.join(args.mirror_dir, "step1_5b_progress.json") if args.mirror_dir else ""
        local_runs: List[Dict[str, Any]] = []
        mirror_runs: List[Dict[str, Any]] = []
        if os.path.exists(prog_p):
            try:
                local_runs = json.load(open(prog_p, "r", encoding="utf-8"))
            except Exception:
                local_runs = []
        if mirror_prog and os.path.exists(mirror_prog):
            try:
                mirror_runs = json.load(open(mirror_prog, "r", encoding="utf-8"))
            except Exception:
                mirror_runs = []
        if len(mirror_runs) > len(local_runs):
            runs = mirror_runs
            _atomic_write_json(prog_p, runs)
            print(f"[Resume] Restored {len(runs)} completed runs from mirror {mirror_prog}", flush=True)
        elif local_runs:
            runs = local_runs
            print(f"[Resume] Loaded {len(runs)} completed runs from {prog_p}", flush=True)
    done_keys = {(r["cell_id"], int(r["seed"])) for r in runs}

    specs = build_factorial_cell_specs(smoke_test=args.smoke_test)
    total_runs = len(specs) * len(seeds)
    completed_now = 0
    t_loop = time.perf_counter()
    for cfg in specs:
        for sd in seeds:
            idx_done = len(runs)
            if (cfg["cell_id"], sd) in done_keys:
                print(f"  [SKIP] {cfg['cell_id']} s{sd} already completed.", flush=True)
                continue
            r = run_one_cell_seed(
                cfg, sd, tr_gpu, val_sets, x_probe, device, amp_ctx, scaler,
                args.steps, args.s3_steps, args.kv_steps, args.copy_steps, args.smoke_test,
            )
            runs.append(r)
            done_keys.add((cfg["cell_id"], sd))
            completed_now += 1
            _atomic_write_json(prog_p, runs)
            _mirror_file(prog_p, args.mirror_dir)
            elapsed_m = (time.perf_counter() - t_loop) / 60.0
            left_runs = total_runs - len(runs)
            eta_m = (elapsed_m / max(1, completed_now)) * left_runs
            vram_pk = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0
            print(
                f"  [{len(runs)}/{total_runs} SAVED{'+MIRRORED' if args.mirror_dir else ''}] "
                f"elapsed={elapsed_m:.1f}m | ETA={eta_m:.1f}m | peak_VRAM={vram_pk:.2f} GiB",
                flush=True,
            )

    analysis = analyze_factorial(runs)
    wall_all = round(time.perf_counter() - t_all, 1)
    summary = {
        "experiment": "step1_5b_8m_2pow3_factorial",
        "hardware": dev_name,
        "hardware_info": hw_info,
        "smoke_test": bool(args.smoke_test),
        "triton_smooth_sl2c_enabled": bool(triton_ok),
        "steps_per_run": int(args.steps),
        "seeds": seeds,
        "wall_clock_s": wall_all,
        "unit_invariants": unit_aud,
        "runs": runs,
        "analysis": analysis,
    }
    out_json = os.path.join(args.out_dir, "step1_5b_8m_factorial.json")
    _atomic_write_json(out_json, summary)

    out_png = os.path.join(args.out_dir, "step1_5b_8m_factorial_summary.png")
    plot_ok = render_factorial_summary_plot(analysis, out_png, hw_info)

    win_c = analysis["cells"][analysis["winning_cell"]]
    rec = make_receipt_v2(
        sprint="step1_5b_8m_factorial",
        experiment="step1_5b_8m_non_emb_2pow3_factorial",
        env=f"{dev_name}_smoke{int(args.smoke_test)}",
        model=analysis["winning_cell"],
        seed=seeds[0],
        params_neural=win_c["params_non_embed"] + (3 * (128 if win_c["depth"] == "L4" else 72) * 8192),
        train_seq_len=(64 if args.smoke_test else 256),
        K_train=1,
        steps=args.steps * len(runs),
        wall_clock_s=wall_all,
        tokens_per_sec_train=win_c["train_tok_s_mean"],
        metrics={
            "val_metric_name": "winning_cell_d4_10qat_bpb",
            "val_1x": win_c["d4_10qat_mean"],
            "win_bf16_bpb": win_c["bf16_bpb_mean"],
            "win_s3_4x_mean": win_c["s3_4x_mean"],
            "win_kv_4x_mean": win_c["kv_4x_mean"],
            "win_copy_256_mean": win_c["copy_256_mean"],
            "eff_A_L12_minus_L4": analysis["effects_d4_10qat_bpb"]["main_A_L12_minus_L4"],
            "eff_B_cbglu_minus_bglu": analysis["effects_d4_10qat_bpb"]["main_B_cbglu_minus_bglu"],
            "eff_C_win1_minus_win0": analysis["effects_d4_10qat_bpb"]["main_C_win1_minus_win0"],
            "l12_max_abs_chi": analysis["opus_r17_verdicts"]["q2_l12_max_abs_chi"],
        },
        physics_audit={
            "smooth_cap_a_max": 1.2,
            "d4_branchless_max_err": unit_aud["d4_branchless_max_err"],
            "ring_wrap_err": unit_aud["ring_wrap_around_parity_err"],
            "non_embed_spread_pct": unit_aud["non_embed_spread_pct"],
            "q1_keep_cbglu": analysis["opus_r17_verdicts"]["q1_keep_cbglu"],
            "q2_depth_signal_status": analysis["opus_r17_verdicts"]["q2_depth_signal_status"],
        },
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r, f"Receipt invalid: {err_r}"
    out_rec = os.path.join(args.out_dir, "step1_5b_8m_factorial.result_v2.json")
    save_receipt_v2(rec, out_rec)

    if args.mirror_dir:
        _mirror_file(out_json, args.mirror_dir)
        _mirror_file(out_rec, args.mirror_dir)
        if plot_ok:
            _mirror_file(out_png, args.mirror_dir)
        print(f"[Mirror] Synced final JSON, receipt, and plot -> {args.mirror_dir}", flush=True)

    print(
        f"\n=== [DONE in {wall_all}s] WINNER={analysis['winning_cell']} | RUNNER_UP={analysis['runner_up_cell']} | "
        f"Verdicts={json.dumps(analysis['opus_r17_verdicts'])} | Plot={plot_ok} | Receipt VALID={ok_r} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()

