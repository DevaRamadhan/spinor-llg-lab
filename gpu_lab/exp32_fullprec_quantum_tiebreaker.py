"""
Round 14.5C — Causal 3-Arm Multi-Domain Full-Precession Quantum Tie-Breaker (`T0 / T1 / T2`)
============================================================================================
Settles Cloud Gemini's `b0a84a6` Forensic Catch #1 BEFORE launching paid Colab A100/H100 `Spinor-48M` pretraining:
  Gemini Carbon's `C6` won 6/7 Supreme Court gates (`#1` 4x OOD `S_3 = 41.60%`, `#1` 4x OOD `KV = 92.19%`,
  ONLY `0/5 ALL GREEN` 4-domain Dual-Lyapunov, `0.0%` dead purity) while accidentally running `USE_PREC = False`
  (shutting off gyroscopic SO(3) precession, which alone cost `+0.0235` BPB!).

This script runs a strictly matched **3-Arm Multi-Domain (`Wiki + Real Python Code + SymPy Symbolic Math`)**
tie-breaker (`H=96, L=4, g=16, d_k=64`, `~5.16M` params, `1,200` steps x `4,096` tok = `4.92M` tokens/arm)
plus matched `4x` OOD `S_3` (`T=16->64`) and `4x` OOD KV Overwrite (`8->32` pairs) on RTX 4060 SM 8.9:

  - **`T0` (`c0_v32_locked`)**: Exact locked `Spinor C3a v3.2` (`triton_loxo_ewald_scan` + `triton_c3a_llb_zeeman_tick`).
  - **`T1` (`t1_fullprec_epsloxo_enaqt_dfs`)**: Keeps `C0`'s FULL 2-stage midpoint Cayley-LLG intact + Cirno's
    `C^inf` passive `triton_eps_loxo_rel_scan` (`0 B` state) + fused `triton_c3a_quantum_fullprec_tick`
    (Plenio-Huelga ENAQT detuning-matched boost resonance + Lidar/Ritz pairwise SO(3) singlet DFS shielding, `0 B` state).
  - **`T2` (`t2_fullprec_plus_dicke`)**: Exact `T1` + Babcock/Celardo Orthonormal Dicke Bright/Dark (`U^T U = I_4`,
    `+48 B/blk` cavity state, bright broadcast + subradiant dark `g1` purity shielding).

Evaluates ALL 7 Pre-`48M` Promotion Gate Axes (incl. Axis #7 live post-SGD zero-out ablations & exact `48M` `Dual-D4` L2
working set `< 24.0 MB`) and emits an automatic `LOCK_V32` vs `PROMOTE_V33` ruling!

Outputs (strictly inside `results/gpu/round14_5c_local/`):
  - `results/gpu/round14_5c_local/exp32_fullprec_quantum_tiebreaker.json`
  - `results/gpu/round14_5c_local/exp32_fullprec_quantum_tiebreaker.result_v2.json`
"""

from __future__ import annotations
import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import bound_field_so3, count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp23c_slop_filter_and_carbonbrain_v5 import filter_track8c_doc  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import sample_kv_recall_batch, sample_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import eval_multidomain_bpb_gpu  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import (  # noqa: E402
    V32HybridMuonAdamW,
    audit_dual_lyap_all4_domains,
    audit_purity_quantiles,
    compute_diff_perturbed_s0_lyap,
    forward_c3a_proprioceptive_autohalt,
    run_selfdiag_v32,
)
from gpu_lab.kernels.triton_c3a_llb_zeeman import (  # noqa: E402
    triton_c3a_llb_zeeman_tick,
    triton_dm_tripartite_ema,
    triton_loxo_ewald_scan,
)
from gpu_lab.kernels.triton_c3a_quantum_fullprec import (  # noqa: E402
    dicke_post_add,
    dicke_pre_step,
    gram_schmidt_r4,
    triton_c3a_quantum_fullprec_tick,
    triton_eps_loxo_rel_scan,
    triton_shifted_ema_3d,
    verify_fullprec_quantum_kernels,
)
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402
from gpu_lab.kernels.triton_spinor_ops import (  # noqa: E402
    triton_bounded_exchange,
    triton_cluster_delta_scan,
    triton_ewald_scan,
)
from gpu_lab.kernels.triton_wy_prefill import triton_wy_cluster_delta_prefill  # noqa: E402
from gpu_lab.models_c3a_v32 import SpinorC3aV32GPU  # noqa: E402


# =============================================================================
# 1. Zero-Download Balanced 3-Domain BPE-8192 Corpus (`Wiki + Real Code + SymPy Math`)
# =============================================================================

def _generate_sympy_math_docs(
    rng: random.Random,
    target_bytes: int,
    var_names: Tuple[str, ...],
    val_mode: bool = False,
) -> Tuple[List[str], int]:
    """Generate unique, SymPy-verified, step-by-step symbolic & numerical math derivations
    with strictly disjoint variable sets & prime/integer ranges between train and val!
    """
    syms = [sp.Symbol(v) for v in var_names]
    docs: List[str] = []
    tot_b = 0
    primes = [17, 19, 23, 29, 31, 37, 41, 43, 47] if not val_mode else [53, 59, 61, 67, 71, 73, 79, 83, 89]
    c_lo, c_hi = (-9, 9) if not val_mode else (-13, 13)

    def _nz(lo: int, hi: int) -> int:
        v = 0
        while v == 0:
            v = rng.randint(lo, hi)
        return v

    idx = 0
    while tot_b < target_bytes:
        fam = idx % 6
        idx += 1
        x, y = syms[idx % len(syms)], syms[(idx + 1) % len(syms)]
        if fam == 0:
            # Polynomial derivative & definite/indefinite integral
            a, b, c, d = _nz(c_lo, c_hi), _nz(c_lo, c_hi), _nz(c_lo, c_hi), rng.randint(c_lo, c_hi)
            expr = a * x**3 + b * x**2 + c * x + d
            dx = sp.diff(expr, x)
            ix = sp.integrate(expr, x)
            x0 = rng.randint(-4, 4)
            val_d = int(dx.subs(x, x0))
            txt = (
                f"Problem: Let f({x}) = {expr}. Compute the first derivative f'({x}), evaluate f'({x0}), "
                f"and find an antiderivative F({x}).\n"
                f"Step 1: Differentiate term-by-term: f'({x}) = {dx}.\n"
                f"Step 2: Substitute {x} = {x0}: f'({x0}) = {val_d}.\n"
                f"Step 3: Integrate term-by-term: F({x}) = {ix} + C.\n"
                f"Final Answer: f'({x}) = {dx}; f'({x0}) = {val_d}; F({x}) = {ix} + C."
            )
        elif fam == 1:
            # Exact polynomial expansion & factoring
            a, b, c, d = _nz(-7, 7), _nz(-8, 8), _nz(-7, 7), _nz(-8, 8)
            if val_mode:
                a, c = _nz(-11, 11), _nz(-11, 11)
            p1 = a * x + b
            p2 = c * x + d
            expanded = sp.expand(p1 * p2)
            factored = sp.factor(expanded)
            txt = (
                f"Problem: Expand ({p1})*({p2}) and verify its factorization over Z[{x}].\n"
                f"Step 1: Distribute products: ({a}*{c})*{x}^2 + ({a}*{d} + {b}*{c})*{x} + ({b}*{d}).\n"
                f"Step 2: Combine like terms: {expanded}.\n"
                f"Step 3: Factor back over integers: {factored}.\n"
                f"Final Answer: expanded = {expanded}; factored = {factored}."
            )
        elif fam == 2:
            # 2x2 Linear system with exact unique integer solution!
            sol_x = rng.randint(-12, 12) if not val_mode else rng.randint(-19, 19)
            sol_y = rng.randint(-12, 12) if not val_mode else rng.randint(-19, 19)
            a, b, c, d = _nz(-6, 6), _nz(-6, 6), _nz(-6, 6), _nz(-6, 6)
            det = a * d - b * c
            if det == 0:
                d += 1
                det = a * d - b * c
            r1 = a * sol_x + b * sol_y
            r2 = c * sol_x + d * sol_y
            txt = (
                f"Problem: Solve the 2x2 linear system:\n"
                f"  ({a})*{x} + ({b})*{y} = {r1}\n"
                f"  ({c})*{x} + ({d})*{y} = {r2}\n"
                f"Step 1: Compute determinant D = ({a})*({d}) - ({b})*({c}) = {det}.\n"
                f"Step 2: Apply Cramer's rule: Dx = ({r1})*({d}) - ({b})*({r2}) = {r1*d - b*r2}, "
                f"Dy = ({a})*({r2}) - ({r1})*({c}) = {a*r2 - r1*c}.\n"
                f"Step 3: Divide by D = {det}: {x} = {sol_x}, {y} = {sol_y}.\n"
                f"Final Answer: {x} = {sol_x}, {y} = {sol_y}."
            )
        elif fam == 3:
            # 2x2 Matrix trace, determinant, and characteristic polynomial
            m00, m01 = rng.randint(c_lo, c_hi), rng.randint(c_lo, c_hi)
            m10, m11 = rng.randint(c_lo, c_hi), rng.randint(c_lo, c_hi)
            tr = m00 + m11
            dt = m00 * m11 - m01 * m10
            disc = tr * tr - 4 * dt
            lam_sym = sp.Symbol("t")
            ch = sp.expand(lam_sym**2 - tr * lam_sym + dt)
            txt = (
                f"Problem: Given A = [[{m00}, {m01}], [{m10}, {m11}]], find tr(A), det(A), "
                f"and the characteristic polynomial p(t) = det(t*I - A).\n"
                f"Step 1: Trace tr(A) = {m00} + ({m11}) = {tr}.\n"
                f"Step 2: Determinant det(A) = ({m00})*({m11}) - ({m01})*({m10}) = {dt}.\n"
                f"Step 3: Characteristic polynomial p(t) = {ch}, discriminant = {disc}.\n"
                f"Final Answer: tr(A) = {tr}; det(A) = {dt}; p(t) = {ch}."
            )
        elif fam == 4:
            # Modular arithmetic: GCD, modular power & modular inverse
            p = rng.choice(primes)
            a = rng.randint(2, p - 1)
            e = rng.randint(4, 15) if not val_mode else rng.randint(6, 21)
            mpow = pow(a, e, p)
            minv = pow(a, -1, p)
            b = rng.randint(12, 180)
            g = math.gcd(a * p + b, b)
            txt = (
                f"Problem: Working modulo prime p = {p}, compute {a}^{e} mod {p}, find the inverse "
                f"{a}^(-1) mod {p}, and compute gcd({a*p + b}, {b}).\n"
                f"Step 1: Repeated squaring gives {a}^{e} mod {p} = {mpow}.\n"
                f"Step 2: By Fermat's Little Theorem {a}^({p}-2) mod {p} = {minv}; check ({a}*{minv}) mod {p} = {(a*minv)%p}.\n"
                f"Step 3: Euclidean reduction gcd({a*p + b}, {b}) = {g}.\n"
                f"Final Answer: pow = {mpow}; inv = {minv}; gcd = {g}."
            )
        else:
            # Multi-step arithmetic & finite series reasoning
            a0 = rng.randint(2, 25)
            d = rng.randint(2, 14)
            n = rng.randint(5, 24) if not val_mode else rng.randint(7, 30)
            an = a0 + (n - 1) * d
            sn = n * (a0 + an) // 2
            k_mul = rng.randint(2, 9)
            offset = rng.randint(10, 99)
            final_v = sn * k_mul - offset
            txt = (
                f"Problem: An arithmetic progression starts at a_1 = {a0} with common difference d = {d}. "
                f"Find the {n}-th term a_{n}, the partial sum S_{n}, and compute {k_mul}*S_{n} - {offset}.\n"
                f"Step 1: a_{n} = {a0} + ({n} - 1)*{d} = {an}.\n"
                f"Step 2: S_{n} = {n}*({a0} + {an})/2 = {sn}.\n"
                f"Step 3: {k_mul}*{sn} - {offset} = {sn*k_mul} - {offset} = {final_v}.\n"
                f"Final Answer: a_{n} = {an}; S_{n} = {sn}; result = {final_v}."
            )
        docs.append(txt)
        tot_b += len(txt.encode("utf-8"))
    return docs, tot_b


def build_or_load_local_multidomain_corpus(
    cache_dir: str,
    tok_path: str,
    seed: int = 14599,
) -> Dict[str, Any]:
    """Build a 100% zero-download, slop-filtered, balanced 3-domain BPE-8192 corpus (~14M train tokens):
      - `wiki` (50%): Existing `data/wikitext103/bpe_8192/{train_full_ids.bin, val_ids.bin}`
      - `code` (25%): Real Python 3.12 stdlib + site-packages `.py` files (strict file-hash train/val split!)
      - `math` (25%): SymPy-verified 6-family symbolic/numerical math derivations (strict disjoint train/val!)
    """
    os.makedirs(cache_dir, exist_ok=True)
    meta_p = os.path.join(cache_dir, "meta.json")
    if os.path.exists(meta_p) and os.path.exists(os.path.join(cache_dir, "train_mixed_ids.bin")):
        with open(meta_p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        print(f"[Corpus] Reusing cached 3-domain corpus in {cache_dir} ({meta['total_train_tokens']:,} train toks)", flush=True)
        return meta

    from tokenizers import Tokenizer

    t0 = time.perf_counter()
    tok_raw = Tokenizer.from_file(tok_path)
    tok = tok_raw.compile() if hasattr(tok_raw, "compile") else tok_raw
    eos_id = tok.token_to_id("<END>") or 12

    # 1. WikiText-103 (already tokenized!)
    wt_dir = os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192")
    with open(os.path.join(wt_dir, "meta.json"), "r", encoding="utf-8") as f:
        wt_bpt = float(json.load(f).get("val_bytes_per_tok", 4.066731))
    wt_tr_all = np.memmap(os.path.join(wt_dir, "train_full_ids.bin"), dtype=np.uint16, mode="r")
    wt_va_all = np.memmap(os.path.join(wt_dir, "val_ids.bin"), dtype=np.uint16, mode="r")
    wiki_tr = np.array(wt_tr_all[:7_000_000], dtype=np.uint16)
    wiki_va = np.array(wt_va_all[:120_000], dtype=np.uint16)
    wiki_va.tofile(os.path.join(cache_dir, "val_wiki_ids.bin"))

    # 2. Real Python Code from Python 3.12 stdlib + site-packages (strictly disjoint from repo!)
    py_roots = [
        "/usr/lib/python3.12",
        "/home/hmmdp/spinor-venv/lib/python3.12/site-packages/torch",
        "/home/hmmdp/spinor-venv/lib/python3.12/site-packages/numpy",
        "/home/hmmdp/spinor-venv/lib/python3.12/site-packages/sympy",
        "/home/hmmdp/spinor-venv/lib/python3.12/site-packages/scipy",
        "/home/hmmdp/spinor-venv/lib/python3.12/site-packages/numba",
        "/home/hmmdp/spinor-venv/lib/python3.12/site-packages/triton",
    ]
    py_files: List[str] = []
    for root in py_roots:
        if os.path.isdir(root):
            py_files.extend(sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)))
    rng_py = random.Random(seed)
    rng_py.shuffle(py_files)

    code_tr_ids: List[int] = []
    code_va_ids: List[int] = []
    code_tr_bytes = code_va_bytes = code_kept = code_purged = 0
    tr_code_budget = 14_000_000  # ~14 MB -> ~3.5M tokens
    va_code_budget = 600_000     # ~600 KB -> ~150K val tokens
    for fp in py_files:
        if code_tr_bytes >= tr_code_budget and code_va_bytes >= va_code_budget:
            break
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
        except OSError:
            continue
        if len(txt) < 200 or len(txt) > 120_000:
            continue
        ok, _ = filter_track8c_doc(txt[:8000])
        if not ok:
            code_purged += 1
            continue
        h = int(hashlib.sha256(fp.encode("utf-8")).hexdigest()[:8], 16)
        is_val = (h % 12 == 0)
        b_len = len(txt.encode("utf-8"))
        if is_val and code_va_bytes < va_code_budget:
            enc = tok.encode(txt)
            code_va_ids.extend(enc.ids)
            code_va_ids.append(eos_id)
            code_va_bytes += b_len
            code_kept += 1
        elif (not is_val) and code_tr_bytes < tr_code_budget:
            enc = tok.encode(txt)
            code_tr_ids.extend(enc.ids)
            code_tr_ids.append(eos_id)
            code_tr_bytes += b_len
            code_kept += 1

    code_bpt = round(code_va_bytes / max(1, len(code_va_ids)), 6)
    np.array(code_va_ids, dtype=np.uint16).tofile(os.path.join(cache_dir, "val_code_ids.bin"))

    # 3. SymPy-Verified Symbolic & Numerical Math (disjoint train/val vars & primes!)
    math_tr_docs, math_tr_bytes = _generate_sympy_math_docs(
        random.Random(seed + 1), target_bytes=12_000_000, var_names=("x", "y", "z", "a", "b", "c"), val_mode=False
    )
    math_va_docs, math_va_bytes = _generate_sympy_math_docs(
        random.Random(seed + 99991), target_bytes=550_000, var_names=("p", "q", "r", "u", "v", "w"), val_mode=True
    )
    math_tr_ids: List[int] = []
    for i in range(0, len(math_tr_docs), 512):
        for enc in tok.encode_batch(math_tr_docs[i : i + 512]):
            math_tr_ids.extend(enc.ids)
            math_tr_ids.append(eos_id)
    math_va_ids: List[int] = []
    for i in range(0, len(math_va_docs), 512):
        for enc in tok.encode_batch(math_va_docs[i : i + 512]):
            math_va_ids.extend(enc.ids)
            math_va_ids.append(eos_id)
    math_bpt = round(math_va_bytes / max(1, len(math_va_ids)), 6)
    np.array(math_va_ids, dtype=np.uint16).tofile(os.path.join(cache_dir, "val_math_ids.bin"))

    # Balance 50% Wiki / 25% Code / 25% Math into shuffled 512-token chunks!
    n_c_math = len(math_tr_ids) // 512
    n_c_code = len(code_tr_ids) // 512
    n_c_side = min(n_c_code, n_c_math, 7000)  # ~3.58M tokens each for code & math
    n_c_wiki = min(len(wiki_tr) // 512, 2 * n_c_side)
    chunks: List[np.ndarray] = []
    for i in range(n_c_wiki):
        chunks.append(wiki_tr[i * 512 : (i + 1) * 512])
    code_arr = np.array(code_tr_ids[: n_c_side * 512], dtype=np.uint16)
    math_arr = np.array(math_tr_ids[: n_c_side * 512], dtype=np.uint16)
    for i in range(n_c_side):
        chunks.append(code_arr[i * 512 : (i + 1) * 512])
        chunks.append(math_arr[i * 512 : (i + 1) * 512])
    rng_sh = random.Random(seed)
    rng_sh.shuffle(chunks)
    mixed = np.concatenate(chunks)
    mixed.tofile(os.path.join(cache_dir, "train_mixed_ids.bin"))

    meta = {
        "zero_download": True,
        "total_train_tokens": int(len(mixed)),
        "wiki": {"train_tokens": int(n_c_wiki * 512), "val_tokens": int(len(wiki_va)), "val_bpt": wt_bpt},
        "code": {"train_tokens": int(n_c_side * 512), "val_tokens": int(len(code_va_ids)), "val_bpt": code_bpt, "files_kept": code_kept, "files_purged_slop": code_purged},
        "math": {"train_tokens": int(n_c_side * 512), "val_tokens": int(len(math_va_ids)), "val_bpt": math_bpt, "train_docs": len(math_tr_docs), "val_docs": len(math_va_docs)},
        "build_s": round(time.perf_counter() - t0, 1),
    }
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(
        f"[Corpus] Built 3-domain zero-download corpus in {meta['build_s']}s: "
        f"total={meta['total_train_tokens']:,} tok | wiki={n_c_wiki*512:,} (bpt={wt_bpt:.4f}) | "
        f"code={n_c_side*512:,} (bpt={code_bpt:.4f}) | math={n_c_side*512:,} (bpt={math_bpt:.4f})",
        flush=True,
    )
    return meta


def _val_windows(va_ids: np.ndarray, device: torch.device, n_win: int = 16, T_v: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    stride = max(T_v + 2, (len(va_ids) - T_v - 2) // n_win)
    xv = torch.tensor(np.stack([va_ids[i * stride : i * stride + T_v].astype(np.int64) for i in range(n_win)]), dtype=torch.long, device=device)
    yv = torch.tensor(np.stack([va_ids[i * stride + 1 : i * stride + T_v + 1].astype(np.int64) for i in range(n_win)]), dtype=torch.long, device=device)
    return xv, yv


# =============================================================================
# 2. Strictly Matched 3-Arm Model (`T0` / `T1` / `T2`)
# =============================================================================

class SpinorTieBreakerGPU(SpinorC3aV32GPU):
    """Strictly matched 3-arm architecture:
      - `t0`: Locked `Spinor C3a v3.2` (`triton_loxo_ewald_scan` + `triton_c3a_llb_zeeman_tick`).
      - `t1`: `C0` FULL 2-stage midpoint Cayley-LLG + `triton_eps_loxo_rel_scan` + fused ENAQT & Pairwise SO(3) DFS.
      - `t2`: `T1` + Babcock/Celardo Orthonormal Dicke Bright/Dark (`U^T U = I_4`, `+48 B/blk`).
    """

    def __init__(
        self,
        arm: str = "t0",
        vocab_size: int = 8192,
        n_heads: int = 96,
        n_layers: int = 4,
        cluster_g: int = 16,
        d_k: int = 64,
        base_n_heads: int = 48,
        n_dicke_modes: int = 4,
    ):
        super().__init__(
            vocab_size=vocab_size,
            n_heads=n_heads,
            n_layers=n_layers,
            cluster_g=cluster_g,
            d_k=d_k,
            base_n_heads=base_n_heads,
            mup_mode="unclamped_mup",
            beta_max=0.84,
            use_fused_c3a=True,
            use_triton=True,
        )
        assert arm in ("t0", "t1", "t2")
        self.arm = str(arm)
        self.n_dicke_modes = int(n_dicke_modes)
        # Fine-grained Axis #7 post-SGD live ablation switches
        self.ablate_enaqt = False
        self.ablate_dfs = False
        self.ablate_dicke = False

        for blk in self.blocks:
            if self.arm in ("t1", "t2"):
                blk.raw_enaqt_gam_sp = nn.Parameter(torch.full((n_heads,), -0.85))
                blk.raw_enaqt_chi_sp = nn.Parameter(torch.full((n_heads,), 0.25))
                blk.raw_enaqt_gam_loc = nn.Parameter(torch.full((n_heads,), -0.85))
                blk.raw_enaqt_chi_loc = nn.Parameter(torch.full((n_heads,), 0.25))
                blk.raw_dfs_sigma_sp = nn.Parameter(torch.full((n_heads // 2,), 0.0))
                blk.raw_dfs_sigma_loc = nn.Parameter(torch.full((n_heads // 2,), 0.0))
            if self.arm == "t2":
                blk.dicke_v_raw = nn.Parameter(torch.randn(self.n_dicke_modes, n_heads) / math.sqrt(float(n_heads)))
                blk.dicke_gamma_rad = nn.Parameter(torch.full((self.n_dicke_modes,), 0.26))
                blk.dicke_omega_disp = nn.Parameter(torch.full((self.n_dicke_modes,), 0.15))
                blk.dicke_raw_eta = nn.Parameter(torch.full((self.n_dicke_modes,), -0.85))
                blk.dicke_dark_shield = nn.Parameter(torch.tensor(0.45))

    def _glial_forward_arm(self, blk, s_dir: torch.Tensor, m_obs: torch.Tensor) -> torch.Tensor:
        if self.arm == "t0":
            return self._glial_forward_c3a(blk.glial, s_dir, m_obs)

        g = blk.glial
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        x_c = F.pad(m_flat.transpose(1, 2), (g.k_short - 1, 0))
        short = g.short_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)

        use_tri = g.use_triton and s_dir.is_cuda
        parts = []
        if g.n_ewald > 0:
            gate = torch.sigmoid(g.ewald_emit_gate(m_flat)).unsqueeze(-1)
            j_e = g.ewald_j_proj(m_flat).reshape(B, T, g.n_ewald, 3) * gate
            lam = F.softplus(g.raw_lambda_fwd.float()).clamp(g.lam_min, 5.0)
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                if getattr(g, "ewald_omega0", None) is not None and use_tri:
                    ew = triton_eps_loxo_rel_scan(j_e.float(), lam, g.ewald_omega0.float(), eps=1e-4)
                elif use_tri:
                    ew = triton_ewald_scan(j_e.float(), lam, reverse=False)
                else:
                    from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField
                    ew = FastHybridGlialField._causal_ewald_conv(j_e.float(), lam)
            parts.append((g.alpha_ewald.float() * ew).to(short.dtype))

        if g.n_clusters > 0:
            Nc, dk, dv = g.n_clusters, g.d_k, g.d_v
            qkv_pre = g.qkv_proj(m_flat).transpose(1, 2)
            qkv_c = g.qkv_conv(F.pad(qkv_pre, (3, 0))).transpose(1, 2)
            q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                q = F.normalize(F.silu(q_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k = F.normalize(F.silu(k_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                s_delta = normalize_s2(s_dir[:, :, g.n_ewald : g.n_ewald + g.n_delta_spinors, :].float())
                v_3d = v_raw.float().reshape(B, T, g.n_delta_spinors, 3) + g.v_id_skip.float() * s_delta
                v = normalize_s2(v_3d).reshape(B, T, Nc, dv)
            og = torch.sigmoid(g.o_gate(m_flat).float())
            gates = g.gate_proj(m_flat).float()
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                if (not torch.is_grad_enabled()) and self.wy_mode == "wy_ieee" and T >= 64 and use_tri:
                    mem = triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=32, input_precision="ieee")
                else:
                    mem = triton_cluster_delta_scan(q, k, v, beta, gamma)
            mem_gated = (mem.reshape(B, T, g.n_delta_spinors * 3) * og).to(short.dtype)
            parts.append(g.alpha_delta.to(short.dtype) * mem_gated.reshape(B, T, g.n_delta_spinors, 3))

        a_h3 = g.alpha_short.to(short.dtype) * short + torch.cat(parts, dim=2)
        if g.spatial_bound > 0.0:
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                a_h3 = bound_field_so3(a_h3.float(), g.spatial_bound).to(short.dtype)
        a_flat = a_h3.reshape(B, T, 3 * H)
        out = g.spatial_out(a_flat)
        if g.alpha_sp_res is not None:
            out = out + g.alpha_sp_res.to(out.dtype) * a_flat.to(out.dtype)
        return out.reshape(B, T, H, 3)

    def _step_block_c3a(self, blk, s, p, m_in, h_anc, s0_bnd):
        B, T, H, _ = s.shape
        sf, pf = s.float(), p.float()

        a_sp = self._glial_forward_arm(blk, sf, m_in)
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            a_dm, e_tri = triton_dm_tripartite_ema(sf, a_sp.float(), blk.dm_scale.float(), eta_f=0.30, eta_s=0.04)

            g1_sp_eff = blk.llb_g1_sp.float()
            g1_loc_eff = blk.llb_g1_loc.float()
            if self.arm == "t2" and not self.ablate_dicke:
                U, psi_bright, eta_r, g1_sp_eff, g1_loc_eff = dicke_pre_step(
                    blk.dicke_v_raw, m_in, blk.dicke_raw_eta, blk.llb_g1_sp, blk.llb_g1_loc, blk.dicke_dark_shield
                )
                psi_cavity = triton_shifted_ema_3d(psi_bright, eta_r)
                a_dm = dicke_post_add(a_dm, U, psi_cavity, sf, blk.dicke_gamma_rad, blk.dicke_omega_disp)

            if self.arm == "t0":
                s_half, p_half, m_half = triton_c3a_llb_zeeman_tick(
                    sf, pf, a_dm, e_tri, h_anc.float(), s0_bnd.float(),
                    blk.ext_sp.float(), blk.raw_alpha_sp.float(), blk.raw_zeta_sp.float(), blk.raw_rap_sp.float(),
                    blk.tri_th_sp.float(), blk.tri_rk_sp.float(), g1_sp_eff, blk.llb_gp_sp.float(),
                    dt=float(blk.dt), h_max=float(blk.h_max), beta_max=float(self.beta_max),
                )
            else:
                chi_sp = torch.zeros_like(blk.raw_enaqt_chi_sp.float()) if self.ablate_enaqt else blk.raw_enaqt_chi_sp.float()
                dfs_sp = torch.full_like(blk.raw_dfs_sigma_sp.float(), -30.0) if self.ablate_dfs else blk.raw_dfs_sigma_sp.float()
                s_half, p_half, m_half = triton_c3a_quantum_fullprec_tick(
                    sf, pf, a_dm, e_tri, h_anc.float(), s0_bnd.float(),
                    blk.ext_sp.float(), blk.raw_alpha_sp.float(), blk.raw_zeta_sp.float(), blk.raw_rap_sp.float(),
                    blk.tri_th_sp.float(), blk.tri_rk_sp.float(), g1_sp_eff, blk.llb_gp_sp.float(),
                    blk.raw_enaqt_gam_sp.float(), chi_sp, dfs_sp,
                    dt=float(blk.dt), h_max=float(blk.h_max), beta_max=float(self.beta_max),
                )

        ug = blk.in_fuse(m_half.reshape(B, T, 3 * H).to(a_sp.dtype))
        nl = triton_bounded_exchange(ug)
        h_nl = blk.out_field(nl).reshape(B, T, H, 3).float()

        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            if self.arm == "t0":
                s_out, p_out, m_out = triton_c3a_llb_zeeman_tick(
                    s_half, p_half, h_nl, e_tri, s_half, s0_bnd.float(),
                    blk.ext_loc.float(), blk.raw_alpha_loc.float(), blk.raw_zeta_loc.float(), blk.raw_rap_loc.float(),
                    blk.tri_th_loc.float(), blk.tri_rk_loc.float(), g1_loc_eff, blk.llb_gp_loc.float(),
                    dt=float(blk.dt), h_max=float(blk.h_max), beta_max=float(self.beta_max),
                )
            else:
                chi_loc = torch.zeros_like(blk.raw_enaqt_chi_loc.float()) if self.ablate_enaqt else blk.raw_enaqt_chi_loc.float()
                dfs_loc = torch.full_like(blk.raw_dfs_sigma_loc.float(), -30.0) if self.ablate_dfs else blk.raw_dfs_sigma_loc.float()
                s_out, p_out, m_out = triton_c3a_quantum_fullprec_tick(
                    s_half, p_half, h_nl, e_tri, s_half, s0_bnd.float(),
                    blk.ext_loc.float(), blk.raw_alpha_loc.float(), blk.raw_zeta_loc.float(), blk.raw_rap_loc.float(),
                    blk.tri_th_loc.float(), blk.tri_rk_loc.float(), g1_loc_eff, blk.llb_gp_loc.float(),
                    blk.raw_enaqt_gam_loc.float(), chi_loc, dfs_loc,
                    dt=float(blk.dt), h_max=float(blk.h_max), beta_max=float(self.beta_max),
                )
        return s_out, p_out, m_out

    def rollout_states(
        self,
        s0: torch.Tensor,
        s0_bnd: torch.Tensor,
        K_top: int = 1,
        return_block_purities: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        B, T, H, _ = s0.shape
        s = s0
        p = torch.ones((B, T, H, 1), device=s0.device, dtype=torch.float32)
        m = s0
        nL = len(self.blocks)
        kt = max(1, int(K_top))
        p_blocks: List[torch.Tensor] = []
        ticks_s, ticks_m = [], []
        for idx, blk in enumerate(self.blocks):
            h_anc = s0_bnd if idx == 0 else s
            if idx < nL - 1:
                s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd)
                if return_block_purities:
                    p_blocks.append(p.detach())
            else:
                for _k in range(kt):
                    s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd)
                    ticks_s.append(s)
                    ticks_m.append(m)
                if return_block_purities:
                    p_blocks.append(p.detach())
        self._last_ticks_s = ticks_s if (kt >= 2 and torch.is_grad_enabled()) else []
        self._last_ticks_m = ticks_m if (kt >= 2 and torch.is_grad_enabled()) else []
        return s, p, m, p_blocks


# =============================================================================
# 3. 3-Domain Evaluator, 48M Budget Audit, Axis #7 Inspector, and Training Runner
# =============================================================================

@torch.no_grad()
def eval_3domain_suite(
    mdl: SpinorTieBreakerGPU,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
) -> Dict[str, Any]:
    """Evaluate `K1`, `K2`, `K8`, and `K8_rel062_brake105` (AutoHalt) across Wiki, Code, and Math!"""
    mdl.eval()
    per_dom: Dict[str, Dict[str, float]] = {}
    for dom, (xv, yv, bpt) in val_sets.items():
        r = {}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for kt in (1, 2, 8):
                lg = mdl(xv, K_top=kt)["logits"].float()
                ce = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item())
                r[f"K{kt}"] = round(ce / (math.log(2.0) * bpt), 4)
            ah = forward_c3a_proprioceptive_autohalt(mdl, xv, K_max=8, rel_halt_eps=0.62, rho_brake=1.05)
            ce_ah = float(F.cross_entropy(ah["logits"].float().reshape(-1, ah["logits"].shape[-1]), yv.reshape(-1)).item())
            r["AH"] = round(ce_ah / (math.log(2.0) * bpt), 4)
            r["avgK"] = round(float(ah["avg_K"]), 3)
        per_dom[dom] = r

    agg = {
        "K1": round(sum(per_dom[d]["K1"] for d in val_sets) / len(val_sets), 4),
        "K2": round(sum(per_dom[d]["K2"] for d in val_sets) / len(val_sets), 4),
        "K8": round(sum(per_dom[d]["K8"] for d in val_sets) / len(val_sets), 4),
        "AH": round(sum(per_dom[d]["AH"] for d in val_sets) / len(val_sets), 4),
        "avgK": round(sum(per_dom[d]["avgK"] for d in val_sets) / len(val_sets), 3),
    }
    agg["mean_k1_k2_ah"] = round((agg["K1"] + agg["K2"] + agg["AH"]) / 3.0, 4)
    return {"per_domain": per_dom, "mean_3dom": agg}


@torch.no_grad()
def audit_48m_arm_budget(arm: str, device: torch.device) -> Dict[str, Any]:
    m48 = SpinorTieBreakerGPU(arm=arm, vocab_size=8192, n_heads=352, n_layers=4, cluster_g=16, d_k=64, base_n_heads=48).to(device).eval()
    n_p, _ = count_params(m48)
    base_state_bytes = 1118720  # verified 1,092.50 KB at H=352, L=4
    extra_state_per_blk = 0 if arm in ("t0", "t1") else (4 * 3 * 4)
    tot_state_kb = round((base_state_bytes + 4 * extra_state_per_blk) / 1024.0, 3)

    _, d4_aud = convert_v22_to_dual_d4(m48, per_channel=False, quant_act=False, use_double_had32_readout=True)
    extra_fp32_params = max(0, int(n_p) - 48116649)
    base_l2_mb = float(d4_aud.get("total_decode_working_set_mb", d4_aud.get("total_d4_mb", 23.160)))
    tot_l2_mb = round(base_l2_mb + (extra_fp32_params * 4 + 4 * extra_state_per_blk) / (1024.0 ** 2), 4)
    del m48
    torch.cuda.empty_cache()
    return {
        "arm": arm,
        "params_48m": int(n_p),
        "extra_params_over_t0_48m": extra_fp32_params,
        "o1_state_kb_48m": tot_state_kb,
        "o1_state_under_1p25mb": bool(tot_state_kb < 1280.0),
        "dual_d4_l2_mb_48m": tot_l2_mb,
        "dual_d4_l2_under_24mb": bool(tot_l2_mb < 24.0),
    }


@torch.no_grad()
def inspect_axis7_physics(m_d4: SpinorTieBreakerGPU, val_sets, base_d4_mean: float, xb_sample: torch.Tensor) -> Dict[str, Any]:
    arm = m_d4.arm
    out: Dict[str, Any] = {"arm": arm}
    if arm == "t0":
        out["zero_out_delta_bpb"] = 0.0
        out["axis7_pass"] = True
        return out

    # Record trained quantum parameter magnitudes + live SO(3) DFS invariance
    egams, echis, dfss = [], [], []
    for blk in m_d4.blocks:
        egams.append(float(F.softplus(blk.raw_enaqt_gam_sp.float()).mean().item()))
        echis.append(float((0.45 * torch.tanh(blk.raw_enaqt_chi_sp.float())).abs().mean().item()))
        dfss.append(float((0.75 * torch.sigmoid(blk.raw_dfs_sigma_sp.float())).mean().item()))
    out["enaqt_mean_gamma"] = round(sum(egams) / len(egams), 4)
    out["enaqt_mean_abs_chi"] = round(sum(echis) / len(echis), 4)
    out["dfs_mean_sigma"] = round(sum(dfss) / len(dfss), 4)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        st = m_d4(xb_sample[:2, :64], K_top=1, return_state=True)["state"].float()
    B, T, H, _ = st.shape
    sp_p = st.reshape(B, T, H // 2, 2, 3)
    ps0 = 0.5 * (1.0 - (sp_p[:, :, :, 0, :] * sp_p[:, :, :, 1, :]).sum(dim=-1))
    Qr, _ = torch.linalg.qr(torch.randn(3, 3, device=st.device, dtype=torch.float32))
    if torch.linalg.det(Qr) < 0:
        Qr[:, 0] = -Qr[:, 0]
    sp_r = torch.matmul(st, Qr.T).reshape(B, T, H // 2, 2, 3)
    ps1 = 0.5 * (1.0 - (sp_r[:, :, :, 0, :] * sp_r[:, :, :, 1, :]).sum(dim=-1))
    out["live_dfs_so3_invariance_err"] = float(f"{float((ps0 - ps1).abs().max().item()):.2e}")

    if arm == "t2":
        orths, gaps = [], []
        for blk in m_d4.blocks:
            U = gram_schmidt_r4(blk.dicke_v_raw.float())
            orths.append(float((U.T @ U - torch.eye(m_d4.n_dicke_modes, device=U.device)).abs().max().item()))
            pi_b = (U * U).sum(dim=-1).clamp(0.0, 1.0)
            sh = 0.80 * torch.sigmoid(blk.dicke_dark_shield.float())
            g1e = F.softplus(blk.llb_g1_sp.float() - sh * (1.0 - pi_b)).clamp(0.02, 4.0)
            tb = torch.topk(pi_b, k=m_d4.n_dicke_modes).indices
            bd = torch.topk(pi_b, k=m_d4.n_heads // 2, largest=False).indices
            gaps.append(float((g1e[tb].mean() / g1e[bd].mean().clamp_min(1e-6)).item()))
        out["dicke_orth_max_err"] = float(f"{max(orths):.2e}")
        out["dicke_bright_over_dark_g1_ratio"] = round(sum(gaps) / len(gaps), 4)

    # Individual & joint zero-out ablations on 3-domain Dual-D4 BPB (K1/K2/AH mean!)
    def _ablate(e=False, d=False, dk=False) -> float:
        m_d4.ablate_enaqt, m_d4.ablate_dfs, m_d4.ablate_dicke = e, d, dk
        r = eval_3domain_suite(m_d4, val_sets)["mean_3dom"]["mean_k1_k2_ah"]
        m_d4.ablate_enaqt = m_d4.ablate_dfs = m_d4.ablate_dicke = False
        return round(r - base_d4_mean, 4)

    out["delta_zero_enaqt_only"] = _ablate(e=True)
    out["delta_zero_dfs_only"] = _ablate(d=True)
    if arm == "t2":
        out["delta_zero_dicke_only"] = _ablate(dk=True)
        out["zero_out_delta_bpb"] = _ablate(e=True, d=True, dk=True)
    else:
        out["zero_out_delta_bpb"] = _ablate(e=True, d=True, dk=False)
    out["axis7_pass"] = bool(out["zero_out_delta_bpb"] >= 0.002)
    return out


def run_arm_full_suite(
    arm: str,
    label: str,
    tr_ids: np.ndarray,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    lyap_pool: List[torch.Tensor],
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    steps: int = 1200,
    hinge_every: int = 10,
    hinge_target: float = -0.055,
) -> Dict[str, Any]:
    torch.manual_seed(14599)
    np.random.seed(14599)
    rng = np.random.default_rng(14599)

    mdl = SpinorTieBreakerGPU(arm=arm, vocab_size=8192, n_heads=96, n_layers=4, cluster_g=16, d_k=64, base_n_heads=48).to(device)
    mdl.set_c3a_exec_mode("seq", use_fused_c3a=True)
    n_p, _ = count_params(mdl)
    opt = V32HybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    swa = SWAAccumulator()

    B_tr, T_tr = 16, 256  # 4,096 tok/step -> 4.92M multi-domain tokens @ 1,200 steps!
    max_s = len(tr_ids) - T_tr - 1

    # Warm up Triton JIT 2 steps outside timer
    mdl.train()
    t0 = time.perf_counter()
    for step in range(steps):
        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        starts = rng.integers(0, max_s, size=B_tr)
        xb = torch.from_numpy(np.stack([tr_ids[s : s + T_tr].astype(np.int64) for s in starts], axis=0)).to(device)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + T_tr + 1].astype(np.int64) for s in starts], axis=0)).to(device)
        kt = 2 if (step >= int(0.50 * steps) and (step % 2 == 1)) else 1

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = mdl(xb, K_top=kt)
            loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
            if kt >= 2:
                scale_ro = mdl.tau_out.clamp_min(0.25) / float(mdl.width_mult)
                lg1 = mdl.readout((scale_ro * mdl._last_ticks_m[0].reshape(B_tr, T_tr, mdl.d_model)).to(mdl.readout.weight.dtype))
                loss = loss + 0.25 * F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1)) + 0.05 * (mdl._last_ticks_s[1].float() - mdl._last_ticks_s[0].float().detach()).pow(2).mean()
        loss.backward()

        # Tightened Unsupervised Perturbed-s0 Contraction Hinge (--hinge-every 10 --hinge-target -0.055)
        if step >= 40 and (step % hinge_every == 0):
            xh = lyap_pool[(step // hinge_every) % len(lyap_pool)]
            ly_p = compute_diff_perturbed_s0_lyap(mdl, xh, eps=0.05)
            h_loss = 0.65 * F.relu(ly_p - hinge_target).pow(2)
            if h_loss.requires_grad and float(h_loss.item()) > 0.0:
                h_loss.backward()

        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        if step >= int(0.82 * steps) and (step % 10 == 0 or step == steps - 1):
            swa.update(mdl)

    torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t0, 2)
    train_tok_s = round((steps * B_tr * T_tr) / train_s, 1)

    swa.apply_to(mdl)
    apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
    mdl._last_ticks_s = []
    mdl._last_ticks_m = []
    mdl.eval()

    m_d4, _ = convert_v22_to_dual_d4(mdl, per_channel=False, quant_act=False, use_double_had32_readout=True)
    m_d4 = m_d4.to(device).eval()

    bf16_3d = eval_3domain_suite(mdl, val_sets)
    d4_3d = eval_3domain_suite(m_d4, val_sets)
    zs_4d = eval_multidomain_bpb_gpu(mdl, tok_pure, device, max_len=160, use_bf16=True, K_top=1)
    pur = audit_purity_quantiles(mdl, val_sets["wiki"][0][:8])
    dual_lyap = audit_dual_lyap_all4_domains(mdl, tok_pure, device, T_slice=64)

    # Adapt SelfDiag v3.2 directly to 3-domain pooled BF16 & Dual-D4 metrics
    halt_bf_stub = {"K1_fixed": {"wt103_bpb": bf16_3d["mean_3dom"]["K1"]}, "K8_rel062_brake105": {"wt103_bpb": bf16_3d["mean_3dom"]["AH"]}}
    halt_d4_stub = {"K1_fixed": {"wt103_bpb": d4_3d["mean_3dom"]["K1"]}, "K8_rel062_brake105": {"wt103_bpb": d4_3d["mean_3dom"]["AH"]}}
    sd = run_selfdiag_v32(dual_lyap, pur, halt_bf_stub, halt_d4_stub, bf16_3d["mean_3dom"]["K1"], d4_3d["mean_3dom"]["K1"])
    axis7 = inspect_axis7_physics(m_d4, val_sets, d4_3d["mean_3dom"]["mean_k1_k2_ah"], val_sets["wiki"][0])

    del mdl, m_d4, opt
    torch.cuda.empty_cache()

    # Matched 4x OOD Non-Abelian S_3 (T=16 -> 64, 420 steps) & 4x OOD KV Overwrite (8 -> 32 pairs, 380 steps)
    torch.manual_seed(14540); rng_s3 = np.random.default_rng(14540)
    m_s3 = SpinorTieBreakerGPU(arm=arm, vocab_size=16, n_heads=32, n_layers=4, cluster_g=8, d_k=16, base_n_heads=32).to(device)
    m_s3.set_c3a_exec_mode("seq", use_fused_c3a=True)
    opt_s3 = V32HybridMuonAdamW(m_s3, base_lr=0.018, muon_lr=0.034, wd=0.02)
    m_s3.train()
    for step in range(420):
        opt_s3.set_lr_factor(wsd_lr_factor(step, 420, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb = sample_s3_batch(32, 16, rng_s3); xb, yb = xb.to(device), yb.to(device)
        opt_s3.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m_s3(xb, K_top=1)["logits"][:, :, :6].reshape(-1, 6), yb.reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0); opt_s3.step()
    m_s3.eval(); rng_ev = np.random.default_rng(99540)
    with torch.no_grad():
        x1, y1 = sample_s3_batch(128, 16, rng_ev); x4, y4 = sample_s3_batch(128, 64, rng_ev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s3_1x = round(100.0 * (m_s3(x1.to(device))["logits"][:, :, :6].argmax(-1) == y1.to(device)).float().mean().item(), 2)
            s3_4x = round(100.0 * (m_s3(x4.to(device))["logits"][:, :, :6].argmax(-1) == y4.to(device)).float().mean().item(), 2)
    del m_s3, opt_s3

    torch.manual_seed(14541); rng_kv = np.random.default_rng(14541)
    m_kv = SpinorTieBreakerGPU(arm=arm, vocab_size=40, n_heads=32, n_layers=4, cluster_g=8, d_k=16, base_n_heads=32).to(device)
    m_kv.set_c3a_exec_mode("seq", use_fused_c3a=True)
    opt_kv = V32HybridMuonAdamW(m_kv, base_lr=0.015, muon_lr=0.030, wd=0.02)
    m_kv.train()
    for step in range(380):
        opt_kv.set_lr_factor(wsd_lr_factor(step, 380, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb = sample_kv_recall_batch(32, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kv); xb, yb = xb.to(device), yb.to(device)
        opt_kv.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m_kv(xb, K_top=1)["logits"][:, -1, :], yb)
        loss.backward(); torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 1.0); opt_kv.step()
    m_kv.eval(); rng_kev = np.random.default_rng(99541)
    with torch.no_grad():
        xk1, yk1 = sample_kv_recall_batch(256, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kev)
        xk4, yk4 = sample_kv_recall_batch(256, n_pairs=32, n_keys=16, n_vals=16, rng=rng_kev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kv_1x = round(100.0 * (m_kv(xk1.to(device))["logits"][:, -1, :].argmax(-1) == yk1.to(device)).float().mean().item(), 2)
            kv_4x = round(100.0 * (m_kv(xk4.to(device))["logits"][:, -1, :].argmax(-1) == yk4.to(device)).float().mean().item(), 2)
    del m_kv, opt_kv
    torch.cuda.empty_cache()

    hw48 = audit_48m_arm_budget(arm, device)
    d4_drift = round(d4_3d["mean_3dom"]["mean_k1_k2_ah"] - bf16_3d["mean_3dom"]["mean_k1_k2_ah"], 4)
    worst_dead_frac = max(b["frac_le_005"] for b in pur["blocks"].values())

    res = {
        "arm": arm,
        "label": label,
        "params_5m": int(n_p),
        "train_wall_s": train_s,
        "train_tok_s": train_tok_s,
        "bf16_3domain": bf16_3d,
        "dual_d4_3domain": d4_3d,
        "dual_d4_drift_bpb": d4_drift,
        "zeroshot_4domain_bpb": zs_4d,
        "dual_lyap_4domain": {
            "worst_fixed_s0": dual_lyap["worst_fixed_s0_eps005"],
            "worst_perturbed_s0": dual_lyap["worst_perturbed_s0_eps005"],
            "worst_layer1_kick": dual_lyap["worst_layer1_kick_eps005"],
            "per_domain": dual_lyap["by_domain"],
        },
        "purity_health": {
            "s2_norm_max_err": pur["s2_norm_max_err"],
            "worst_dead_purity_frac": worst_dead_frac,
            "block3_med": pur["blocks"]["block_3"]["median"],
        },
        "selfdiag_v32": {"n_defects": sd["n_defects"], "all_green": sd["all_green"], "defects": sd["defects"]},
        "ood_algo": {"s3_1x_pct": s3_1x, "s3_4x_pct": s3_4x, "kv_1x_pct": kv_1x, "kv_4x_pct": kv_4x},
        "axis7_physics": axis7,
        "hardware_48m": hw48,
    }
    print(
        f"  [{arm.upper()} {label:32s}] {train_tok_s:7.0f} tok/s | "
        f"BF16={bf16_3d['mean_3dom']['mean_k1_k2_ah']:.4f} | "
        f"Dual-D4={d4_3d['mean_3dom']['mean_k1_k2_ah']:.4f} ({d4_drift:+.4f}) "
        f"[W={d4_3d['per_domain']['wiki']['AH']:.3f} C={d4_3d['per_domain']['code']['AH']:.3f} M={d4_3d['per_domain']['math']['AH']:.3f}] | "
        f"S3_4x={s3_4x:.1f}% KV_4x={kv_4x:.1f}% | "
        f"Lyap={dual_lyap['worst_fixed_s0_eps005']:+.3f}/{dual_lyap['worst_perturbed_s0_eps005']:+.3f} "
        f"dead={100*worst_dead_frac:.2f}% GREEN={sd['all_green']} | "
        f"Ax7={axis7['zero_out_delta_bpb']:+.4f} | 48M_L2={hw48['dual_d4_l2_mb_48m']:.3f}MB",
        flush=True,
    )
    return res


def evaluate_7axis_gate(arms: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    t0 = arms["t0"]
    t0_d4 = t0["dual_d4_3domain"]["mean_3dom"]["mean_k1_k2_ah"]
    t0_s3 = t0["ood_algo"]["s3_4x_pct"]
    t0_kv = t0["ood_algo"]["kv_4x_pct"]
    t0_tps = t0["train_tok_s"]

    verdicts: Dict[str, Any] = {}
    winners: List[str] = []
    for k in ("t1", "t2"):
        a = arms[k]
        d_d4 = round(a["dual_d4_3domain"]["mean_3dom"]["mean_k1_k2_ah"] - t0_d4, 4)
        d_s3 = round(a["ood_algo"]["s3_4x_pct"] - t0_s3, 2)
        d_kv = round(a["ood_algo"]["kv_4x_pct"] - t0_kv, 2)
        spd_pct = round(100.0 * a["train_tok_s"] / max(t0_tps, 1.0), 1)
        ax1 = bool(d_d4 <= -0.003)
        ax2 = bool(d_s3 >= -0.5 and d_kv >= -0.5)
        ax3 = bool(
            a["selfdiag_v32"]["all_green"]
            and a["dual_lyap_4domain"]["worst_fixed_s0"] < 0.0
            and a["dual_lyap_4domain"]["worst_perturbed_s0"] < 0.0
            and a["purity_health"]["worst_dead_purity_frac"] <= 0.01
        )
        ax4 = bool(a["dual_d4_3domain"]["mean_3dom"]["AH"] <= a["dual_d4_3domain"]["mean_3dom"]["K1"] + 0.002)
        ax5 = bool(spd_pct >= 93.0 and a["hardware_48m"]["dual_d4_l2_under_24mb"] and a["hardware_48m"]["o1_state_under_1p25mb"])
        ax6 = bool(a["purity_health"]["s2_norm_max_err"] < 1e-6)
        ax7 = bool(a["axis7_physics"]["axis7_pass"])
        axes = {"axis1_dual_d4_bpb": ax1, "axis2_4x_ood_s3_kv": ax2, "axis3_4dom_lyap_green": ax3,
                "axis4_autohalt": ax4, "axis5_speed_and_48m_l2": ax5, "axis6_elegance_s2": ax6, "axis7_zero_out_ablation": ax7}
        n_pass = sum(1 for v in axes.values() if v)
        promote = (n_pass == 7)
        if promote:
            winners.append(k)
        verdicts[k] = {
            "delta_dual_d4_mean_vs_t0": d_d4,
            "delta_s3_4x_vs_t0": d_s3,
            "delta_kv_4x_vs_t0": d_kv,
            "speed_pct_of_t0": spd_pct,
            "axes": axes,
            "passed_count": f"{n_pass}/7",
            "promote_eligible": promote,
        }

    if winners:
        best_w = min(winners, key=lambda k: arms[k]["dual_d4_3domain"]["mean_3dom"]["mean_k1_k2_ah"])
        decision = f"PROMOTE_{best_w.upper()}_TO_SPINOR_48M_V33"
    else:
        decision = "LOCK_SPINOR_48M_V32_PURE"
    return {"final_decision": decision, "per_challenger": verdicts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--hinge-every", type=int, default=10)
    ap.add_argument("--hinge-target", type=float, default=-0.055)
    ap.add_argument("--cache-dir", type=str, default="/tmp/spinor_r14_5c_multidomain")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round14_5c_local"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)

    print("=== Round 14.5C: 3-Arm Multi-Domain Full-Precession Quantum Tie-Breaker (T0 / T1 / T2) ===", flush=True)
    kernel_audit = verify_fullprec_quantum_kernels(device)
    assert kernel_audit["parity_pass"], f"Kernel parity failed: {kernel_audit}"
    print(
        f"  [Kernel Parity] fwd={kernel_audit['fwd_max_diff']:.2e} | bwd={kernel_audit['bwd_max_diff']:.2e} "
        f"| s2_err={kernel_audit['s2_norm_max_err']:.2e} | eps_loxo_passivity={kernel_audit['eps_loxo_passivity_max_norm']} "
        f"| 48M tick ratio={kernel_audit['microbench_fwd_bwd']['48M_B8x1024_H352']['ratio_t1_over_t0']}x -> PASS!",
        flush=True,
    )

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok_pure = PureByteLevelBPE(tok_path)
    meta = build_or_load_local_multidomain_corpus(args.cache_dir, tok_path, seed=14599)

    tr_ids = np.memmap(os.path.join(args.cache_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    val_wiki = np.memmap(os.path.join(args.cache_dir, "val_wiki_ids.bin"), dtype=np.uint16, mode="r")
    val_code = np.memmap(os.path.join(args.cache_dir, "val_code_ids.bin"), dtype=np.uint16, mode="r")
    val_math = np.memmap(os.path.join(args.cache_dir, "val_math_ids.bin"), dtype=np.uint16, mode="r")

    val_sets = {
        "wiki": (*_val_windows(val_wiki, device, n_win=16, T_v=256), float(meta["wiki"]["val_bpt"])),
        "code": (*_val_windows(val_code, device, n_win=16, T_v=256), float(meta["code"]["val_bpt"])),
        "math": (*_val_windows(val_math, device, n_win=16, T_v=256), float(meta["math"]["val_bpt"])),
    }

    # Unsupervised 3-domain Lyapunov hinge pool (strictly from train_mixed slices, zero val overlap!)
    lyap_pool = [
        torch.tensor(tr_ids[i * 1024 : i * 1024 + 48].astype(np.int64), dtype=torch.long, device=device).unsqueeze(0)
        for i in range(12)
    ]

    arm_specs = [
        ("t0", "C0 Locked Spinor C3a v3.2"),
        ("t1", "FullPrec C0 + eps-Loxo + ENAQT + DFS"),
        ("t2", "T1 + Orthonormal Dicke (U^T U = I_4)"),
    ]
    arms_out: Dict[str, Any] = {}
    for arm, lbl in arm_specs:
        arms_out[arm] = run_arm_full_suite(
            arm, lbl, tr_ids, val_sets, lyap_pool, tok_pure, device,
            steps=args.steps, hinge_every=args.hinge_every, hinge_target=args.hinge_target,
        )

    gate = evaluate_7axis_gate(arms_out)
    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)

    summary = {
        "experiment": "round14_5c_exp32_fullprec_quantum_tiebreaker",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "steps_per_arm": args.steps,
        "tokens_per_arm": int(args.steps * 16 * 256),
        "hinge_every": args.hinge_every,
        "hinge_target": args.hinge_target,
        "corpus_meta": meta,
        "kernel_parity_audit": kernel_audit,
        "arms": arms_out,
        "decision_gate": gate,
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp32_fullprec_quantum_tiebreaker.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    best_k = min(("t0", "t1", "t2"), key=lambda k: arms_out[k]["dual_d4_3domain"]["mean_3dom"]["mean_k1_k2_ah"])
    rec = make_receipt_v2(
        sprint="round14_5c_local_tiebreaker",
        experiment="round14_5c_exp32_fullprec_quantum_tiebreaker",
        env="local_pc_rtx4060_sm89_5m_multidomain",
        model=f"{best_k}_{gate['final_decision'].lower()}",
        seed=14599,
        params_neural=arms_out[best_k]["params_5m"],
        train_seq_len=256,
        K_train=2,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=arms_out[best_k]["train_tok_s"],
        peak_vram_mb=peak_vram,
        metrics={
            "t0_dual_d4_3dom_mean_bpb": arms_out["t0"]["dual_d4_3domain"]["mean_3dom"]["mean_k1_k2_ah"],
            "t1_dual_d4_3dom_mean_bpb": arms_out["t1"]["dual_d4_3domain"]["mean_3dom"]["mean_k1_k2_ah"],
            "t2_dual_d4_3dom_mean_bpb": arms_out["t2"]["dual_d4_3domain"]["mean_3dom"]["mean_k1_k2_ah"],
            "t1_delta_dual_d4_vs_t0": gate["per_challenger"]["t1"]["delta_dual_d4_mean_vs_t0"],
            "t2_delta_dual_d4_vs_t0": gate["per_challenger"]["t2"]["delta_dual_d4_mean_vs_t0"],
            "t0_s3_4x_pct": arms_out["t0"]["ood_algo"]["s3_4x_pct"],
            "t1_s3_4x_pct": arms_out["t1"]["ood_algo"]["s3_4x_pct"],
            "t2_s3_4x_pct": arms_out["t2"]["ood_algo"]["s3_4x_pct"],
            "t0_kv_4x_pct": arms_out["t0"]["ood_algo"]["kv_4x_pct"],
            "t1_kv_4x_pct": arms_out["t1"]["ood_algo"]["kv_4x_pct"],
            "t2_kv_4x_pct": arms_out["t2"]["ood_algo"]["kv_4x_pct"],
            "t1_axis7_zero_out_delta_bpb": arms_out["t1"]["axis7_physics"]["zero_out_delta_bpb"],
            "t2_axis7_zero_out_delta_bpb": arms_out["t2"]["axis7_physics"]["zero_out_delta_bpb"],
            "t1_speed_pct_of_t0": gate["per_challenger"]["t1"]["speed_pct_of_t0"],
            "t2_speed_pct_of_t0": gate["per_challenger"]["t2"]["speed_pct_of_t0"],
            "t1_48m_l2_mb": arms_out["t1"]["hardware_48m"]["dual_d4_l2_mb_48m"],
            "t2_48m_l2_mb": arms_out["t2"]["hardware_48m"]["dual_d4_l2_mb_48m"],
        },
        physics_audit={
            "t0_worst_pert_lyap": arms_out["t0"]["dual_lyap_4domain"]["worst_perturbed_s0"],
            "t1_worst_pert_lyap": arms_out["t1"]["dual_lyap_4domain"]["worst_perturbed_s0"],
            "t2_worst_pert_lyap": arms_out["t2"]["dual_lyap_4domain"]["worst_perturbed_s0"],
            "final_decision": gate["final_decision"],
        },
        extra={
            "final_decision": gate["final_decision"],
            "summary_json": "results/gpu/round14_5c_local/exp32_fullprec_quantum_tiebreaker.json",
        },
    )
    rp = os.path.join(args.out_dir, "exp32_fullprec_quantum_tiebreaker.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Exp 32 receipt invalid: {errs}"
    print(f"\n=== [Exp 32 DONE in {wall_s}s] FINAL DECISION: {gate['final_decision']} | Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
