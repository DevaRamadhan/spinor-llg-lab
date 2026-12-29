"""
Round 15.1b-v2 (`Exp 37B-v2`) — 4-Fix Stabilized `32 KB B_span_det_v2` + `<CALL_SYMPY>` + Two-Pass `SC-049`
=============================================================================================================
Warm-starts from locked `M3c-E` (`m3ce_base_s42.pt`, audited PASS in `303cdf5`) and applies ALL 4 surgical fixes
identified by Cloud's `303cdf5` root-cause audit (`2,000` steps, `2` clean causal arms):

  1. **2-Line `O1SpanDetBinding` v2 Stabilizer (zero new params, zero `Sigma` mask):**
     - Hard-lock eval continuation (`copy_fire = (copy_p_eff > 0.35)` -> binary `rd_cont_prev = copy_fire * has_more`),
       eliminating soft `~0.45` truncation (`R0->R, xi->x, w_vec->w`).
     - Prompt + `<RES_SYMPY>`-only `B_mat` writes (`allow_write_mask = 1 - sol_mask`), freezing `B_mat` during model-
       generated `<STEP>`, `<CALL_SYMPY>`, and `<FINAL>` tokens so a `<STEP>` slip can NEVER pollute `B_mat`.
     - Moderate `sym_drop_p = 0.50` (down from `0.95`).
     - Prompt-exact `space_after_open_paren` inside `<CALL_SYMPY>` (`0 / 481` BPE subword-split mismatches vs `15/481`
       without space after `(` and `35/481` with spaced `*`/`/`!).
  2. **Close the `0% -> 100%` Multi-Token Role Cliff (strict 0% OOD leakage):**
     - `37.5%` standard `Exp 35` train + `37.5%` length-randomized `Exp 35` train where EVERY role (`coord, mass, limit,
       r_ec, energy_ec, speed_ec, vec1_llg, vec2_llg, coeff, vel_el, acc_el`) draws `1..4`-subword synthetic names
       programmatically asserted `0%` disjoint from ALL `Exp 35` `ood_symbols`!
  3. **General Expression-Copy & Equation-Wrapping Augmentation (`25%`, strict 0% `OOD-Combos` leakage):**
     - Generic multi-term / factored / rational polynomials, two-sided `LHS_expr = RHS_expr -> solve_pos((LHS) - (RHS), v)`,
       and generic 1..3-term vector dot expressions strictly disjoint from ALL `ood_combos` forms (programmatically asserted
       `0%` prompt & non-zero `final_expr` overlap with `id_val`, `ood_symbols`, and `ood_combos`!).
  4. **Two-Pass `SC-049` Null-Space Protection + `30%` Multi-Domain Prose Replay (`2,000` SFT steps):**
     - Label-free float64 Gram covariance `G_l = X_l^T X_l` + Two-Pass `MGS2` (`energy_thresh=0.85, max_rank_frac=0.25`,
       leaving `>= 75%` free null-space!) extracted on `m3ce_base_s42.pt` over unlabeled multi-domain `train_mixed_ids.bin`.
     - Projects ONLY `M3c-E` backbone linear grads & post-step weight deltas into prose null-space (leaving `O1SpanDetBinding`'s
       `~15K` controller params unconstrained!), paired with `30%` multi-domain prose replay batches.

Two Clean Causal Arms (exact same data, steps, and `SC-049`/replay):
  - **Arm A:** `M3c-E + B_span_det_v2 + <CALL_SYMPY> + SC-049/30% Replay` (saves untracked checkpoint to
    `/tmp/m3ce_bspan_v2_sympy_sc049_s42.pt` & `results/gpu/round15_1_local/m3ce_bspan_v2_sympy_sc049_s42.pt`)
  - **Arm B:** `M3c-E` WITHOUT `B_span` + `<CALL_SYMPY>` + exact same data + `SC-049/30%` Replay (causal control)

Evaluated on UNMODIFIED `Exp 35` splits (`n=120` each + `64`-pair bijective renaming), reporting BOTH:
  - **Pure Neural `<FINAL>` E2E** (`sympy_acc`), AND
  - **Direct-Commit Sandbox E2E** (`direct_commit_e2e_acc` — exact SymPy accuracy of executed `<RES_SYMPY>` output!),
  plus `WikiR6` before->after and 3-domain (`Wiki + Python + Math`) `BF16` & `Dual-D_4 PC` retention!

Outputs (strictly inside `results/gpu/round15_1_local/`):
  - `results/gpu/round15_1_local/exp37b_v2_bspan_sympy_sc049.json`
  - `results/gpu/round15_1_local/exp37b_v2_bspan_sympy_sc049.result_v2.json`
"""

from __future__ import annotations
import argparse
import copy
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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter, SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import sc049_project_rows_2pass  # noqa: E402
from cloud_lab.exp35_sympy_derivation_dataset import (  # noqa: E402
    OOD_ACC,
    OOD_COEFF,
    OOD_COORD,
    OOD_MASS,
    OOD_VECS,
    OOD_VEL,
    grade_derivation_sympy,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import V32HybridMuonAdamW  # noqa: E402
from gpu_lab.exp32_fullprec_quantum_tiebreaker import (  # noqa: E402
    _val_windows,
    build_or_load_local_multidomain_corpus,
)
from gpu_lab.exp36b_phase2_v4_vs_flat_deltanet import eval_3domain_k_curve  # noqa: E402
from gpu_lab.exp36b_phase3_ood_binding_crucible import load_or_build_exp35_cached  # noqa: E402
from gpu_lab.exp36c_task3_span_fock_binding import (  # noqa: E402
    _build_renamed_ood_pairs,
    _row_is_multitoken_ood,
)
from gpu_lab.exp37b_bspan_det_and_sympy_tool import (  # noqa: E402
    _mark_symbol_spans,
    eval_wikir6_bpb,
)
from gpu_lab.models_spinor_v4 import convert_any_model_to_dual_d4_pc  # noqa: E402
from gpu_lab.models_spinor_v4_r15_1 import (  # noqa: E402
    O1SpanDetBinding,
    SpinorV4FinalM3d,
    _convert_infix_cross_to_func,
    build_general_sympy_tool_target,
    build_m3ce_model,
    build_vocab_id_and_space_flags,
    check_call_arg_binding_exact,
    clamp_m3ce_ext_sp,
    compute_universal_2tok_is_cont,
    execute_sympy_cas_call,
)
from gpu_lab.train_round12_48m_v31_local import orthonormalize_rows_mgs2_f64_gpu  # noqa: E402


# =============================================================================
# 1. Exact BPE-Safe `<CALL_SYMPY>` Formatting (`0/481` Subword-Split Mismatch!)
# =============================================================================

def build_general_sympy_tool_target_v2(row: Dict[str, Any]) -> Dict[str, str]:
    """Exact general-primitive `<CALL_SYMPY>` target with prompt-matched `space_after_open_paren`
    (`0 / 481` BPE subword-split mismatches on `Exp 35` `ood_symbols`, vs `15/481` without space after `(`
    and `35/481` when spacing `*`/`/`!). Keeps `*` and `/` tight to match `str(sp.simplify(...))`.
    """
    base = build_general_sympy_tool_target(row)
    call_v2 = base["call_str"].replace("(", "( ")
    # Reconstruct clean prefix_solution using call_v2 (exact same <STEP> text!)
    m_st = re.search(r"(<STEP>.*?</STEP>)", base["prefix_solution"], flags=re.DOTALL)
    step_blk = m_st.group(1) if m_st else "<STEP> Compute symbolic expression </STEP>"
    prefix_v2 = f"{step_blk}<CALL_SYMPY> {call_v2} </CALL_SYMPY>"
    return {
        "call_str": call_v2,
        "prefix_solution": prefix_v2,
        "res_block": base["res_block"],
        "suffix_solution": base["suffix_solution"],
        "full_solution": prefix_v2 + base["res_block"] + base["suffix_solution"],
    }


def verify_bpe_call_parity(
    rows: List[Dict[str, Any]],
    tok: CleanRoomTokenizerAdapter,
    vocab_strs: List[str],
    is_id: List[float],
    has_sp: List[float],
) -> Tuple[int, int]:
    """Audit prompt vs `<CALL_SYMPY>` BPE subword-split mismatches on all variable occurrences."""
    def _span_keys(txt: str, syms: Set[str]) -> Dict[str, Set[Tuple[str, ...]]]:
        ids = tok.encode_ids(txt)
        out: Dict[str, Set[Tuple[str, ...]]] = {}
        i = 0
        while i < len(ids):
            if is_id[ids[i]] > 0.5:
                j = i + 1
                while j < len(ids) and is_id[ids[j]] > 0.5 and has_sp[ids[j]] < 0.5:
                    j += 1
                pieces = tuple(vocab_strs[k].lstrip(" \u0120") for k in ids[i:j])
                word = "".join(pieces)
                if word in syms:
                    out.setdefault(word, set()).add(pieces)
                i = j
            else:
                i += 1
        return out

    mismatches = 0
    total = 0
    for r in rows:
        syms = set(r["symbols"]) - {"S2", "sdotH"}
        pk = _span_keys(r["prompt"], syms)
        call = build_general_sympy_tool_target_v2(r)["call_str"]
        ck = _span_keys(call, syms)
        for w, ps in ck.items():
            for p in ps:
                total += 1
                if p not in pk.get(w, set()):
                    mismatches += 1
    return mismatches, total


# =============================================================================
# 2. Strictly Disjoint `1..4`-Subword Role Pools & General Expression-Copy Data
# =============================================================================

_FORBIDDEN_IDENTIFIERS: Set[str] = {
    # All explicit Exp 35 OOD symbols
    *OOD_COORD, *OOD_MASS, *OOD_VEL, *OOD_ACC, *OOD_COEFF,
    "L0", "X0", "R0", "H0", "D0", "E0", "W0", "u_s", "w_s",
    *{a for a, _ in OOD_VECS}, *{b for _, b in OOD_VECS},
    # SymPy / CAS / Python reserved or prompt-colliding keywords
    "S2", "sdotH", "I", "O", "Q", "S", "W", "L", "F", "in", "is", "or", "if", "as", "to", "do",
    "pi", "exp", "log", "sin", "cos", "tan", "diff", "sqrt", "cross", "Rational", "Abs",
}

_RAW_ROLE_POOLS: Dict[str, List[str]] = {
    "coord": [
        "x", "q", "r", "z", "t",
        "x1", "q1", "r1", "z1", "p1", "s1", "x0", "q0", "z0", "px", "rx", "qx",
        "x_a", "q_a", "r_a", "z_a", "x_1", "q_2", "th1", "r_1",
        "x_co", "q_co", "r_co", "z_pt", "x_pos",
    ],
    "mass": [
        "m", "M",
        "m1", "m2", "M1", "M2", "ms", "mp", "mb", "mc", "m3",
        "m_1", "m_2", "m_a", "m_p", "m_b", "M_0", "M_1",
        "m_in", "m_pt", "m_ob", "m_sy",
    ],
    "limit": [
        "X", "d", "b",
        "X1", "L1", "d1", "d0", "B0", "Z0", "P0", "b1", "X2", "L2",
        "X_1", "L_1", "d_0", "b_0", "l_a", "x_b", "d_a",
        "x_hi", "l_hi", "d_hi", "x_mx",
    ],
    "r_ec": [
        "R", "h", "x",
        "R1", "H1", "h1", "h0", "r0", "r2", "P1", "Z1", "R2", "H2",
        "R_1", "h_0", "r_0", "d_1", "h_a", "R_a", "r_b",
        "r_hi", "h_hi", "R_pt", "h_pt",
    ],
    "energy_ec": [
        "E", "U",
        "E1", "U0", "U1", "U2", "T0", "T1", "V0", "V1", "E2",
        "E_1", "U_0", "T_0", "V_0", "E_a", "U_a", "T_a",
        "E_in", "U_in", "T_in", "V_in",
    ],
    "speed_ec": [
        "v",
        "v0", "v1", "v2", "vs", "vp", "vc", "vr", "v3",
        "v_e", "v_0", "v_1", "v_p", "v_a", "v_c", "v_r",
        "v_sp", "v_in", "v_pt", "v_fn",
    ],
    "vel_el": [
        "v",
        "v1", "v0", "vr", "vz", "vp", "vx", "vq",
        "xdot", "qdot", "rdot", "zdot", "p_v", "r_v", "z_v", "q_v", "x_v",
        "x_dot", "q_dot", "r_dot", "z_dot", "v_el",
    ],
    "acc_el": [
        "a",
        "a0", "a1", "ar", "az", "ap", "ax", "aq", "a2",
        "xdd", "qdd", "rdd", "zdd", "a_x", "a_q", "a_r", "a_z", "a_0",
        "x_dd", "q_dd", "r_dd", "z_dd", "a_el",
    ],
    "coeff": [
        "k", "c", "g", "A", "B", "G", "alpha", "beta", "nu", "tau", "rho",
        "k0", "k1", "k2", "c0", "c1", "c2", "g0", "g1", "A0", "A1", "B1", "G0", "sig", "chi", "omg", "del1", "eps1",
        "k_0", "k_1", "c_0", "g_0", "a_c", "b_c", "p_c", "r_c", "rho0", "tau0", "sig0", "chi0",
        "k_sp", "c_sp", "g_pt", "a_co", "b_co", "k_el",
    ],
    "vec1_llg": [
        "s", "n", "p", "e",
        "s0", "s1", "n0", "n1", "p0", "e0", "sv", "nv", "pv", "s2", "n2",
        "s_v", "n_v", "p_v", "e_v", "s_0", "n_0", "p_0", "rho1", "tau1",
        "s_vec", "n_vec", "p_vec", "e_vec", "q_vec", "r_vec",
    ],
    "vec2_llg": [
        "H", "B", "C", "N", "P", "Z",
        "H1", "B1", "F1", "C1", "H2", "B2", "M0", "N0", "P1", "Z2",
        "H_1", "B_1", "F_1", "C_1", "H_a", "B_a", "N_1",
        "h_vec", "b_vec", "f_vec", "c_vec", "m_vec",
    ],
}


def _count_id_subwords(sym: str, tok: CleanRoomTokenizerAdapter, is_id: List[float]) -> Tuple[int, int]:
    """Return `(n_id_tok_spaced, n_id_tok_bare)` so we guarantee `1 <= max <= 4` (fits `n_offs=4`!)."""
    ids_sp = tok.encode_ids(" " + sym)
    ids_br = tok.encode_ids(sym)
    n_sp = sum(1 for i in ids_sp if is_id[i] > 0.5)
    n_br = sum(1 for i in ids_br if is_id[i] > 0.5)
    return n_sp, n_br


def build_verified_length_randomized_pools(
    ds_ood_rows: List[Dict[str, Any]],
    tok: CleanRoomTokenizerAdapter,
    is_id: List[float],
) -> Tuple[Dict[str, Dict[int, List[str]]], Dict[str, Any]]:
    """Filter & verify all 11 synthetic role pools:
      - STRICTLY 0% overlap with ALL `Exp 35` `ood_symbols` (explicit + dynamically harvested from `ds["ood_symbols"]`)!
      - Every symbol has `1 <= n_id_subwords <= 4` BOTH spaced and bare (never overflows `n_offs = 4`)!
      - Bucketed by BPE subword length (`1, 2, 3, 4`) so length-randomized sampling balances 1-tok vs multi-tok!
    """
    ood_all: Set[str] = set(_FORBIDDEN_IDENTIFIERS)
    for r in ds_ood_rows:
        for sy in r.get("symbols", []):
            ood_all.add(str(sy))

    pools: Dict[str, Dict[int, List[str]]] = {}
    audit: Dict[str, Any] = {}
    all_used_syn: Set[str] = set()

    for role, cands in _RAW_ROLE_POOLS.items():
        by_len: Dict[int, List[str]] = {1: [], 2: [], 3: [], 4: []}
        for sym in cands:
            if sym in ood_all:
                continue
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", sym):
                continue
            n_sp, n_br = _count_id_subwords(sym, tok, is_id)
            if 1 <= n_sp <= 4 and 1 <= n_br <= 4:
                L_eff = max(n_sp, n_br)
                if sym not in by_len[L_eff]:
                    by_len[L_eff].append(sym)
                    all_used_syn.add(sym)
        # Drop empty length buckets for sampling
        active_buckets = {k: v for k, v in by_len.items() if v}
        n_multi = sum(len(v) for k, v in active_buckets.items() if k >= 2)
        assert n_multi >= 4, f"Role {role} has too few multi-token symbols: {active_buckets}"
        pools[role] = active_buckets
        audit[role] = {f"len_{k}": len(by_len[k]) for k in (1, 2, 3, 4)}

    # Programmatic ZERO OOD leakage assertion!
    ood_eval_syms = {str(sy) for r in ds_ood_rows for sy in r.get("symbols", [])} - {"S2", "sdotH"}
    leaks = all_used_syn & ood_eval_syms
    assert len(leaks) == 0, f"CRITICAL OOD SYMBOL LEAK: {leaks}"
    return pools, {"role_length_counts": audit, "ood_symbol_overlap": 0, "total_unique_syn_syms": len(all_used_syn)}


def _sample_role_sym(
    rng: np.random.Generator,
    pools: Dict[str, Dict[int, List[str]]],
    role: str,
    used: Set[str],
    force_multitok_p: float = 0.78,
) -> str:
    """Sample a distinct symbol for `role`, strongly favoring multi-token `2..4`-subword spans (78%) to close the cliff!"""
    buckets = pools[role]
    lens = sorted(buckets.keys())
    mt_lens = [k for k in lens if k >= 2]
    for _ in range(40):
        if mt_lens and float(rng.random()) < force_multitok_p:
            L = int(mt_lens[int(rng.integers(0, len(mt_lens)))])
        else:
            L = int(lens[int(rng.integers(0, len(lens)))])
        cands = buckets[L]
        sy = cands[int(rng.integers(0, len(cands)))]
        if sy not in used:
            used.add(sy)
            return sy
    # Fallback across all buckets
    for L in lens:
        for sy in buckets[L]:
            if sy not in used:
                used.add(sy)
                return sy
    raise RuntimeError(f"Exhausted symbol pool for role={role}")


def _fmt(expr: sp.Expr) -> str:
    return str(expr)


def _fmt_simp(expr: sp.Expr) -> str:
    return str(sp.simplify(expr))


def _pick_int(rng: np.random.Generator, lo: int = 1, hi: int = 6) -> int:
    return int(rng.integers(lo, hi + 1))


def generate_length_randomized_exp35_row(
    rng: np.random.Generator,
    fam: str,
    pools: Dict[str, Dict[int, List[str]]],
) -> Dict[str, Any]:
    """Exact `Exp 35` train family templates, with EVERY role drawing length-randomized `1..4`-subword synthetic names!"""
    used: Set[str] = set()
    n1 = _pick_int(rng, 1, 5)
    n2 = _pick_int(rng, 1, 4)

    if fam == "work_energy":
        x_nm = _sample_role_sym(rng, pools, "coord", used)
        c1_nm = _sample_role_sym(rng, pools, "coeff", used)
        c2_nm = _sample_role_sym(rng, pools, "coeff", used)
        lim_nm = _sample_role_sym(rng, pools, "limit", used)
        x, c1, c2, lim = sp.symbols(f"{x_nm} {c1_nm} {c2_nm} {lim_nm}", positive=True, real=True)
        kind = int(rng.integers(0, 5))
        F_expr = [n1 * c1, n1 * c1 * x, n1 * c1 * x**2, n1 * c1 * x**3, n1 * c1 + n2 * c2 * x][kind]
        W_ans = sp.integrate(F_expr, (x, 0, lim))
        prompt = (
            f"<DERIVE> Family: work_energy. Given force F({x_nm}) = {F_expr}, "
            f"derive the work W done from {x_nm} = 0 to {x_nm} = {lim_nm}. </DERIVE>"
        )
        return {"family": fam, "split_mode": "train_lenrand", "prompt": prompt, "final_expr": str(W_ans), "symbols": [x_nm, c1_nm, c2_nm, lim_nm]}

    if fam == "euler_lagrange":
        q_nm = _sample_role_sym(rng, pools, "coord", used)
        v_nm = _sample_role_sym(rng, pools, "vel_el", used)
        a_nm = _sample_role_sym(rng, pools, "acc_el", used)
        m_nm = _sample_role_sym(rng, pools, "mass", used)
        c1_nm = _sample_role_sym(rng, pools, "coeff", used)
        c2_nm = _sample_role_sym(rng, pools, "coeff", used)
        q, m, v, a, c1, c2 = sp.symbols(f"{q_nm} {m_nm} {v_nm} {a_nm} {c1_nm} {c2_nm}", positive=True, real=True)
        kin_scale = int(rng.choice([1, 2]))
        T_expr = sp.Rational(kin_scale, 2) * m * v**2
        kind = int(rng.integers(0, 5))
        V_expr = [
            sp.Rational(n1, 2) * c1 * q**2,
            n1 * c1 * q,
            sp.Rational(n1, 3) * c1 * q**3,
            -n1 * c1 / q,
            sp.Rational(n1, 2) * c1 * q**2 + n2 * c2 * q,
        ][kind]
        L_expr = T_expr - V_expr
        el_lhs = sp.expand(sp.diff(L_expr, v, 2) * a - sp.diff(L_expr, q))
        prompt = (
            f"<DERIVE> Family: euler_lagrange. Given Lagrangian L = {L_expr} with coordinate {q_nm}, "
            f"velocity {v_nm}, and acceleration {a_nm}, derive the Euler-Lagrange LHS d/dt(dL/d{v_nm}) - dL/d{q_nm}. </DERIVE>"
        )
        return {"family": fam, "split_mode": "train_lenrand", "prompt": prompt, "final_expr": str(el_lhs), "symbols": [q_nm, m_nm, v_nm, a_nm, c1_nm, c2_nm]}

    if fam == "energy_conserv":
        m_nm = _sample_role_sym(rng, pools, "mass", used)
        v_nm = _sample_role_sym(rng, pools, "speed_ec", used)
        r_nm = _sample_role_sym(rng, pools, "r_ec", used)
        c1_nm = _sample_role_sym(rng, pools, "coeff", used)
        c2_nm = _sample_role_sym(rng, pools, "coeff", used)
        E_nm = _sample_role_sym(rng, pools, "energy_ec", used)
        m, v, r, c1, c2, E = sp.symbols(f"{m_nm} {v_nm} {r_nm} {c1_nm} {c2_nm} {E_nm}", positive=True, real=True)
        kind = int(rng.integers(0, 4))
        if kind == 0:
            eq_lhs, eq_rhs = sp.Rational(1, 2) * m * v**2 - n1 * c1 * m / r, sp.Integer(0)
        elif kind == 1:
            eq_lhs, eq_rhs = sp.Rational(1, 2) * m * v**2 - n1 * c1 * m * r, sp.Integer(0)
        elif kind == 2:
            eq_lhs, eq_rhs = sp.Rational(1, 2) * m * v**2 - sp.Rational(n1, 2) * c1 * r**2, sp.Integer(0)
        else:
            eq_lhs, eq_rhs = sp.Rational(1, 2) * m * v**2, n1 * E
        v2_expr = sp.cancel(2 * (eq_rhs - (eq_lhs - sp.Rational(1, 2) * m * v**2)) / m)
        v_ans = sp.sqrt(v2_expr)
        prompt = (
            f"<DERIVE> Family: energy_conserv. From energy conservation {eq_lhs} = {eq_rhs}, "
            f"solve for the positive speed {v_nm}. </DERIVE>"
        )
        return {"family": fam, "split_mode": "train_lenrand", "prompt": prompt, "final_expr": str(v_ans), "symbols": [m_nm, v_nm, r_nm, c1_nm, c2_nm, E_nm]}

    # cross_llg
    s_nm = _sample_role_sym(rng, pools, "vec1_llg", used)
    h_nm = _sample_role_sym(rng, pools, "vec2_llg", used)
    c1_nm = _sample_role_sym(rng, pools, "coeff", used)
    c2_nm = _sample_role_sym(rng, pools, "coeff", used)
    c3_nm = _sample_role_sym(rng, pools, "coeff", used)
    c1, c2, c3, S2, sdotH = sp.symbols(f"{c1_nm} {c2_nm} {c3_nm} S2 sdotH", real=True)
    kind = int(rng.integers(0, 4))
    if kind == 0:
        rhs_txt = f"-{n1}*{c1_nm}*({s_nm} x {h_nm}) - {n2}*{c2_nm}*({s_nm} x ({s_nm} x {h_nm}))"
        ans_expr = sp.Integer(0)
    elif kind == 1:
        rhs_txt = f"{n1}*{c1_nm}*({h_nm} x {s_nm})"
        ans_expr = sp.Integer(0)
    elif kind == 2:
        rhs_txt = f"-{n1}*{c1_nm}*({s_nm} x {h_nm}) + {n2}*{c2_nm}*{s_nm}"
        ans_expr = n2 * c2 * S2
    else:
        rhs_txt = f"-{n1}*{c1_nm}*({s_nm} x ({s_nm} x {h_nm})) + {n2}*{c2_nm}*{h_nm}"
        ans_expr = n2 * c2 * sdotH
    prompt = (
        f"<DERIVE> Family: cross_llg. Given 3D vectors {s_nm}, {h_nm} (write S2 for |{s_nm}|^2 and sdotH for {s_nm}.{h_nm}), "
        f"compute the dot product {s_nm} . ({rhs_txt}). </DERIVE>"
    )
    return {"family": fam, "split_mode": "train_lenrand", "prompt": prompt, "final_expr": _fmt(ans_expr), "symbols": [s_nm, h_nm, c1_nm, c2_nm, c3_nm, "S2", "sdotH"]}


def generate_general_expr_copy_row(
    rng: np.random.Generator,
    fam: str,
    pools: Dict[str, Dict[int, List[str]]],
) -> Dict[str, Any]:
    """Generic symbolic expression-copy & two-sided equation-wrapping augmentation (STRICTLY DISJOINT from ALL
    `Exp 35` `ood_combos` templates AND ALL `ood_symbols`!). Teaches arbitrary expression copying into `<CALL_SYMPY>`
    and verbatim `<RES_SYMPY> -> <FINAL>` copying rather than narrow single-template memorization!
    """
    used: Set[str] = set()
    n1, n2, n3 = _pick_int(rng, 1, 5), _pick_int(rng, 1, 4), _pick_int(rng, 1, 4)

    if fam == "work_energy":
        # Strictly DISJOINT from ood_combos (`c1*x+c2*x^2`, `c1*x^2+c2*x^3`, `c1*x^4`)!
        x_nm = _sample_role_sym(rng, pools, "coord", used, force_multitok_p=0.55)
        c1_nm = _sample_role_sym(rng, pools, "coeff", used, force_multitok_p=0.55)
        c2_nm = _sample_role_sym(rng, pools, "coeff", used, force_multitok_p=0.55)
        c3_nm = _sample_role_sym(rng, pools, "coeff", used, force_multitok_p=0.55)
        lim_nm = _sample_role_sym(rng, pools, "limit", used, force_multitok_p=0.55)
        x, c1, c2, c3, lim = sp.symbols(f"{x_nm} {c1_nm} {c2_nm} {c3_nm} {lim_nm}", positive=True, real=True)
        kind = int(rng.integers(0, 4))
        if kind == 0:
            # 3-term constant + linear + quadratic
            F_expr = n1 * c1 + n2 * c2 * x + n3 * c3 * x**2
        elif kind == 1:
            # Linear + cubic (1+3, NOT 1+2 or 2+3!)
            F_expr = n1 * c1 * x + n2 * c2 * x**3
        elif kind == 2:
            # Power 5 (NOT 4!)
            F_expr = n1 * c1 * x**5
        else:
            # Factored product c1 * (n1*x + n2*c2) -> simplified multi-term with parentheses
            F_expr = c1 * (n1 * x + n2 * c2) + n3 * c3 * x**3
        W_ans = sp.integrate(F_expr, (x, 0, lim))
        prompt = (
            f"<DERIVE> Family: work_energy. Given force F({x_nm}) = {F_expr}, "
            f"derive the work W done from {x_nm} = 0 to {x_nm} = {lim_nm}. </DERIVE>"
        )
        return {"family": fam, "split_mode": "train_gencopy", "prompt": prompt, "final_expr": str(W_ans), "symbols": [x_nm, c1_nm, c2_nm, c3_nm, lim_nm]}

    if fam == "euler_lagrange":
        # Strictly DISJOINT from ood_combos (`q^2+q^4`, `q+q^3`, `q^2 - c/q`)!
        q_nm = _sample_role_sym(rng, pools, "coord", used, force_multitok_p=0.55)
        v_nm = _sample_role_sym(rng, pools, "vel_el", used, force_multitok_p=0.55)
        a_nm = _sample_role_sym(rng, pools, "acc_el", used, force_multitok_p=0.55)
        m_nm = _sample_role_sym(rng, pools, "mass", used, force_multitok_p=0.55)
        c1_nm = _sample_role_sym(rng, pools, "coeff", used, force_multitok_p=0.55)
        c2_nm = _sample_role_sym(rng, pools, "coeff", used, force_multitok_p=0.55)
        c3_nm = _sample_role_sym(rng, pools, "coeff", used, force_multitok_p=0.55)
        q, m, v, a, c1, c2, c3 = sp.symbols(f"{q_nm} {m_nm} {v_nm} {a_nm} {c1_nm} {c2_nm} {c3_nm}", positive=True, real=True)
        T_expr = sp.Rational(int(rng.choice([1, 2])), 2) * m * v**2
        kind = int(rng.integers(0, 4))
        if kind == 0:
            # Constant + linear + quadratic (3-term potential)
            V_expr = n1 * c1 + n2 * c2 * q + sp.Rational(n3, 2) * c3 * q**2
        elif kind == 1:
            # Linear + inverse-r (NOT quadratic + inverse-r!)
            V_expr = n1 * c1 * q - n2 * c2 / q
        elif kind == 2:
            # Pure quintic (power 5, NOT quartic Duffing!)
            V_expr = sp.Rational(n1, 5) * c1 * q**5 + n2 * c2
        else:
            # Shifted rational c1/(q + c2)
            V_expr = -n1 * c1 / (q + c2)
        L_expr = T_expr - V_expr
        el_lhs = sp.expand(sp.diff(L_expr, v, 2) * a - sp.diff(L_expr, q))
        prompt = (
            f"<DERIVE> Family: euler_lagrange. Given Lagrangian L = {L_expr} with coordinate {q_nm}, "
            f"velocity {v_nm}, and acceleration {a_nm}, derive the Euler-Lagrange LHS d/dt(dL/d{v_nm}) - dL/d{q_nm}. </DERIVE>"
        )
        return {"family": fam, "split_mode": "train_gencopy", "prompt": prompt, "final_expr": str(el_lhs), "symbols": [q_nm, m_nm, v_nm, a_nm, c1_nm, c2_nm, c3_nm]}

    if fam == "energy_conserv":
        # Teaches general two-sided `LHS_expr = RHS_expr -> solve_pos((LHS) - (RHS), v)`!
        # Strictly DISJOINT from ood_combos (`-c1*m/r = E`, `= c1*m*r + c2*r^2/2`, `= c1*r^4/2`)!
        m_nm = _sample_role_sym(rng, pools, "mass", used, force_multitok_p=0.55)
        v_nm = _sample_role_sym(rng, pools, "speed_ec", used, force_multitok_p=0.55)
        r_nm = _sample_role_sym(rng, pools, "r_ec", used, force_multitok_p=0.55)
        c1_nm = _sample_role_sym(rng, pools, "coeff", used, force_multitok_p=0.55)
        c2_nm = _sample_role_sym(rng, pools, "coeff", used, force_multitok_p=0.55)
        E_nm = _sample_role_sym(rng, pools, "energy_ec", used, force_multitok_p=0.55)
        m, v, r, c1, c2, E = sp.symbols(f"{m_nm} {v_nm} {r_nm} {c1_nm} {c2_nm} {E_nm}", positive=True, real=True)
        kind = int(rng.integers(0, 4))
        if kind == 0:
            # Non-zero RHS with subtracted linear term on LHS -> strictly positive v^2!
            eq_lhs = sp.Rational(1, 2) * m * v**2 - n1 * c1 * r
            eq_rhs = n2 * E + n3 * c2 * r
        elif kind == 1:
            # Two-term RHS with inverse-r + constant E (NOT -c1*m/r = E!)
            eq_lhs = sp.Rational(1, 2) * m * v**2
            eq_rhs = n1 * E + n2 * c1 * m / r
        elif kind == 2:
            # Two-term RHS with linear + cubic (NOT m*r + r^2 or r^4!)
            eq_lhs = sp.Rational(1, 2) * m * v**2
            eq_rhs = n1 * c1 * r + sp.Rational(n2, 2) * c2 * r**3
        else:
            # Two-sided quadratic equation with positive RHS shift
            eq_lhs = sp.Rational(1, 2) * m * v**2 - sp.Rational(n1, 2) * c1 * r**2
            eq_rhs = n2 * E
        v2_expr = sp.cancel(2 * (eq_rhs - (eq_lhs - sp.Rational(1, 2) * m * v**2)) / m)
        v_ans = sp.sqrt(v2_expr)
        prompt = (
            f"<DERIVE> Family: energy_conserv. From energy conservation {eq_lhs} = {eq_rhs}, "
            f"solve for the positive speed {v_nm}. </DERIVE>"
        )
        return {"family": fam, "split_mode": "train_gencopy", "prompt": prompt, "final_expr": str(v_ans), "symbols": [m_nm, v_nm, r_nm, c1_nm, c2_nm, E_nm]}

    # cross_llg: generic 2..3-term combinations with distinct sign/order structures from ood_combos!
    s_nm = _sample_role_sym(rng, pools, "vec1_llg", used, force_multitok_p=0.55)
    h_nm = _sample_role_sym(rng, pools, "vec2_llg", used, force_multitok_p=0.55)
    c1_nm = _sample_role_sym(rng, pools, "coeff", used, force_multitok_p=0.55)
    c2_nm = _sample_role_sym(rng, pools, "coeff", used, force_multitok_p=0.55)
    c3_nm = _sample_role_sym(rng, pools, "coeff", used, force_multitok_p=0.55)
    c1, c2, c3, S2, sdotH = sp.symbols(f"{c1_nm} {c2_nm} {c3_nm} S2 sdotH", real=True)
    kind = int(rng.integers(0, 4))
    if kind == 0:
        rhs_txt = f"{n1}*{c1_nm}*{s_nm} + {n2}*{c2_nm}*{h_nm}"
        ans_expr = n1 * c1 * S2 + n2 * c2 * sdotH
    elif kind == 1:
        rhs_txt = f"{n1}*{c1_nm}*({h_nm} x {s_nm}) + {n2}*{c2_nm}*{s_nm} + {n3}*{c3_nm}*{h_nm}"
        ans_expr = n2 * c2 * S2 + n3 * c3 * sdotH
    elif kind == 2:
        rhs_txt = f"{n1}*{c1_nm}*({s_nm} x ({s_nm} x {h_nm})) + {n2}*{c2_nm}*({h_nm} x {s_nm}) - {n3}*{c3_nm}*{h_nm}"
        ans_expr = -n3 * c3 * sdotH
    else:
        rhs_txt = f"{n1}*{c1_nm}*({s_nm} x {h_nm}) + {n2}*{c2_nm}*({s_nm} x ({s_nm} x {h_nm}))"
        ans_expr = sp.Integer(0)
    prompt = (
        f"<DERIVE> Family: cross_llg. Given 3D vectors {s_nm}, {h_nm} (write S2 for |{s_nm}|^2 and sdotH for {s_nm}.{h_nm}), "
        f"compute the dot product {s_nm} . ({rhs_txt}). </DERIVE>"
    )
    return {"family": fam, "split_mode": "train_gencopy", "prompt": prompt, "final_expr": _fmt(ans_expr), "symbols": [s_nm, h_nm, c1_nm, c2_nm, c3_nm, "S2", "sdotH"]}


def build_v2_training_rows(
    ds: Dict[str, List[Dict[str, Any]]],
    tok: CleanRoomTokenizerAdapter,
    is_id: List[float],
    seed: int = 3720,
    n_std: int = 3000,
    n_lenrand: int = 3000,
    n_gencopy: int = 2000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build `8,000` training rows (`37.5%` std Exp 35 + `37.5%` length-randomized `1..4`-subword + `25%` general
    expression-copy/equation-wrapping), with strict programmatic `0%` leakage assertions against ALL eval splits!
    """
    rng = np.random.default_rng(seed)
    pools, pool_audit = build_verified_length_randomized_pools(ds["ood_symbols"], tok, is_id)
    fams = ("work_energy", "euler_lagrange", "energy_conserv", "cross_llg")

    eval_prompts: Set[str] = set()
    eval_nonzero_ans: Set[str] = set()
    for sp_nm in ("id_val", "ood_symbols", "ood_combos"):
        for r in ds[sp_nm]:
            eval_prompts.add(r["prompt"])
            if str(r["final_expr"]).strip() != "0":
                eval_nonzero_ans.add(str(r["final_expr"]).strip())

    # 1. Standard Exp 35 train (37.5%)
    std_rows = list(ds["train"][:n_std])

    # 2. Length-randomized 1..4-subword train (37.5%)
    lenrand_rows: List[Dict[str, Any]] = []
    seen_p: Set[str] = {r["prompt"] for r in std_rows} | eval_prompts
    tries = 0
    while len(lenrand_rows) < n_lenrand and tries < n_lenrand * 10:
        tries += 1
        fam = fams[len(lenrand_rows) % 4]
        row = generate_length_randomized_exp35_row(rng, fam, pools)
        if row["prompt"] in seen_p:
            continue
        seen_p.add(row["prompt"])
        lenrand_rows.append(row)
    assert len(lenrand_rows) == n_lenrand

    # 3. General expression-copy & equation-wrapping rows (25%)
    gencopy_rows: List[Dict[str, Any]] = []
    tries = 0
    while len(gencopy_rows) < n_gencopy and tries < n_gencopy * 10:
        tries += 1
        fam = fams[len(gencopy_rows) % 4]
        row = generate_general_expr_copy_row(rng, fam, pools)
        ans_s = str(row["final_expr"]).strip()
        if row["prompt"] in seen_p:
            continue
        if ans_s != "0" and ans_s in eval_nonzero_ans:
            continue
        seen_p.add(row["prompt"])
        gencopy_rows.append(row)
    assert len(gencopy_rows) == n_gencopy

    all_rows = std_rows + lenrand_rows + gencopy_rows

    # Programmatic ZERO leakage audit against ALL 3 eval splits!
    tr_prompts = {r["prompt"] for r in all_rows}
    prompt_ov = len(tr_prompts & eval_prompts)
    gencopy_nonzero = {str(r["final_expr"]).strip() for r in gencopy_rows if str(r["final_expr"]).strip() != "0"}
    combo_nonzero = {str(r["final_expr"]).strip() for r in ds["ood_combos"] if str(r["final_expr"]).strip() != "0"}
    ans_ov_combo = len(gencopy_nonzero & combo_nonzero)
    assert prompt_ov == 0, f"Prompt leakage detected: {prompt_ov}"
    assert ans_ov_combo == 0, f"OOD-Combos final_expr leakage detected: {ans_ov_combo}"

    # Verify 100% CAS exactness on random sample of 120 augmented rows (60 lenrand + 60 gencopy)!
    cas_chk_rows = lenrand_rows[:60] + gencopy_rows[:60]
    cas_ok = 0
    for r in cas_chk_rows:
        tgt = build_general_sympy_tool_target_v2(r)
        ev = execute_sympy_cas_call(tgt["call_str"], timeout_s=1.0)
        if ev["ok"]:
            gr = grade_derivation_sympy(f"<FINAL> {ev['result']} </FINAL>", r["final_expr"], r["symbols"])
            if gr["ok"]:
                cas_ok += 1
    assert cas_ok == len(cas_chk_rows), f"Augmented CAS verification failed: {cas_ok}/{len(cas_chk_rows)}"

    audit = {
        "n_std": len(std_rows),
        "n_lenrand": len(lenrand_rows),
        "n_gencopy": len(gencopy_rows),
        "total_train_rows": len(all_rows),
        "eval_prompt_overlap": prompt_ov,
        "gencopy_ood_combos_nonzero_ans_overlap": ans_ov_combo,
        "aug_cas_exact_check": f"{cas_ok}/{len(cas_chk_rows)}",
        **pool_audit,
    }
    return all_rows, audit


def encode_sympy_tool_rows_v2(
    rows: List[Dict[str, Any]],
    tok_path: str,
    max_len: int = 384,
) -> List[Tuple[List[int], List[int], List[int]]]:
    """Encode `(prompt + prefix_solution_v2 + res_block + suffix_solution)` with exact per-segment BPE boundaries:
      - `sol_mask = 1` on `prefix_solution_v2` and `suffix_solution`; `0` on `prompt` and `res_block`
        (so `allow_write_mask = 1 - sol_mask` freezes `B_mat` on model-generated tokens and allows writes ONLY on
        prompt & injected `<RES_SYMPY>`!).
      - `sym_slot_mask = 1` on exact whole-word variable spans!
    """
    from tokenizers import Tokenizer
    raw_tok = Tokenizer.from_file(tok_path)
    encoded: List[Tuple[List[int], List[int], List[int]]] = []
    for r in rows:
        tgt = build_general_sympy_tool_target_v2(r)
        segs = [
            (r["prompt"], 0),
            (tgt["prefix_solution"], 1),
            (tgt["res_block"], 0),
            (tgt["suffix_solution"], 1),
        ]
        row_syms = [str(sy) for sy in r.get("symbols", []) if str(sy) not in ("S2", "sdotH")]
        full_ids: List[int] = []
        sol_mask: List[int] = []
        sym_pos: List[int] = []
        for txt, sm_val in segs:
            enc = raw_tok.encode(txt)
            ids = list(enc.ids)
            full_ids.extend(ids)
            sol_mask.extend([sm_val] * len(ids))
            sym_pos.extend(_mark_symbol_spans(txt, list(enc.offsets), row_syms))
        full_ids = full_ids[:max_len]
        sol_mask = sol_mask[:max_len]
        sym_pos = sym_pos[:max_len]
        if sum(sol_mask[1:]) > 0:
            encoded.append((full_ids, sol_mask, sym_pos))
    return encoded


# =============================================================================
# 3. GPU Label-Free Two-Pass `SC-049` Subspace Extractor & Projector for `M3c-E`
# =============================================================================

def build_sc049_subspaces_m3ce(
    bb: SpinorV4FinalM3d,
    tr_ids: np.ndarray,
    device: torch.device,
    seed: int = 4901,
    energy_thresh: float = 0.85,
    max_rank_frac: float = 0.25,
    n_seqs: int = 64,
    seq_len: int = 256,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """100% LABEL-FREE GPU Float64 Gram Covariance + Two-Pass `MGS2` `SC-049` on `M3c-E` (`8.029M`):
      - Extracts protected orthogonal prose subspaces `Q_l` across EVERY `nn.Linear` of `M3c-E`
        (including `blocks.3.ffn.w_hop` and `readout` mapped to `embed.weight`!), leaving `>= 75%` free nullspace!
      - Leaves `O1SpanDetBinding`'s `~15K` controller params 100% unconstrained!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    bb.eval()
    old_wy = bb.wy_mode
    bb.wy_mode = "wy_ieee"

    gram_by_layer: Dict[str, torch.Tensor] = {}
    count_by_layer: Dict[str, int] = {}
    hooks = []
    for name, mod in bb.named_modules():
        if isinstance(mod, nn.Linear):
            d_in = mod.in_features
            gram_by_layer[name] = torch.zeros((d_in, d_in), dtype=torch.float64, device=device)
            count_by_layer[name] = 0

            def _make_hk(nm: str):
                def _hk(_m, inp):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
                    gram_by_layer[nm].add_(x.T @ x)
                    count_by_layer[nm] += int(x.size(0))
                return _hk

            hooks.append(mod.register_forward_pre_hook(_make_hk(name)))

    max_s = len(tr_ids) - seq_len - 1
    with torch.no_grad():
        for _ in range(0, n_seqs, 8):
            bs = min(8, n_seqs)
            starts = rng.integers(0, max_s, size=bs)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + seq_len].astype(np.int64) for s in starts])).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = bb(xb, K_top=1)
    for h in hooks:
        h.remove()
    bb.wy_mode = old_wy

    Q_by_param: Dict[str, torch.Tensor] = {}
    free_pcts: List[float] = []
    cap_pcts: List[float] = []
    max_orth_err = 0.0
    total_q_bytes = 0

    for name, G_raw in gram_by_layer.items():
        if count_by_layer[name] == 0:
            continue
        G = G_raw / float(count_by_layer[name])
        d_in = G.size(0)
        evals, evecs = torch.linalg.eigh(G)
        evals = evals.flip(0).clamp_min(0.0)
        evecs = evecs.flip(1).T
        cum = torch.cumsum(evals, dim=0) / evals.sum().clamp_min(1e-18)
        r_e = int(torch.searchsorted(cum, torch.tensor(float(energy_thresh), dtype=torch.float64, device=device)).item()) + 1
        r_cap = max(1, int(math.floor(float(max_rank_frac) * d_in)))
        r = min(r_e, r_cap, d_in - 1)
        Q = orthonormalize_rows_mgs2_f64_gpu(evecs[:r])
        Qf = Q.to(torch.float64)
        orth_e = float((Qf @ Qf.T - torch.eye(Q.size(0), dtype=torch.float64, device=device)).abs().max().item())
        max_orth_err = max(max_orth_err, orth_e)
        pkey = "embed.weight" if name == "readout" else f"{name}.weight"
        Q_by_param[pkey] = Q
        total_q_bytes += int(Q.numel() * 4)
        free_pcts.append(100.0 * (d_in - Q.size(0)) / float(d_in))
        cap_pcts.append(100.0 * float(cum[Q.size(0) - 1].item()))

    gram_by_layer.clear()
    torch.cuda.empty_cache()

    audit = {
        "n_linear_layers_protected": len(Q_by_param),
        "q_vram_mb": round(total_q_bytes / (1024.0 ** 2), 2),
        "mean_free_nullspace_pct": round(float(np.mean(free_pcts)), 1),
        "mean_captured_energy_pct": round(float(np.mean(cap_pcts)), 1),
        "mgs2_max_orth_err_f64": float(f"{max_orth_err:.2e}"),
        "extract_wall_s": round(time.perf_counter() - t0, 2),
    }
    return Q_by_param, audit


@torch.no_grad()
def project_bb_grads_sc049(bb: SpinorV4FinalM3d, Q_by_param: Dict[str, torch.Tensor]) -> None:
    for nm, p in bb.named_parameters():
        if p.grad is not None and nm in Q_by_param:
            g_proj = sc049_project_rows_2pass(p.grad.detach().float(), Q_by_param[nm])
            p.grad.copy_(g_proj.to(p.grad.dtype))


@torch.no_grad()
def project_bb_deltas_sc049(
    bb: SpinorV4FinalM3d,
    base_weights: Dict[str, torch.Tensor],
    Q_by_param: Dict[str, torch.Tensor],
) -> None:
    for nm, p in bb.named_parameters():
        if nm in Q_by_param and nm in base_weights:
            wb = base_weights[nm]
            dw = p.data.float() - wb
            dw_proj = sc049_project_rows_2pass(dw, Q_by_param[nm])
            p.data.copy_((wb + dw_proj).to(p.dtype))
    bb.readout.weight = bb.embed.weight


@torch.no_grad()
def measure_sc049_max_drift(
    bb: SpinorV4FinalM3d,
    base_weights: Dict[str, torch.Tensor],
    Q_by_param: Dict[str, torch.Tensor],
) -> float:
    max_d = 0.0
    for nm, p in bb.named_parameters():
        if nm in Q_by_param and nm in base_weights:
            dw = p.data.float() - base_weights[nm]
            d = float((dw @ Q_by_param[nm].T).abs().max().item())
            if d > max_d:
                max_d = d
    return max_d


# =============================================================================
# 4. Write-Frozen `B_span_det_v2` Live Evaluator (BOTH Pure Neural & Direct-Commit!)
# =============================================================================

@torch.no_grad()
def _generate_batch_v2(
    model: nn.Module,
    seqs: List[List[int]],
    allow_write_masks: Optional[List[List[float]]],
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    stop_substrs: Tuple[str, ...],
    id_pad: int,
    id_end: int,
    max_new: int,
) -> List[List[int]]:
    """Greedy batched generation with `B_mat` write-freeze during model generation (`allow_write=False`!)
    while allowing writes on prompt & injected `<RES_SYMPY>` prefill segments (`allow_write_masks`).
    """
    n = len(seqs)
    gen_only: List[List[int]] = [[] for _ in range(n)]

    if isinstance(model, O1SpanDetBinding):
        by_len: Dict[int, List[int]] = {}
        for i, s in enumerate(seqs):
            by_len.setdefault(len(s), []).append(i)
        for _L, idxs in by_len.items():
            for st in range(0, len(idxs), 32):
                sub = idxs[st : st + 32]
                cur = torch.tensor([seqs[i] for i in sub], dtype=torch.long, device=device)
                aw_t = (
                    torch.tensor([allow_write_masks[i] for i in sub], dtype=torch.float32, device=device)
                    if allow_write_masks is not None
                    else None
                )
                done = [False] * len(sub)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, cache = model.init_eval_bspan_cache(cur, allow_write_mask=aw_t)
                for step_i in range(max_new):
                    nts = lg.argmax(dim=-1).cpu().tolist()
                    nxt_col = []
                    all_done = True
                    for bi, orig_i in enumerate(sub):
                        if done[bi]:
                            nxt_col.append(id_end)
                            continue
                        nt = int(nts[bi])
                        seqs[orig_i].append(nt)
                        gen_only[orig_i].append(nt)
                        nxt_col.append(nt)
                        if nt == id_end:
                            done[bi] = True
                        elif stop_substrs and len(gen_only[orig_i]) >= 6:
                            tail_txt = tok.decode_ids(gen_only[orig_i][-16:])
                            for ss in stop_substrs:
                                if ss in tail_txt:
                                    done[bi] = True
                                    break
                        if not done[bi]:
                            all_done = False
                    if all_done or step_i == max_new - 1:
                        break
                    nxt_t = torch.tensor(nxt_col, dtype=torch.long, device=device).unsqueeze(1)
                    cur = torch.cat([cur, nxt_t], dim=1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        # FREEZE B_mat writes on ALL model-generated tokens!
                        lg, cache = model.step_eval_bspan_cache(cur, cache, allow_write=False)
        return gen_only

    done = [False] * n
    for _ in range(max_new):
        act = [i for i, d in enumerate(done) if not d]
        if not act:
            break
        ml = max(len(seqs[i]) for i in act)
        x_np = np.full((len(act), ml), id_pad, dtype=np.int64)
        lens = []
        for ri, idx in enumerate(act):
            x_np[ri, : len(seqs[idx])] = seqs[idx]
            lens.append(len(seqs[idx]) - 1)
        xb = torch.from_numpy(x_np).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(xb, K_top=1)["logits"]
        nts = lg[torch.arange(len(act), device=device), torch.tensor(lens, device=device)].argmax(dim=-1).cpu().tolist()
        for ri, idx in enumerate(act):
            nt = int(nts[ri])
            seqs[idx].append(nt)
            gen_only[idx].append(nt)
            if nt == id_end:
                done[idx] = True
            elif stop_substrs and len(gen_only[idx]) >= 6:
                tail_txt = tok.decode_ids(gen_only[idx][-16:])
                for ss in stop_substrs:
                    if ss in tail_txt:
                        done[idx] = True
                        break
    return gen_only


@torch.no_grad()
def evaluate_v2_split(
    model: nn.Module,
    rows: List[Dict[str, Any]],
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    batch_size: int = 32,
    max_new_pre: int = 160,
    max_new_post: int = 96,
    track_ood_breakdowns: bool = False,
) -> Dict[str, Any]:
    """Live closed-loop `<CALL_SYMPY>` evaluation reporting BOTH:
      (1) Pure Neural `<FINAL>` E2E (`sympy_acc`), AND
      (2) Direct-Commit Sandbox E2E (`direct_commit_e2e_acc` — exact SymPy accuracy of executed `<RES_SYMPY>` output)!
    """
    model.eval()
    id_pad = tok.token_to_id("<|pad|>")
    id_end = tok.token_to_id("<END>")

    raw_outputs: List[str] = [""] * len(rows)
    call_records: List[Dict[str, Any]] = [{} for _ in range(len(rows))]

    for st in range(0, len(rows), batch_size):
        ch = rows[st : st + batch_size]
        seqs = [tok.encode_ids(r["prompt"]) for r in ch]
        aw1 = [[1.0] * len(s) for s in seqs]

        # Phase 1: prefill prompt (`aw=1`), generate until `</CALL_SYMPY>` (`allow_write=False`!)
        gen1 = _generate_batch_v2(model, seqs, aw1, tok, device, ("</CALL_SYMPY>",), id_pad, id_end, max_new=max_new_pre)

        phase2_idxs: List[int] = []
        phase2_seqs: List[List[int]] = []
        phase2_aws: List[List[float]] = []
        pre_texts: List[str] = []
        res_texts: List[str] = []

        for i, r in enumerate(ch):
            t1 = tok.decode_ids(gen1[i])
            pre_texts.append(t1)
            m_call = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", t1, flags=re.DOTALL)
            gt_tgt = build_general_sympy_tool_target_v2(r)
            if m_call:
                c_str = m_call.group(1).strip()
                chk = check_call_arg_binding_exact(c_str, gt_tgt["call_str"], r["symbols"])
                res_block = f"<RES_SYMPY> {chk['result']} </RES_SYMPY>"
                res_texts.append(res_block)
                call_records[st + i] = {
                    "has_call_tag": True,
                    "pred_call": c_str,
                    "gt_call": gt_tgt["call_str"],
                    **chk,
                }
                cut_pos = t1.find("</CALL_SYMPY>") + len("</CALL_SYMPY>")
                clean_pre = t1[:cut_pos]
                pre_texts[-1] = clean_pre
                p_ids = tok.encode_ids(r["prompt"])
                c_ids = tok.encode_ids(clean_pre)
                r_ids = tok.encode_ids(res_block)
                phase2_idxs.append(i)
                phase2_seqs.append(p_ids + c_ids + r_ids)
                # Prompt = 1, model-generated prefix = 0 (frozen!), injected <RES_SYMPY> = 1!
                phase2_aws.append([1.0] * len(p_ids) + [0.0] * len(c_ids) + [1.0] * len(r_ids))
            else:
                res_texts.append("")
                call_records[st + i] = {
                    "has_call_tag": False,
                    "pred_call": "",
                    "gt_call": gt_tgt["call_str"],
                    "arg_bind_ok": False,
                    "syms_present_ok": False,
                    "exec_ok": False,
                    "result": "",
                    "error": "no_call_tag",
                }
                raw_outputs[st + i] = t1

        if phase2_idxs:
            gen2 = _generate_batch_v2(model, phase2_seqs, phase2_aws, tok, device, (), id_pad, id_end, max_new=max_new_post)
            for k_i, orig_i in enumerate(phase2_idxs):
                t2 = tok.decode_ids(gen2[k_i])
                raw_outputs[st + orig_i] = pre_texts[orig_i] + res_texts[orig_i] + t2

    n_ok = n_dc_ok = n_parsed = 0
    fam_ok: Dict[str, int] = {}
    fam_dc_ok: Dict[str, int] = {}
    fam_tot: Dict[str, int] = {}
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
        # Direct-Commit Sandbox E2E: exact SymPy grade of executed <RES_SYMPY> output itself!
        dc_ok_i = False
        if cr.get("exec_ok", False) and cr.get("result", ""):
            gr_dc = grade_derivation_sympy(f"<FINAL> {cr['result']} </FINAL>", r["final_expr"], r["symbols"])
            dc_ok_i = bool(gr_dc["ok"])

        fam = r["family"]
        fam_tot[fam] = fam_tot.get(fam, 0) + 1
        if gr["ok"]:
            n_ok += 1
            fam_ok[fam] = fam_ok.get(fam, 0) + 1
        if dc_ok_i:
            n_dc_ok += 1
            fam_dc_ok[fam] = fam_dc_ok.get(fam, 0) + 1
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
def evaluate_renaming_v2(
    model: nn.Module,
    ood_rows: List[Dict[str, Any]],
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    n_pairs: int = 64,
) -> Dict[str, Any]:
    """Exact 64-pair bijective renaming equivariance `f(pi(x)) == pi(f(x))` for BOTH Pure Neural & Direct-Commit!"""
    pairs = _build_renamed_ood_pairs(ood_rows, n_pairs=n_pairs)
    rows_a = [p[0] for p in pairs]
    rows_b = [p[1] for p in pairs]

    def _run(rows: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
        id_pad = tok.token_to_id("<|pad|>")
        id_end = tok.token_to_id("<END>")
        outs_neural = [""] * len(rows)
        outs_dc = [""] * len(rows)
        for st in range(0, len(rows), 32):
            ch = rows[st : st + 32]
            seqs = [tok.encode_ids(r["prompt"]) for r in ch]
            aw1 = [[1.0] * len(s) for s in seqs]
            gen1 = _generate_batch_v2(model, seqs, aw1, tok, device, ("</CALL_SYMPY>",), id_pad, id_end, max_new=160)
            p2_i, p2_s, p2_a, pre_t, res_t = [], [], [], [], []
            for i, r in enumerate(ch):
                t1 = tok.decode_ids(gen1[i])
                m = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", t1, flags=re.DOTALL)
                if m:
                    ev = execute_sympy_cas_call(m.group(1).strip(), timeout_s=1.0)
                    if ev["ok"]:
                        outs_dc[st + i] = f"<FINAL> {ev['result']} </FINAL>"
                    rb = f"<RES_SYMPY> {ev['result']} </RES_SYMPY>"
                    cut = t1.find("</CALL_SYMPY>") + len("</CALL_SYMPY>")
                    cp = t1[:cut]
                    pre_t.append(cp); res_t.append(rb); p2_i.append(i)
                    p_ids = tok.encode_ids(r["prompt"])
                    c_ids = tok.encode_ids(cp)
                    r_ids = tok.encode_ids(rb)
                    p2_s.append(p_ids + c_ids + r_ids)
                    p2_a.append([1.0] * len(p_ids) + [0.0] * len(c_ids) + [1.0] * len(r_ids))
                else:
                    pre_t.append(t1); res_t.append(""); outs_neural[st + i] = t1
            if p2_i:
                gen2 = _generate_batch_v2(model, p2_s, p2_a, tok, device, (), id_pad, id_end, max_new=96)
                for k_i, oi in enumerate(p2_i):
                    outs_neural[st + oi] = pre_t[oi] + res_t[oi] + tok.decode_ids(gen2[k_i])
        return outs_neural, outs_dc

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
        n_tot = max(1, len(pairs))
        return {
            "parsed_both_pct": round(100.0 * n_pb / n_tot, 1),
            "equivariant_f_pi_eq_pi_f_pct": round(100.0 * eq_ok / n_tot, 1),
            "both_sympy_correct_pct": round(100.0 * both_ok / n_tot, 1),
        }

    model.eval()
    na, da = _run(rows_a)
    nb, db = _run(rows_b)
    sc_n = _score(na, nb)
    sc_d = _score(da, db)
    return {
        "n_pairs": len(pairs),
        **sc_n,
        "direct_commit_equivariant_pct": sc_d["equivariant_f_pi_eq_pi_f_pct"],
        "direct_commit_both_correct_pct": sc_d["both_sympy_correct_pct"],
    }


@torch.no_grad()
def eval_3domain_bf16_and_d4(
    mdl: nn.Module,
    use_bspan: bool,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    device: torch.device,
) -> Dict[str, Any]:
    """Measure exact 3-domain (`Wiki + Python + Math`) `BF16` (both wrapped model AND backbone) + `Dual-D_4 PC`."""
    mdl.eval()
    bb = mdl.backbone if use_bspan else mdl
    old_wy = bb.wy_mode
    bb.wy_mode = "wy_ieee"

    # 1. Full model BF16 (tests genuine wrapped prose safety with allow_write_mask=None!)
    bf16_full = eval_3domain_k_curve(mdl, val_sets, k_list=(1,))
    # 2. Backbone BF16 & Dual-D4 PC (1:1 apples-to-apples with Exp 37A base!)
    bf16_bb = eval_3domain_k_curve(bb, val_sets, k_list=(1,)) if use_bspan else bf16_full
    bb_d4, d4_stats = convert_any_model_to_dual_d4_pc(bb, use_double_had32_readout=True, per_channel=True)
    bb_d4 = bb_d4.to(device).eval()
    d4_bb = eval_3domain_k_curve(bb_d4, val_sets, k_list=(1,))
    del bb_d4
    torch.cuda.empty_cache()
    bb.wy_mode = old_wy

    return {
        "bf16_full_mean_bpb": bf16_full["mean_3dom"]["K1"],
        "bf16_full_per_domain": {d: v["K1"] for d, v in bf16_full["per_domain"].items()},
        "bf16_backbone_mean_bpb": bf16_bb["mean_3dom"]["K1"],
        "d4_pc_backbone_mean_bpb": d4_bb["mean_3dom"]["K1"],
        "d4_pc_backbone_per_domain": {d: v["K1"] for d, v in d4_bb["per_domain"].items()},
        "d4_packed_mb": round(float(d4_stats.get("packed_mb", 0.0)), 3),
    }


# =============================================================================
# 5. Arm Training (`2,000` Steps, Two-Pass `SC-049` + `30%` Prose Replay + SWA)
# =============================================================================

def train_and_eval_arm_v2(
    arm_id: str,
    use_bspan: bool,
    base_state: Dict[str, torch.Tensor],
    Q_by_param: Dict[str, torch.Tensor],
    train_enc: List[Tuple[List[int], List[int], List[int]]],
    tr_ids: np.ndarray,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    ds: Dict[str, List[Dict[str, Any]]],
    vocab_strings: List[str],
    tok: CleanRoomTokenizerAdapter,
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    steps: int = 2000,
    batch_size: int = 16,
    prose_replay_frac: float = 0.30,
    prose_seq_len: int = 128,
    sym_drop_p: float = 0.50,
    eval_n: int = 120,
    rename_n: int = 64,
    seed: int = 3720,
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

    if use_bspan:
        mdl: nn.Module = O1SpanDetBinding(bb, vocab_strings=vocab_strings, d_u=128, n_slots=16, n_offs=4, code_seed=15371).to(device)
    else:
        mdl = bb
    n_p, _ = count_params(mdl)

    opt = V32HybridMuonAdamW(mdl, base_lr=0.005 if use_bspan else 0.004, muon_lr=0.015, wd=0.015)
    opt.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt.muon_params]
    swa = SWAAccumulator()

    # Length-bucketed sampling for tool rows
    sorted_idx = np.argsort([len(x[0]) for x in train_enc])
    buckets = np.array_split(sorted_idx, 4)
    max_prose_s = len(tr_ids) - prose_seq_len - 1

    t0 = time.perf_counter()
    tot_toks = 0
    tool_losses: List[float] = []
    prose_losses: List[float] = []
    n_prose_steps = 0

    print(
        f"\n--- [{arm_id}] params={n_p/1e6:.3f}M | B_span_v2={use_bspan} | sym_drop_p={sym_drop_p if use_bspan else 0.0} | "
        f"SC-049={len(Q_by_param)}L | prose_replay={int(round(prose_replay_frac*100))}% (T={prose_seq_len}) | steps={steps} ---",
        flush=True,
    )
    mdl.train()
    for step in range(1, steps + 1):
        opt.set_lr_factor(wsd_lr_factor(step - 1, steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
        # Deterministic interleaved 30% prose replay (3 out of every 10 steps: steps 3, 6, 9, ...)
        is_prose = ((step % 10) in (3, 6, 9)) and (prose_replay_frac > 0.0)

        opt.zero_grad(set_to_none=True)
        if is_prose:
            n_prose_steps += 1
            starts = rng.integers(0, max_prose_s, size=batch_size)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + prose_seq_len].astype(np.int64) for s in starts])).to(device)
            yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + prose_seq_len + 1].astype(np.int64) for s in starts])).to(device)
            tot_toks += batch_size * prose_seq_len
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_bspan:
                    # Full-write prose replay teaches write_proj & read_proj to stay quiet on natural prose!
                    out = mdl(xb, K_top=1, allow_write_mask=None)
                    ce = F.cross_entropy(out["logits"].reshape(-1, 8192), yb.reshape(-1))
                    loss = ce + 0.08 * out["write_sparse_pen"]
                else:
                    out = mdl(xb, K_top=1)
                    ce = F.cross_entropy(out["logits"].float().reshape(-1, 8192), yb.reshape(-1))
                    loss = ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            # Keep strict SC-049 invariance post-step
            project_bb_deltas_sc049(bb, base_weights, Q_by_param)
            clamp_m3ce_ext_sp(bb, max_ext_sp=1.0)
            prose_losses.append(float(ce.item()))
        else:
            bkt = buckets[int(rng.integers(0, len(buckets)))]
            idxs = bkt[rng.integers(0, len(bkt), size=batch_size)]
            b_seqs = [train_enc[int(i)][0] for i in idxs]
            b_msks = [train_enc[int(i)][1] for i in idxs]
            b_syms = [train_enc[int(i)][2] for i in idxs]
            Lmax = max(len(s) for s in b_seqs)

            xb = torch.zeros((batch_size, Lmax - 1), dtype=torch.long, device=device)
            yb = torch.full((batch_size, Lmax - 1), -100, dtype=torch.long, device=device)
            aw_in = torch.zeros((batch_size, Lmax - 1), dtype=torch.float32, device=device)
            sdrop_in = torch.zeros((batch_size, Lmax - 1), dtype=torch.float32, device=device)
            sdrop_tgt = torch.zeros((batch_size, Lmax - 1), dtype=torch.float32, device=device)

            for bi, (seq, msk, sym_m) in enumerate(zip(b_seqs, b_msks, b_syms)):
                L = len(seq) - 1
                xb[bi, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
                tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
                am = torch.tensor(msk[1:], dtype=torch.bool, device=device)
                yb[bi, :L] = torch.where(am, tgt, torch.full_like(tgt, -100))
                # v2 Write-Freeze: allow B_mat writes ONLY on prompt & <RES_SYMPY> (`msk[:-1] == 0`), freeze on sol!
                aw_in[bi, :L] = 1.0 - torch.tensor(msk[:-1], dtype=torch.float32, device=device)
                if use_bspan and sym_drop_p > 0.0 and float(rng.random()) < sym_drop_p:
                    sdrop_in[bi, :L] = torch.tensor(sym_m[:-1], dtype=torch.float32, device=device)
                    sdrop_tgt[bi, :L] = torch.tensor(sym_m[1:], dtype=torch.float32, device=device) * am.float()
                tot_toks += L

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_bspan:
                    out = mdl(xb, K_top=1, sym_drop_mask=sdrop_in, sym_tgt_drop_mask=sdrop_tgt, allow_write_mask=aw_in)
                    ce = F.cross_entropy(out["logits"].reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                    loss = ce + 0.50 * out["base_var_pen"] + 0.02 * out["orth_pen"] + 0.08 * out["write_sparse_pen"]
                else:
                    out = mdl(xb, K_top=1)
                    ce = F.cross_entropy(out["logits"].float().reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                    loss = ce
            loss.backward()
            # Project ONLY M3c-E backbone linear grads into prose nullspace (O1SpanDetBinding 15K params stay free!)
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
            extra_s = ""
            if use_bspan and not is_prose:
                extra_s = f" pen={float(out['base_var_pen']):.4f} sp={float(out['write_sparse_pen']):.3f} cg={out['copy_gate_mean']:.2f}"
            print(
                f"    [{arm_id:24s} step {step:4d}/{steps}] tool_ce={t_ce:.4f} prose_ce={p_ce:.4f}{extra_s} "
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
            "sc049_max_drift": sc049_max_drift,
        }
        for cp in save_ckpt_paths:
            os.makedirs(os.path.dirname(os.path.abspath(cp)), exist_ok=True)
            torch.save(payload, cp)
            print(f"  [Saved untracked checkpoint -> {cp}]", flush=True)

    # Full unmodified Exp 35 eval + WikiR6 + 3-Domain BF16 & Dual-D4 PC retention!
    mdl.eval()
    t_ev = time.perf_counter()
    ev_id = evaluate_v2_split(mdl, ds["id_val"][:eval_n], tok, device, batch_size=32, track_ood_breakdowns=False)
    ev_ood_sym = evaluate_v2_split(mdl, ds["ood_symbols"][:eval_n], tok, device, batch_size=32, track_ood_breakdowns=True)
    ev_ood_cmb = evaluate_v2_split(mdl, ds["ood_combos"][:eval_n], tok, device, batch_size=32, track_ood_breakdowns=False)
    ev_rename = evaluate_renaming_v2(mdl, ds["ood_symbols"], tok, device, n_pairs=rename_n)
    wikir6_after = eval_wikir6_bpb(mdl, tok_pure, device, T_seq=256)
    dom3_after = eval_3domain_bf16_and_d4(mdl, use_bspan, val_sets, device)
    eval_wall = round(time.perf_counter() - t_ev, 1)

    bd = ev_ood_sym["breakdowns"]
    tm_o = ev_ood_sym["tool_metrics"]
    tm_c = ev_ood_cmb["tool_metrics"]
    print(
        f"  ==> [{arm_id}] ID={ev_id['sympy_acc']:.1f}% (DC={ev_id['direct_commit_e2e_acc']:.1f}%) | "
        f"OOD-Sym={ev_ood_sym['sympy_acc']:.1f}% (DC={ev_ood_sym['direct_commit_e2e_acc']:.1f}%, "
        f"1t={bd['1tok']['sympy_acc']:.1f}%, mt={bd['multitok']['sympy_acc']:.1f}%, nz={bd['non_zero']['sympy_acc']:.1f}%, "
        f"ArgBind={tm_o['arg_bind_exact_pct']:.1f}%, Exec={tm_o['sandbox_exec_ok_pct']:.1f}%) | "
        f"OOD-Combos={ev_ood_cmb['sympy_acc']:.1f}% (DC={ev_ood_cmb['direct_commit_e2e_acc']:.1f}%, "
        f"EC={ev_ood_cmb['by_family_pct'].get('energy_conserv', 0.0):.1f}%, ArgBind={tm_c['arg_bind_exact_pct']:.1f}%) | "
        f"Rename={ev_rename['equivariant_f_pi_eq_pi_f_pct']:.1f}% (DC={ev_rename['direct_commit_equivariant_pct']:.1f}%) | "
        f"WikiR6={wikir6_after:.4f} | 3Dom BF16={dom3_after['bf16_full_mean_bpb']:.4f} D4={dom3_after['d4_pc_backbone_mean_bpb']:.4f} | "
        f"SC049_drift={sc049_max_drift:.2e} (eval {eval_wall}s)",
        flush=True,
    )

    del mdl, bb, opt, base_weights
    torch.cuda.empty_cache()

    return {
        "arm_id": arm_id,
        "use_bspan_det_v2": use_bspan,
        "params": int(n_p),
        "readout_tied": True,
        "binding_state_bytes": 32768 if use_bspan else 0,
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
        "id_val": ev_id,
        "ood_symbols": ev_ood_sym,
        "ood_combos": ev_ood_cmb,
        "renaming_consistency_64pairs": ev_rename,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, default="")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--prose-replay-frac", type=float, default=0.30)
    ap.add_argument("--prose-seq-len", type=int, default=128)
    ap.add_argument("--sym-drop-p", type=float, default=0.50)
    ap.add_argument("--sc049-energy", type=float, default=0.85)
    ap.add_argument("--sc049-max-rank-frac", type=float, default=0.25)
    ap.add_argument("--eval-n", type=int, default=120)
    ap.add_argument("--rename-n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=3720)
    ap.add_argument("--dry-check", action="store_true", help="Run zero-leakage, BPE-parity, CAS, and SC-049 extraction self-check only")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round15_1_local"))
    args = ap.parse_args()

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.perf_counter()

    # 1. Resolve M3c-E seed-42 warm-start checkpoint
    ckpt_candidates = [
        args.base_ckpt,
        os.path.join(args.out_dir, "m3ce_base_s42.pt"),
        "/tmp/m3ce_base_s42.pt",
    ]
    ckpt_path = next((p for p in ckpt_candidates if p and os.path.exists(p)), "")
    assert ckpt_path, f"Missing M3c-E seed-42 base checkpoint! Checked: {ckpt_candidates}"
    base_payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base_state = base_payload["state_dict"]
    print(f"=== Exp 37B-v2: 4-Fix B_span_det_v2 + <CALL_SYMPY> + Two-Pass SC-049 | Warm-start: {ckpt_path} ===", flush=True)

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = CleanRoomTokenizerAdapter(tok_path)
    tok_pure = PureByteLevelBPE(tok_path)
    vocab_strings = [tok.decode_ids([i]) for i in range(8192)]
    is_id_l, has_sp_l = build_vocab_id_and_space_flags(vocab_strings)

    # 2. Persistent ext4 cache dir (survives WSL2 idle restarts; NEVER inside git repo!)
    cache_root = os.path.expanduser("~/spinor_cache")
    os.makedirs(cache_root, exist_ok=True)
    ds = load_or_build_exp35_cached(os.path.join(cache_root, "exp35_dataset_4000.json"))
    mm_id, tot_id = verify_bpe_call_parity(ds["id_val"], tok, vocab_strings, is_id_l, has_sp_l)
    mm_oo, tot_oo = verify_bpe_call_parity(ds["ood_symbols"], tok, vocab_strings, is_id_l, has_sp_l)
    mm_cm, tot_cm = verify_bpe_call_parity(ds["ood_combos"], tok, vocab_strings, is_id_l, has_sp_l)
    print(
        f"  [BPE Audit] prompt-vs-<CALL_SYMPY> subword mismatches (space_after_open_paren): "
        f"id_val={mm_id}/{tot_id}, ood_symbols={mm_oo}/{tot_oo}, ood_combos={mm_cm}/{tot_cm}",
        flush=True,
    )
    assert mm_oo == 0, f"Expected 0 BPE subword mismatches on ood_symbols, got {mm_oo}/{tot_oo}"

    # 3. Build (or load cached) 8,000 v2 training rows (37.5% std + 37.5% lenrand + 25% general expr-copy) with 0% leakage!
    v2_cache = os.path.join(cache_root, f"exp37b_v2_train_rows_s{args.seed}.json")
    if os.path.exists(v2_cache):
        with open(v2_cache, "r", encoding="utf-8") as f:
            cached_obj = json.load(f)
        v2_rows, data_audit = cached_obj["rows"], cached_obj["audit"]
    else:
        v2_rows, data_audit = build_v2_training_rows(ds, tok, is_id_l, seed=args.seed)
        with open(v2_cache, "w", encoding="utf-8") as f:
            json.dump({"rows": v2_rows, "audit": data_audit}, f)
    print(
        f"  [Data Audit] rows={data_audit['total_train_rows']} (std={data_audit['n_std']}, "
        f"lenrand={data_audit['n_lenrand']}, gencopy={data_audit['n_gencopy']}) | "
        f"OOD_sym_ov={data_audit['ood_symbol_overlap']} | eval_prompt_ov={data_audit['eval_prompt_overlap']} | "
        f"combo_ans_ov={data_audit['gencopy_ood_combos_nonzero_ans_overlap']} | aug_CAS={data_audit['aug_cas_exact_check']}",
        flush=True,
    )

    # 4. Load multi-domain corpus (Wiki + Python + Math) for SC-049 extraction, 30% replay, & 3-domain retention!
    cache_dir = os.path.join(cache_root, "spinor_r15_v4_multidomain")
    meta = build_or_load_local_multidomain_corpus(cache_dir, tok_path, seed=14599)
    tr_ids = np.memmap(os.path.join(cache_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    val_wiki = np.memmap(os.path.join(cache_dir, "val_wiki_ids.bin"), dtype=np.uint16, mode="r")
    val_code = np.memmap(os.path.join(cache_dir, "val_code_ids.bin"), dtype=np.uint16, mode="r")
    val_math = np.memmap(os.path.join(cache_dir, "val_math_ids.bin"), dtype=np.uint16, mode="r")
    val_sets = {
        "wiki": (*_val_windows(val_wiki, device, n_win=16, T_v=256), float(meta["wiki"]["val_bpt"])),
        "code": (*_val_windows(val_code, device, n_win=16, T_v=256), float(meta["code"]["val_bpt"])),
        "math": (*_val_windows(val_math, device, n_win=16, T_v=256), float(meta["math"]["val_bpt"])),
    }

    # 5. Measure Pre-FT Baseline retention + Extract Label-Free Two-Pass SC-049 Subspaces on M3c-E!
    bb_base = build_m3ce_model(8192, algo_small=False).to(device)
    bb_base.load_state_dict(base_state, strict=True)
    bb_base.wy_mode = "wy_ieee"
    wikir6_before = eval_wikir6_bpb(bb_base, tok_pure, device, T_seq=256)
    dom3_before = eval_3domain_bf16_and_d4(bb_base, False, val_sets, device)
    Q_by_param, sc049_audit = build_sc049_subspaces_m3ce(
        bb_base, tr_ids, device, seed=4901,
        energy_thresh=args.sc049_energy, max_rank_frac=args.sc049_max_rank_frac,
        n_seqs=64, seq_len=256,
    )
    del bb_base
    torch.cuda.empty_cache()
    print(
        f"  [Baseline] Pre-FT M3c-E: WikiR6={wikir6_before:.4f} | 3-Dom BF16={dom3_before['bf16_backbone_mean_bpb']:.4f} | "
        f"Dual-D4 PC={dom3_before['d4_pc_backbone_mean_bpb']:.4f}",
        flush=True,
    )
    print(
        f"  [SC-049] Protected={sc049_audit['n_linear_layers_protected']} linears | "
        f"free_nullspace={sc049_audit['mean_free_nullspace_pct']:.1f}% | "
        f"captured_energy={sc049_audit['mean_captured_energy_pct']:.1f}% | "
        f"MGS2_orth_err={sc049_audit['mgs2_max_orth_err_f64']:.2e} ({sc049_audit['extract_wall_s']}s)",
        flush=True,
    )

    train_enc = encode_sympy_tool_rows_v2(v2_rows, tok_path, max_len=384)
    print(f"  Encoded v2 <CALL_SYMPY> train rows = {len(train_enc)} (mean_len={np.mean([len(x[0]) for x in train_enc]):.1f}, max_len={max(len(x[0]) for x in train_enc)})", flush=True)

    if args.dry_check:
        print("DRY CHECK PASSED 100%!", flush=True)
        return

    # 6. Run Arm A (`B_span_det_v2 + <CALL_SYMPY> + SC-049/30%`) & Arm B (`No B_span + <CALL_SYMPY> + SC-049/30%`)!
    arm_a_ckpts = [
        "/tmp/m3ce_bspan_v2_sympy_sc049_s42.pt",
        os.path.join(args.out_dir, "m3ce_bspan_v2_sympy_sc049_s42.pt"),
    ]
    arm_a = train_and_eval_arm_v2(
        "ArmA_M3cE_BspanV2_SymPy_SC049", use_bspan=True,
        base_state=base_state, Q_by_param=Q_by_param, train_enc=train_enc,
        tr_ids=tr_ids, val_sets=val_sets, ds=ds, vocab_strings=vocab_strings,
        tok=tok, tok_pure=tok_pure, device=device,
        steps=args.steps, batch_size=args.batch_size,
        prose_replay_frac=args.prose_replay_frac, prose_seq_len=args.prose_seq_len,
        sym_drop_p=args.sym_drop_p, eval_n=args.eval_n, rename_n=args.rename_n,
        seed=args.seed + 1, save_ckpt_paths=arm_a_ckpts,
    )
    arm_b = train_and_eval_arm_v2(
        "ArmB_M3cE_NoBspan_SymPy_SC049", use_bspan=False,
        base_state=base_state, Q_by_param=Q_by_param, train_enc=train_enc,
        tr_ids=tr_ids, val_sets=val_sets, ds=ds, vocab_strings=vocab_strings,
        tok=tok, tok_pure=tok_pure, device=device,
        steps=args.steps, batch_size=args.batch_size,
        prose_replay_frac=args.prose_replay_frac, prose_seq_len=args.prose_seq_len,
        sym_drop_p=0.0, eval_n=args.eval_n, rename_n=args.rename_n,
        seed=args.seed + 2, save_ckpt_paths=None,
    )

    # 7. Gate Check to Unlock Round 15.1c/d!
    a_combos = arm_a["ood_combos"]["sympy_acc"]
    a_combos_dc = arm_a["ood_combos"]["direct_commit_e2e_acc"]
    a_argbind = arm_a["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"]
    a_ood_e2e = arm_a["ood_symbols"]["sympy_acc"]
    a_ood_dc = arm_a["ood_symbols"]["direct_commit_e2e_acc"]
    a_wiki_drift = round(arm_a["wikir6_bpb_after"] - wikir6_before, 4)
    b_wiki_drift = round(arm_b["wikir6_bpb_after"] - wikir6_before, 4)

    gate_bars = {
        "ood_combos_ge_85": bool(a_combos >= 85.0),
        "ood_combos_opus_ge_90": bool(a_combos >= 90.0),
        "ood_sym_argbind_ge_85": bool(a_argbind >= 85.0),
        "ood_sym_argbind_opus_ge_95": bool(a_argbind >= 95.0),
        "ood_sym_e2e_ge_80": bool(a_ood_e2e >= 80.0),
        "wikir6_drift_le_005": bool(a_wiki_drift <= 0.05),
        "wikir6_drift_ideal_le_002": bool(a_wiki_drift <= 0.02),
    }
    unlock_core = (
        gate_bars["ood_combos_ge_85"]
        and gate_bars["ood_sym_argbind_ge_85"]
        and gate_bars["ood_sym_e2e_ge_80"]
        and gate_bars["wikir6_drift_le_005"]
    )
    unlock_dc = (
        (a_combos_dc >= 85.0)
        and gate_bars["ood_sym_argbind_ge_85"]
        and (a_ood_dc >= 80.0)
        and gate_bars["wikir6_drift_le_005"]
    )
    if unlock_core:
        verdict = "PASS_UNLOCK_ROUND15_1CD"
    elif unlock_dc:
        verdict = "PASS_DIRECT_COMMIT_ONLY (Sandbox exact >=85/80%, check <RES_SYMPY>-><FINAL> neural copy)"
    else:
        verdict = "PARTIAL_OR_HOLD (inspect failure traces before Round 15.1c/d)"

    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)

    print("\n================ EXP 37B-V2 CAUSAL SUMMARY ================", flush=True)
    for a in (arm_a, arm_b):
        bd = a["ood_symbols"]["breakdowns"]
        tm_o = a["ood_symbols"]["tool_metrics"]
        tm_c = a["ood_combos"]["tool_metrics"]
        wd = a["wikir6_bpb_after"] - wikir6_before
        print(
            f"  {a['arm_id']:30s} | ID={a['id_val']['sympy_acc']:5.1f}% (DC={a['id_val']['direct_commit_e2e_acc']:5.1f}%) | "
            f"OOD-Sym={a['ood_symbols']['sympy_acc']:5.1f}% (DC={a['ood_symbols']['direct_commit_e2e_acc']:5.1f}%, "
            f"1t={bd['1tok']['sympy_acc']:5.1f}%, mt={bd['multitok']['sympy_acc']:5.1f}%, nz={bd['non_zero']['sympy_acc']:5.1f}%, "
            f"ArgBind={tm_o['arg_bind_exact_pct']:5.1f}%) | "
            f"Combos={a['ood_combos']['sympy_acc']:5.1f}% (DC={a['ood_combos']['direct_commit_e2e_acc']:5.1f}%, "
            f"EC={a['ood_combos']['by_family_pct'].get('energy_conserv', 0.0):5.1f}%) | "
            f"Rename={a['renaming_consistency_64pairs']['equivariant_f_pi_eq_pi_f_pct']:5.1f}% | "
            f"WikiR6={wikir6_before:.4f}->{a['wikir6_bpb_after']:.4f} ({wd:+.4f})",
            flush=True,
        )
    print(f"  Gate Bars: {gate_bars} -> {verdict}", flush=True)

    summary = {
        "experiment": "round15_1b_v2_exp37b_v2_bspan_sympy_sc049",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "base_ckpt_used": os.path.basename(ckpt_path),
        "bpe_call_parity_audit": {
            "id_val_mismatches": f"{mm_id}/{tot_id}",
            "ood_symbols_mismatches": f"{mm_oo}/{tot_oo}",
            "ood_combos_mismatches": f"{mm_cm}/{tot_cm}",
        },
        "data_audit": data_audit,
        "sc049_audit": sc049_audit,
        "retention_baseline": {
            "wikir6_bpb_before": wikir6_before,
            **dom3_before,
        },
        "arms": {
            "arm_a_bspan_v2_sympy_sc049": arm_a,
            "arm_b_no_bspan_sympy_sc049": arm_b,
        },
        "causal_deltas": {
            "arm_a_minus_arm_b_ood_sym_e2e_pts": round(arm_a["ood_symbols"]["sympy_acc"] - arm_b["ood_symbols"]["sympy_acc"], 1),
            "arm_a_minus_arm_b_ood_sym_dc_pts": round(arm_a["ood_symbols"]["direct_commit_e2e_acc"] - arm_b["ood_symbols"]["direct_commit_e2e_acc"], 1),
            "arm_a_minus_arm_b_ood_sym_argbind_pts": round(
                arm_a["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"] - arm_b["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"], 1
            ),
            "arm_a_minus_arm_b_ood_sym_multitok_pts": round(
                arm_a["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"] - arm_b["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"], 1
            ),
            "arm_a_minus_arm_b_ood_combos_pts": round(arm_a["ood_combos"]["sympy_acc"] - arm_b["ood_combos"]["sympy_acc"], 1),
            "arm_a_wikir6_drift": a_wiki_drift,
            "arm_b_wikir6_drift": b_wiki_drift,
        },
        "gate_bars": gate_bars,
        "verdict": verdict,
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp37b_v2_bspan_sympy_sc049.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_1_v4_lock_and_sympy_cas",
        experiment="round15_1b_v2_exp37b_v2_bspan_sympy_sc049",
        env="local_pc_rtx4060_sm89_8m_bspan_v2_sympy_sc049",
        model="M3c-E_O1SpanDetBindingV2_32KB_SymPyCAS_SC049",
        seed=args.seed,
        params_neural=arm_a["params"],
        train_seq_len=384,
        K_train=1,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=arm_a["train_tok_s"],
        peak_vram_mb=peak_vram,
        metrics={
            "wikir6_bpb_before": wikir6_before,
            "dom3_bf16_before": dom3_before["bf16_backbone_mean_bpb"],
            "dom3_d4_before": dom3_before["d4_pc_backbone_mean_bpb"],
            "arm_a_id_val_acc": arm_a["id_val"]["sympy_acc"],
            "arm_a_id_val_dc_acc": arm_a["id_val"]["direct_commit_e2e_acc"],
            "arm_a_ood_sym_acc": arm_a["ood_symbols"]["sympy_acc"],
            "arm_a_ood_sym_dc_acc": arm_a["ood_symbols"]["direct_commit_e2e_acc"],
            "arm_a_ood_sym_1tok_acc": arm_a["ood_symbols"]["breakdowns"]["1tok"]["sympy_acc"],
            "arm_a_ood_sym_multitok_acc": arm_a["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"],
            "arm_a_ood_sym_nonzero_acc": arm_a["ood_symbols"]["breakdowns"]["non_zero"]["sympy_acc"],
            "arm_a_ood_sym_argbind_pct": arm_a["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"],
            "arm_a_ood_sym_exec_ok_pct": arm_a["ood_symbols"]["tool_metrics"]["sandbox_exec_ok_pct"],
            "arm_a_ood_combos_acc": arm_a["ood_combos"]["sympy_acc"],
            "arm_a_ood_combos_dc_acc": arm_a["ood_combos"]["direct_commit_e2e_acc"],
            "arm_a_ood_combos_ec_acc": arm_a["ood_combos"]["by_family_pct"].get("energy_conserv", 0.0),
            "arm_a_rename_equiv_pct": arm_a["renaming_consistency_64pairs"]["equivariant_f_pi_eq_pi_f_pct"],
            "arm_a_rename_dc_equiv_pct": arm_a["renaming_consistency_64pairs"]["direct_commit_equivariant_pct"],
            "arm_a_wikir6_after": arm_a["wikir6_bpb_after"],
            "arm_a_wikir6_drift": a_wiki_drift,
            "arm_a_dom3_bf16_after": arm_a["domain3_after"]["bf16_full_mean_bpb"],
            "arm_a_dom3_d4_after": arm_a["domain3_after"]["d4_pc_backbone_mean_bpb"],
            "arm_a_sc049_max_drift": arm_a["sc049_max_drift"],
            "arm_b_id_val_acc": arm_b["id_val"]["sympy_acc"],
            "arm_b_id_val_dc_acc": arm_b["id_val"]["direct_commit_e2e_acc"],
            "arm_b_ood_sym_acc": arm_b["ood_symbols"]["sympy_acc"],
            "arm_b_ood_sym_dc_acc": arm_b["ood_symbols"]["direct_commit_e2e_acc"],
            "arm_b_ood_sym_multitok_acc": arm_b["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"],
            "arm_b_ood_sym_argbind_pct": arm_b["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"],
            "arm_b_ood_combos_acc": arm_b["ood_combos"]["sympy_acc"],
            "arm_b_ood_combos_dc_acc": arm_b["ood_combos"]["direct_commit_e2e_acc"],
            "arm_b_ood_combos_ec_acc": arm_b["ood_combos"]["by_family_pct"].get("energy_conserv", 0.0),
            "arm_b_rename_equiv_pct": arm_b["renaming_consistency_64pairs"]["equivariant_f_pi_eq_pi_f_pct"],
            "arm_b_wikir6_after": arm_b["wikir6_bpb_after"],
            "arm_b_wikir6_drift": b_wiki_drift,
            "arm_b_dom3_bf16_after": arm_b["domain3_after"]["bf16_full_mean_bpb"],
            "arm_b_dom3_d4_after": arm_b["domain3_after"]["d4_pc_backbone_mean_bpb"],
        },
        physics_audit={
            "binding_state_bytes": 32768,
            "readout_tied": True,
            "zero_sigma_mask_at_inference": True,
            "ood_symbols_bpe_mismatches": f"{mm_oo}/{tot_oo}",
            "ood_symbol_overlap": data_audit["ood_symbol_overlap"],
            "eval_prompt_overlap": data_audit["eval_prompt_overlap"],
            "gencopy_ood_combos_ans_overlap": data_audit["gencopy_ood_combos_nonzero_ans_overlap"],
            "sc049_free_nullspace_pct": sc049_audit["mean_free_nullspace_pct"],
            "sc049_mgs2_orth_err_f64": sc049_audit["mgs2_max_orth_err_f64"],
            "verdict": verdict,
        },
        extra={"summary_json": "results/gpu/round15_1_local/exp37b_v2_bspan_sympy_sc049.json"},
    )
    rp = os.path.join(args.out_dir, "exp37b_v2_bspan_sympy_sc049.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Exp 37B-v2 receipt invalid: {errs}"
    print(f"\n=== [Exp 37B-v2 DONE in {wall_s}s] Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
