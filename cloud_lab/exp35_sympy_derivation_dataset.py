"""
Exp 35 — SymPy-Verified Synthetic Physics Derivation Dataset & Symbolic Equivalence Grader
==========================================================================================
Clean, brutally honest test of **Data/Format vs 48M Capacity/Architecture** before Round 15 (`48M -> 150M`):

Covers 4 core physics derivation families, every single step & final expression generated AND formally verified
by SymPy at build time, with strict zero-leakage splits:
  1. `work_energy`   : Work integral W = integral F(x) dx from x=0 to X (or kinematic work W = integral m v dv)
  2. `euler_lagrange`: Equation of motion d/dt(dL/dv) - dL/dx = 0 from L = (1/2) m v^2 - V(x)
  3. `energy_conserv`: Solve (1/2) m v^2 + V(r) = E_0 for speed v = sqrt(...)
  4. `cross_llg`     : Vector dot-product identities s . (c1*(s x H) + c2*(s x (s x H)) + c3*s)
                       (BOTH pure orthogonal LLG == 0 AND non-zero parallel c3*S2 anti-shortcut traps!)

Strict Evaluation Splits (0% prompt leakage, programmatically asserted):
  - `id_val`      : In-distribution held-out setups (same symbol pool & potential families, unseen instances)
  - `ood_symbols` : Strictly DISJOINT variable & parameter names NEVER seen in training!
  - `ood_combos`  : Strictly UNSEEN potential forms / higher powers / 2-term combinations (e.g., Duffing
                    anharmonic oscillator V(q) = a*q**2 + b*q**4, cubic+quartic forces, two-potential escape,
                    3-term mixed LLG + parallel damping identities) NEVER seen in training!

Grader: Pure SymPy symbolic equivalence (`simplify(parse(pred) - parse(gt)) == 0`), accepting any algebraically
equivalent form (e.g. `m*v**2/2`, `(1/2)*m*v**2`, `0.5*m*v**2`) with zero brittle string bias!
"""

from __future__ import annotations
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sympy as sp


# Strictly disjoint symbol pools across ALL 4 families (Train vs Held-Out OOD-Symbols!)
TRAIN_COORD = ["x", "q", "r", "z"]
OOD_COORD = ["y", "u", "w", "xi"]

TRAIN_MASS = ["m", "M"]
OOD_MASS = ["mu", "m0"]

TRAIN_VEL = ["v", "xdot", "qdot"]
OOD_VEL = ["u_v", "ydot", "wdot"]

TRAIN_ACC = ["a", "xdd", "qdd"]
OOD_ACC = ["acc", "ydd", "wdd"]

TRAIN_COEFF = ["k", "c", "g", "A", "B", "G", "alpha", "beta"]
OOD_COEFF = ["kap", "lam", "gam", "D", "K0", "Q", "eta", "zeta"]

TRAIN_VECS = [("s", "H"), ("n", "B"), ("p", "F"), ("e", "C")]
OOD_VECS = [("u_vec", "J"), ("w_vec", "K"), ("psi", "W"), ("phi", "D")]


def _fmt(expr: sp.Expr) -> str:
    return str(sp.simplify(expr))


def _pick_int(rng: np.random.Generator, lo: int = 1, hi: int = 6) -> int:
    return int(rng.integers(lo, hi + 1))


# -----------------------------------------------------------------------------
# Family 1: Work-Energy Theorem (W = integral_0^X F(x) dx)
# -----------------------------------------------------------------------------
def _gen_work_energy(rng: np.random.Generator, mode: str) -> Dict[str, Any]:
    if mode == "ood_symbols":
        x_name = str(rng.choice(OOD_COORD))
        c1_name, c2_name = rng.choice(OOD_COEFF, size=2, replace=False)
        lim_name = str(rng.choice(["L0", "X0", "R0"]))
    else:
        x_name = str(rng.choice(TRAIN_COORD))
        c1_name, c2_name = rng.choice(TRAIN_COEFF, size=2, replace=False)
        lim_name = str(rng.choice(["X", "L", "d"]))

    x, c1, c2, lim = sp.symbols(f"{x_name} {c1_name} {c2_name} {lim_name}", positive=True, real=True)
    n1 = _pick_int(rng, 1, 5)
    n2 = _pick_int(rng, 1, 4)

    if mode == "ood_combos":
        # Strictly unseen in train: 2-term combined polynomial force OR x**4 power!
        kind = int(rng.integers(0, 3))
        if kind == 0:
            F_expr = n1 * c1 * x + n2 * c2 * x**2
            step1 = f"W = integral_0^{lim_name} ({_fmt(F_expr)}) d{x_name}"
            step2 = f"Integrate term-by-term: [{_fmt(sp.integrate(F_expr, x))}]_0^{lim_name}"
        elif kind == 1:
            F_expr = n1 * c1 * x**2 + n2 * c2 * x**3
            step1 = f"W = integral_0^{lim_name} ({_fmt(F_expr)}) d{x_name}"
            step2 = f"Integrate term-by-term: [{_fmt(sp.integrate(F_expr, x))}]_0^{lim_name}"
        else:
            F_expr = n1 * c1 * x**4
            step1 = f"W = integral_0^{lim_name} ({_fmt(F_expr)}) d{x_name}"
            step2 = f"Power rule: [{_fmt(sp.integrate(F_expr, x))}]_0^{lim_name}"
    else:
        # Train / ID / OOD-symbols: single-term power 0, 1, 2, 3 OR constant+linear
        kind = int(rng.integers(0, 5))
        if kind == 0:
            F_expr = n1 * c1
        elif kind == 1:
            F_expr = n1 * c1 * x
        elif kind == 2:
            F_expr = n1 * c1 * x**2
        elif kind == 3:
            F_expr = n1 * c1 * x**3
        else:
            F_expr = n1 * c1 + n2 * c2 * x
        step1 = f"W = integral_0^{lim_name} ({_fmt(F_expr)}) d{x_name}"
        step2 = f"Antiderivative: [{_fmt(sp.integrate(F_expr, x))}]_0^{lim_name}"

    W_ans = sp.simplify(sp.integrate(F_expr, (x, 0, lim)))
    # SymPy self-verification: dW/d(lim) must equal F(lim)!
    assert sp.simplify(sp.diff(W_ans, lim) - F_expr.subs(x, lim)) == 0

    prompt = (
        f"<DERIVE> Family: work_energy. Given force F({x_name}) = {_fmt(F_expr)}, "
        f"derive the work W done from {x_name} = 0 to {x_name} = {lim_name}. </DERIVE>"
    )
    ans_str = _fmt(W_ans)
    solution = f"<STEP> {step1} </STEP><STEP> {step2} </STEP><FINAL> {ans_str} </FINAL><END>"
    return {
        "family": "work_energy",
        "split_mode": mode,
        "prompt": prompt,
        "solution": solution,
        "final_expr": ans_str,
        "symbols": [x_name, c1_name, c2_name, lim_name],
    }


# -----------------------------------------------------------------------------
# Family 2: Euler-Lagrange Equation (d/dt(dL/dv) - dL/dq = 0 -> LHS expression)
# -----------------------------------------------------------------------------
def _gen_euler_lagrange(rng: np.random.Generator, mode: str) -> Dict[str, Any]:
    if mode == "ood_symbols":
        q_name, v_name, a_name = [("y", "ydot", "ydd"), ("w", "wdot", "wdd"), ("u", "u_v", "acc")][int(rng.integers(0, 3))]
        m_name = str(rng.choice(OOD_MASS))
        c1_name, c2_name = rng.choice(OOD_COEFF, size=2, replace=False)
    else:
        q_name, v_name, a_name = [("x", "xdot", "xdd"), ("q", "qdot", "qdd"), ("r", "v", "a"), ("z", "v", "a")][int(rng.integers(0, 4))]
        m_name = str(rng.choice(TRAIN_MASS))
        c1_name, c2_name = rng.choice(TRAIN_COEFF, size=2, replace=False)

    q, m, v, a, c1, c2 = sp.symbols(f"{q_name} {m_name} {v_name} {a_name} {c1_name} {c2_name}", positive=True, real=True)
    n1 = _pick_int(rng, 1, 5)
    n2 = _pick_int(rng, 1, 4)
    kin_scale = int(rng.choice([1, 2]))  # (1/2)*m*v^2 or m*v^2
    T_expr = sp.Rational(kin_scale, 2) * m * v**2

    if mode == "ood_combos":
        # Strictly unseen in train: Duffing anharmonic (a q^2 + b q^4), cubic+quartic, OR gravity+spring!
        kind = int(rng.integers(0, 3))
        if kind == 0:
            V_expr = sp.Rational(n1, 2) * c1 * q**2 + sp.Rational(n2, 4) * c2 * q**4
        elif kind == 1:
            V_expr = n1 * c1 * q + sp.Rational(n2, 3) * c2 * q**3
        else:
            V_expr = sp.Rational(n1, 2) * c1 * q**2 - n2 * c2 / q
    else:
        # Train / ID / OOD-symbols: pure linear, pure harmonic, pure cubic, pure inverse-r, or shifted linear+harmonic
        kind = int(rng.integers(0, 5))
        if kind == 0:
            V_expr = sp.Rational(n1, 2) * c1 * q**2
        elif kind == 1:
            V_expr = n1 * c1 * q
        elif kind == 2:
            V_expr = sp.Rational(n1, 3) * c1 * q**3
        elif kind == 3:
            V_expr = -n1 * c1 / q
        else:
            V_expr = sp.Rational(n1, 2) * c1 * q**2 + n2 * c2 * q

    L_expr = T_expr - V_expr
    dL_dv = sp.simplify(sp.diff(L_expr, v))
    ddt_dL_dv = sp.simplify(sp.diff(dL_dv, v) * a)
    dL_dq = sp.simplify(sp.diff(L_expr, q))
    el_lhs = sp.simplify(ddt_dL_dv - dL_dq)

    # SymPy formal verification using explicit Function q(t)
    t = sp.Symbol("t", real=True)
    qt = sp.Function("qt")(t)
    Lt = L_expr.subs({v: sp.diff(qt, t), q: qt})
    el_check = sp.simplify(sp.diff(sp.diff(Lt, sp.diff(qt, t)), t) - sp.diff(Lt, qt))
    el_check_sub = sp.simplify(el_check.subs({sp.diff(qt, t, 2): a, sp.diff(qt, t): v, qt: q}))
    assert sp.simplify(el_lhs - el_check_sub) == 0

    prompt = (
        f"<DERIVE> Family: euler_lagrange. Given Lagrangian L = {_fmt(L_expr)} with coordinate {q_name}, "
        f"velocity {v_name}, and acceleration {a_name}, derive the Euler-Lagrange LHS d/dt(dL/d{v_name}) - dL/d{q_name}. </DERIVE>"
    )
    ans_str = _fmt(el_lhs)
    solution = (
        f"<STEP> dL/d{v_name} = {_fmt(dL_dv)}, so d/dt(dL/d{v_name}) = {_fmt(ddt_dL_dv)} </STEP>"
        f"<STEP> dL/d{q_name} = {_fmt(dL_dq)}, hence LHS = ({_fmt(ddt_dL_dv)}) - ({_fmt(dL_dq)}) </STEP>"
        f"<FINAL> {ans_str} </FINAL><END>"
    )
    return {
        "family": "euler_lagrange",
        "split_mode": mode,
        "prompt": prompt,
        "solution": solution,
        "final_expr": ans_str,
        "symbols": [q_name, m_name, v_name, a_name, c1_name, c2_name],
    }


# -----------------------------------------------------------------------------
# Family 3: Energy Conservation -> Solve for Speed v (v > 0)
# -----------------------------------------------------------------------------
def _gen_energy_conserv(rng: np.random.Generator, mode: str) -> Dict[str, Any]:
    if mode == "ood_symbols":
        m_name = str(rng.choice(OOD_MASS))
        v_name = str(rng.choice(["u_s", "w_s"]))
        r_name = str(rng.choice(["R0", "H0", "D0"]))
        c1_name, c2_name = rng.choice(OOD_COEFF, size=2, replace=False)
        E_name = str(rng.choice(["E0", "W0"]))
    else:
        m_name = str(rng.choice(TRAIN_MASS))
        v_name = str(rng.choice(["v", "v_e"]))
        r_name = str(rng.choice(["R", "h", "x"]))
        c1_name, c2_name = rng.choice(TRAIN_COEFF, size=2, replace=False)
        E_name = str(rng.choice(["E", "U0"]))

    m, v, r, c1, c2, E = sp.symbols(f"{m_name} {v_name} {r_name} {c1_name} {c2_name} {E_name}", positive=True, real=True)
    n1 = _pick_int(rng, 1, 5)
    n2 = _pick_int(rng, 1, 4)

    if mode == "ood_combos":
        # Unseen 2-potential or non-zero E0 + gravity/spring combinations!
        kind = int(rng.integers(0, 3))
        if kind == 0:
            # Non-zero E0 + gravitational escape: (1/2) m v^2 - n1*c1*m/r = E
            eq_lhs = sp.Rational(1, 2) * m * v**2 - n1 * c1 * m / r
            eq_rhs = E
        elif kind == 1:
            # Combined gravity + harmonic potential: (1/2) m v^2 = n1*c1*m*r + (1/2)*n2*c2*r^2
            eq_lhs = sp.Rational(1, 2) * m * v**2
            eq_rhs = n1 * c1 * m * r + sp.Rational(n2, 2) * c2 * r**2
        else:
            # Shifted kinetic with quartic potential: (1/2) m v^2 = n1*c1*r^4 / 2
            eq_lhs = sp.Rational(1, 2) * m * v**2
            eq_rhs = sp.Rational(n1, 2) * c1 * r**4
    else:
        kind = int(rng.integers(0, 4))
        if kind == 0:
            # Escape velocity: (1/2) m v^2 - n1*c1*m/r = 0
            eq_lhs = sp.Rational(1, 2) * m * v**2 - n1 * c1 * m / r
            eq_rhs = sp.Integer(0)
        elif kind == 1:
            # Free-fall height: (1/2) m v^2 - n1*c1*m*r = 0
            eq_lhs = sp.Rational(1, 2) * m * v**2 - n1 * c1 * m * r
            eq_rhs = sp.Integer(0)
        elif kind == 2:
            # Harmonic release: (1/2) m v^2 - (n1/2)*c1*r^2 = 0
            eq_lhs = sp.Rational(1, 2) * m * v**2 - sp.Rational(n1, 2) * c1 * r**2
            eq_rhs = sp.Integer(0)
        else:
            # Constant total energy E: (1/2) m v^2 = n1*E
            eq_lhs = sp.Rational(1, 2) * m * v**2
            eq_rhs = n1 * E

    v2_expr = sp.simplify(sp.solve(sp.Eq(eq_lhs, eq_rhs), v**2)[0])
    v_ans = sp.simplify(sp.sqrt(v2_expr))
    # SymPy formal check: substituting v = v_ans back satisfies eq_lhs - eq_rhs == 0!
    assert sp.simplify((eq_lhs - eq_rhs).subs(v, v_ans)) == 0

    prompt = (
        f"<DERIVE> Family: energy_conserv. From energy conservation {_fmt(eq_lhs)} = {_fmt(eq_rhs)}, "
        f"solve for the positive speed {v_name}. </DERIVE>"
    )
    ans_str = _fmt(v_ans)
    solution = (
        f"<STEP> Isolate {v_name}^2: {v_name}^2 = {_fmt(v2_expr)} </STEP>"
        f"<STEP> Take positive square root: {v_name} = sqrt({_fmt(v2_expr)}) </STEP>"
        f"<FINAL> {ans_str} </FINAL><END>"
    )
    return {
        "family": "energy_conserv",
        "split_mode": mode,
        "prompt": prompt,
        "solution": solution,
        "final_expr": ans_str,
        "symbols": [m_name, v_name, r_name, c1_name, c2_name, E_name],
    }


# -----------------------------------------------------------------------------
# Family 4: 3D Vector Cross-Product & LLG Identities (Anti-Shortcut: Zero AND Non-Zero!)
# -----------------------------------------------------------------------------
def _gen_cross_llg(rng: np.random.Generator, mode: str) -> Dict[str, Any]:
    if mode == "ood_symbols":
        s_name, h_name = OOD_VECS[int(rng.integers(0, len(OOD_VECS)))]
        c1_name, c2_name, c3_name = rng.choice(OOD_COEFF, size=3, replace=False)
    else:
        s_name, h_name = TRAIN_VECS[int(rng.integers(0, len(TRAIN_VECS)))]
        c1_name, c2_name, c3_name = rng.choice(TRAIN_COEFF, size=3, replace=False)

    c1, c2, c3, S2, sdotH = sp.symbols(f"{c1_name} {c2_name} {c3_name} S2 sdotH", real=True)
    n1, n2, n3 = _pick_int(rng, 1, 5), _pick_int(rng, 1, 5), _pick_int(rng, 1, 5)

    # Exact R^3 symbolic vectors to formally prove every identity!
    sx, sy, sz, hx, hy, hz = sp.symbols("sx sy sz hx hy hz", real=True)
    sv = sp.Matrix([sx, sy, sz])
    hv = sp.Matrix([hx, hy, hz])
    sxh = sv.cross(hv)
    sxsxh = sv.cross(sxh)

    if mode == "ood_combos":
        # Strictly unseen 3-term combinations (both LLG terms + parallel + Zeeman s.H term!)
        kind = int(rng.integers(0, 3))
        if kind == 0:
            # s . (-n1*c1*(s x H) - n2*c2*(s x (s x H)) + n3*c3*s) -> n3*c3*S2
            rhs_txt = f"-{n1}*{c1_name}*({s_name} x {h_name}) - {n2}*{c2_name}*({s_name} x ({s_name} x {h_name})) + {n3}*{c3_name}*{s_name}"
            vec_rhs = -n1 * c1 * sxh - n2 * c2 * sxsxh + n3 * c3 * sv
            ans_expr = n3 * c3 * S2
            step1 = f"Orthogonality cancels both cross-product terms: {s_name}.({s_name} x {h_name}) = 0 and {s_name}.({s_name} x ({s_name} x {h_name})) = 0"
            step2 = f"Remaining parallel term gives {n3}*{c3_name}*({s_name}.{s_name}) = {n3}*{c3_name}*S2"
        elif kind == 1:
            # s . (n1*c1*(s x H) + n2*c2*H - n3*c3*s) -> n2*c2*sdotH - n3*c3*S2
            rhs_txt = f"{n1}*{c1_name}*({s_name} x {h_name}) + {n2}*{c2_name}*{h_name} - {n3}*{c3_name}*{s_name}"
            vec_rhs = n1 * c1 * sxh + n2 * c2 * hv - n3 * c3 * sv
            ans_expr = n2 * c2 * sdotH - n3 * c3 * S2
            step1 = f"Cross-product term vanishes: {s_name}.({s_name} x {h_name}) = 0"
            step2 = f"Dot remaining terms: {n2}*{c2_name}*({s_name}.{h_name}) - {n3}*{c3_name}*({s_name}.{s_name}) = {n2}*{c2_name}*sdotH - {n3}*{c3_name}*S2"
        else:
            # Pure 3-term orthogonal combination -> 0! (Tests it doesn't blindly predict non-zero on 3 terms)
            rhs_txt = f"-{n1}*{c1_name}*({s_name} x {h_name}) - {n2}*{c2_name}*({s_name} x ({s_name} x {h_name})) + {n3}*{c3_name}*({h_name} x {s_name})"
            vec_rhs = -n1 * c1 * sxh - n2 * c2 * sxsxh + n3 * c3 * hv.cross(sv)
            ans_expr = sp.Integer(0)
            step1 = f"Every cross product with {s_name} is perpendicular to {s_name}"
            step2 = f"All three dot products vanish: 0 + 0 + 0 = 0"
    else:
        # Train / ID / OOD-symbols: 50% pure orthogonal (0), 50% single/double with parallel S2 or sdotH!
        kind = int(rng.integers(0, 4))
        if kind == 0:
            rhs_txt = f"-{n1}*{c1_name}*({s_name} x {h_name}) - {n2}*{c2_name}*({s_name} x ({s_name} x {h_name}))"
            vec_rhs = -n1 * c1 * sxh - n2 * c2 * sxsxh
            ans_expr = sp.Integer(0)
            step1 = f"Both ({s_name} x {h_name}) and ({s_name} x ({s_name} x {h_name})) are orthogonal to {s_name}"
            step2 = f"Therefore dot product is 0 - 0 = 0"
        elif kind == 1:
            rhs_txt = f"{n1}*{c1_name}*({h_name} x {s_name})"
            vec_rhs = n1 * c1 * hv.cross(sv)
            ans_expr = sp.Integer(0)
            step1 = f"({h_name} x {s_name}) is perpendicular to {s_name}"
            step2 = f"Dot product vanishes: 0"
        elif kind == 2:
            rhs_txt = f"-{n1}*{c1_name}*({s_name} x {h_name}) + {n2}*{c2_name}*{s_name}"
            vec_rhs = -n1 * c1 * sxh + n2 * c2 * sv
            ans_expr = n2 * c2 * S2
            step1 = f"Cross term vanishes: {s_name}.({s_name} x {h_name}) = 0"
            step2 = f"Parallel term gives {n2}*{c2_name}*({s_name}.{s_name}) = {n2}*{c2_name}*S2"
        else:
            rhs_txt = f"-{n1}*{c1_name}*({s_name} x ({s_name} x {h_name})) + {n2}*{c2_name}*{h_name}"
            vec_rhs = -n1 * c1 * sxsxh + n2 * c2 * hv
            ans_expr = n2 * c2 * sdotH
            step1 = f"Double cross term is orthogonal to {s_name}, giving 0"
            step2 = f"Remaining dot product is {n2}*{c2_name}*({s_name}.{h_name}) = {n2}*{c2_name}*sdotH"

    # Exact R^3 SymPy proof!
    dot_exact = sp.expand(sv.dot(vec_rhs))
    ans_exact = sp.expand(ans_expr.subs({S2: sv.dot(sv), sdotH: sv.dot(hv)}))
    assert sp.simplify(dot_exact - ans_exact) == 0

    prompt = (
        f"<DERIVE> Family: cross_llg. Given 3D vectors {s_name}, {h_name} (write S2 for |{s_name}|^2 and sdotH for {s_name}.{h_name}), "
        f"compute the dot product {s_name} . ({rhs_txt}). </DERIVE>"
    )
    ans_str = _fmt(ans_expr)
    solution = f"<STEP> {step1} </STEP><STEP> {step2} </STEP><FINAL> {ans_str} </FINAL><END>"
    return {
        "family": "cross_llg",
        "split_mode": mode,
        "prompt": prompt,
        "solution": solution,
        "final_expr": ans_str,
        "symbols": [s_name, h_name, c1_name, c2_name, c3_name, "S2", "sdotH"],
    }


_GENERATORS = {
    "work_energy": _gen_work_energy,
    "euler_lagrange": _gen_euler_lagrange,
    "energy_conserv": _gen_energy_conserv,
    "cross_llg": _gen_cross_llg,
}
FAMILIES = tuple(_GENERATORS.keys())


def build_exp35_dataset(
    n_train: int = 4000,
    n_id_val: int = 120,
    n_ood_sym: int = 120,
    n_ood_combo: int = 120,
    seed: int = 3500,
) -> Dict[str, List[Dict[str, Any]]]:
    """Generate 100%-SymPy-verified train + 3 strict disjoint eval splits with zero prompt leakage."""
    rng = np.random.default_rng(seed)
    seen_hashes = set()

    def _sample_unique(n: int, mode: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        tries = 0
        while len(rows) < n and tries < n * 20:
            tries += 1
            fam = FAMILIES[len(rows) % len(FAMILIES)]
            item = _GENERATORS[fam](rng, mode)
            h = hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest()[:16]
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            rows.append(item)
        assert len(rows) == n, f"Could only generate {len(rows)}/{n} unique items for {mode}"
        return rows

    # Sample test splits FIRST so training can NEVER collide with any held-out test prompt!
    ood_combo = _sample_unique(n_ood_combo, "ood_combos")
    ood_sym = _sample_unique(n_ood_sym, "ood_symbols")
    id_val = _sample_unique(n_id_val, "train")
    train = _sample_unique(n_train, "train")

    # Verify zero prompt leakage across splits
    tr_p = {r["prompt"] for r in train}
    for nm, sp_rows in [("id_val", id_val), ("ood_symbols", ood_sym), ("ood_combos", ood_combo)]:
        ov = tr_p.intersection({r["prompt"] for r in sp_rows})
        assert len(ov) == 0, f"Leakage in {nm}: {len(ov)}"

    return {"train": train, "id_val": id_val, "ood_symbols": ood_sym, "ood_combos": ood_combo}


def grade_derivation_sympy(raw_output: str, expected_expr: str, symbol_names: List[str]) -> Dict[str, Any]:
    """Grade model output by exact SymPy symbolic equivalence (`simplify(pred - gt) == 0`)."""
    m = re.search(r"<FINAL>\s*(.*?)\s*</FINAL>", raw_output, flags=re.DOTALL)
    if not m:
        return {"ok": False, "parsed": False, "pred_str": "", "reason": "no_final_tag"}
    pred_str = m.group(1).strip()
    if not pred_str:
        return {"ok": False, "parsed": False, "pred_str": "", "reason": "empty_final"}

    local_dict: Dict[str, Any] = {"sqrt": sp.sqrt, "Abs": sp.Abs}
    extra_syms = [
        "X", "L", "d", "L0", "X0", "R0", "R", "h", "H0", "D0", "E", "U0", "E0", "W0",
        "v_e", "u_s", "w_s", "S2", "sdotH", "u_vec", "w_vec", "psi", "phi", "J", "K", "W", "D", "C", "e", "s", "H", "n", "p", "F",
    ]
    for s in set(symbol_names + TRAIN_COORD + OOD_COORD + TRAIN_MASS + OOD_MASS + TRAIN_VEL + OOD_VEL + TRAIN_ACC + OOD_ACC + TRAIN_COEFF + OOD_COEFF + extra_syms):
        local_dict[s] = sp.Symbol(s, positive=True, real=True)

    try:
        # Normalize ^ -> ** just in case the model outputs caret exponentiation
        p_norm = pred_str.replace("^", "**")
        g_norm = expected_expr.replace("^", "**")
        p_sym = sp.sympify(p_norm, locals=local_dict)
        g_sym = sp.sympify(g_norm, locals=local_dict)
        diff = sp.simplify(sp.expand(p_sym - g_sym))
        ok = bool(diff == 0)
        if not ok:
            # Also check radical equivalence by squaring if both contain sqrt and are positive
            if p_sym.has(sp.sqrt) or g_sym.has(sp.sqrt):
                ok = bool(sp.simplify(sp.expand(p_sym**2 - g_sym**2)) == 0 and sp.simplify(p_sym + g_sym) != 0)
        return {"ok": ok, "parsed": True, "pred_str": pred_str, "reason": "exact_sympy" if ok else "wrong_math"}
    except Exception as exc:
        return {"ok": False, "parsed": False, "pred_str": pred_str, "reason": f"parse_err:{type(exc).__name__}"}


if __name__ == "__main__":
    ds = build_exp35_dataset(n_train=4000, n_id_val=120, n_ood_sym=120, n_ood_combo=120, seed=3500)
    print(f"Dataset generated & 100% SymPy-verified! Sizes: { {k: len(v) for k, v in ds.items()} }")
    # Self-test grader on all 3 eval splits (ground truth = 100%, corrupted +1 = 0%!)
    for split in ("id_val", "ood_symbols", "ood_combos"):
        gt_ok = sum(int(grade_derivation_sympy(r["solution"], r["final_expr"], r["symbols"])["ok"]) for r in ds[split])
        bad_ok = sum(int(grade_derivation_sympy(f"<FINAL> ({r['final_expr']}) + 1 </FINAL>", r["final_expr"], r["symbols"])["ok"]) for r in ds[split])
        print(f"  [{split:12s}] GT grade={gt_ok}/{len(ds[split])} | Corrupted(+1) false-pos={bad_ok}/{len(ds[split])}")
        assert gt_ok == len(ds[split]) and bad_ok == 0
    print("\nSample OOD-Combos (never seen in train):")
    for r in ds["ood_combos"][:4]:
        print(f"  [{r['family']}] {r['prompt']}\n    -> {r['solution']}")
