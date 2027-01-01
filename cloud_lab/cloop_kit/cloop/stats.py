"""Paired and Welch t-tests and Holm-Bonferroni, with no SciPy dependency (so every machine
gives identical gate results). G4 uses the paired test with Holm (kit v1.1).

The Student t tail uses the regularised incomplete beta function, computed with the
continued fraction of Numerical Recipes (Lentz's method). tests/test_stats.py checks it
against SciPy when SciPy is installed.
"""
from __future__ import annotations

import math
from statistics import mean, variance
from typing import Sequence, Tuple


def _betacf(a: float, b: float, x: float, max_iter: int = 500, eps: float = 3e-16) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                 + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def t_sf(t: float, df: float) -> float:
    """P(T > t) for Student's t with df degrees of freedom."""
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    tail = 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))
    return tail if t >= 0 else 1.0 - tail


def paired_t(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    """Paired t-test of mean(a_i - b_i) over matched pairs: (t, df, two-sided p).

    Used for G4: each seed's loop twin and unlooped twin share initial weights and batches."""
    if len(a) != len(b):
        raise ValueError("paired test needs matched lists")
    n = len(a)
    if n < 2:
        raise ValueError("need at least 2 pairs")
    d = [x - y for x, y in zip(a, b)]
    md, vd = mean(d), variance(d)
    if vd == 0.0:
        if md == 0.0:
            return 0.0, float(n - 1), 1.0
        return math.copysign(math.inf, md), float(n - 1), 0.0
    t = md / math.sqrt(vd / n)
    return t, float(n - 1), min(1.0, 2.0 * t_sf(abs(t), n - 1))


def holm(pvals: Sequence[float], alpha: float) -> list:
    """Holm-Bonferroni step-down: which hypotheses are rejected, in input order. NaN never is."""
    p = [x if x == x else 1.0 for x in pvals]
    order = sorted(range(len(p)), key=lambda i: p[i])
    rejected = [False] * len(p)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (len(p) - rank):
            rejected[i] = True
        else:
            break
    return rejected


def welch_t(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    """Welch's unequal-variance t-test of mean(a) - mean(b): (t, df, two-sided p)."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        raise ValueError("each group needs at least 2 values")
    ma, mb = mean(a), mean(b)
    va, vb = variance(a), variance(b)
    se2 = va / na + vb / nb
    if se2 == 0.0:
        if ma == mb:
            return 0.0, float(na + nb - 2), 1.0
        return math.copysign(math.inf, ma - mb), float(na + nb - 2), 0.0
    t = (ma - mb) / math.sqrt(se2)
    denom = (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
    df = se2 * se2 / denom
    return t, df, min(1.0, 2.0 * t_sf(abs(t), df))
