"""The no-SciPy tests must agree with SciPy wherever SciPy is installed."""
import math
import random

import pytest

from cloop.stats import betainc, holm, paired_t, t_sf, welch_t


def test_betainc_limits():
    assert betainc(2.0, 3.0, 0.0) == 0.0 and betainc(2.0, 3.0, 1.0) == 1.0
    assert betainc(1.0, 1.0, 0.3) == pytest.approx(0.3, abs=1e-14)


def test_t_tail_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for df in (1.0, 2.5, 7.0, 14.0, 30.0, 200.0):
        for t in (0.0, 0.3, 1.0, 2.0, 3.5, 8.0):
            assert t_sf(t, df) == pytest.approx(stats.t.sf(t, df), abs=1e-12, rel=1e-9)
            assert t_sf(-t, df) == pytest.approx(stats.t.sf(-t, df), abs=1e-12, rel=1e-9)


def test_welch_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    rng = random.Random(0)
    for _ in range(200):
        na, nb = rng.randint(2, 10), rng.randint(2, 10)
        a = [rng.gauss(0.5, rng.uniform(0.01, 0.2)) for _ in range(na)]
        b = [rng.gauss(0.45, rng.uniform(0.01, 0.2)) for _ in range(nb)]
        t, df, p = welch_t(a, b)
        ref = stats.ttest_ind(a, b, equal_var=False)
        assert t == pytest.approx(ref.statistic, rel=1e-10)
        assert p == pytest.approx(ref.pvalue, rel=1e-8, abs=1e-14)


def test_welch_edge_cases():
    assert welch_t([0.5, 0.5], [0.5, 0.5])[2] == 1.0
    assert welch_t([0.6, 0.6], [0.5, 0.5])[2] == 0.0
    with pytest.raises(ValueError):
        welch_t([0.5], [0.4, 0.6])


def test_paired_t_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    rng = random.Random(1)
    for _ in range(200):
        n = rng.randint(2, 10)
        b = [rng.gauss(0.4, 0.1) for _ in range(n)]
        a = [x + rng.gauss(0.03, rng.uniform(0.005, 0.1)) for x in b]
        t, df, p = paired_t(a, b)
        ref = stats.ttest_rel(a, b)
        assert df == n - 1
        assert t == pytest.approx(ref.statistic, rel=1e-10)
        assert p == pytest.approx(ref.pvalue, rel=1e-8, abs=1e-14)


def test_paired_t_edge_cases():
    assert paired_t([0.5, 0.6], [0.5, 0.6]) == (0.0, 1.0, 1.0)
    t, _, p = paired_t([0.6, 0.7], [0.5, 0.6])              # constant positive difference
    assert t == math.inf and p == 0.0
    with pytest.raises(ValueError):
        paired_t([0.5], [0.4])
    with pytest.raises(ValueError):
        paired_t([0.5, 0.6], [0.4])


def test_holm_step_down():
    assert holm([0.01, 0.04, 0.03, 0.005], 0.05) == [True, False, False, True]
    assert holm([0.01, 0.02, 0.03], 0.05) == [True, True, True]      # 0.01<=1/60, 0.02<=1/40, 0.03<=1/20
    assert holm([0.02, 0.02], 0.05) == [True, True]
    assert holm([0.03, 0.04], 0.05) == [False, False]                 # 0.03 > 0.025 stops at once
    assert holm([float("nan"), 0.001], 0.05) == [False, True]
    assert holm([], 0.05) == []


def test_holm_matches_statsmodels():
    mt = pytest.importorskip("statsmodels.stats.multitest")
    rng = random.Random(2)
    for _ in range(200):
        p = [rng.random() ** 3 for _ in range(rng.randint(1, 8))]
        ref = mt.multipletests(p, alpha=0.05, method="holm")[0]
        assert holm(p, 0.05) == list(ref)
