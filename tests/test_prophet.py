import itertools

import numpy as np
import pytest

from carbonshift import prophet as P
from carbonshift import temporal


def _ci(seed, T=24 * 60):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    w = np.cumsum(rng.normal(0, 8, T // 24)).repeat(24)[:T]
    return 300 + 100 * np.sin(2 * np.pi * t / 24) + w + rng.normal(0, 20, T)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("k", [1, 2, 7])
def test_block_decomposition_equals_sukprasert_defer(seed, k):
    ci = _ci(seed)
    n = P.n_arrivals(len(ci), 10)
    d1, beyond = P.hindsight_saving(ci, k, n)
    r = temporal.shift_one_zone(ci, 1, 24 * k - 1)
    ref = (r.baseline[:n] - r.defer[:n]).mean()
    assert d1 + beyond == pytest.approx(ref, rel=1e-12)
    if k == 1:
        assert beyond == 0.0


def test_expected_max_normal_known_values():
    assert P.expected_max_normal(1) == 0.0
    assert P.expected_max_normal(2) == pytest.approx(1 / np.sqrt(np.pi), rel=1e-8)
    rng = np.random.default_rng(0)
    mc = rng.standard_normal((200000, 7)).max(axis=1).mean()
    assert P.expected_max_normal(7) == pytest.approx(mc, abs=0.01)


def test_k_effective_limits():
    assert P.k_effective(10, 0.0) == pytest.approx(10)
    assert P.k_effective(10, 0.999) == pytest.approx(1, abs=0.01)


def test_iid_stopping_matches_classical_recursion():
    # iid N(0,1): V_{j} = E[min(Z, V_{j-1})], V_1 = 0 (Moser 1956 house selling)
    from scipy import stats
    v = 0.0
    for _ in range(6):
        a = -v  # gains in max form
        a = a * stats.norm.cdf(a) + stats.norm.pdf(a)
        v = -a
    Vs = P.ar1_values(0.0, 7)
    # expected value at stage 7 before seeing today's draw
    exp7 = (np.interp(P._GH_X, P._GRID, Vs[6]) * P._GH_W).sum()
    assert exp7 == pytest.approx(v, abs=6e-3)  # quadrature on a kinked V


def test_stopping_rule_is_optimal_against_all_constant_thresholds():
    rng = np.random.default_rng(1)
    rho, k = 0.7, 5
    prophet, opt = P.ar1_keep_mc(rho, k, n=40000, seed=2)
    assert opt <= prophet
    # brute force over a grid of per-day thresholds (common random numbers)
    rng = np.random.default_rng(2)
    n = 40000
    Z = np.empty((n, k))
    Z[:, 0] = rng.standard_normal(n)
    for j in range(1, k):
        Z[:, j] = rho * Z[:, j - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    best = -np.inf
    for thr in itertools.product(np.linspace(-1.5, 0.5, 9), repeat=2):
        t = np.array([thr[0]] * 2 + [thr[1]] * 2 + [np.inf])
        stop = Z <= t[None, :]
        got = Z[np.arange(n), stop.argmax(axis=1)]
        best = max(best, -got.mean())
    assert opt >= best - 0.01


def test_lookahead_monotone_and_full_lookahead_is_prophet():
    ci = _ci(4)
    n = P.n_arrivals(len(ci), 14)
    m = P.daily_troughs(ci)
    B = P.trough_matrix(m, 14, n)
    mu, sd, rho = P.trough_stats(ci)
    gains = [(B[:, 0] - P.stop_policy(B, mu, sd, rho, L)).mean() for L in (1, 3, 14)]
    assert gains[2] == pytest.approx((B[:, 0] - B.min(axis=1)).mean())
    assert gains[0] <= gains[2] + 1e-9


def test_persistence_widens_prophet_gap():
    keep = []
    for rho in (0.0, 0.8):
        p, o = P.ar1_keep_mc(rho, 7, n=20000, seed=3)
        keep.append(o / p)
    assert keep[0] > 0.75 and keep[1] < 0.6


def test_ar1_expected_max_k2_closed_form_and_slepian():
    for rho in (0.0, 0.5, 0.8):
        assert P.ar1_expected_max(2, rho) == pytest.approx(np.sqrt((1 - rho) / np.pi), abs=0.01)
    # Slepian: positive correlation lowers the expected maximum
    assert P.ar1_expected_max(7, 0.8) < P.ar1_expected_max(7, 0.3) < P.expected_max_normal(7) + 0.01
