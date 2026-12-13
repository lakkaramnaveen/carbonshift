import itertools

import numpy as np
import pytest

from carbonshift import pause as P
from carbonshift import temporal


def _ci(seed, T=400):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    return 300 + 120 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 40, T)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("kappa", [0.0, 0.3, 1.5])
def test_dp_matches_milp(seed, kappa):
    rng = np.random.default_rng(seed)
    w = rng.uniform(50, 600, 14)
    job = int(rng.integers(2, 7))
    dp = P.costed(w[None, :], job, kappa).cost[0]
    assert dp == pytest.approx(P.milp_costed(w, job, kappa), rel=1e-9)


def test_dp_matches_brute_force():
    rng = np.random.default_rng(3)
    w = rng.uniform(0, 10, 10)
    job, kappa = 4, 0.7
    best = np.inf
    for S in itertools.combinations(range(10), job):
        m = np.zeros(10, bool)
        m[list(S)] = True
        st = [t for t in range(10) if m[t] and (t == 0 or not m[t - 1])]
        best = min(best, w[m].sum() + kappa * sum(w[t] for t in st[1:]))
    assert P.costed(w[None, :], job, kappa).cost[0] == pytest.approx(best)


@pytest.mark.parametrize("job,slack", [(6, 24), (24, 24), (12, 48)])
def test_limits_match_sukprasert_bounds(job, slack):
    ci = _ci(1)
    W = P.windows(ci, job, slack, stride=5)
    ref = temporal.shift_one_zone(ci, job, slack)
    free = P.costed(W, job, 0.0)
    assert np.allclose(free.run, ref.interrupt[::5])
    assert np.allclose(P.budgeted(W, job, 1), ref.defer[::5])
    big = P.costed(W, job, 1e6)
    assert np.allclose(big.cost, ref.defer[::5]) and np.all(big.blocks == 1)


def test_budget_monotone_and_free_blocks():
    ci = _ci(2)
    W = P.windows(ci, 24, 24, stride=7)
    vals = [P.budgeted(W, 24, K) for K in (1, 2, 3, 6)]
    for a, b in zip(vals, vals[1:]):
        assert np.all(b <= a + 1e-9)
    free = P.costed(W, 24, 0.0)
    # with continuous noise there are no ties, so the DP block count equals the threshold-set count
    assert np.array_equal(free.blocks, P.free_blocks(W, 24))
    K = int(free.blocks.max())
    assert np.allclose(P.budgeted(W, 24, K), free.run)


def test_overhead_reduces_blocks():
    ci = _ci(4)
    W = P.windows(ci, 24, 24, stride=7)
    b = [P.costed(W, 24, k).blocks.mean() for k in (0.0, 0.1, 0.5, 2.0)]
    assert b[0] >= b[1] >= b[2] >= b[3] >= 1


def test_rice_reasonable_on_gaussian_ar1():
    rng = np.random.default_rng(0)
    rho, T = 0.8, 6000
    x = np.zeros(T)
    for t in range(1, T):
        x[t] = rho * x[t - 1] + np.sqrt(1 - rho**2) * rng.normal()
    W = P.windows(x, 12, 36, stride=3)
    emp = P.free_blocks(W, 12).mean()
    assert P.rice_segments(W, 12) == pytest.approx(emp, rel=0.25)


@pytest.mark.parametrize("kappa", [0.0, 0.4, 3.0])
def test_year_end_backward_dp_matches_forward(kappa):
    ci = _ci(5, T=150)
    job = 10
    back = P.costed_to_year_end(ci, job, kappa)
    for i in (0, 17, 60, 139, 140):
        w = ci[i:]
        fwd = P.costed(w[None, :], job, kappa)
        assert back.cost[i] == pytest.approx(fwd.cost[0])
        assert back.run[i] == pytest.approx(fwd.run[0])
        assert back.blocks[i] == fwd.blocks[0]
    ref = temporal.shift_one_zone(ci, job, 10**6)
    if kappa == 0:
        assert np.allclose(back.run, ref.interrupt)
    if kappa == 3.0:
        assert np.all(back.cost <= ref.defer + 1e-9) and np.all(back.cost >= ref.interrupt - 1e-9)
