import numpy as np
import pytest

from carbonshift import coalesce as C


def _case(seed, T=24, lam=0.5, s=3):
    rng = np.random.default_rng(seed)
    return rng.uniform(50, 600, T), C.poisson_triggers(T, lam, rng), s


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("e0", [1.0, 0.5, 0.0])
def test_dp_matches_milp(seed, e0):
    ci, n, s = _case(seed)
    if n.sum() == 0:
        pytest.skip("no triggers")
    dp, _ = C.optimal(ci, n, s, e0, 1 - e0)
    assert dp == pytest.approx(C.lp_optimal(ci, n, s, e0, 1 - e0), rel=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_optimal_below_heuristics_and_lazy_fewest_runs(seed):
    ci, n, s = _case(seed, T=60, lam=0.3, s=5)
    opt, eo = C.optimal(ci, n, s)
    assert C.lazy(ci, n, s)[0] >= opt - 1e-9
    assert C.greedy(ci, n, s)[0] >= opt - 1e-9
    assert C.immediate(ci, n)[0] >= opt - 1e-9
    assert C.lazy(ci, n, s)[1] <= eo + 1e-9  # greedy-at-deadline stabbing is min-cardinality


def test_dp_vectorised_over_zones_equals_per_zone():
    rng = np.random.default_rng(1)
    ci = rng.uniform(10, 500, (80, 4))
    n = C.poisson_triggers(80, 0.4, rng)
    em, en = C.optimal(ci, n, 6, 0.7, 0.3)
    for k in range(4):
        e1, n1 = C.optimal(ci[:, k], n, 6, 0.7, 0.3)
        assert em[k] == pytest.approx(e1) and en[k] == pytest.approx(n1)


def test_runs_cover_every_trigger_within_slack():
    ci, n, s = _case(3, T=200, lam=0.2, s=7)
    _, _, runs = C.optimal(ci, n, s, return_runs=True)
    r = np.flatnonzero(runs)
    for a in np.flatnonzero(n):
        assert ((r >= a) & (r <= a + s)).any()


def test_constant_signal_and_additive_work():
    T, s = 100, 4
    n = C.poisson_triggers(T, 0.5, np.random.default_rng(2))
    flat = np.full(T, 300.0)
    # flat signal: timing saves nothing; coalescing saves exactly its energy cut
    assert C.timing_only(flat, n, s)[0] == pytest.approx(C.immediate(flat, n)[0])
    em, en = C.optimal(flat, n, s)
    assert em == pytest.approx(300.0 * en)
    # purely additive work: lazy coalescing saves no energy
    assert C.lazy(flat, n, s, 0.0, 1.0)[1] == pytest.approx(n.sum())


def test_greedy_can_lose_to_lazy():
    # clean hour at the start of each window forfeits the later triggers
    ci = np.array([100, 500, 500, 500, 500, 500, 500, 500.0])
    n = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    s = 3
    g, eg = C.greedy(ci, n, s)
    lz, el = C.lazy(ci, n, s)
    # greedy runs at hour 0 (clean), then each later trigger opens a new batch
    # whose window is uniformly dirty (earliest tie): four runs
    assert eg == 4 and el == 1
    assert g == pytest.approx(1600) and lz == pytest.approx(500)
    assert C.optimal(ci, n, s)[0] == pytest.approx(500)


def test_renewal_law():
    T, lam, s = 24 * 365 * 10, 0.25, 6
    n = C.poisson_triggers(T, lam, np.random.default_rng(5))
    sim = C.lazy(np.ones(T), n, s)[1] / n.sum()
    assert sim == pytest.approx(C.lazy_energy_share(lam, s), rel=0.02)
    assert C.lazy_energy_share(1e-4, 10) == pytest.approx(C.continuous_lazy_share(1e-4, 10), rel=1e-3)


def test_breakeven():
    tau, s = 0.16, 24
    lam = C.breakeven_rate(tau, s)
    assert 1 - C.continuous_lazy_share(lam, s) == pytest.approx(tau)


def test_workday_rate_mean_and_share():
    T = 24 * 7 * 10
    r = C.workday_rate(T, 1.0, offset=0, start_weekday=0, day_share=0.8)
    assert r.mean() == pytest.approx(1.0)
    t = np.arange(T)
    work = ((t % 24) >= 9) & ((t % 24) < 18) & (((t // 24) % 7) < 5)
    assert r[work].sum() / r.sum() == pytest.approx(0.8)
