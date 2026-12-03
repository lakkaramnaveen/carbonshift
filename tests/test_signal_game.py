import numpy as np
import pytest

from carbonshift import signal_game as G
from carbonshift.curtailment import herd_profile
from carbonshift.herding import coarse_herd_profile

DAYS = 30
T = np.arange(24 * DAYS)


def _setup(seed=5):
    r = np.random.default_rng(seed)
    avg = 300 + np.repeat(r.normal(0, 40, DAYS), 24) - 90 * np.cos(2 * np.pi * (T % 24) / 24) + r.normal(0, 10, T.size)
    hour = T % 24
    C = np.where((hour <= 3) | (hour >= 21), 300.0, 0.0) * r.uniform(0.5, 1.5, T.size)  # MW of free supply
    m = np.full(T.size, 490.0)
    X = np.array([herd_profile(avg, 0.5, np.inf, 24)] + [coarse_herd_profile(avg, b, 0.5, 24) for b in (1, 2, 3)])
    return avg, C, m, X


def test_potential_gradient_equals_marginal_costs():
    _, C, m, X = _setup()
    P = 400.0
    w = np.array([0.3, 0.2, 0.3, 0.2])
    c = G.marginal_costs(w, X, P, C, m)
    # directional derivative of fleet emissions (per unit P, per hour) along e_i - e_j equals c_i - c_j
    h = 1e-6
    for i, j in [(0, 2), (1, 3), (2, 3)]:
        d = np.zeros(4)
        d[i], d[j] = h, -h
        fd = (G.fleet_cost(w + d, X, P, C, m) - G.fleet_cost(w, X, P, C, m)) * 1000 / (P * len(C) * h)
        assert fd == pytest.approx(c[i] - c[j], abs=0.5)


def test_lp_equilibrium_is_best_mixture_and_unexploitable():
    _, C, m, X = _setup()
    P = 400.0
    w, e = G.menu_equilibrium(X, P, C, m)
    # brute force over a simplex grid
    grid = [np.array([a, b, c, 1 - a - b - c]) for a in np.linspace(0, 1, 11) for b in np.linspace(0, 1, 11)
            for c in np.linspace(0, 1, 11) if a + b + c <= 1 + 1e-9]
    best = min(G.fleet_cost(np.clip(g, 0, None), X, P, C, m) for g in grid)
    assert e <= best + 1e-6
    assert G.exploitability(w, X, P, C, m) < 0.01 * float(w @ G.marginal_costs(w, X, P, C, m)) + 1e-9


def test_precise_is_dominant_under_location_accounting():
    avg, C, m, X = _setup()
    loc = (X * avg).mean(axis=1)
    assert int(np.argmin(loc)) == 0


def test_replicator_approaches_lp():
    _, C, m, X = _setup()
    P = 400.0
    _, e = G.menu_equilibrium(X, P, C, m)
    wr = G.replicator(X, P, C, m, iters=4000)
    base = G.fleet_cost(np.eye(4)[0], X, P, C, m)
    assert G.fleet_cost(wr, X, P, C, m) <= e + 0.1 * abs(base - e) + 1e-6
