import numpy as np
import pandas as pd

from carbonshift import crowd_in as ci

PHI, CAP = 0.5, 1 / 0.7


def _toy(n=5, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(24)
    bump = np.clip(np.sin((t - 6) / 12 * np.pi), 0, None)
    sol = np.array([rng.uniform(0.6, 1.0) * 1000 * bump for _ in range(n)])
    S = np.where(bump > 0.8, rng.uniform(0, 200, (n, 24)), 0.0)
    G = np.maximum(1500 - 1200 * bump + rng.uniform(-100, 100, (n, 24)), 0.0)
    G[S > 0] = 0.0
    return S, G, sol


def test_closed_form_equals_lp():
    S, G, sol = _toy()
    for k in (0.0, 0.5, 1.5):
        for sh in (False, True):
            a = ci.gas_closed(S, G, k * sol, 300.0, PHI, CAP, sh)
            b = ci.gas_lp(S, G, k * sol, 300.0, PHI, CAP, shifted=sh)
            assert abs(a - b) < 1e-6 * max(1.0, abs(b))


def test_flat_fleet_formula():
    S, G, sol = _toy()
    P = 200.0
    R = 0.7 * sol
    expect = np.maximum(P - S - R, -G).sum()
    assert abs(ci.gas_closed(S, G, R, P, PHI, CAP, shifted=False) - expect) < 1e-9


def test_gas_convex_in_solar():
    S, G, sol = _toy()
    ks = np.linspace(0, 3, 61)
    for sh in (False, True):
        g = ci.gas_curve(S, G, sol, 300.0, PHI, CAP, ks, sh)
        assert np.all(np.diff(g, 2) >= -1e-6)


def test_identity_and_crowd_in():
    S, G, sol = _toy()
    ks = np.linspace(0, 3, 601)
    gf = ci.gas_curve(S, G, sol, 300.0, PHI, CAP, ks, False)
    gs = ci.gas_curve(S, G, sol, 300.0, PHI, CAP, ks, True)
    for u in (0.3, 0.5, 0.7):
        r = ci.long_run(ks, gf, gs, sol.sum(), u)
        assert r.identity_gap >= -1e-6
        assert r.k_shift >= r.k_flat - 1e-12  # shifting never makes solar less valuable here
        assert r.long_run >= r.short_run - 1e-6


def test_root_matches_grid():
    S, G, sol = _toy()
    u = 0.5
    ks = np.linspace(0, 3, 3001)
    gs = ci.gas_curve(S, G, sol, 300.0, PHI, CAP, ks, True)
    _, kg, _ = ci.free_entry(ks, gs, u * sol.sum())
    kr = ci.k_star_root(S, G, sol, 300.0, PHI, CAP, u, True, tol=1e-6)
    assert abs(kg - kr) < 0.01


def test_joint_identity():
    S, G, sol = _toy(n=3)
    ks = np.array([0.0, 0.5, 1.0])
    ebs = np.array([0.0, 500.0, 1000.0])
    gf = ci.joint_surface(S, G, sol, 300.0, PHI, CAP, ks, ebs, shifted=False)
    gs = ci.joint_surface(S, G, sol, 300.0, PHI, CAP, ks, ebs, shifted=True)
    for u, n in ((0.3, 0.2), (0.5, 1.0)):
        r = ci.joint_long_run(ks, ebs, gf, gs, sol.sum(), u, n)
        assert r.identity_gap >= -1e-6


def test_caiso_arrays_floor():
    days = pd.date_range("2022-01-01", periods=2)
    df = pd.DataFrame([dict(date=d, hour=h, load=1.0, solar=float(h), wind=0.0, thermal=100.0 + h, imports=-50.0,
                            curtail=0.0) for d in days for h in range(1, 25)])
    S, G, sol = ci.caiso_arrays(df, floor_q=0.0)
    assert S.shape == G.shape == sol.shape == (2, 24)
    assert G.min() == 0.0 and np.allclose(G[0], np.arange(24))
