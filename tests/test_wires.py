import numpy as np
import pytest

from carbonshift import horizon as hz
from carbonshift import wires as wr


def _grid(days=20, seed=0):
    rng = np.random.default_rng(seed)
    h = np.arange(24 * days) % 24
    D = 1000 * (1 + 0.2 * np.sin(2 * np.pi * (h - 12) / 24)) + 20 * rng.standard_normal(24 * days)
    m = 500 + 150 * np.cos(2 * np.pi * (h - 3) / 24) + 30 * rng.standard_normal(24 * days)
    return D, m


def test_calibration_marginal_is_twice_average():
    D, _ = _grid()
    lam = 0.02
    a = wr.loss_coeff(D, lam)
    assert np.isclose((a * D ** 2).sum() / D.sum(), lam)
    mu = wr.marginal_loss_factor(D, lam)
    # load-weighted marginal loss rate is exactly twice the average rate
    assert np.isclose((mu * D).sum() / D.sum(), 2 * lam)


def test_flat_demand_has_no_timing_term():
    _, m = _grid()
    D = np.full_like(m, 800.0)
    mu = wr.marginal_loss_factor(D, 0.03)
    dr = hz.waterfill_draw(m, 0.5, 1.2)
    dec = wr.decompose(m, dr, mu)
    assert abs(dec["timing"]) < 1e-9 and abs(dec["energy"]) < 1e-12
    assert np.isclose(dec["wires"], dec["scale"])
    assert np.isclose(dec["total"], (1 + mu.mean()) * dec["signal"])


def test_energy_cov_identity_and_small_fleet_limit():
    D, m = _grid(seed=3)
    dr = hz.waterfill_draw(D, 0.5, 1.2)  # valley filler: must cut losses
    lam = 0.02
    mu = wr.marginal_loss_factor(D, lam)
    e = wr.decompose(m, dr, mu)["energy"]
    assert e > 0
    assert np.isclose(e, wr.wires_energy_cov(D, dr, lam), rtol=1e-10)
    ex = -wr.exact_loss_change(D, dr, lam, F=1e-4 * D.mean())
    assert ex == pytest.approx(e, rel=1e-3)


def test_self_loss_nonnegative_and_breakeven():
    D, _ = _grid(seed=5)
    dr = hz.waterfill_draw(D, 0.5, 1.2)
    lam = 0.02
    assert wr.self_loss(D, dr, lam, 50.0) >= 0
    Fs = wr.breakeven_fleet(D, dr)
    assert 0 < Fs < np.inf
    assert abs(wr.exact_loss_change(D, dr, lam, Fs)) < 1e-9
    assert wr.exact_loss_change(D, dr, lam, 0.5 * Fs) < 0 < wr.exact_loss_change(D, dr, lam, 2 * Fs)
    assert np.isinf(wr.breakeven_fleet(D, np.ones(len(D) // 24 * 24)))
