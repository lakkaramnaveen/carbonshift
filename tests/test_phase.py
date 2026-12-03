import numpy as np
import pytest

from carbonshift import phase


def _random_blocks(seed, days=6):
    rng = np.random.default_rng(seed)
    return rng.uniform(50, 500, size=(days, 24))


@pytest.mark.parametrize("room", [np.inf, 0.7, 0.55])
def test_greedy_matches_independent_lp(room):
    cb = _random_blocks(1)
    arr = 0.5 * np.ones(24)
    y = phase.anchored_served(cb, arr, room)
    for d in range(cb.shape[0]):
        y_lp = phase.lp_anchored(cb[d], arr, room)
        assert (cb[d] * y[d]).sum() == pytest.approx((cb[d] * y_lp).sum(), rel=1e-9, abs=1e-9)


def test_greedy_matches_lp_workday_arrivals():
    cb = _random_blocks(2)
    arr = 0.5 * phase.arrival_shape("workday", 8)
    y = phase.anchored_served(cb, arr, 1.6)
    for d in range(cb.shape[0]):
        y_lp = phase.lp_anchored(cb[d], arr, 1.6)
        assert (cb[d] * y[d]).sum() == pytest.approx((cb[d] * y_lp).sum(), rel=1e-9)


def test_feasibility_and_causality():
    cb = _random_blocks(3)
    arr = 0.5 * np.ones(24)
    y = phase.anchored_served(cb, arr, 0.7)
    assert np.allclose(y.sum(axis=1), arr.sum())
    assert (y <= 0.7 + 1e-12).all() and (y >= -1e-12).all()
    assert (np.cumsum(y, axis=1) <= np.cumsum(arr)[None, :] + 1e-9).all()


def test_suffix_min_closed_form():
    cb = _random_blocks(4)
    y = phase.anchored_served(cb, np.ones(24), np.inf)
    direct = (cb.sum() - (cb * y).sum()) / cb.size
    assert direct == pytest.approx(phase.suffix_min_saving(cb))


@pytest.mark.parametrize("a,w", [(0, 6), (5, 6), (10, 8), (16, 8)])
def test_box_reach_law(a, w):
    day = np.full(24, 400.0)
    day[a:a + w] = 100.0
    kept = phase.suffix_min_saving(day[None, :]) / ((24 - w) / 24 * 300.0)
    assert kept == pytest.approx(phase.box_kept(a, w))


def test_blocks_alignment():
    ci = np.arange(24 * 5, dtype=float)  # value = UTC hour index
    b = phase.blocks(ci, deadline_local=8, offset=-8)  # local 8 = 16 UTC
    assert b[0, 0] == 16 and b.shape == (4, 24)


def test_cap_too_small_raises():
    with pytest.raises(ValueError):
        phase.anchored_served(np.ones((1, 24)), np.ones(24), 0.5)


def test_mean_delay_run_on_arrival_is_zero():
    arr = np.ones(24)
    assert phase.mean_delay_anchored(arr, arr[None, :]) == pytest.approx(0.0)
