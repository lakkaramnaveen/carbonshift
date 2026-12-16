import numpy as np
import pandas as pd
import pytest

from carbonshift import signal_forensics as F
from carbonshift.temporal import shift_one_zone

IDX = pd.date_range("2022-01-01", periods=24 * 90, freq="h")


def _measured(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(len(IDX))
    return 400 + 60 * np.sin(2 * np.pi * t / 24) + np.cumsum(rng.normal(0, 3, len(t))) + rng.normal(0, 10, len(t))


def _clipped():
    """Solar-only estimator: constant monthly ceiling at night, solar dip by day."""
    h = IDX.hour.to_numpy()
    sun = np.clip(np.sin(np.pi * (h - 6) / 12), 0, None)
    ceiling = 500 + 5 * IDX.month.to_numpy()
    return ceiling - 80 * sun


def test_run_lengths_and_plateau():
    x = np.array([1, 1, 1, 2, 3, 3, 4.0])
    assert F.run_lengths(x).tolist() == [3, 3, 3, 1, 2, 2, 1]
    assert F.plateau_share(x, 3) == pytest.approx(3 / 7)


def test_classes():
    assert F.classify(np.full(len(IDX), 30.0), IDX) == "flat"
    assert F.classify(_clipped(), IDX) == "clipped"
    assert F.classify(_measured(), IDX) == "measured"


def test_measured_ceiling_is_rare():
    assert F.ceiling_mask(_measured(), IDX).mean() < 0.01


def test_ceiling_attribution_sums_to_shift_one_zone():
    ci = _clipped()
    a = F.ceiling_attribution(ci, IDX)
    r = shift_one_zone(ci, 1, 24)
    assert a["saving"] == pytest.approx((r.baseline - r.defer).mean())
    assert a["saving_from_ceiling"] > 0.5  # most of the saving is escaping the ceiling
    assert 0.4 < a["arrivals_at_ceiling"] < 0.6


def test_clock_share_template_is_one_and_weather_is_less():
    assert F.clock_share(_clipped(), IDX) == pytest.approx(1.0)
    rng = np.random.default_rng(1)
    t = np.arange(len(IDX))
    # trough moves from day to day: a clock cannot find it
    phase = rng.uniform(0, 24, len(t) // 24).repeat(24)
    w = 400 + 60 * np.sin(2 * np.pi * (t - phase) / 24)
    assert F.clock_share(w, IDX) < 0.6


def test_affine_invariance_of_clock_share():
    ci = _measured(3)
    assert F.clock_share(2 * ci + 50, IDX) == pytest.approx(F.clock_share(ci, IDX))
