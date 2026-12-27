import numpy as np
import pytest

from carbonshift import flexshare as fx
from carbonshift.facility import capped_shift
from carbonshift.waterfill import HOURS_PER_YEAR, saving_waterfill


def sine(days=60, amp=100.0, mean=400.0):
    t = np.arange(24 * days)
    return mean - amp * np.cos(2 * np.pi * t / 24)


def test_phi_from_totals():
    assert fx.phi_from_totals([1.0, 1.0], [0.8, 0.6]) == pytest.approx(0.3)


def test_sinc_kept_limits():
    assert fx.sinc_kept(1e-9, 1.0) == pytest.approx(1.0, abs=1e-6)
    assert fx.sinc_kept(0.5, 0.5) == pytest.approx(2 / np.pi)


def test_homogeneity_and_euler():
    ci = sine()
    a = fx.marginal_values(ci, 0.14, 0.42)
    b = fx.marginal_values(ci, 0.28, 0.84)
    assert b["S"] == pytest.approx(2 * a["S"], rel=1e-6)
    assert abs(a["euler_gap"]) < 0.08


def test_binding_input_flips():
    ci = sine()
    meas = fx.marginal_values(ci, 0.14, 0.42)
    assumed = fx.marginal_values(ci, 0.5, 0.42)
    assert meas["dSdphi"] > 3 * meas["dSdh"]  # work binds
    assert assumed["dSdphi"] < assumed["dSdh"]  # power binds
    assert meas["cap_share"] < assumed["cap_share"]


def test_waterfill_matches_lp_small():
    ci = sine(days=5) + np.random.default_rng(0).normal(0, 5, 120)
    r = capped_shift(ci, 0.14, 1.42, 24)
    lp = r.baseline_g - r.optimised_g
    wf = saving_waterfill(ci, 0.14, 1.42)
    # day blocks may pre-run work (non-causal), rolling windows only defer: neither bounds the other
    assert lp == pytest.approx(wf, rel=0.25)


def test_domain_table_measured_share():
    t = fx.domain_table(strict=True)
    assert len(t) >= 50
    assert 0.08 < t.phi.median() < 0.2
    assert t.phi.max() < 0.3
    assert 0.3 < t.h.median() < 0.55
    lenient = fx.domain_table(strict=False)
    assert abs(lenient.phi.median() - t.phi.median()) < 0.01
    assert HOURS_PER_YEAR == 8760
