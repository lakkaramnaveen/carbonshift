import numpy as np
import pandas as pd
import pytest

from carbonshift import demand_charge as dc
from carbonshift.facility import capped_shift

IDX = pd.date_range("2022-01-01", periods=24 * 59, freq="h")  # January + February
MONTHS = dc.month_index(IDX)
T = np.arange(len(IDX))
SINE = 300.0 - 100.0 * np.cos(2 * np.pi * ((T % 24) - 12) / 24)  # cleanest at 00 h, dirtiest at 12 h
NOON_CLEAN = 300.0 + 100.0 * np.cos(2 * np.pi * ((T % 24) - 12) / 24)  # cleanest at noon
RATED = 1.4


def test_month_index_and_bill():
    assert MONTHS[0] == 0 and MONTHS[-1] == 1 and (MONTHS == 0).sum() == 31 * 24
    draw = np.ones(len(IDX))
    draw[5] = 1.3
    assert dc.demand_bill(draw, MONTHS, 10.0) == pytest.approx(10 * 1.3 + 10 * 1.0)
    window = (T % 24) >= 16
    assert dc.demand_bill(draw, MONTHS, 0.0, 10.0, window) == pytest.approx(20.0)


def test_no_charge_recovers_carbon_only_schedule():
    ref = capped_shift(SINE, 0.5, RATED, 24)
    r = dc.billed_shift(SINE, 0.5, 24, MONTHS, 1e6, 0.0, RATED)
    assert r.saving_g == pytest.approx(ref.baseline_g - ref.optimised_g, rel=1e-6)
    assert r.draw.max() == pytest.approx(RATED, abs=1e-6)


def test_carbon_only_schedule_pays_full_headroom():
    r = dc.billed_shift(SINE, 0.5, 24, MONTHS, 1e6, 0.0, RATED)
    extra = dc.demand_bill(r.draw, MONTHS, 15.0) - dc.demand_bill(np.ones(len(IDX)), MONTHS, 15.0)
    assert extra == pytest.approx(15.0 * 2 * (RATED - 1.0), rel=1e-6)
    assert dc.implied_price(r.saving_g, extra) == pytest.approx(extra / (r.saving_g * 8760 / 1e6))


def test_expensive_peak_uses_no_headroom():
    r = dc.billed_shift(SINE, 0.5, 24, MONTHS, 10.0, 50.0, RATED)
    # only the month-length arbitrage of the virtual battery: at most s*phi / hours-in-month
    assert r.draw.max() <= 1.0 + 12.0 / (28 * 24) + 1e-6
    assert r.extra_bill <= 1e-6
    assert r.saving_g < 0.05 * (capped_shift(SINE, 0.5, RATED, 24).baseline_g
                                - capped_shift(SINE, 0.5, RATED, 24).optimised_g)


def test_envelope_condition_capacity_dual_brackets_charge_over_price():
    """At the cost-optimal monthly peak, the capped LP's capacity value brackets D/p (a subgradient)."""
    price, D = 190.0, 10.0
    r = dc.billed_shift(SINE, 0.5, 24, MONTHS, price, D, RATED)
    peaks = pd.Series(r.draw).groupby(MONTHS).max().to_numpy()
    assert np.all((peaks > 1.01) & (peaks < RATED - 0.01))  # interior
    target = D / price * 1e6

    def value(delta):
        c = capped_shift(SINE, 0.5, peaks[MONTHS] + delta, 24)
        return pd.Series(c.shadow).groupby(MONTHS).sum().to_numpy()

    assert np.all(value(0.02) <= target * 1.02)
    assert np.all(value(-0.02) >= target * 0.98)


def test_bill_neutral_flat_load_saves_nothing():
    r = dc.bill_neutral_shift(SINE, 0.5, 24, MONTHS)
    assert r.baseline_g - r.optimised_g == pytest.approx(0.0, abs=1e-9)


def test_bill_neutral_shaped_load_uses_its_own_valleys():
    load = 1.0 + 0.1 * np.sin(2 * np.pi * (T % 24) / 24)
    r = dc.bill_neutral_shift(SINE, 0.5, 24, MONTHS, load=load)
    assert r.baseline_g - r.optimised_g > 0
    draw = (1 - 0.5) * load + r.served
    assert dc.demand_bill(draw, MONTHS, 1.0) <= dc.demand_bill(load, MONTHS, 1.0) + 1e-6


def test_peak_window_charge_spares_solar_shifting():
    window = ((T % 24) >= 16) & ((T % 24) < 21)
    ref = capped_shift(NOON_CLEAN, 0.5, RATED, 24)
    S = ref.baseline_g - ref.optimised_g
    win = dc.billed_shift(NOON_CLEAN, 0.5, 24, MONTHS, 190.0, 0.0, RATED, Dw=15.0, window=window)
    allh = dc.billed_shift(NOON_CLEAN, 0.5, 24, MONTHS, 190.0, 15.0, RATED)
    assert win.saving_g > 0.6 * S
    assert allh.saving_g < 0.5 * win.saving_g


def test_headroom_law_monotone_in_charge():
    hs = [dc.optimal_headroom_law(SINE, 0.5, 190.0, D, RATED)[0] for D in (0.0, 1.0, 5.0, 50.0)]
    assert hs[0] == pytest.approx(RATED - 1.0)
    assert hs == sorted(hs, reverse=True)
    assert hs[-1] == 0.0


def test_first_kw_value_sine_amplitude():
    assert dc.first_kw_value(SINE) == pytest.approx(8760 * 100.0, rel=1e-3)
