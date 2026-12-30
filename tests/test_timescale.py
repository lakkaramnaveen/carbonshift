import numpy as np
import pandas as pd
import pytest

from carbonshift import timescale as ts


def reservoir_grid(days=120, seed=0):
    """A grid whose reservoir has a fixed daily energy: it follows demand within the day and
    cannot follow a change in the day's energy, which gas (and imports) must answer."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2022-01-01", periods=24 * days, freq="h")
    h = t.hour.to_numpy()
    day_level = np.repeat(1000 + 80 * rng.standard_normal(days), 24)
    shape = 150 * np.sin((h - 8) / 24 * 2 * np.pi) + 30 * rng.standard_normal(len(t))
    demand = day_level + shape
    daily_mean = pd.Series(demand, index=t).groupby(t.floor("D")).transform("mean").to_numpy()
    hydro = 600 + (demand - daily_mean)            # fixed daily energy, follows the shape
    extra = daily_mean - 600                       # the day's energy beyond the water budget
    gas = 0.7 * extra
    imports = 0.3 * extra
    d = pd.DataFrame(0.0, index=t, columns=ts.FUELS)
    d["hydro"], d["gas"] = hydro, gas
    d["demand"] = demand
    return d, imports


def test_shares_sum_to_one_and_reservoir_answers_only_within_the_day():
    d, _ = reservoir_grid()
    x = ts.clean(d)
    b = ts.bands(x)
    for k in ts.BANDS:
        s = ts.shares(b[k])
        assert s.sum() == pytest.approx(1.0, abs=1e-9)
    s_in, s_days = ts.shares(b["intraday"]), ts.shares(b["days"])
    assert s_in["hydro"] == pytest.approx(1.0, abs=1e-9)
    assert s_days["hydro"] == pytest.approx(0.0, abs=1e-9)
    assert s_days["gas"] == pytest.approx(0.7, abs=1e-9)
    assert s_days["imports"] == pytest.approx(0.3, abs=1e-9)


def test_first_difference_method_agrees_on_the_reservoir():
    d, _ = reservoir_grid(seed=3)
    b = ts.diff_bands(ts.clean(d))
    assert ts.shares(b["intraday"])["hydro"] == pytest.approx(1.0, abs=1e-9)
    assert ts.shares(b["days"])["hydro"] == pytest.approx(0.0, abs=1e-9)


def test_bands_are_additive():
    d, _ = reservoir_grid(seed=5)
    x = ts.clean(d)
    b = ts.bands(x)
    day = x.index.floor("D")
    total = b["intraday"]["demand"] + (b["days"]["demand"] + b["weeks"]["demand"] + b["season"]["demand"]).reindex(day).to_numpy()
    ok = total.notna()
    assert np.allclose(total[ok], (x["demand"] - x["demand"].groupby(day).mean().rolling(28, center=True).mean().mean())[ok])


def test_clean_drops_incomplete_days_and_spikes():
    d, _ = reservoir_grid(days=30, seed=1)
    d.iloc[30, d.columns.get_loc("demand")] = 1e6
    x = ts.clean(d)
    assert x.loc[d.index[30].floor("D"):d.index[30].floor("D") + pd.Timedelta("23h"), "demand"].isna().all()
    assert x["demand"].notna().sum() == 24 * 29


def test_emissions_regression_recovers_the_margin_of_each_region():
    rng = np.random.default_rng(7)
    t = pd.date_range("2022-01-01", periods=24 * 200, freq="h")
    rows = []
    din = 500 + np.repeat(60 * rng.standard_normal(200), 24) + 40 * rng.standard_normal(len(t))
    dout = 2000 + np.repeat(150 * rng.standard_normal(200), 24) + 90 * rng.standard_normal(len(t))
    # inside region: all of its changes are met by gas in the outside region (pure imports)
    for ba, dem, gas in (("BPAT", din, np.zeros(len(t))), ("CISO", dout, 200 + dout + din)):
        f = pd.DataFrame(0.0, index=t, columns=ts.FUELS)
        f["gas"] = gas
        f["hydro"] = 300.0 if ba == "BPAT" else 0.0
        f["demand"] = dem
        f["ba"] = ba
        rows.append(f.rename_axis("utc").reset_index())
    df = pd.concat(rows, ignore_index=True)
    er = ts.emissions_regression(df, ["BPAT"]).set_index("band")
    for k in ("intraday", "days", "weeks"):
        assert er.loc[k, "dE_d_inside"] == pytest.approx(ts.EF["gas"], rel=1e-6)
    reg = ts.region(df, ["BPAT"], m_ext={k: ts.EF["gas"] for k in ts.BANDS}).set_index("band")
    assert reg.loc["days", "share_imports"] == pytest.approx(1.0, abs=1e-9)
    assert reg.loc["days", "margin"] == pytest.approx(ts.EF["gas"], rel=1e-9)
    assert reg.loc["days", "average"] == pytest.approx(ts.EF["hydro"])


def test_committed_demand_table_covers_the_panel():
    df = ts.load((2022,))
    assert {"BPAT", "CISO", "PJM", "ERCO"} <= set(df.dropna(subset=["demand"]).ba.unique())
