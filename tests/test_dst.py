import numpy as np
import pandas as pd

from carbonshift import dst


def _run(**kw):
    x = dst.synthetic(**kw)
    season = kw.get("season", "spring")
    e = dst.event_effect(x, pd.Timestamp(kw.get("transition", "2022-03-13")), season)
    assert e is not None
    return x, e


def test_template_zero_sum_and_direction():
    p = np.sin(2 * np.pi * np.arange(24) / 24)
    for s in ("spring", "fall"):
        assert abs(dst.template(p, s).sum()) < 1e-9
    # spring: the value at UTC h after equals the value at h+1 before
    assert np.allclose(dst.template(p, "spring") + p, np.roll(p, -1))


def test_kappa_recovered_and_linear_drift_cancels():
    # kappa is a projection on a first-order template; a fully clock-bound load gives ~1
    for k in (0.0, 0.4, 1.0):
        _, e = _run(kappa_true=k)
        est = dst.kappa(e["d"], e["T"])
        assert abs(est - k) < 0.12 * max(k, 0.2)
    _, e0 = _run(kappa_true=0.0)
    assert np.abs(e0["d"]["demand"].to_numpy()).max() < 1e-6   # drift removed exactly


def test_fall_transition_sign():
    _, e = _run(kappa_true=0.6, transition="2022-11-06", start="2022-09-20", season="fall")
    assert abs(dst.kappa(e["d"], e["T"]) - 0.6) < 0.1


def test_shares_sum_to_one_and_recover_beta():
    beta = {"gas": 0.6, "coal": 0.3, "imports": 0.1}
    _, e = _run(kappa_true=0.8, beta=beta)
    sh = dst.shares([e["d"]], [e["T"]])
    assert abs(sh["ols"].sum() - 1) < 1e-9 and abs(sh["iv"].sum() - 1) < 1e-9
    for s, b in beta.items():
        assert abs(sh.loc[s, "iv"] - b) < 1e-9 and abs(sh.loc[s, "ols"] - b) < 1e-9
    assert abs(sh.loc["solar", "iv"]) < 1e-9 and abs(sh.loc["nuclear", "iv"]) < 1e-9


def test_retiming_value_uniform_margin_is_zero():
    _, e = _run(kappa_true=0.8, beta={"gas": 1.0})
    sp = dst.split_response([e["d"]], [e["T"]])
    assert abs(sp.loc["gas", "plus"] - 1) < 1e-6 and abs(sp.loc["gas", "minus"] - 1) < 1e-6
    assert abs(dst.retiming_value(sp)) < 1e-3


def test_claimed_value_flat_signal_zero():
    T = dst.template(np.sin(2 * np.pi * np.arange(24) / 24), "spring")
    assert abs(dst.claimed_value(np.full(24, 400.0), T)) < 1e-9


def test_clock_lag_second_estimator():
    h = np.arange(24)
    f = lambda t: 300 * np.sin(2 * np.pi * (t - 14) / 24) + 150 * np.sin(4 * np.pi * (t - 8) / 24)
    assert abs(dst.clock_lag(f(h), f(h + 1.0)) - 1.0) < 0.02
    assert abs(dst.clock_lag(f(h), f(h - 1.0)) + 1.0) < 0.02
    assert abs(dst.clock_lag(f(h), f(h))) < 0.02
    assert abs(dst.clock_lag(f(h), 0.5 * f(h + 0.5) + 0.5 * f(h)) - 0.25) < 0.05


def test_placebos_have_no_shift():
    _, e = _run(kappa_true=1.0)
    for p in e["placebos"]:
        assert np.abs(p["d"]["demand"].to_numpy()).max() < 1e-6
