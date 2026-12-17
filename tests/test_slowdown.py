import numpy as np
import pandas as pd
import pytest

from carbonshift import slowdown as sd


def test_rep_length_rounds_up_and_snaps():
    r = sd.rep_length([0.1, 1.0, 1.2, 5.0, 23.5, 30.0, 2000.0])
    assert list(r) == [1, 1, 2, 6, 24, 36, 1024]  # 5 h is log-closer to 6 than to 4


def test_policy_slack():
    L = np.array([1, 24, 168])
    assert list(sd.policy_slack(("abs", 24), L)) == [24, 24, 24]
    assert list(sd.policy_slack(("rel", 0.5), L)) == [0, 12, 84]  # rint(0.5) = 0
    assert list(sd.policy_slack(("mice", 1, 24), L)) == [24, 0, 0]
    with pytest.raises(ValueError):
        sd.policy_slack(("x",), L)


def test_reduction_brute_force():
    rng = np.random.default_rng(0)
    ci = rng.uniform(100, 500, 300)
    L, s = 5, 7
    base = ins = 0.0
    for i in range(len(ci) - L):
        base += ci[i:i + L].sum()
        w = ci[i:min(i + L + s, len(ci))]
        ins += np.sort(w)[:L].sum()
    assert sd.reduction(ci, L, s) == pytest.approx(1 - ins / base, rel=1e-12)
    assert sd.reduction(ci, L, 0) == 0.0
    assert sd.reduction(ci, L, s, interruptible=False) <= sd.reduction(ci, L, s) + 1e-12


def test_expected_shortfall_law_on_a_sine():
    # Long job, relative slack 1: keep the cleaner half of every day.
    t = np.arange(24 * 365)
    c0, A = 300.0, 60.0
    ci = c0 + A * np.sin(2 * np.pi * t / 24)
    closed = 2 * A / np.pi / c0  # mean of |sin| over the lower half
    assert sd.expected_shortfall_law(ci, 240, 1.0) == pytest.approx(closed, rel=0.02)
    assert sd.reduction(ci, 240, 240) == pytest.approx(closed, rel=0.03)
    assert sd.expected_shortfall_law(ci, 240, 0.0) == 0.0


def test_saving_depends_on_kappa_not_length_for_long_jobs():
    rng = np.random.default_rng(1)
    t = np.arange(24 * 365)
    ci = 300 + 50 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 10, t.size)
    a, b = sd.reduction(ci, 96, 48), sd.reduction(ci, 384, 192)
    assert a == pytest.approx(b, rel=0.05)


def test_waiting_stats():
    jobs = pd.DataFrame({"run_h": [0.5, 2.0, 100.0], "gpu_h": [0.5, 2.0, 800.0]})
    w = sd.waiting_stats(jobs, ("abs", 24))
    assert w["mean_slack_h"] == 24 and w["share_jobs_delayable"] == 1.0
    w = sd.waiting_stats(jobs, ("rel", 0.25))
    assert w["share_jobs_delayable"] == pytest.approx(1 / 3)
    assert w["p90_slowdown"] <= 1.25 + 1e-9


def test_fleet_schedule_conserves_gpu_hours():
    rng = np.random.default_rng(2)
    ci = rng.uniform(100, 400, 500)
    jobs = pd.DataFrame({"submit_h": [0.5, 10.2, 50.0, 480.0], "run_h": [3.0, 0.4, 20.0, 30.0],
                         "gpus": [2.0, 1.0, 8.0, 4.0]})
    b, s = sd.fleet_schedule(ci, jobs, ("abs", 24), len(ci))
    assert b.sum() == pytest.approx(s.sum())
    assert s @ ci <= b @ ci + 1e-9
    b0, s0 = sd.fleet_schedule(ci, jobs, ("rel", 0.0), len(ci))
    assert np.allclose(b0, s0)


def test_philly_mix_is_heavy_tailed():
    mix = sd.length_mix()
    assert mix.job_share.sum() == pytest.approx(1) and mix.energy_share.sum() == pytest.approx(1)
    assert mix.loc[1, "job_share"] > 0.7 and mix.loc[1, "energy_share"] < 0.01
    assert mix.loc[mix.index >= 24, "energy_share"].sum() > 0.85
    assert sd.cluster_gpus() == 2490
