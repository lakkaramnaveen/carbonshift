import numpy as np
import pandas as pd

from carbonshift import burnin as b


def _jobs(run_h, status=None, gpus=None, submit=None):
    n = len(run_h)
    return pd.DataFrame({"submit_h": np.arange(n, dtype=float) * 7.3 if submit is None else submit,
                         "wait_h": 0.0, "run_h": np.asarray(run_h, float),
                         "gpu_h": np.asarray(run_h, float) * (1 if gpus is None else np.asarray(gpus)),
                         "gpus": 1.0 if gpus is None else np.asarray(gpus, float),
                         "status": ["Failed"] * n if status is None else status})


def test_weibull_mle_recovers_shape_with_censoring():
    rng = np.random.default_rng(0)
    t = 50.0 * rng.weibull(0.4, 20000)
    c = 50.0 * rng.weibull(1.0, 20000) * 3
    obs = np.minimum(t, c)
    k, lam = b.weibull_mle(obs, t <= c)
    assert abs(k - 0.4) < 0.02
    assert abs(lam / 50.0 - 1) < 0.1


def test_hazard_table_counts_and_exposure():
    j = _jobs([0.01, 0.5, 2.0, 30.0], status=["Failed", "Pass", "Failed", "Killed"])
    h = b.hazard_table(j, edges_h=(0, 1, np.inf))
    assert list(h.failures) == [1, 1]
    assert np.isclose(h.exposure_job_h.iloc[0], 0.01 + 0.5 + 1 + 1)
    assert np.isclose(h.exposure_job_h.iloc[1], 1.0 + 29.0)


def test_lorenz_dominance_under_decreasing_hazard():
    rng = np.random.default_rng(1)
    t = 10 * rng.weibull(0.5, 5000)
    st = np.where(rng.random(5000) < 0.4, "Failed", "Pass")
    j = _jobs(t, status=list(st))
    assert b.dfr_dominance(j) >= -0.02  # sampling noise only
    lz = b.lorenz(j, np.array([0.1, 1.0]), weight="job")
    assert (lz.failures_caught >= lz.energy_share - 0.02).all()


def test_lorenz_energy_share_is_exact():
    j = _jobs([0.1, 1.0, 10.0], gpus=[1, 2, 4], status=["Failed", "Pass", "Failed"])
    lz = b.lorenz(j, np.array([0.5]))
    assert np.isclose(lz.energy_share.iloc[0], (0.1 + 2 * 0.5 + 4 * 0.5) / (0.1 + 2 + 40))
    assert np.isclose(lz.failures_caught.iloc[0], 0.5)


def test_burnin_saving_limits():
    rng = np.random.default_rng(2)
    ci = 300 + 100 * np.sin(np.arange(24 * 60) * 2 * np.pi / 24) + rng.normal(0, 5, 24 * 60)
    j = _jobs([0.2, 3.0, 30.0, 100.0], gpus=[1, 1, 2, 8])
    r0 = b.burnin_saving(ci, j, 0.0)
    assert np.isclose(r0["retained"], 1.0)
    r = b.burnin_saving(ci, j, 0.5)
    assert 0 < r["retained"] < 1
    assert abs(r["retained"] - r["closed_form_weighted"]) < 0.05
    rbig = b.burnin_saving(ci, j, 1000.0)
    assert np.isclose(rbig["burnin"], 0.0) and np.isclose(rbig["energy_share"], 1.0)


def test_discovery_delay_monotone_signals():
    n = 24 * 30
    j = _jobs([0.1, 0.5, 2.0], submit=np.array([10.0, 50.0, 100.0]))
    up = b.discovery_delay(np.arange(n, dtype=float), j, 1 / 6, slack=24)
    assert np.isclose(up["mean_whole_h"], 0.0)  # cleanest hours come first: no delay
    down = b.discovery_delay(-np.arange(n, dtype=float), j, 1 / 6, slack=24)
    assert np.isclose(down["mean_whole_h"], 24.0)  # cleanest hours are last: full slack
    # burn-in reveals the 6-minute failure at once; the others still wait
    assert down["share_zero_burnin"] == 1 / 3
    assert down["mean_burnin_h"] < down["mean_whole_h"]
