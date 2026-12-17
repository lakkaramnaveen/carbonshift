"""Flexibility in the wrong unit: absolute slack versus slowdown (F57).

Every carbon-aware study, including Sukprasert et al. (EuroSys'24), gives each job an
*absolute* slack: 24 h, a week, a year, whatever the job's length. Queueing theory
measures waiting relative to service time, as *slowdown* (response time / run time;
Harchol-Balter's fairness criterion). The two units disagree exactly where the energy
is: on a real GPU cluster (Microsoft Philly, Jeon et al., ATC'19) 72% of jobs run
under an hour and burn 0.8% of the GPU-hours, while jobs over a day are 6% of jobs and
89% of the GPU-hours. A 24 h slack is a slowdown bound of ~70 for the median job and
~1.1 for a week-long one: it spends the users' patience on the jobs with no energy.

This module evaluates slack *policies* on the real job-length mix:

* ``("abs", s)``      every job gets s hours (the field's convention),
* ``("rel", kappa)``  every job gets round(kappa * L) hours: slowdown <= 1 + kappa,
* ``("mice", Lmax, s)`` only jobs up to Lmax hours get s hours (the common practice of
  deferring short CI / batch jobs).

Savings use the exact per-arrival bounds of ``temporal.shift_one_zone`` (uncapped,
perfect foresight, pooled over all arrival hours), weighted by GPU-hours (energy) or
by job count. ``expected_shortfall_law`` is the closed form for long jobs: with
relative slack kappa, an interruptible job of length L >> 1 day keeps the cleanest
p = 1/(1+kappa) of its window, so its saving is the expected shortfall (CVaR, finance)
of the carbon signal around its moving mean at level p, independent of L.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .temporal import shift_one_zone

DIR = Path(__file__).resolve().parents[2] / "data" / "philly"
REP_LENGTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, 72, 96, 128, 168, 256, 384, 512, 768, 1024)


@lru_cache(maxsize=1)
def load_jobs() -> pd.DataFrame:
    """Per-job Philly table (see scripts/philly_extract.py)."""
    return pd.read_csv(DIR / "philly_jobs.csv.gz")


def cluster_gpus() -> int:
    return int(pd.read_csv(DIR / "philly_cluster.csv").gpus.iloc[0])


def rep_length(run_h, reps=REP_LENGTHS) -> np.ndarray:
    """Nearest representative length (log distance) to ceil(run_h), at least 1 h."""
    L = np.maximum(1.0, np.ceil(np.asarray(run_h, dtype=float)))
    r = np.asarray(reps, dtype=float)
    idx = np.abs(np.log(L)[:, None] - np.log(r)[None, :]).argmin(axis=1)
    return r[idx].astype(int)


def length_mix(jobs: pd.DataFrame | None = None, reps=REP_LENGTHS) -> pd.DataFrame:
    """Job count and GPU-hour share per representative length."""
    jobs = load_jobs() if jobs is None else jobs
    d = pd.DataFrame({"L": rep_length(jobs.run_h, reps), "gpu_h": jobs.gpu_h})
    t = d.groupby("L").agg(jobs=("gpu_h", "size"), gpu_h=("gpu_h", "sum")).reindex(list(reps), fill_value=0)
    t["job_share"] = t.jobs / t.jobs.sum()
    t["energy_share"] = t.gpu_h / t.gpu_h.sum()
    return t


def policy_slack(policy: tuple, L) -> np.ndarray:
    """Slack in hours granted to jobs of length L (hours) under a policy."""
    L = np.asarray(L, dtype=float)
    kind = policy[0]
    if kind == "abs":
        return np.full(L.shape, int(policy[1]))
    if kind == "rel":
        return np.rint(policy[1] * L).astype(int)
    if kind == "mice":
        return np.where(L <= policy[1], int(policy[2]), 0)
    raise ValueError(policy)


def reduction(ci: np.ndarray, L: int, s: int, interruptible: bool = True) -> float:
    """Pooled relative reduction 1 - sum(shifted)/sum(baseline) over all arrivals."""
    if s <= 0:
        return 0.0
    r = shift_one_zone(ci, int(L), int(s))
    x = r.interrupt if interruptible else r.defer
    return float(1.0 - x.sum() / r.baseline.sum())


def evaluate(ci_matrix: np.ndarray, zones: list[str], mix: pd.DataFrame, policy: tuple,
             interruptible: bool = True) -> pd.DataFrame:
    """Per zone: energy-weighted and job-weighted saving (fraction) under a policy."""
    Ls = mix.index.to_numpy()
    S = policy_slack(policy, Ls)
    cache: dict[tuple[int, int], np.ndarray] = {}
    rows = []
    for j, z in enumerate(zones):
        ci = ci_matrix[:, j]
        red = np.array([reduction(ci, L, s, interruptible) for L, s in zip(Ls, S)])
        cache[j] = red
        rows.append({"zone": z,
                     "energy_weighted": float(red @ mix.energy_share.to_numpy()),
                     "job_weighted": float(red @ mix.job_share.to_numpy())})
    return pd.DataFrame(rows).set_index("zone")


def reduction_table(ci_matrix: np.ndarray, zones: list[str], policy: tuple, reps=REP_LENGTHS,
                    interruptible: bool = True) -> pd.DataFrame:
    """Zone x length matrix of reductions under a policy."""
    Ls = np.asarray(reps)
    S = policy_slack(policy, Ls)
    return pd.DataFrame([[reduction(ci_matrix[:, j], L, s, interruptible) for L, s in zip(Ls, S)]
                         for j in range(len(zones))], index=zones, columns=Ls)


def waiting_stats(jobs: pd.DataFrame, policy: tuple) -> dict[str, float]:
    """What a policy asks of users: slack (h) and slowdown bound 1 + s/run_h.

    Slowdown uses the job's real run time (at least 1 minute) and the slack its
    representative length receives.
    """
    L = rep_length(jobs.run_h)
    s = policy_slack(policy, L).astype(float)
    run = np.maximum(jobs.run_h.to_numpy(), 1 / 60)
    slow = 1 + s / run
    w = jobs.gpu_h.to_numpy() / jobs.gpu_h.sum()
    return {"mean_slack_h": float(s.mean()), "median_slack_h": float(np.median(s)),
            "share_jobs_delayable": float((s > 0).mean()),
            "median_slowdown": float(np.median(slow)), "p90_slowdown": float(np.quantile(slow, 0.9)),
            "energy_weighted_slack_h": float(s @ w)}


def moving_mean(ci: np.ndarray, window: int) -> np.ndarray:
    """Centred moving mean with edge shrinkage (valid everywhere)."""
    c = np.concatenate(([0.0], np.cumsum(ci)))
    n = len(ci)
    h = window // 2
    lo = np.clip(np.arange(n) - h, 0, n)
    hi = np.clip(np.arange(n) - h + window, 0, n)
    return (c[hi] - c[lo]) / (hi - lo)


def expected_shortfall_law(ci: np.ndarray, L: int, kappa: float) -> float:
    """Closed form for long interruptible jobs under relative slack kappa.

    The job keeps the cleanest p = 1/(1+kappa) of a (1+kappa)L window, so its relative
    saving is -E[r | r <= Q_p(r)] / mean(c), r = c - moving mean over the window: the
    lower expected shortfall of the de-trended signal at level p.
    """
    if kappa <= 0:
        return 0.0
    W = int(round((1 + kappa) * L))
    r = ci - moving_mean(ci, W)
    p = 1.0 / (1.0 + kappa)
    q = np.quantile(r, p)
    return float(-r[r <= q].mean() / ci.mean())


def fleet_schedule(ci: np.ndarray, jobs: pd.DataFrame, policy: tuple, hours: int,
                   offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """GPU demand per hour when every job runs at arrival vs in its cleanest hours.

    Jobs (interruptible, hourly resolution, run_h rounded up) arrive at their trace
    submission hour + ``offset`` into ``ci``; each one independently picks the
    ceil(run_h) cleanest hours of its window [a, a + L + s), as the per-job bound
    assumes. Returns (baseline, shifted) GPU demand per hour over ``hours``.
    Jobs whose window runs past ``hours`` keep their baseline schedule.
    """
    base = np.zeros(hours)
    shift = np.zeros(hours)
    L = np.maximum(1, np.ceil(jobs.run_h.to_numpy())).astype(int)
    s = policy_slack(policy, rep_length(jobs.run_h))
    a = (np.floor(jobs.submit_h.to_numpy()).astype(int) + offset)
    g = jobs.gpus.to_numpy() * jobs.run_h.to_numpy() / L  # GPU-hours spread over L hourly slots
    for ai, Li, si, gi in zip(a, L, s, g):
        if ai < 0 or ai + Li > hours:
            continue
        base[ai:ai + Li] += gi
        end = ai + Li + si
        if si <= 0 or end > hours:
            shift[ai:ai + Li] += gi
            continue
        win = ci[ai:end]
        pick = np.argpartition(win, Li - 1)[:Li]
        shift[ai + pick] += gi
    return base, shift
