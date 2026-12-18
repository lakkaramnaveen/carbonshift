"""Burn-in before you shift: a job's information is at its front, its energy at its back (F58).

Every carbon-aware model (Sukprasert et al., EuroSys'24; F1-F57 here) gives slack to a
*job*: the whole job may start later. But a job is not homogeneous in time. On a real
GPU cluster (Microsoft Philly, Jeon et al., ATC'19) a third of all GPU-hours end in
failure, and job failures have a strongly *decreasing hazard* (infant mortality: bad
configs, missing files, OOM at the first batch). Reliability engineering's answer to a
decreasing hazard is *burn-in*: run every unit briefly before deployment, because the
early minutes reveal most defects at little cost.

Applied to carbon-aware scheduling: run the first p minutes of every job at arrival
(burn-in), then checkpoint and defer the remainder to clean hours. Two quantities matter:

* information: the share of eventually-failing jobs whose failure is seen at once,
  F(p) = P(ttf <= p | failed);
* energy: the share of GPU-hours spent in burn-in, e(p) = sum g min(L, p) / sum g L,
  which earns no carbon saving.

Proposition (Lorenz dominance under DFR). Let N(p) be the failures with ttf <= p and
X(p) = sum_j min(L_j, p) the job-time exposure up to age p. Then dN/dX = h(p), the
failure hazard per unit of exposure at age p. If h is non-increasing, N is concave in
X, so the share of failures caught always exceeds the share of exposure spent:
N(p)/N(inf) >= X(p)/X(inf) for every p. Carbon retained by burn-in-then-defer is
about 1 - e_r(p), e_r = sum g min(L,p) r(L) / sum g L r(L) the *saving-weighted*
burn-in share (the burn-in hours forfeit their saving and fall on short jobs, which
save most per kWh; the remainder keeps the per-kWh saving of its own length).

Functions here are pure and work on the per-job Philly table (``slowdown.load_jobs``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .slowdown import rep_length, reduction

PROBES_MIN = (2, 5, 10, 30, 60)


# ---------------------------------------------------------------- information side
def hazard_table(jobs: pd.DataFrame, edges_h=(0, 1 / 60, 5 / 60, 10 / 60, 0.5, 1, 4, 24, 168, np.inf)) -> pd.DataFrame:
    """Discrete failure hazard per job-hour of exposure, by age band.

    Failure = status 'Failed' at run_h; every other job is censored at run_h.
    hazard = failures in band / job-hours of exposure in band (actuarial estimator).
    """
    L = jobs.run_h.to_numpy(dtype=float)
    fail = (jobs.status == "Failed").to_numpy()
    rows = []
    for lo, hi in zip(edges_h[:-1], edges_h[1:]):
        expo = np.clip(L, lo, hi) - lo
        expo = expo[L > lo].sum()
        n = int(((L > lo) & (L <= hi) & fail).sum())
        at_risk = int((L > lo).sum())
        rows.append({"lo_h": lo, "hi_h": hi, "at_risk": at_risk, "failures": n,
                     "exposure_job_h": float(expo),
                     "hazard_per_job_h": n / expo if expo > 0 else np.nan,
                     "cond_fail_prob": n / at_risk if at_risk else np.nan})
    return pd.DataFrame(rows)


def weibull_mle(t: np.ndarray, event: np.ndarray, iters: int = 200) -> tuple[float, float]:
    """Right-censored Weibull MLE (shape k, scale lam) by Newton on the profile likelihood.

    k < 1 means a decreasing hazard (infant mortality).
    """
    t = np.maximum(np.asarray(t, dtype=float), 1e-6)
    d = np.asarray(event, dtype=bool)
    r = d.sum()
    lt = np.log(t)

    def g(k):
        tk = t ** k
        return (tk * lt).sum() / tk.sum() - 1.0 / k - lt[d].mean()

    lo, hi = 1e-3, 20.0
    for _ in range(iters):  # bisection on the monotone profile score
        mid = 0.5 * (lo + hi)
        if g(mid) > 0:
            hi = mid
        else:
            lo = mid
    k = 0.5 * (lo + hi)
    lam = ((t ** k).sum() / r) ** (1.0 / k)
    return float(k), float(lam)


def lorenz(jobs: pd.DataFrame, probes_h: np.ndarray, weight: str = "gpu") -> pd.DataFrame:
    """Share of failures (and kills) revealed vs share of energy spent, for burn-in p.

    weight='gpu' measures energy in GPU-hours (g * min(L, p)); 'job' in job-hours.
    """
    L = jobs.run_h.to_numpy(dtype=float)
    g = jobs.gpus.to_numpy(dtype=float) if weight == "gpu" else np.ones(len(jobs))
    fail = (jobs.status == "Failed").to_numpy()
    kill = (jobs.status == "Killed").to_numpy()
    tot = (g * L).sum()
    rows = []
    for p in np.atleast_1d(probes_h):
        rows.append({"p_h": float(p), "p_min": float(p) * 60,
                     "energy_share": float((g * np.minimum(L, p)).sum() / tot),
                     "failures_caught": float((fail & (L <= p)).sum() / fail.sum()),
                     "kills_by_p": float((kill & (L <= p)).sum() / max(kill.sum(), 1)),
                     "failed_energy_caught": float((g * L)[fail & (L <= p)].sum() / (g * L)[fail].sum())})
    return pd.DataFrame(rows)


def dfr_dominance(jobs: pd.DataFrame, grid_h: np.ndarray | None = None) -> float:
    """min over p of [failure share caught - job-hour exposure share spent] (>= 0 under DFR)."""
    grid_h = np.geomspace(1 / 600, 2000, 200) if grid_h is None else grid_h
    lz = lorenz(jobs, grid_h, weight="job")
    return float((lz.failures_caught - lz.energy_share).min())


# ---------------------------------------------------------------- carbon side
def burnin_saving(ci: np.ndarray, jobs: pd.DataFrame, p_h: float, slack: int = 24,
                  cache: dict | None = None) -> dict[str, float]:
    """Energy-weighted saving of whole-job deferral vs burn-in-then-defer in one zone.

    Whole job: every job is interruptible with ``slack`` hours (per-arrival bound of
    ``temporal.shift_one_zone``, pooled over arrival hours, by representative length).
    Burn-in: the first min(L, p) hours run at arrival (no saving); the remainder L - p
    is deferred with the same slack and keeps the per-kWh saving of its own length.
    """
    cache = {} if cache is None else cache
    L = jobs.run_h.to_numpy(dtype=float)
    g = jobs.gpus.to_numpy(dtype=float)
    E = g * L

    def r(lengths):
        reps = rep_length(lengths)
        out = np.empty(len(reps))
        for u in np.unique(reps):
            if u not in cache:
                cache[u] = reduction(ci, int(u), slack, True)
            out[reps == u] = cache[u]
        return out

    rL = r(L)
    whole = (E * rL).sum() / E.sum()
    rem = np.maximum(L - p_h, 0.0)
    m = rem > 0
    burn = (g[m] * rem[m] * r(rem[m])).sum() / E.sum()
    e = (g * np.minimum(L, p_h)).sum() / E.sum()
    # saving-weighted burn-in share: burn-in hours fall on short jobs, which save most per kWh
    e_r = (g * np.minimum(L, p_h) * rL).sum() / (E * rL).sum() if whole else np.nan
    return {"whole": float(whole), "burnin": float(burn), "retained": float(burn / whole) if whole else np.nan,
            "closed_form": float(1 - e), "closed_form_weighted": float(1 - e_r), "energy_share": float(e)}


def discovery_delay(ci: np.ndarray, jobs: pd.DataFrame, p_h: float, slack: int = 24,
                    offset: int = 0, max_len: int = 168) -> dict[str, float]:
    """Extra hours before a failure is seen, whole-job deferral vs burn-in-then-defer.

    Each failed job (ttf = run_h <= max_len) arrives at floor(submit_h) + offset (mod
    the year) and runs in the ceil(L) cleanest hours of [a, a + ceil(L) + slack). Its
    failure is seen when cumulative runtime reaches ttf; the delay is that instant minus
    a - frac(submit) - ttf (what it would be if run at once). Under burn-in a failure
    with ttf <= p is seen with zero delay; later failures run p at once and the rest in
    the cleanest hours of the remainder's window.
    """
    f = jobs[(jobs.status == "Failed") & (jobs.run_h <= max_len)]
    n = len(ci)
    a0 = (np.floor(f.submit_h.to_numpy()).astype(int) + offset)
    ttf = f.run_h.to_numpy(dtype=float)

    def seen_at(a, t, start_used):
        """Wall-clock offset (h from a) at which cumulative runtime t is reached."""
        Lh = max(1, int(np.ceil(t - 1e-12)))
        hi = a + Lh + slack
        if hi > n:
            a = a % (n - Lh - slack - 1)
            hi = a + Lh + slack
        win = ci[a:hi]
        pick = np.sort(np.argpartition(win, Lh - 1)[:Lh])
        last = pick[Lh - 1]
        frac = t - (Lh - 1)
        return start_used + last + frac

    whole, burn = [], []
    for a, t in zip(a0 % n, ttf):
        dw = seen_at(a, t, 0.0) - t
        whole.append(dw)
        if t <= p_h:
            burn.append(0.0)
        else:
            # burn-in occupies [0, p); the remainder is scheduled from hour ceil(p)
            s0 = int(np.ceil(p_h))
            db = seen_at((a + s0) % n, t - p_h, s0) - t
            burn.append(max(db, 0.0))
    whole = np.asarray(whole)
    burn = np.asarray(burn)
    return {"n_failed": int(len(whole)), "mean_whole_h": float(whole.mean()), "mean_burnin_h": float(burn.mean()),
            "median_whole_h": float(np.median(whole)), "median_burnin_h": float(np.median(burn)),
            "share_zero_burnin": float((burn == 0).mean())}
