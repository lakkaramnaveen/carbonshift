"""F53: pausing is level-crossing. What suspend/resume is worth once pauses cost something.

Sukprasert et al. (EuroSys'24) value interruptibility with free, unlimited
suspend/resume: an interruptible job of ``J`` hours runs in the ``J`` cleanest
hours of its window ``[i, i+S+J)``. That optimum is a *threshold set*
``{t : c_t <= theta}``, so the number of blocks it runs in is the number of
times the carbon signal crosses ``theta`` inside the window. On an hourly
signal most of those crossings are hour-to-hour jitter, and each one buys
very little.

This module computes, exactly, for every arrival:

* ``costed(ci, J, S, kappa)``: the clairvoyant optimum when each resume after
  the first start costs ``kappa`` hours of the job's power at the resume
  hour's intensity (state restore / warm-up). ``kappa = 0`` is Sukprasert's
  interruptible bound (ties broken toward fewer blocks); ``kappa = inf`` is
  their deferral bound (one contiguous block). DP over (hours done, running).
* ``budgeted(ci, J, S, K)``: the optimum with at most ``K`` blocks
  (``K = 1`` is deferral).
* ``rice_segments``: an independent prediction of the free optimum's block
  count from the discrete-time Rice formula for a Gaussian process with the
  window's variance and lag-1 autocorrelation.

Windows and edge handling follow ``temporal.shift_one_zone`` (finite slack:
arrivals ``0 .. T-J-1``, windows padded with +inf at the end of the year).
All emissions are in g per kWh of job power summed over the job, as in
``temporal``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def windows(ci: np.ndarray, job: int, slack: int, stride: int = 1) -> np.ndarray:
    """(arrivals x (slack+job)) matrix of window intensities, +inf past the year's end."""
    ci = np.asarray(ci, dtype=float)
    n = len(ci) - job
    pad = np.concatenate((ci, np.full(slack, np.inf)))
    return sliding_window_view(pad, slack + job)[:n:stride]


@dataclass(frozen=True)
class PauseResult:
    cost: np.ndarray  # emissions incl. resume overhead, per arrival
    run: np.ndarray  # emissions of the run hours only
    blocks: np.ndarray  # number of contiguous run blocks


def costed(W: np.ndarray, job: int, kappa: float) -> PauseResult:
    """Exact optimum with a resume overhead of ``kappa`` job-hours per extra block.

    ``W`` is (arrivals x window) as returned by :func:`windows`. Ties in cost
    are broken toward fewer blocks.
    """
    W = np.atleast_2d(np.asarray(W, dtype=float))
    A, T = W.shape
    inf = np.inf
    H = job + 1
    # state arrays (A x H): cost, run-emission, blocks; idle (0) and running (1)
    c0 = np.full((A, H), inf)
    c0[:, 0] = 0.0
    c1 = np.full((A, H), inf)
    r0 = np.zeros((A, H))
    r1 = np.zeros((A, H))
    b0 = np.zeros((A, H))
    b1 = np.zeros((A, H))
    started = np.arange(H) > 0  # a resume (not the first start) when h > 0
    for t in range(T):
        x = W[:, t][:, None]
        pen = np.where(started[None, :], kappa * x, 0.0) if kappa > 0 else 0.0
        # run this hour: from running (no penalty) or from idle (penalty, +1 block)
        a_cost = c1[:, :-1]
        b_cost = c0[:, :-1] + (pen[:, :-1] if kappa > 0 else 0.0)
        a_bl = b1[:, :-1]
        b_bl = b0[:, :-1] + 1
        take_a = (a_cost < b_cost) | ((a_cost == b_cost) & (a_bl <= b_bl))
        n1c = np.full((A, H), inf)
        n1r = np.zeros((A, H))
        n1b = np.zeros((A, H))
        n1c[:, 1:] = np.where(take_a, a_cost, b_cost) + x
        n1r[:, 1:] = np.where(take_a, r1[:, :-1], r0[:, :-1]) + x
        n1b[:, 1:] = np.where(take_a, a_bl, b_bl)
        # idle this hour
        take0 = (c0 < c1) | ((c0 == c1) & (b0 <= b1))
        n0c = np.where(take0, c0, c1)
        n0r = np.where(take0, r0, r1)
        n0b = np.where(take0, b0, b1)
        c0, r0, b0, c1, r1, b1 = n0c, n0r, n0b, n1c, n1r, n1b
    fin0 = (c0[:, job] < c1[:, job]) | ((c0[:, job] == c1[:, job]) & (b0[:, job] <= b1[:, job]))
    return PauseResult(
        np.where(fin0, c0[:, job], c1[:, job]),
        np.where(fin0, r0[:, job], r1[:, job]),
        np.where(fin0, b0[:, job], b1[:, job]),
    )


def budgeted(W: np.ndarray, job: int, K: int) -> np.ndarray:
    """Minimum run emissions using at most ``K`` contiguous blocks (no overhead)."""
    W = np.atleast_2d(np.asarray(W, dtype=float))
    A, T = W.shape
    H = job + 1
    inf = np.inf
    v0 = np.full((A, H, K + 1), inf)  # idle; [h, k] = hours done, blocks started
    v0[:, 0, 0] = 0.0
    v1 = np.full((A, H, K + 1), inf)
    for t in range(T):
        x = W[:, t][:, None, None]
        n1 = np.full((A, H, K + 1), inf)
        cont = v1[:, :-1, :]
        new = np.full((A, H - 1, K + 1), inf)
        new[:, :, 1:] = v0[:, :-1, :-1]
        n1[:, 1:, :] = np.minimum(cont, new) + x
        v0 = np.minimum(v0, v1)
        v1 = n1
    return np.minimum(v0[:, job, :], v1[:, job, :]).min(axis=1)


def free_blocks(W: np.ndarray, job: int) -> np.ndarray:
    """Blocks of the free (kappa = 0) optimum, from the threshold set directly.

    Independent of the DP: mark the ``job`` cheapest hours (stable order, so
    among equal values the earliest are taken) and count runs of marks. With
    ties this can exceed the DP's fewest-block tie-break; on real data it
    matches it almost everywhere.
    """
    W = np.atleast_2d(np.asarray(W, dtype=float))
    idx = np.argsort(W, axis=1, kind="stable")[:, :job]
    m = np.zeros(W.shape, dtype=bool)
    np.put_along_axis(m, idx, True, axis=1)
    starts = m[:, 0].astype(int) + (m[:, 1:] & ~m[:, :-1]).sum(axis=1)
    return starts


def rice_segments(W: np.ndarray, job: int) -> float:
    """Discrete-time Rice prediction of the mean free-optimum block count.

    Treat the window as a stationary Gaussian process with the windows' mean
    variance ``l0`` and mean squared hourly increment ``l2``, so the lag-1
    correlation is ``rho = 1 - l2 / (2 l0)``. The optimum runs below the
    ``q = J/(S+J)`` quantile ``u``. Blocks = P(start below) + number of
    down-crossings of ``u`` = ``q + (T-1) P(X_t > u, X_{t+1} <= u)``.
    """
    from scipy.stats import multivariate_normal, norm

    W = np.atleast_2d(np.asarray(W, dtype=float))
    W = W[np.isfinite(W).all(axis=1)]
    T = W.shape[1]
    q = job / T
    if q >= 1:
        return 1.0
    l0 = W.var(axis=1).mean()
    l2 = (np.diff(W, axis=1) ** 2).mean()
    if l0 <= 0:
        return 1.0
    rho = float(np.clip(1 - l2 / (2 * l0), -0.999999, 0.999999))
    u = norm.ppf(q)
    # P(X > u, Y <= u) = P(Y <= u) - P(X <= u, Y <= u)
    both = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([u, u])
    down = q - both
    return float(q + (T - 1) * down)


def milp_costed(w: np.ndarray, job: int, kappa: float) -> float:
    """Reference MILP for one window (tests): run x_t, resume y_t >= x_t - x_{t-1}."""
    from scipy.optimize import LinearConstraint, milp

    w = np.asarray(w, dtype=float)
    T = len(w)
    # variables: run x_t, costed resume s_t, free first start f_t with
    # s_t + f_t >= x_t - x_{t-1} (x_{-1} = 0), sum f <= 1 and x_t <= sum_{tau<=t} f_tau.
    n = 3 * T
    cobj = np.concatenate((w, kappa * w, np.zeros(T)))
    rows, lb, ub = [], [], []
    for t in range(T):
        r = np.zeros(n)
        r[t] = -1
        if t > 0:
            r[t - 1] = 1
        r[T + t] = 1
        r[2 * T + t] = 1
        rows.append(r)
        lb.append(0)
        ub.append(np.inf)
    r = np.zeros(n)
    r[:T] = 1
    rows.append(r)
    lb.append(job)
    ub.append(job)
    r = np.zeros(n)
    r[2 * T :] = 1
    rows.append(r)
    lb.append(0)
    ub.append(1)
    for t in range(T):  # the free start is the first one: no run before it
        r = np.zeros(n)
        r[t] = 1
        r[2 * T : 2 * T + t + 1] = -1
        rows.append(r)
        lb.append(-np.inf)
        ub.append(0)
    res = milp(
        cobj,
        constraints=LinearConstraint(np.array(rows), lb, ub),
        integrality=np.ones(n),
        bounds=(0, 1),
    )
    return float(res.fun)


def costed_to_year_end(ci: np.ndarray, job: int, kappa: float) -> PauseResult:
    """One-year slack (window = arrival .. end of year) for every arrival, by one backward DP.

    Arrivals ``0 .. T-J`` as in ``temporal.shift_one_zone``. State: hours still
    to run ``h`` and whether the previous hour ran; the first start (``h = J``)
    is free, every later resume costs ``kappa`` job-hours at that hour.
    """
    ci = np.asarray(ci, dtype=float)
    T = len(ci)
    H = job + 1
    inf = np.inf
    g = np.full(H, inf)  # previous hour idle
    g[0] = 0.0
    r = g.copy()  # previous hour running
    gr, rr = np.zeros(H), np.zeros(H)  # run emissions
    gb, rb = np.zeros(H), np.zeros(H)  # blocks
    resume = np.arange(H) < job  # starting with h < J remaining is a resume
    out_c = np.empty(T - job + 1)
    out_r = np.empty(T - job + 1)
    out_b = np.empty(T - job + 1)
    for t in range(T - 1, -1, -1):
        x = ci[t]
        # from idle: idle on, or start running (penalty if resume, +1 block)
        run_c = np.full(H, inf)
        run_c[1:] = x + np.where(resume[1:], kappa * x, 0.0) + r[:-1]
        run_r = np.zeros(H)
        run_r[1:] = x + rr[:-1]
        run_b = np.zeros(H)
        run_b[1:] = 1 + rb[:-1]
        tg = (g < run_c) | ((g == run_c) & (gb <= run_b))
        ng, ngr, ngb = np.where(tg, g, run_c), np.where(tg, gr, run_r), np.where(tg, gb, run_b)
        # from running: stop (idle onwards, no block yet counted) or continue (same block)
        cont_c = np.full(H, inf)
        cont_c[1:] = x + r[:-1]
        cont_b = np.zeros(H)
        cont_b[1:] = rb[:-1]
        tr = (g < cont_c) | ((g == cont_c) & (gb <= cont_b))
        nr = np.where(tr, g, cont_c)
        nrr = np.where(tr, gr, run_r)
        nrb = np.where(tr, gb, cont_b)
        g, gr, gb, r, rr, rb = ng, ngr, ngb, nr, nrr, nrb
        if t <= T - job:
            out_c[t], out_r[t], out_b[t] = g[job], gr[job], gb[job]
    return PauseResult(out_c, out_r, out_b)
