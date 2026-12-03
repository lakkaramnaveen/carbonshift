"""Deadlines are clocks, not durations: the phase law (F42).

Carbon-aware shifting studies give every job a *relative* slack ("finish within
24 h of arrival"). Real batch deadlines are *anchored* to the clock: "ready by
8 am", "done before the end of the day". Under an anchored deadline at local
hour D, the work arriving in hour t of the block that starts at D must be served
in [t, next D); the mean slack is 12 h whatever D is, and the longest window is
24 h. This module asks how much of the rolling-24 h saving an anchored deadline
keeps as a function of its *phase* D.

Within one block the feasible service vectors y (flexible kWh per hour) satisfy
the nested prefix constraints  sum_{tau<=t} y_tau <= A_t  (work cannot run before
it arrives), 0 <= y_t <= room_t, and sum y = A_T. Nested (laminar) prefix
constraints plus a box define a polymatroid, so the greedy that fills hours in
order of increasing carbon, each as far as every prefix constraint containing it
allows, is optimal for the linear carbon objective (Edmonds 1970). That greedy is
``anchored_served``; ``lp_anchored`` is an independent scipy LP used to check it.

Uncapped closed form (suffix-minimum law): each arrival waits for the cleanest
hour left in its block, so the saving per flexible kWh is
    mean_t ( c_t - min_{tau in [t, end of block)} c_tau ),
the area between the day's carbon curve and its running minimum taken from the
deadline backwards. Box corollary (reach law): for a day that is clean (c0) for
w consecutive hours and dirty (c1) otherwise, with the clean window starting
``a`` hours after the deadline, the anchored deadline keeps
    a / (24 - w)
of the rolling-24 h saving: the share of the dirty hours that lie *before* the
clean window. It keeps everything when the clean window ends at the deadline and
nothing when the clean window starts at it.

Local time is mean solar time from the hub longitude (round(lon / 15) hours from
UTC), which can differ from civil time by one to two hours.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .cooling import HUBS

T = 24


def utc_offset(zone: str) -> int:
    """Hours to add to UTC to get (mean solar) local time at the zone's hub."""
    return int(round(HUBS[zone][2] / 15.0))


def blocks(ci: np.ndarray, deadline_local: int, offset: int) -> np.ndarray:
    """(days, 24) carbon array; column 0 is the hour starting at the deadline.

    ``ci`` is an hourly UTC series that starts at 00 UTC. Partial blocks at both
    ends are dropped.
    """
    ci = np.asarray(ci, dtype=float)
    start = (deadline_local - offset) % T
    n = (len(ci) - start) // T
    return ci[start:start + T * n].reshape(n, T)


def arrival_shape(kind: str, deadline_local: int) -> np.ndarray:
    """Flexible arrivals per hour of the block (mean 1), in block order.

    ``flat``: uniform. ``workday``: all flexible work is submitted 09-17 local.
    """
    if kind == "flat":
        return np.ones(T)
    if kind == "workday":
        local_hour = (deadline_local + np.arange(T)) % T
        a = ((local_hour >= 9) & (local_hour < 17)).astype(float)
        return a * T / a.sum()
    raise ValueError(kind)


def anchored_served(cb: np.ndarray, arrivals: np.ndarray, room) -> np.ndarray:
    """Carbon-optimal flexible service per block hour (polymatroid greedy).

    cb: (days, 24) carbon; arrivals: (24,) flexible kWh arriving each hour;
    room: scalar or (24,) flexible service limit per hour (np.inf = uncapped).
    """
    cb = np.asarray(cb, dtype=float)
    D = cb.shape[0]
    A = np.cumsum(np.asarray(arrivals, dtype=float))
    room = np.broadcast_to(np.asarray(room, dtype=float), (T,))
    if np.isfinite(room).all() and room.sum() < A[-1] - 1e-9:
        raise ValueError("cap too small to serve the day's work")
    y = np.zeros((D, T))
    order = np.argsort(cb, axis=1, kind="stable")
    rows = np.arange(D)
    for k in range(T):
        t = order[:, k]
        slack = A[None, :] - np.cumsum(y, axis=1)
        sufmin = np.minimum.accumulate(slack[:, ::-1], axis=1)[:, ::-1]
        y[rows, t] = np.maximum(np.minimum(room[t], sufmin[rows, t]), 0.0)
    return y


def anchored_saving(ci: np.ndarray, phi: float, cap, deadline_local: int, offset: int,
                    shape: str = "flat") -> float:
    """Saving in g per kWh of mean load (flexible share phi, total cap in mean-load units)."""
    cb = blocks(ci, deadline_local, offset)
    arr = phi * arrival_shape(shape, deadline_local)
    room = np.inf if np.isinf(cap) else cap - (1.0 - phi)
    y = anchored_served(cb, arr, room)
    return float(((cb * arr[None, :]).sum() - (cb * y).sum()) / cb.size)


def suffix_min_saving(cb: np.ndarray) -> float:
    """Uncapped anchored saving per flexible kWh, flat arrivals (closed form)."""
    cb = np.asarray(cb, dtype=float)
    sufmin = np.minimum.accumulate(cb[:, ::-1], axis=1)[:, ::-1]
    return float((cb - sufmin).mean())


def box_kept(a: float, w: float) -> float:
    """Reach law: share of the rolling-24 h saving kept for a box day (see module doc)."""
    if not 0 <= a <= T - w:
        raise ValueError("clean window must lie inside the block")
    return a / (T - w)


def lp_anchored(cb_day: np.ndarray, arrivals: np.ndarray, room) -> np.ndarray:
    """Independent check: per-arrival transport LP for one block (x[i, j], j >= i)."""
    cb_day = np.asarray(cb_day, dtype=float)
    arrivals = np.asarray(arrivals, dtype=float)
    room = np.broadcast_to(np.asarray(room, dtype=float), (T,))
    pairs = [(i, j) for i in range(T) for j in range(i, T)]
    c = np.array([cb_day[j] for _, j in pairs])
    n = len(pairs)
    rows_eq, rows_ub = [], []
    for k, (i, j) in enumerate(pairs):
        rows_eq.append((i, k))
        rows_ub.append((j, k))
    A_eq = sparse.csr_matrix((np.ones(n), ([r for r, _ in rows_eq], [k for _, k in rows_eq])), shape=(T, n))
    A_ub = sparse.csr_matrix((np.ones(n), ([r for r, _ in rows_ub], [k for _, k in rows_ub])), shape=(T, n))
    finite = np.isfinite(room)
    res = linprog(c, A_ub=A_ub[finite] if finite.any() else None,
                  b_ub=room[finite] if finite.any() else None,
                  A_eq=A_eq, b_eq=arrivals, bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    y = np.zeros(T)
    for k, (_, j) in enumerate(pairs):
        y[j] += res.x[k]
    return y


def mean_delay_anchored(arrivals: np.ndarray, served: np.ndarray) -> float:
    """Little's law: mean wait (h) = mean backlog / mean arrival rate, per block."""
    arrivals = np.asarray(arrivals, dtype=float)
    served = np.atleast_2d(served)
    B = np.cumsum(arrivals)[None, :] - np.cumsum(served, axis=1)
    return float(B.sum(axis=1).mean() / arrivals.sum())
