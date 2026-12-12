"""Slack cuts work: carbon-aware shifting of *superseding* work (F52).

Every carbon-aware model so far (Sukprasert et al., and F3-F51 here) treats a
job's energy as invariant to when it runs: slack can only *move* work. A large
class of data-centre work is *superseding*: a CI build of the branch head, a
cache / index / materialised-view rebuild, a model refresh on the latest data,
a dashboard recompute. A run processes the *current* state, so one run covers
every trigger that arrived before it. Slack then has two dividends: running in
cleaner hours (timing) and running *less often* (coalescing).

Model (hourly grid). ``n[t]`` triggers arrive in hour t. Each trigger arriving in
hour a must be covered by a run in hours [a, a + s] (slack s hours). A run in hour
r covers every trigger that arrived in hours <= r and is not yet covered. A run
costs ``e0`` (the superseding part: independent of how many triggers it covers)
plus ``e1`` per covered trigger (the additive part). Units: e0 + e1 = 1, so the
run-on-arrival baseline uses one unit of energy per trigger. Emissions of a run
in hour r are c_r times its energy. Runs are small next to the facility, so no
power cap binds (the capped water-filling of F21/F22 applies to the additive
part only).

Policies
--------
* ``immediate``      : every trigger runs on arrival, alone.
* ``timing_only``    : the standard carbon-aware scheduler: every trigger runs
                       alone at the cleanest hour of its window (no coalescing).
* ``lazy``           : carbon-blind coalescing: run at a + s, a the oldest
                       pending trigger (the 'debounce' rule).
* ``greedy``         : carbon-aware coalescing done the intuitive way: when a
                       batch opens at a, run at the cleanest hour of [a, a + s].
* ``optimal``        : offline optimum (dynamic programme below).

Optimal policy: a dynamic programme in the style of Wagner & Whitin (1958)
lot sizing, with the grid's carbon intensity as a time-varying setup cost.
F(t) = minimum emissions to cover every trigger in hours <= t with the last run
in hour t:
    F(t) = e0 c_t + min_{t' in [L(t), t-1]} [ F(t') + e1 c_t (N_t - N_t') ]
where N is the cumulative trigger count and L(t) the last trigger hour < t - s
(the previous run may not leave a trigger uncovered for more than s hours);
t' = -1 is a virtual start with F = N = 0. ``lp_optimal`` is an independent
integer programme (scipy ``milp``) used to check it on small instances.

Closed forms (discrete-hour versions, used as independent checks):
* lazy run rate with Bernoulli trigger hours (probability p = 1 - exp(-lambda)):
  a renewal cycle is 1/p hours of waiting for the first trigger plus s hours, so
  runs per hour = 1 / (s + 1/p) and the energy kept is 1 / (lambda (s + 1/p)),
  which tends to 1 / (1 + lambda s) for small lambda (the continuous-time law).
* the coalescing dividend beats the timing dividend tau(s) when
  lambda s > tau / (1 - tau) (continuous-time law, superseding work).
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- arrivals
def poisson_triggers(T: int, rate, rng: np.random.Generator) -> np.ndarray:
    """Trigger counts per hour; ``rate`` is a scalar or a length-T array."""
    lam = np.broadcast_to(np.asarray(rate, dtype=float), (T,))
    return rng.poisson(lam).astype(np.int64)


def workday_rate(T: int, mean_rate: float, offset: int, start_weekday: int = 2,
                 day_share: float = 0.8) -> np.ndarray:
    """Hourly rate with ``day_share`` of triggers in local 09-18 on weekdays.

    ``offset`` = hours to add to UTC for local time; the series starts at
    00 UTC on a day of week ``start_weekday`` (0 = Monday; 2020-01-01 = Wed).
    The mean over the series equals ``mean_rate``.
    """
    t = np.arange(T) + offset
    hour = t % 24
    dow = (start_weekday + t // 24) % 7
    work = (hour >= 9) & (hour < 18) & (dow < 5)
    w = np.where(work, day_share / max(work.mean(), 1e-9),
                 (1 - day_share) / max((~work).mean(), 1e-9))
    return mean_rate * w


# ---------------------------------------------------------------- helpers
def window_min(ci: np.ndarray, s: int) -> tuple[np.ndarray, np.ndarray]:
    """For each hour a: min of ci[a..a+s] (truncated at the end) and its
    earliest argmin. ``ci`` is (T,) or (T, Z)."""
    ci = np.asarray(ci, dtype=float)
    T = ci.shape[0]
    pad = np.concatenate([ci, np.full((s,) + ci.shape[1:], np.inf)])
    stack = np.stack([pad[k:k + T] for k in range(s + 1)])  # (s+1, T, ...)
    k = np.argmin(stack, axis=0)
    return np.take_along_axis(stack, k[None], 0)[0], np.arange(T).reshape(
        (T,) + (1,) * (ci.ndim - 1)) + k


def _last_trigger_before(n: np.ndarray) -> np.ndarray:
    """last[t] = max{a < t : n[a] > 0}, or -1."""
    T = len(n)
    idx = np.where(n > 0, np.arange(T), -1)
    run = np.maximum.accumulate(idx)
    out = np.full(T, -1, dtype=np.int64)
    out[1:] = run[:-1]
    return out


# ---------------------------------------------------------------- policies
def immediate(ci, n, e0=1.0, e1=0.0):
    ci = np.asarray(ci, float)
    em = (n.reshape((-1,) + (1,) * (ci.ndim - 1)) * ci).sum(0) * (e0 + e1)
    return em, float(n.sum() * (e0 + e1))


def timing_only(ci, n, s, e0=1.0, e1=0.0):
    """Every trigger alone at the cleanest hour of its window."""
    m, _ = window_min(ci, s)
    em = (n.reshape((-1,) + (1,) * (m.ndim - 1)) * m).sum(0) * (e0 + e1)
    return em, float(n.sum() * (e0 + e1))


def _simulate(ci: np.ndarray, n: np.ndarray, s: int, e0: float, e1: float,
              pick) -> tuple[float, int]:
    """Batch simulator for one zone; ``pick(a)`` returns the run hour for a
    batch whose oldest trigger is in hour a."""
    T = len(n)
    trig = np.flatnonzero(n)
    N = np.concatenate([[0], np.cumsum(n)])  # N[t] = triggers in hours < t
    em, runs, i, covered = 0.0, 0, 0, 0
    while i < len(trig):
        a = trig[i]
        r = min(pick(a), T - 1)
        k = N[r + 1] - covered  # triggers covered by this run
        em += ci[r] * (e0 + e1 * k)
        covered += k
        runs += 1
        i = np.searchsorted(trig, r + 1)
    return em, runs


def lazy(ci, n, s, e0=1.0, e1=0.0):
    """Carbon-blind coalescing: run s hours after the oldest pending trigger."""
    ci = np.asarray(ci, float)
    em, runs = _simulate(ci, n, s, e0, e1, lambda a: a + s)
    return em, runs * e0 + n.sum() * e1


def greedy(ci, n, s, e0=1.0, e1=0.0):
    """Carbon-aware coalescing: run at the cleanest hour of the oldest pending
    trigger's window (earliest tie)."""
    ci = np.asarray(ci, float)
    _, arg = window_min(ci, s)
    em, runs = _simulate(ci, n, s, e0, e1, lambda a: int(arg[a]))
    return em, runs * e0 + n.sum() * e1


def optimal(ci, n, s, e0=1.0, e1=0.0, return_runs=False):
    """Offline optimum by the lot-sizing DP; ``ci`` (T,) or (T, Z).

    Returns (emissions per zone, energy per zone[, run indicator (T, Z)]).
    Triggers in the last s hours are assumed to be served by the horizon end.
    """
    ci = np.asarray(ci, float)
    one = ci.ndim == 1
    C = ci[:, None] if one else ci
    T, Z = C.shape
    n = np.asarray(n, dtype=np.int64)
    N = np.cumsum(n).astype(float)  # N[t] = triggers in hours <= t
    last = _last_trigger_before(n)
    # previous-run lower bound: L(t) = last trigger hour < t - s
    tt = np.arange(T)
    L = np.where(tt - s >= 0, last[np.maximum(tt - s, 0)], -1)
    # F has a virtual row 0 for t' = -1; row j+1 holds hour j
    F = np.full((T + 1, Z), np.inf)
    F[0] = 0.0
    Np = np.concatenate([[0.0], N])
    arg = np.zeros((T, Z), dtype=np.int64)
    for t in range(T):
        # previous run t' in [L, min(L+s, t-1)] U [max(t-s, L), t-1]: a run in
        # (L+s, t-s) covers no trigger it alone could cover, so it is dominated.
        # Row index = hour + 1 (row 0 = virtual start, allowed when L = -1).
        l0 = int(L[t]) + 1
        a_hi = min(int(L[t]) + s, t - 1) + 2
        b_lo = max(t - s, int(L[t])) + 1
        rows = np.r_[l0:a_hi, max(b_lo, a_hi):t + 1]
        cand = F[rows] - e1 * C[t] * Np[rows, None]
        j = np.argmin(cand, axis=0)
        F[t + 1] = e0 * C[t] + e1 * C[t] * N[t] + cand[j, np.arange(Z)]
        arg[t] = rows[j] - 1  # hour of previous run (-1 = virtual)
    if n.sum() == 0:
        em = np.zeros(Z)
        runs = np.zeros((T, Z), bool)
    else:
        a_last = np.flatnonzero(n)[-1]
        rows = np.arange(a_last, min(a_last + s, T - 1) + 1) + 1
        k = np.argmin(F[rows], axis=0)
        em = F[rows][k, np.arange(Z)]
        runs = np.zeros((T, Z), bool)
        cur = rows[k] - 1
        for z in range(Z):
            t = int(cur[z])
            while t >= 0:
                runs[t, z] = True
                t = int(arg[t, z])
    energy = runs.sum(0) * e0 + n.sum() * e1
    if one:
        em, energy, runs = em[0], float(energy[0]), runs[:, 0]
    return (em, energy, runs) if return_runs else (em, energy)


def lp_optimal(ci, n, s, e0=1.0, e1=0.0):
    """Independent check: the optimum as an integer programme (small T only).

    Variables: x_r in {0,1} (run in hour r); y_{a,r} in [0,1] = share of the
    triggers of hour a served by the run in hour r, r in [a, a+s]. Constraints:
    sum_r y_{a,r} = 1, y_{a,r} <= x_r, and *first-run* service: if a run exists
    in (a, r) the triggers of hour a cannot wait for r: y_{a,r} + x_q <= 1 for
    a <= q < r. Objective e0 sum c_r x_r + e1 sum n_a c_r y_{a,r}.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    ci = np.asarray(ci, float)
    T = len(ci)
    trig = [a for a in range(T) if n[a] > 0]
    pairs = [(a, r) for a in trig for r in range(a, min(a + s, T - 1) + 1)]
    nv = T + len(pairs)
    c = np.zeros(nv)
    c[:T] = e0 * ci
    for k, (a, r) in enumerate(pairs):
        c[T + k] = e1 * n[a] * ci[r]
    rows, lo, hi = [], [], []
    A = lil_matrix((len(trig) + 2 * len(pairs) * (s + 1), nv))
    m = 0
    pidx = {p: T + k for k, p in enumerate(pairs)}
    for a in trig:
        for r in range(a, min(a + s, T - 1) + 1):
            A[m, pidx[(a, r)]] = 1
        lo.append(1); hi.append(1); m += 1
    for (a, r), v in pidx.items():
        A[m, v] = 1; A[m, r] = -1; lo.append(-np.inf); hi.append(0); m += 1
        for q in range(a, r):
            A[m, v] = 1; A[m, q] = 1; lo.append(-np.inf); hi.append(1); m += 1
    A = A[:m].tocsr()
    integ = np.r_[np.ones(T), np.zeros(len(pairs))]
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ,
               bounds=Bounds(0, 1))
    if not res.success:
        raise RuntimeError(res.message)
    return float(res.fun)


# ---------------------------------------------------------------- laws
def lazy_energy_share(lam: float, s: int) -> float:
    """Expected energy kept by lazy coalescing (superseding work), hourly
    Bernoulli trigger hours: 1 / (lambda (s + 1/p)), p = 1 - exp(-lambda)."""
    p = 1.0 - np.exp(-lam)
    return 1.0 / (lam * (s + 1.0 / p))


def continuous_lazy_share(lam: float, s: float) -> float:
    return 1.0 / (1.0 + lam * s)


def breakeven_rate(tau: float, s: float) -> float:
    """Trigger rate above which coalescing (continuous law) beats timing tau."""
    return tau / ((1.0 - tau) * s)
