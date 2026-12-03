"""Coarse public carbon signals tame the herd (F41).

F24: when every facility of a large flexible fleet optimises alone against one precise
public signal, all of them pick the same cleanest hour of each window. Uncapped, the
fleet's flexible draw piles into that hour, exhausts the curtailed (free) supply and
can raise emissions. F38: the decision needs only the *order* of hours, and a few
bits of fixed gram bands keep almost all of one facility's saving.

This module joins the two. Publish a b-bit code (fixed gram bands) and let each
facility break ties inside a band with its own random key (a hash of its id). Each
facility is still a price-taker on the public code, but facilities that see the same
band now choose *different* hours.

Mean-field identity (exact, uncapped). Let M_s be the hours of the lowest level in
arrival s's window [s, s + slack]. With independent uniform tie-break keys the
cheapest key in M_s is uniform on M_s, so the fleet's expected flexible draw is

    E[y_t] = sum_{s : t in M_s} a_s / |M_s|.

Precise signal: |M_s| = 1 and all of a window's work lands in one hour (peak up to
phi (slack + 1)). Coarse code: the work is spread over the band, so coarseness acts
as a soft power cap, peak <= phi (slack + 1) / min_s |M_s|. It costs the individual
facility only the within-band spread (F38) and needs no coordination.
"""

from __future__ import annotations

import numpy as np

from .facility import capped_shift
from .ordinal import code_absolute, tiebroken


def meanfield_profile(levels: np.ndarray, arrivals: np.ndarray, slack: int) -> np.ndarray:
    """Expected flexible draw of an infinite uncapped fleet with random tie-breaks inside each level.

    Arrival s is served uniformly over the lowest-level hours of [s, min(s + slack, L - 1)].
    """
    lev = np.asarray(levels, dtype=float)
    a = np.asarray(arrivals, dtype=float)
    L = len(lev)
    out = np.zeros(L)
    for s in range(L):
        w = lev[s: min(s + slack, L - 1) + 1]
        idx = np.flatnonzero(w == w.min())
        out[s + idx] += a[s] / len(idx)
    return out


def sampled_profile(levels: np.ndarray, phi: float, cap, slack: int, n: int, seed0: int = 0) -> np.ndarray:
    """Mean per-unit draw of n equal facilities, each optimising alone on the levels with its own tie-break key."""
    lev = np.asarray(levels, dtype=float)
    profs = [(1.0 - phi) + capped_shift(tiebroken(lev, "random", seed0 + i), phi, cap, slack).served for i in range(n)]
    return np.mean(profs, axis=0)


def coarse_herd_profile(signal: np.ndarray, bits: int | None, phi: float, slack: int) -> np.ndarray:
    """Per-unit uncapped fleet draw under a b-bit absolute code (``bits=None``: the precise signal)."""
    signal = np.asarray(signal, dtype=float)
    a = phi * np.ones(len(signal))
    lev = signal if bits is None else code_absolute(signal, bits)
    return (1.0 - phi) + meanfield_profile(lev, a, slack)


def peak_bound(levels: np.ndarray, phi: float, slack: int) -> float:
    """Soft-cap bound on the mean-field draw: (1 - phi) + phi (slack + 1) / min_s |M_s|."""
    lev = np.asarray(levels, dtype=float)
    L = len(lev)
    m = min(int((lev[s: min(s + slack, L - 1) + 1] == lev[s: min(s + slack, L - 1) + 1].min()).sum()) for s in range(L))
    return (1.0 - phi) + phi * (slack + 1) / m
