"""Patience is priced by capacity, not carbon (F61).

Every carbon-aware model in this project (and in Sukprasert et al.) takes the
users' slack as given and asks what it saves. This module asks who buys slack,
at what price, and what they then do with it.

(A) The price wedge. The only public market price for computational patience
is the batch discount: OpenAI, Anthropic, Google and AWS sell LLM inference
with a 24 h completion window at 50% off the synchronous price. A provider
offers it only if a 24 h window is worth at least the discount to it. The
carbon value of the same window, valued at a social cost of carbon p_C, is
p_C * S, with S the grams saved per flexible kWh by 24 h of slack. So

    wedge = delta * P / (p_C * S)          (delta = discount, P = $ per kWh of compute)
    p*    = delta * P / S                  (break-even carbon price, $/t when S is t/kWh)

and the wedge factors as (P / energy price) x (energy price / carbon value).

(B) Who spends the slack. A provider that sells patience for capacity fills
its own load valleys: with an inflexible human-clock load b_t = (1 - phi) I_t
and flexible energy 24 phi per day, the capacity-optimal (minimum sum of
squared draw, i.e. any convex cost of load) schedule water-fills from below,
y_t = max(w - b_t, 0). The carbon-optimal schedule under the same cap fills
the cleanest hours. Both are evaluated on the carbon signal against the
carbon-blind schedule that runs flexible work on arrival (y_t = phi I_t).
Human load peaks in daylight, so on solar grids the capacity valley is the
dirty night and valley filling *raises* emissions, the data-centre analogue of
off-peak EV charging (Weis et al. 2016; MIT 2020).

Second derivation (F36 correlation law): a schedule optimised on signal A keeps
about rho(A, B) of B's optimum, rho the correlation of within-day deviations.
Valley filling is a schedule optimised on the signal I, so its carbon saving
should be about rho(I, c) times the carbon-optimal saving.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

T = 24

# Public anchors (checked online 2026-12-21; see RESEARCH_LOG F61).
BATCH_DISCOUNT = 0.5          # OpenAI / Anthropic / Google / AWS Bedrock batch inference, 24 h window
SCC_USD_PER_T = 190.0         # US EPA 2023 social cost of carbon (2020 USD, 2% discount)
ELECTRICITY_USD_PER_KWH = 0.08
# $ per kWh of compute at the wall: GPU-hour rental price / wall kWh per GPU-hour
# (DGX H100 10.2 kW / 8 GPUs x PUE 1.1 = 1.4 kWh). Low / central / high.
GPU_HOUR_USD = {"low": 1.5, "central": 3.0, "high": 6.0}
WALL_KWH_PER_GPU_HOUR = 1.4


def compute_price_per_kwh(gpu_hour_usd: float, kwh: float = WALL_KWH_PER_GPU_HOUR) -> float:
    return gpu_hour_usd / kwh


def human_clock(index_hours: np.ndarray, offset: int, peak_local: float = 15.0,
                trough_over_peak: float = 0.5) -> np.ndarray:
    """Raised-cosine daily activity curve with mean 1, peaking at ``peak_local``.

    ``index_hours`` are UTC hours of day; ``offset`` converts to local time.
    trough/peak = (1 - a) / (1 + a)  =>  a = (1 - r) / (1 + r).
    """
    r = float(trough_over_peak)
    if not 0 < r <= 1:
        raise ValueError("trough_over_peak must be in (0, 1]")
    a = (1 - r) / (1 + r)
    local = (np.asarray(index_hours) + offset) % T
    return 1.0 + a * np.cos(2 * np.pi * (local - peak_local) / T)


def _blocks(x: np.ndarray, start: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = (len(x) - start) // T
    return x[start:start + T * n].reshape(n, T)


def valley_fill(base: np.ndarray, energy: np.ndarray, cap: np.ndarray | float = np.inf) -> np.ndarray:
    """Per row: y = clip(w - base, 0, cap - base) with sum(y) = energy (bisection on w)."""
    base = np.atleast_2d(base)
    energy = np.broadcast_to(np.asarray(energy, dtype=float), (base.shape[0],))
    room = np.broadcast_to(np.asarray(cap, dtype=float), base.shape) - base
    if np.any(room.sum(axis=1) < energy - 1e-9):
        raise ValueError("cap too low to serve the day's flexible energy")
    lo = base.min(axis=1)
    hi = base.max(axis=1) + energy + 1.0
    for _ in range(80):
        w = 0.5 * (lo + hi)
        got = np.clip(w[:, None] - base, 0, room).sum(axis=1)
        big = got > energy
        hi = np.where(big, w, hi)
        lo = np.where(big, lo, w)
    return np.clip(0.5 * (lo + hi)[:, None] - base, 0, room)


def carbon_fill(ci: np.ndarray, base: np.ndarray, energy: np.ndarray, cap) -> np.ndarray:
    """Per row: fill the cleanest hours up to the room cap - base (greedy = LP optimum)."""
    ci = np.atleast_2d(ci)
    base = np.atleast_2d(base)
    room = np.broadcast_to(np.asarray(cap, dtype=float), base.shape) - base
    energy = np.broadcast_to(np.asarray(energy, dtype=float), (base.shape[0],))
    order = np.argsort(ci, axis=1, kind="stable")
    room_sorted = np.take_along_axis(room, order, axis=1)
    before = np.cumsum(room_sorted, axis=1) - room_sorted
    y_sorted = np.clip(energy[:, None] - before, 0, room_sorted)
    y = np.empty_like(y_sorted)
    np.put_along_axis(y, order, y_sorted, axis=1)
    return y


@dataclass(frozen=True)
class SpendResult:
    blind_g: float          # g/kWh of mean total load, flexible work run on arrival
    capacity_g: float       # valley filling (provider's capacity-optimal)
    carbon_g: float         # carbon-optimal under the same cap
    cap: float              # cap used (units of mean load)
    rho: float              # correlation of within-day deviations of I and ci
    blind_peak: float
    valley_peak: float

    @property
    def capacity_saving(self) -> float:
        return self.blind_g - self.capacity_g

    @property
    def carbon_saving(self) -> float:
        return self.blind_g - self.carbon_g

    @property
    def kept(self) -> float:
        """Share of the carbon-optimal saving kept by valley filling (negative = raises emissions)."""
        return self.capacity_saving / self.carbon_saving if self.carbon_saving > 0 else np.nan


def spend(ci: np.ndarray, clock: np.ndarray, phi: float, offset: int = 0, cap: float | None = None) -> SpendResult:
    """Blind vs capacity-optimal vs carbon-optimal use of 24 h (local-day) slack.

    ``ci`` and ``clock`` are hourly UTC series (same length, starting 00 UTC);
    days are local days. ``cap`` defaults to the blind peak (no new capacity).
    """
    start = (-offset) % T
    C = _blocks(ci, start)
    I = _blocks(clock, start)
    base = (1 - phi) * I
    blind_y = phi * I
    energy = blind_y.sum(axis=1)
    blind_peak = float((base + blind_y).max())
    cap_v = blind_peak if cap is None else float(cap)
    yv = valley_fill(base, energy, cap_v)
    yc = carbon_fill(C, base, energy, cap_v)
    n = C.size
    g = lambda y: float((C * (base + y)).sum() / n)
    dc = (C - C.mean(axis=1, keepdims=True)).ravel()
    di = (I - I.mean(axis=1, keepdims=True)).ravel()
    rho = float(np.corrcoef(dc, di)[0, 1]) if dc.std() > 0 and di.std() > 0 else np.nan
    return SpendResult(g(blind_y), g(yv), g(yc), cap_v, rho, blind_peak, float((base + yv).max()))


def slack_value_g_per_kwh(ci: np.ndarray, start: int = 0) -> float:
    """Uncapped 24 h day-block saving per flexible kWh: mean over days of (daily mean - daily min)."""
    C = _blocks(ci, start)
    return float((C.mean(axis=1) - C.min(axis=1)).mean())


@dataclass(frozen=True)
class Wedge:
    saving_g_per_kwh: float
    carbon_value_usd_per_kwh: float
    discount_usd_per_kwh: float
    wedge: float               # discount / carbon value
    breakeven_usd_per_t: float # carbon price at which carbon alone pays the discount
    carbon_funded_discount: float  # discount (share of price) that carbon at SCC pays for


def price_wedge(saving_g_per_kwh: float, price_per_kwh: float, discount: float = BATCH_DISCOUNT,
                scc: float = SCC_USD_PER_T) -> Wedge:
    s_t = saving_g_per_kwh * 1e-6
    cv = scc * s_t
    disc = discount * price_per_kwh
    return Wedge(saving_g_per_kwh, cv, disc,
                 disc / cv if cv > 0 else np.inf,
                 disc / s_t if s_t > 0 else np.inf,
                 cv / price_per_kwh)
