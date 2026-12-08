"""F48: event or habit? Reliability flexibility vs carbon flexibility on the same kW.

(1) Habit: how the carbon saving of daily water-filling (phi = 0.5, cap 1.2 and uncapped)
    is spread over the days of a year, for 123 Electricity Maps zones x 2020-2022 (average
    signal) and 47 EIA-930 balancing authorities (marginal signal, 2022).
(2) Event vs habit on one grid (CAISO 2021-2024, public production workbooks): event days
    are the n days with the highest daily peak net load (load - solar - wind); a 4 h window
    around each peak sheds the flexible share and recovers it the same day in the cleanest
    other hours. Compared with the daily carbon schedule and with the stacked schedule
    (carbon every day, no flexible draw in event windows). Signals: CAISO-derived average
    (thermal at 490 g/kWh, imports at 428), Electricity Maps US-CAL-CISO (2021-22, moved to
    local time) and the EIA-930 CISO marginal signal (2022).
(3) Checks (results/event_habit_checks.csv): HiGHS LP re-solve of the stacked day for
    every event day; the stacking-cost bound (cost <= top-n-day share of the saving); the
    sum of daily savings against the hourly draw profile.

Outputs: results/event_habit_{zones,caiso,checks}.csv, figures/event_habit.png,
paper/sigmetrics/fig_event_habit.pdf. `--plot-only` redraws.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from carbonshift import event_habit as E
from carbonshift.curtailment import caiso_hourly
from carbonshift.data import load_carbon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI = 0.5
CAPS = (1.2, np.inf)
NDAYS = (0, 5, 15, 30, 60, 100, 180)
M_GAS, IMPORT_G = 490.0, 428.0


def _local_index(h: pd.DataFrame) -> pd.DatetimeIndex:
    t = (h.date + pd.to_timedelta(h.hour - 1, unit="h")).dt.tz_localize(
        "America/Los_Angeles", ambiguous=True, nonexistent="shift_forward").dt.tz_convert("UTC").dt.tz_localize(None)
    return pd.DatetimeIndex(t)


def caiso_signals(year: int) -> tuple[np.ndarray, dict]:
    h = caiso_hourly(year)
    nl = (h.load - h.solar - h.wind).to_numpy()
    sig = {"caiso_avg": ((h.thermal * M_GAS + h.imports * IMPORT_G) / h.load).to_numpy()}
    utc = _local_index(h)
    if year in (2021, 2022):
        em = load_carbon(None)["US-CAL-CISO"]
        sig["emaps_avg"] = em.reindex(utc).interpolate().bfill().ffill().to_numpy()
    if year == 2022:
        from carbonshift.eia930 import signals
        s = signals()
        s = s[s.ba == "CISO"].set_index("utc")
        sig["eia_marginal"] = s.marginal.reindex(utc).interpolate().bfill().ffill().to_numpy()
    return nl, sig


def run_zones() -> pd.DataFrame:
    rows = []
    for year in (2020, 2021, 2022):
        df = load_carbon(year)
        for z in df.columns:
            ci = df[z].to_numpy(float)
            for cap in CAPS:
                s = E.daily_savings(ci, PHI, cap)
                if s.sum() <= 1e-9:
                    continue
                c = E.concentration(s)
                amp = E._days(ci).std(axis=1)
                rows.append(dict(signal="average", zone=z, year=year, cap=cap, **c,
                                 gini_swing=E.gini(amp), oracle_kept_50=float(E.top_share(s, 0.5))))
    from carbonshift.eia930 import signals
    S = signals()
    for ba, g in S.groupby("ba"):
        ci = g.sort_values("utc").marginal.to_numpy(float)
        for cap in CAPS:
            s = E.daily_savings(ci, PHI, cap)
            if s.sum() <= 1e-9:
                continue
            c = E.concentration(s)
            rows.append(dict(signal="marginal", zone=ba, year=2022, cap=cap, **c,
                             gini_swing=E.gini(E._days(ci).std(axis=1)), oracle_kept_50=float(E.top_share(s, 0.5))))
    Z = pd.DataFrame(rows)
    Z.to_csv(OUT / "event_habit_zones.csv", index=False)
    # second derivation of the habit: water-filling makes each day's saving proportional to its
    # swing (F15/F21), so the Gini of savings should equal the Gini of the daily std
    from scipy.stats import spearmanr
    for (sig, cap), g in Z.groupby(["signal", "cap"]):
        print(f"gini(saving) vs gini(daily std), {sig} cap {cap}: Spearman {spearmanr(g.gini, g.gini_swing)[0]:.3f}, "
              f"median abs diff {np.median(np.abs(g.gini - g.gini_swing)):.3f}")
    return Z


def _lp_day(c, phi, r, allowed):
    n = len(c)
    bounds = [(0, r if a else 0) for a in allowed]
    res = linprog(c, A_eq=np.ones((1, n)), b_eq=[24 * phi], bounds=bounds, method="highs")
    return res.fun


def run_caiso() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, checks = [], []
    for year in (2021, 2022, 2023, 2024):
        nl, sigs = caiso_signals(year)
        for name, ci in sigs.items():
            n = len(ci) // 24 * 24
            ci, nlx = ci[:n], nl[:n]
            for cap in (1.2, 1.5):
                cd = E.carbon_draw(ci, PHI, cap)
                S = E.saving(ci, cd)
                s = E.daily_savings(ci, PHI, cap)
                checks.append(dict(check="daily_sum_vs_draw", year=year, signal=name, cap=cap,
                                   value=abs(s.mean() - S), ok=abs(s.mean() - S) < 1e-9))
                for nd in NDAYS:
                    m = E.event_mask(nlx, nd)
                    ed = E.event_draw(ci, m, PHI, cap)
                    st = E.carbon_draw(ci, PHI, cap, forbid=m)
                    ev_days = np.where(E._days(m).any(axis=1))[0]
                    rec = dict(year=year, signal=name, cap=cap, n_days=nd, carbon_saving=S,
                               event_share=E.saving(ci, ed) / S, stacked_kept=E.saving(ci, st) / S,
                               bound_kept=1 - s[ev_days].sum() / s.sum() if nd else 1.0)
                    for K in (20, 88):
                        rec[f"relief_carbon_top{K}"] = E.peak_relief(cd, nlx, K)
                        rec[f"relief_event_top{K}"] = E.peak_relief(ed, nlx, K)
                        rec[f"relief_stacked_top{K}"] = E.peak_relief(st, nlx, K)
                    rows.append(rec)
                    if nd == 15 and name == "caiso_avg":
                        d, mm = E._days(ci), E._days(m).astype(bool)
                        r = PHI + cap - 1
                        diff = 0.0
                        for j in ev_days:
                            lp = _lp_day(d[j], PHI, r, ~mm[j])
                            wf = float(np.dot(d[j], E._days(st)[j] - (1 - PHI)))
                            diff = max(diff, abs(lp - wf))
                        checks.append(dict(check="stacked_day_lp_vs_waterfill", year=year, signal=name, cap=cap,
                                           value=diff, ok=diff < 1e-6))
                        checks.append(dict(check="stacked_kept_ge_bound", year=year, signal=name, cap=cap,
                                           value=rec["stacked_kept"] - rec["bound_kept"],
                                           ok=rec["stacked_kept"] >= rec["bound_kept"] - 1e-12))
                        # independent re-derivation of the event programme's saving: per event day,
                        # phi * sum_window(c) minus the cost of the same energy poured into the
                        # cleanest non-window hours at the headroom rate h (sorted by hand, no masks)
                        tot = 0.0
                        for j in ev_days:
                            win = sorted(np.where(mm[j])[0])
                            rest = sorted([c for i, c in enumerate(d[j]) if i not in win])
                            need, cost = PHI * len(win), 0.0
                            for c in rest:
                                take = min(cap - 1, need)
                                cost += take * c
                                need -= take
                            tot += PHI * d[j][win].sum() - cost
                        direct = tot / n / S
                        checks.append(dict(check="event_share_direct", year=year, signal=name, cap=cap,
                                           value=abs(direct - rec["event_share"]), ok=abs(direct - rec["event_share"]) < 1e-9))
    C = pd.DataFrame(rows)
    C.to_csv(OUT / "event_habit_caiso.csv", index=False)
    K = pd.DataFrame(checks)
    K.to_csv(OUT / "event_habit_checks.csv", index=False)
    return C, K


def summarise(Z: pd.DataFrame, C: pd.DataFrame, K: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    print(Z.groupby(["signal", "cap"])[["top15days", "top20pct", "days_for_half", "gini", "gini_swing"]]
          .quantile([0.1, 0.5, 0.9]).round(3))
    print(C[(C.cap == 1.2) & C.n_days.isin([15, 30])][
        ["year", "signal", "n_days", "event_share", "stacked_kept", "bound_kept",
         "relief_carbon_top20", "relief_event_top20", "relief_stacked_top20", "relief_carbon_top88"]].round(3))
    print(K.groupby("check").agg(n=("ok", "size"), ok=("ok", "all"), worst=("value", "max")))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Z = pd.read_csv(OUT / "event_habit_zones.csv")
    C = pd.read_csv(OUT / "event_habit_caiso.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    fr = np.linspace(0, 1, 101)
    for (sig, col) in [("average", "#1f77b4"), ("marginal", "#ff7f0e")]:
        z = Z[(Z.signal == sig) & (Z.cap == 1.2)]
        pts = np.array([[0, 0], [0.01, z.top1pct.median()], [0.05, z.top5pct.median()],
                        [15 / 365, z.top15days.median()], [0.2, z.top20pct.median()],
                        [z.days_for_half.median(), 0.5], [1, 1]])
        pts = pts[np.argsort(pts[:, 0])]
        ax.plot(100 * pts[:, 0], 100 * pts[:, 1], "o-", ms=3, color=col, label=f"carbon value ({sig} signal)")
    ax.plot([0, 100], [0, 100], color="0.6", lw=0.8, ls=":", label="evenly spread")
    ax.axvline(100 * 15 / 365, color="#d62728", lw=0.8, ls="--")
    ax.text(100 * 15 / 365 + 1, 80, "15 event\ndays", fontsize=6, color="#d62728")
    ax.set_xlabel("best days of the year (%)")
    ax.set_ylabel("share of annual carbon saving (%)")
    ax.legend(fontsize=6, loc="lower right")
    ax.grid(alpha=0.3)
    ax = axes[1]
    c = C[(C.signal == "caiso_avg") & (C.cap == 1.2)].groupby("n_days").median(numeric_only=True)
    ax.plot(c.index, 100 * c.event_share, "o-", color="#d62728", ms=3, label="event programme: carbon (% of habit)")
    ax.plot(c.index, 100 * c.stacked_kept, "s-", color="#1f77b4", ms=3, label="habit + events: carbon kept (%)")
    ax.plot(c.index, 100 * c.relief_stacked_top20 / PHI, "^-", color="#2ca02c", ms=3,
            label="habit + events: peak relief (% of max)")
    ax.axhline(100 * c.relief_carbon_top20.iloc[0] / PHI, color="#2ca02c", ls=":", lw=0.8)
    ax.text(100, 100 * c.relief_carbon_top20.iloc[0] / PHI + 2, "habit alone: peak relief", fontsize=6, color="#2ca02c")
    ax.set_xlabel("event days per year (CAISO 2021-24, median)")
    ax.set_ylabel("%")
    ax.set_ylim(-3, 105)
    ax.legend(fontsize=5.5, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "event_habit.png", dpi=200)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_event_habit.pdf")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        Z = run_zones()
        C, K = run_caiso()
        summarise(Z, C, K)
    plot()
