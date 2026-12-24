"""F64: a carbon threshold is a server vacation.

(A) 123 zones x 2020-2022, absolute thresholds at the q = 10/25/50% quantile of the year:
    mean, p99 and max wait of a unit job arriving at a random hour, the saving, the
    dirty-spell statistics (CV^2 of spell length, share of waiting caused by the longest 5% of
    spells), and four comparators at the same share of runnable hours or the same mean wait:
    a clock rule (the cleanest round(24q) hours of day), a causal adaptive threshold (trailing
    7-day quantile), a threshold with a 24 h timeout, and a deadline rule (cleanest hour of the
    next D hours) with D matched to the threshold's mean wait (hindsight) and a causal 24 h
    deadline on a persistence forecast.
(B) 48 US balancing authorities, 2022: the same on the average and marginal signals (q = 25%).
(C) Second derivation: the renewal identity vs a direct count of every arrival's wait, and a
    continuous-time Monte Carlo (uniform real arrival times) vs its closed form sum V^2/2T.

Outputs: results/vacation_*.csv, figures/vacation.png, paper/sigmetrics/fig_vacation.pdf.
Run: python scripts/vacation_experiments.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import vacation as v
from carbonshift.data import as_matrix, load_carbon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
YEARS = (2020, 2021, 2022)
QS = (0.10, 0.25, 0.50)
DS = np.array(list(range(1, 25)) + list(range(26, 170, 4)) + list(range(176, 721, 16)))


def zone_rows(ci: np.ndarray, q: float, W: np.ndarray, S: np.ndarray, **key) -> dict:
    r = v.threshold_runnable(ci, q)
    sp = v.dirty_spells(r)
    th = v.rule_policy(ci, r)
    cl = v.rule_policy(ci, v.clock_runnable(ci, q))
    ro = v.rule_policy(ci, v.rolling_threshold_runnable(ci, q))
    to = v.rule_policy(ci, r, timeout=24)
    d24 = v.deadline_policy(ci, 24)
    p24 = v.deadline_policy_forecast(ci, 24)
    s_match = v.saving_at_wait(W, S, th.mean_wait)
    # the deadline window whose mean wait first reaches the threshold's
    D_match = int(DS[np.searchsorted(W, th.mean_wait)]) if th.mean_wait <= W[-1] else int(DS[-1])
    return dict(**key, q=q, share_runnable=float(r.mean()),
                thr_wait=th.mean_wait, thr_wait_renewal=v.mean_wait_renewal(sp, ci.size),
                thr_p99=th.p99_wait, thr_max=th.max_wait, thr_saving=th.saving,
                n_spells=int(sp.size), spell_mean=float(sp.mean()) if sp.size else 0.0,
                spell_cv2=float(np.var(sp) / np.mean(sp) ** 2) if sp.size else 0.0,
                tail5_share=v.tail_share(sp),
                clock_wait=cl.mean_wait, clock_saving=cl.saving,
                roll_wait=ro.mean_wait, roll_p99=ro.p99_wait, roll_saving=ro.saving,
                timeout_wait=to.mean_wait, timeout_saving=to.saving,
                deadline_match_saving=s_match, deadline_match_D=D_match,
                d24_wait=d24.mean_wait, d24_saving=d24.saving,
                p24_wait=p24.mean_wait, p24_saving=p24.saving)


def part_a() -> pd.DataFrame:
    rows = []
    for y in YEARS:
        m, zones = as_matrix(load_carbon(y))
        for j, z in enumerate(zones):
            ci = m[:, j]
            if np.isnan(ci).any() or np.ptp(ci) == 0:
                continue
            W, S = v.deadline_curve(ci, DS)
            for q in QS:
                rows.append(zone_rows(ci, q, W, S, year=y, zone=z, mean_g=float(ci.mean())))
    return pd.DataFrame(rows)


def part_b() -> pd.DataFrame:
    from carbonshift import eia930
    sig = eia930.signals()
    rows = []
    for ba, g in sig.groupby("ba"):
        for signal in ("average", "marginal"):
            ci = g.sort_values("utc")[signal].to_numpy(dtype=float)
            if np.isnan(ci).any() or ci.size < 8000 or np.ptp(ci) == 0:
                continue
            W, S = v.deadline_curve(ci, DS)
            rows.append(zone_rows(ci, 0.25, W, S, ba=ba, signal=signal))
    return pd.DataFrame(rows)


def part_c() -> pd.DataFrame:
    m, zones = as_matrix(load_carbon(2022))
    rows = []
    for j, z in enumerate(zones):
        ci = m[:, j]
        if np.isnan(ci).any() or np.ptp(ci) == 0:
            continue
        r = v.threshold_runnable(ci, 0.25)
        sp = v.dirty_spells(r)
        rows.append(dict(zone=z, direct=float(v.wait_times(r).mean()),
                         renewal=v.mean_wait_renewal(sp, ci.size),
                         mc_continuous=v.continuous_mean_wait_mc(r, n=100_000, seed=j),
                         closed_continuous=v.continuous_mean_wait(sp, ci.size)))
    return pd.DataFrame(rows)


def summarise(a: pd.DataFrame) -> pd.DataFrame:
    a = a.assign(wait_ratio_clock=a.thr_wait / a.clock_wait,
                 match_gain=a.deadline_match_saving / a.thr_saving.where(a.thr_saving > 0),
                 timeout_kept=a.timeout_saving / a.thr_saving.where(a.thr_saving > 0))
    cols = ["thr_wait", "thr_p99", "thr_max", "thr_saving", "spell_cv2", "tail5_share", "clock_wait",
            "clock_saving", "wait_ratio_clock", "roll_wait", "roll_p99", "roll_saving", "timeout_wait",
            "timeout_saving", "timeout_kept", "deadline_match_saving", "match_gain", "deadline_match_D",
            "d24_saving", "p24_saving"]
    s = a.groupby(["year", "q"])[cols].median()
    s["share_deadline_beats_thr"] = a.groupby(["year", "q"]).apply(
        lambda g: float((g.deadline_match_saving > g.thr_saving).mean()))
    s["share_p24_beats_thr"] = a.groupby(["year", "q"]).apply(lambda g: float((g.p24_saving > g.thr_saving).mean()))
    s["rho_logwait_logcv2"] = a.groupby(["year", "q"]).apply(
        lambda g: float(np.corrcoef(np.log(g.thr_wait[g.thr_wait > 0]),
                                    np.log1p(g.spell_cv2[g.thr_wait > 0]))[0, 1]))
    for pol in ("thr", "roll", "clock", "timeout", "p24"):
        s[f"{pol}_saving_per_hour"] = a.groupby(["year", "q"]).apply(
            lambda g, p=pol: float((g[f"{p}_saving"] / g[f"{p}_wait"].where(g[f"{p}_wait"] > 0)).median()))
    s["n"] = a.groupby(["year", "q"]).size()
    return s.reset_index()


def figure(a: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    from carbonshift import plotting as P
    P.setup()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    g = a[(a.year == 2022) & (a.q == 0.25)]
    for col, c, lab in (("clock_wait", P.AQUA, "clock rule (same share)"),
                        ("roll_wait", P.BLUE, "trailing-week threshold"),
                        ("thr_wait", P.ORANGE, "annual threshold")):
        x = np.sort(g[col].to_numpy())
        ax[0].plot(x, np.arange(1, len(x) + 1) / len(x), color=c, label=lab)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("mean wait of a random job (h, log)")
    ax[0].set_ylabel("share of zones (2022)")
    ax[0].set_title("same 25% runnable hours, different waits")
    ax[0].legend(fontsize=7, loc="lower right")
    ax[1].scatter(100 * g.thr_saving, 100 * g.deadline_match_saving, s=8, color=P.BLUE, alpha=0.7,
                  label="deadline at the same mean wait")
    lim = [0, max(100 * g.deadline_match_saving.max(), 100 * g.thr_saving.max()) * 1.05]
    ax[1].plot(lim, lim, color=P.INK_2, lw=0.8, ls="--")
    ax[1].set_xlabel("threshold saving (%)")
    ax[1].set_ylabel("deadline saving (%)")
    ax[1].set_title("same mean wait, same hindsight")
    ax[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    out = ROOT / "paper/sigmetrics/fig_vacation.pdf"
    if out.parent.exists():
        fig.savefig(out)
    P.save(fig, "vacation")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    a = part_a()
    a.to_csv(RESULTS / "vacation_zones.csv", index=False)
    s = summarise(a)
    s.to_csv(RESULTS / "vacation_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.T.to_string())
    b = part_b()
    b.to_csv(RESULTS / "vacation_bas.csv", index=False)
    print(b.groupby("signal")[["thr_wait", "thr_p99", "thr_saving", "clock_wait", "clock_saving", "spell_cv2",
                               "tail5_share", "deadline_match_saving", "p24_saving", "roll_wait",
                               "roll_saving"]].median().T.to_string())
    c = part_c()
    c.to_csv(RESULTS / "vacation_checks.csv", index=False)
    print("max |direct - renewal|:", float((c.direct - c.renewal).abs().max()))
    print("max rel |MC - closed| (continuous):",
          float(((c.mc_continuous - c.closed_continuous).abs() / c.closed_continuous).max()))
    figure(a)


if __name__ == "__main__":
    main()
