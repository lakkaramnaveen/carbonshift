"""F42: deadlines are clocks, not durations (the phase law).

For the 47 cloud-hosting hub zones (Electricity Maps, 2020-2022), phi = 0.5:

* anchored deadline at every local hour D = 0..23 ("ready by D o'clock"; mean
  slack 12 h, longest window 24 h), flat arrivals (and workday 09-17 arrivals, uncapped only:
  run-on-arrival would exceed a cap),
  headroom h in {uncapped, 0.5, 0.2};
* rolling slack baselines: 3, 6, 12, 24 h (uncapped) and 12, 24 h (capped), from
  the existing LP (`facility.capped_shift`), an independent code path;
* the suffix-minimum closed form, and its prediction from the zone's *average*
  day alone (climatology), against the realised anchored saving;
* mean user delay (Little's law) at each D.

Outputs: results/phase_{zones,summary,checks}.csv, figures/phase_clock.png,
paper/sigmetrics/fig_phase.pdf. `--plot-only` re-plots from the CSVs.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import phase as P
from carbonshift.cooling import HUBS
from carbonshift.data import load_carbon
from carbonshift.facility import capped_shift

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI = 0.5
HS = (np.inf, 0.5, 0.2)
YEARS = (2020, 2021, 2022)
BUSINESS = 8  # "ready by 8 am"


def _profile_prediction(ci, off):
    """Kept share at each D predicted from the zone's average local day only."""
    prof = np.array([P.blocks(ci, d, off)[:, 0].mean() for d in range(24)])  # local hour d mean
    roll = (prof - prof.min()).mean()  # rolling 24 h on a repeating average day
    out = []
    for d in range(24):
        day = np.roll(prof, -d)  # block order starting at local hour d
        out.append(P.suffix_min_saving(day[None, :]) / roll if roll > 0 else np.nan)
    return np.array(out)


def run_zone(args):
    zone, year = args
    ci = load_carbon(year)[zone].to_numpy()
    off = P.utc_offset(zone)
    rows = []
    roll = {}
    for s in (3, 6, 12, 24):
        r = capped_shift(ci, PHI, np.inf, s)
        roll[(np.inf, s)] = r.baseline_g - r.optimised_g
    for h in (0.5, 0.2):
        for s in (12, 24):
            r = capped_shift(ci, PHI, 1 + h, s)
            roll[(h, s)] = r.baseline_g - r.optimised_g
    pred = _profile_prediction(ci, off)
    for h in HS:
        cap = np.inf if np.isinf(h) else 1 + h
        for shape in (("flat", "workday") if np.isinf(h) else ("flat",)):
            for d in range(24):
                cb = P.blocks(ci, d, off)
                arr = PHI * P.arrival_shape(shape, d)
                room = np.inf if np.isinf(h) else cap - (1 - PHI)
                y = P.anchored_served(cb, arr, room)
                sav = float(((cb * arr).sum() - (cb * y).sum()) / cb.size)
                rows.append(dict(zone=zone, year=year, h=h, shape=shape, D=d, saving=sav,
                                 roll12=roll[(h, 12)], roll24=roll[(h, 24)],
                                 roll3=roll[(np.inf, 3)], roll6=roll[(np.inf, 6)],
                                 delay=P.mean_delay_anchored(arr, y),
                                 pred_kept=pred[d] if (np.isinf(h) and shape == "flat") else np.nan,
                                 mean_ci=float(ci.mean())))
    return rows


def summarise(z: pd.DataFrame) -> pd.DataFrame:
    z = z[z.roll24 > 0.5].copy()  # drop zones with (almost) nothing to shift (HK, ID)
    z["kept"] = z.saving / z.roll24
    g = z.groupby(["zone", "year", "h", "shape"])
    per = g.apply(lambda d: pd.Series(dict(
        best_D=int(d.D.iloc[d.saving.argmax()]), worst_D=int(d.D.iloc[d.saving.argmin()]),
        kept_best=d.kept.max(), kept_worst=d.kept.min(), kept_mean=d.kept.mean(),
        kept_business=float(d.kept[d.D == BUSINESS].iloc[0]),
        roll12_kept=float(d.roll12.iloc[0] / d.roll24.iloc[0]),
        best_over_worst=d.saving.max() / max(d.saving.min(), 1e-9),
        best_beats_roll12=bool(d.saving.max() > d.roll12.iloc[0]),
        business_below_roll6=bool(float(d.saving[d.D == BUSINESS].iloc[0]) < d.roll6.iloc[0]),
        business_rank=float(d.kept.rank(pct=True)[d.D == BUSINESS].iloc[0]),
        delay_best=float(d.delay.iloc[d.saving.argmax()]),
        delay_worst=float(d.delay.iloc[d.saving.argmin()]),
    )), include_groups=False).reset_index()
    rows = []
    for (h, shape, year), d in per.groupby(["h", "shape", "year"]):
        rows.append(dict(h=h, shape=shape, year=year, zones=len(d),
                         kept_best_median=d.kept_best.median(), kept_worst_median=d.kept_worst.median(),
                         kept_business_median=d.kept_business.median(),
                         roll12_kept_median=d.roll12_kept.median(),
                         best_over_worst_median=d.best_over_worst.median(),
                         share_best_beats_roll12=d.best_beats_roll12.mean(),
                         share_business_below_roll6=d.business_below_roll6.mean(),
                         share_business_is_bottom_quarter=(d.business_rank <= 0.25).mean(),
                         delay_best_median=d.delay_best.median(), delay_worst_median=d.delay_worst.median()))
    return per, pd.DataFrame(rows)


def checks(z: pd.DataFrame) -> pd.DataFrame:
    u = z[(np.isinf(z.h)) & (z["shape"] == "flat") & (z.roll24 > 0.5)].copy()
    u["kept"] = u.saving / u.roll24
    out = []
    for year, d in u.groupby("year"):
        r = np.corrcoef(d.kept, d.pred_kept)[0, 1]
        # does the average day pick the right deadline? loss of choosing argmax(pred)
        loss = []
        for _, dz in d.groupby("zone"):
            pick = dz.iloc[dz.pred_kept.argmax()]
            loss.append(1 - pick.saving / dz.saving.max())
        out.append(dict(year=year, check="avg_day_predicts_kept", r2=r ** 2,
                        median_loss_of_avg_day_choice=float(np.median(loss)),
                        p90_loss=float(np.quantile(loss, 0.9))))
    return pd.DataFrame(out)


def lp_check() -> pd.DataFrame:
    """Re-derive headline cells with the per-arrival transport LP (independent of the greedy)."""
    out = []
    ci_all = load_carbon(2022)
    for zone in ("US-CAL-CISO", "DE", "IE"):
        ci = ci_all[zone].to_numpy()
        off = P.utc_offset(zone)
        r24 = {h: capped_shift(ci, PHI, np.inf if np.isinf(h) else 1 + h, 24) for h in (np.inf, 0.2)}
        for h in (np.inf, 0.2):
            room = np.inf if np.isinf(h) else 1 + h - (1 - PHI)
            for d in (6, BUSINESS, 14, 18):
                cb = P.blocks(ci, d, off)
                arr = PHI * np.ones(24)
                lp = sum((cb[k] * P.lp_anchored(cb[k], arr, room)).sum() for k in range(len(cb)))
                sav_lp = ((cb * arr).sum() - lp) / cb.size
                sav_greedy = P.anchored_saving(ci, PHI, np.inf if np.isinf(h) else 1 + h, d, off)
                roll = r24[h].baseline_g - r24[h].optimised_g
                out.append(dict(zone=zone, h=h, D=d, saving_lp=sav_lp, saving_greedy=sav_greedy,
                                kept_lp=sav_lp / roll))
    return pd.DataFrame(out)


def plot(z: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zones = ["US-CAL-CISO", "AU-NSW", "DE", "GB", "IE", "US-MIDW-MISO"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, h, title in ((axes[0], np.inf, "uncapped"), (axes[1], 0.2, "+20% headroom")):
        for zone in zones:
            d = z[(z.zone == zone) & (z.year == 2022) & (z["shape"] == "flat") &
                  ((z.h == h) | (np.isinf(z.h) & np.isinf(h)))].sort_values("D")
            ax.plot(d.D, d.saving / d.roll24, marker=".", label=zone)
        ax.axvline(BUSINESS, color="grey", ls=":", lw=1)
        ax.axhline(1.0, color="k", lw=0.5)
        ax.set_xlabel("deadline (local hour)")
        ax.set_title(title)
        ax.set_xticks(range(0, 24, 4))
    axes[0].set_ylabel("share of rolling-24 h saving")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "phase_clock.png", dpi=150)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_phase.pdf")


def main():
    if "--plot-only" not in sys.argv:
        tasks = [(zone, y) for y in YEARS for zone in HUBS]
        with ProcessPoolExecutor() as ex:
            rows = [r for part in ex.map(run_zone, tasks) for r in part]
        z = pd.DataFrame(rows)
        z.to_csv(OUT / "phase_zones.csv", index=False, float_format="%.4f")
    z = pd.read_csv(OUT / "phase_zones.csv")
    per, summ = summarise(z)
    per.to_csv(OUT / "phase_per_zone.csv", index=False, float_format="%.4f")
    summ.to_csv(OUT / "phase_summary.csv", index=False, float_format="%.4f")
    chk = checks(z)
    chk.to_csv(OUT / "phase_checks.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(summ.to_string())
    print(chk.to_string())
    if "--plot-only" not in sys.argv:
        lp = lp_check()
        lp.to_csv(OUT / "phase_lpcheck.csv", index=False, float_format="%.4f")
        print(lp.to_string())
    plot(z)


if __name__ == "__main__":
    main()
