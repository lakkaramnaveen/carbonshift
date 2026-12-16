"""F56: where the signal is imputed, the saving is the estimator's.

For each of the 123 Electricity Maps zones (EuroSys'24 data) and 2020-2022:
* two fingerprint detectors (runs of identical values; mass at the monthly maximum)
  and the resulting class (flat / clipped / measured);
* the paper's 1-hour job, 24-hour slack deferral saving, split by whether the
  arrival hour sits at the ceiling (exact, via temporal.shift_one_zone);
* independent check: the share of the daily-trough saving a pure clock schedule
  (month x hour template, no daily information) keeps;
* the local-time position of the ceiling hours in the clipped zones;
* the effect on the paper's Global and Asia deferral reductions (Fig. 9 metric).

Outputs: results/forensics_{zones,summary,groups}.csv, figures/forensics.png,
paper/sigmetrics/fig_forensics.pdf. ``--plot-only`` re-plots.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import signal_forensics as F
from carbonshift.data import grouping_members, load_carbon
from carbonshift.temporal import relative_reduction

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
YEARS = (2020, 2021, 2022)
# UTC offsets of the clipped zones (standard time) for the local-night check
UTC_OFF = {"IL": 2, "IN-UP": 5.5, "KR": 9}


def run():
    zones, groups = [], []
    for y in YEARS:
        df = load_carbon(y)
        t = F.forensics_table(df)
        t["clock_share"] = [F.clock_share(df[z].to_numpy(), df.index) for z in t.index]
        t["year"] = y
        for z, off in UTC_OFF.items():
            m = F.ceiling_mask(df[z].to_numpy(), df.index)
            loc = ((df.index.hour.to_numpy() + off) % 24)[m]
            t.loc[z, "ceiling_local_night"] = float(((loc >= 19) | (loc < 6)).mean())
        zones.append(t.reset_index())
        bad = t.index[t["class"] != "measured"].tolist()
        for g in ("Global", "Asia"):
            mem = [z for z in grouping_members(g) if z in df]
            keep = [z for z in mem if z not in bad]
            for job in (1, 24):
                a = relative_reduction(df[mem].to_numpy(), job, 24)
                b = relative_reduction(df[keep].to_numpy(), job, 24)
                groups.append(dict(year=y, group=g, job=job, n=len(mem), n_imputed=len(mem) - len(keep),
                                   defer_all=a["defer_pct"], defer_measured=b["defer_pct"],
                                   interrupt_all=a["interrupt_pct"], interrupt_measured=b["interrupt_pct"]))
    Z = pd.concat(zones, ignore_index=True)
    G = pd.DataFrame(groups)
    S = Z.groupby(["year", "class"]).agg(n=("zone", "size"), plateau=("plateau_share", "median"),
                                         ceiling=("ceiling_share", "median"), max_run=("max_run_h", "median"),
                                         saving=("saving", "median"), from_ceiling=("saving_from_ceiling", "median"),
                                         clock=("clock_share", "median")).reset_index()
    RES.mkdir(exist_ok=True)
    Z.to_csv(RES / "forensics_zones.csv", index=False, float_format="%.4f")
    S.to_csv(RES / "forensics_summary.csv", index=False, float_format="%.4f")
    G.to_csv(RES / "forensics_groups.csv", index=False, float_format="%.4f")
    print(S.to_string())
    print(G.round(2).to_string())
    print(Z[Z["class"] != "measured"][["year", "zone", "class", "plateau_share", "max_run_h", "ceiling_share",
                                       "saving", "saving_from_ceiling", "clock_share", "ceiling_local_night"]].round(3).to_string())


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Z = pd.read_csv(RES / "forensics_zones.csv")
    Z = Z[Z.year == 2022]
    df = load_carbon(2022)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    sl = slice(24 * 120, 24 * 127)
    for z, c in (("KR", "#c0392b"), ("DE", "#2c3e50")):
        x = df[z].to_numpy()[sl]
        ax[0].plot(np.arange(len(x)) / 24, x - x.mean(), color=c, lw=1, label=z)
    ax[0].set_xlabel("day (May 2022)")
    ax[0].set_ylabel("g/kWh minus week mean")
    ax[0].legend(frameon=False, fontsize=7)
    ax[0].set_title("KR: one exact value every night", fontsize=8)
    m = Z[Z["class"] == "measured"].clock_share.dropna()
    ax[1].hist(m, bins=np.linspace(0, 1, 21), color="#7f8c8d", label="measured (117)")
    for v in Z[Z["class"] == "clipped"].clock_share:
        ax[1].axvline(v, color="#c0392b", lw=1.5)
    ax[1].set_xlabel("share of saving a clock schedule keeps")
    ax[1].set_ylabel("zones")
    ax[1].set_title("clipped zones (red): a clock is the oracle", fontsize=8)
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "forensics.png", dpi=200)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_forensics.pdf")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        run()
    plot()
