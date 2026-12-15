"""F55: beyond a day, slack buys a prophet's saving.

For every zone (Electricity Maps, 123 zones) and window of k days, 1-hour jobs:
* hindsight (Sukprasert) saving split exactly into the one-day part and the
  beyond-day part (expected minimum of k daily troughs);
* the extreme-value law for the beyond-day part from one-day statistics only
  (trough std, day-to-day correlation): exact AR(1) Gaussian expected maximum,
  the effective-sample-size shortcut, and iid days, against the exact value;
* the share of the beyond-day part a causal scheduler with a *perfect* forecast
  of the next L days keeps (AR(1) optimal stopping; parameters fitted on the
  previous year, and an in-sample 'oracle-parameter' variant);
* synthetic AR(1) keep ratio vs rho (the persistence law).

Test years 2021 and 2022 (parameters from 2020 and 2021).
Cross-check (results/prophet_checks.csv): the exact split equals
temporal.shift_one_zone's deferral bound (an independent code path).

Outputs: results/prophet_{zones,summary,law,synthetic,checks}.csv,
figures/prophet.png, paper/sigmetrics/fig_prophet.pdf. ``--plot-only`` re-plots.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import prophet as P
from carbonshift import temporal
from carbonshift.data import as_matrix, load_carbon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
KS = (2, 3, 7, 14, 30, 90)
LOOKS = (1, 2, 4, 7)
K_MAX = 90


def run_year(test_year: int) -> pd.DataFrame:
    Xtr, ztr = as_matrix(load_carbon(test_year - 1))
    Xte, zte = as_matrix(load_carbon(test_year))
    assert ztr == zte
    n = P.n_arrivals(Xte.shape[0], K_MAX)
    rows = []
    for zi, z in enumerate(zte):
        tr, te = Xtr[:, zi], Xte[:, zi]
        mu, sd, rho = P.trough_stats(tr)
        mu2, sd2, rho2 = P.trough_stats(te)
        if sd < 1 or sd2 < 1:
            continue  # flat hydro/nuclear grids: nothing to shift
        m = P.daily_troughs(te)
        for k in KS:
            B = P.trough_matrix(m, k, n)
            day1, beyond = P.hindsight_saving(te, k, n)
            row = dict(year=test_year, zone=z, k=k, mean=float(te[:n].mean()),
                       day1=day1, beyond=beyond, sigma_m=sd2, rho=rho2,
                       law=P.evt_beyond_day(sd2, rho2, k),
                       law_iid=P.evt_beyond_day(sd2, rho2, k, iid=True),
                       law_ar1=P.evt_beyond_day_ar1(sd2, rho2, k))
            for L in LOOKS:
                if L >= k:
                    continue
                got = P.stop_policy(B, mu, sd, rho, L)
                row[f"online_L{L}"] = float((B[:, 0] - got).mean())
            got = P.stop_policy(B, mu2, sd2, rho2, 1)
            row["online_L1_oracle"] = float((B[:, 0] - got).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def checks(df: pd.DataFrame) -> pd.DataFrame:
    X, zones = as_matrix(load_carbon(2022))
    n = P.n_arrivals(X.shape[0], K_MAX)
    out = []
    for z in ["DE", "US-CAL-CISO", "IN-WE", "GB"]:
        if z not in zones:
            continue
        ci = X[:, zones.index(z)]
        for k in (7, 30):
            r = temporal.shift_one_zone(ci, 1, 24 * k - 1)
            ref = float((r.baseline[:n] - r.defer[:n]).mean())
            row = df[(df.year == 2022) & (df.zone == z) & (df.k == k)].iloc[0]
            out.append(dict(zone=z, k=k, split_sum=row.day1 + row.beyond,
                            temporal_defer=ref, abs_diff=abs(row.day1 + row.beyond - ref)))
    return pd.DataFrame(out)


def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, law = [], []
    for (y, k), g in df.groupby(["year", "k"]):
        r = dict(year=y, k=k, zones=len(g), day1_median=g.day1.median(),
                 beyond_median=g.beyond.median(),
                 beyond_share_of_total=g.beyond.sum() / (g.day1 + g.beyond).sum(),
                 rho_median=g.rho.median())
        for c in [c for c in g.columns if c.startswith("online_") and g[c].notna().any()]:
            r[f"keep_{c[7:]}_pooled"] = g[c].sum() / g.beyond.sum()
            r[f"keep_{c[7:]}_median"] = (g[c] / g.beyond).median()
            r[f"total_keep_{c[7:]}_pooled"] = (g.day1 + g[c]).sum() / (g.day1 + g.beyond).sum()
        rows.append(r)
        for lab in ("law_ar1", "law", "law_iid"):
            e = g.beyond - g[lab]
            law.append(dict(year=y, k=k, model=lab,
                            r2=1 - (e**2).sum() / ((g.beyond - g.beyond.mean()) ** 2).sum(),
                            median_ratio=(g[lab] / g.beyond).median(),
                            spearman=g[[lab, "beyond"]].corr("spearman").iloc[0, 1]))
    return pd.DataFrame(rows), pd.DataFrame(law)


def synthetic() -> pd.DataFrame:
    rows = []
    for rho in (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
        for k in (7, 30):
            p, o = P.ar1_keep_mc(rho, k, n=20000, seed=11)
            rows.append(dict(rho=rho, k=k, prophet_sd=p, online_sd=o, keep=o / p,
                             iid_law_sd=P.expected_max_normal(P.k_effective(k, rho))))
    return pd.DataFrame(rows)


def plot(df, syn):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    g = df[df.year == 2022]
    ax[0].loglog(g.beyond.clip(lower=0.1), g.law_ar1.clip(lower=0.1), ".", ms=3, alpha=0.5,
                 label="AR(1) troughs (one-day statistics)")
    ax[0].loglog(g.beyond.clip(lower=0.1), g.law_iid.clip(lower=0.1), ".", ms=3, alpha=0.3,
                 color="0.6", label="iid days")
    lim = [0.1, g.beyond.max() * 1.5]
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set(xlabel="beyond-day saving, exact (g/kWh)", ylabel="extreme-value law (g/kWh)",
              title="(a) one-day statistics predict k-day slack")
    ax[0].legend(fontsize=7)
    med = g.groupby("k")[["day1", "beyond"]].median()
    tot = g.groupby("k").sum(numeric_only=True)
    ax[1].plot(med.index, med.day1 + med.beyond, "o-", label="hindsight (Sukprasert)")
    for L, c in zip((1, 4), ("C1", "C2")):
        col = f"online_L{L}"
        ks = tot.index[tot[col].notna() & (tot[col] > 0)]
        keep = tot.loc[ks, col] / tot.loc[ks, "beyond"]
        ax[1].plot(ks, med.loc[ks, "day1"] + keep * med.loc[ks, "beyond"], "s-", color=c,
                   label=f"perfect {L}-day forecast, optimal stopping")
    ax[1].axhline(med.day1.iloc[0], color="0.5", ls=":", lw=0.8, label="one-day saving")
    ax[1].set_xscale("log")
    ax[1].set(xlabel="window k (days)", ylabel="median saving (g/kWh)",
              title="(b) slack beyond a day is mostly a prophet's")
    ax[1].legend(fontsize=7)
    for k, mk in ((7, "o-"), (30, "s-")):
        s = syn[syn.k == k]
        ax[2].plot(s.rho, s.keep, mk, label=f"AR(1), k={k}")
    ax[2].axvline(g.rho.median(), color="0.5", ls=":", lw=0.8, label="median zone rho")
    ax[2].set(xlabel="day-to-day trough correlation rho", ylabel="online / prophet",
              title="(c) persistence widens the prophet gap", ylim=(0, 1))
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "prophet.png", dpi=150)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_prophet.pdf")


def main():
    if "--summary-only" in sys.argv:
        df = pd.read_csv(RES / "prophet_zones.csv")
        summ, law = summarize(df)
        summ.to_csv(RES / "prophet_summary.csv", index=False)
        law.to_csv(RES / "prophet_law.csv", index=False)
        plot(df, pd.read_csv(RES / "prophet_synthetic.csv"))
        return
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(RES / "prophet_zones.csv"), pd.read_csv(RES / "prophet_synthetic.csv"))
        return
    df = pd.concat([run_year(2021), run_year(2022)], ignore_index=True)
    df.to_csv(RES / "prophet_zones.csv", index=False)
    summ, law = summarize(df)
    summ.to_csv(RES / "prophet_summary.csv", index=False)
    law.to_csv(RES / "prophet_law.csv", index=False)
    syn = synthetic()
    syn.to_csv(RES / "prophet_synthetic.csv", index=False)
    chk = checks(df)
    chk.to_csv(RES / "prophet_checks.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string())
    print(law.round(3).to_string())
    print(syn.round(3).to_string())
    print(chk.to_string())
    plot(df, syn)


if __name__ == "__main__":
    main()
