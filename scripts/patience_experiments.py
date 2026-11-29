"""F37: the price of patience. Who bears the delay of carbon-aware shifting?

For every zone (Electricity Maps, 123 zones x 2020-2022) and US balancing authority
(EIA-930 2022, average and marginal), phi = 0.5, 24 h slack, headroom h in
{0.2, 0.42, uncapped}:

* the carbon-optimal schedule with the least delay (lexicographic LP), its saving S,
  mean delay D (Little's law), price of patience S/(phi D), and the solver's default
  optimum's delay (is delay left on the table for free?);
* the carbon-delay frontier: waiting cost w in g/kWh per hour (= the tilted signal c_t + w t);
* checks: FIFO cohort delays = Little's law, Abel sum = LP saving, descent bound;
* an independent route to the frontier on 2022 (epsilon-constraint LP: min carbon s.t.
  mean delay <= D/2) and the deadline alternative (slack 3, 6, 12 h at equal headroom).

Outputs: results/patience_{zones,bas,frontier,deadline,summary}.csv,
figures/patience_frontier.png, paper/sigmetrics/fig_patience.pdf.
`--plot-only` recomputes the summary and figures from the CSVs.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from carbonshift import patience as P
from carbonshift.data import load_carbon
from carbonshift.facility import _cumulative_bounds
from carbonshift.waterfill import daily_amplitude

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI = 0.5
HS = (0.2, 0.42, np.inf)
WS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def zone_rows(args):
    label, ci = args
    ci = np.asarray(ci, float)
    a = np.full(len(ci), PHI)
    base = dict(label, A=daily_amplitude(ci, "minmax"), std=float(ci.std()), mean=float(ci.mean()),
                descent=P.mean_descent(ci))
    rows, front = [], []
    for h in HS:
        cap = 1 + h
        r = P.schedule(ci, PHI, cap, 24, min_delay=True)
        row = dict(base, h=h, S=r.saving, D=r.delay_h, price=r.price,
                   D_fifo=P.fifo_delay(a, r.served), S_abel=P.abel_saving(ci, a, r.served),
                   S_bound=P.descent_bound(ci, a, r.served))
        if np.isfinite(h):
            row["D_default"] = P.schedule(ci, PHI, cap, 24, min_delay=False).delay_h
        rows.append(row)
        for w, s, d in P.frontier(ci, PHI, cap, 24, ws=WS):
            front.append(dict(label, h=h, w=w, S=s, D=d, S0=r.saving, D0=r.delay_h))
    return rows, front


def eps_constraint(ci, cap, dmax, slack=24):
    """Independent frontier route: min carbon subject to mean delay <= dmax."""
    ci = np.asarray(ci, float)
    L = len(ci)
    arr = np.full(L, PHI)
    lo, hi = _cumulative_bounds(arr, slack)
    room = np.full(L, cap - (1 - PHI))
    carbon = ci - np.append(ci[1:], 0.0)
    D = sparse.diags([np.ones(L), -np.ones(L - 1)], [0, -1], format="csr")
    # sum B = sum cumsum(arr) - sum Y <= dmax * sum arr  <=>  -sum Y <= dmax*sum(arr) - sum(cumsum arr)
    A = sparse.vstack([D, -D, sparse.csr_matrix(-np.ones((1, L)))], format="csr")
    b = np.concatenate([room, np.zeros(L), [dmax * arr.sum() - np.cumsum(arr).sum()]])
    res = linprog(carbon, A_ub=A, b_ub=b, bounds=np.column_stack([lo, hi]), method="highs")
    served = np.diff(res.x, prepend=0.0)
    return float((ci * arr).sum() - (ci * served).sum()) / L, P.mean_delay(arr, served)


def check_rows(args):
    label, ci, D0, S0 = args
    out = []
    for h in (0.42,):
        s_half, d_half = eps_constraint(ci, 1 + h, D0 / 2)
        row = dict(label, h=h, S0=S0, D0=D0, S_halfdelay=s_half, D_halfdelay=d_half)
        for slack in (3, 6, 12):
            r = P.schedule(ci, PHI, 1 + h, slack, min_delay=True)
            row[f"S_slack{slack}"], row[f"D_slack{slack}"] = r.saving, r.delay_h
            # the tilted (soft) alternative at the same mean delay, by epsilon-constraint
            row[f"S_soft_at_slack{slack}"] = eps_constraint(ci, 1 + h, r.delay_h)[0]
        out.append(row)
    return out


def jobs():
    for year in (2020, 2021, 2022):
        df = load_carbon(year)
        for z in df.columns:
            ci = df[z].to_numpy(float)
            if np.isnan(ci).any() or ci.std() < 1e-9:
                continue
            yield dict(set="zones", zone=z, year=year), ci
    from carbonshift.eia930 import signals
    sig = signals()
    for ba, d in sig.groupby("ba"):
        for kind in ("average", "marginal"):
            ci = d.sort_values("utc")[kind].to_numpy(float)
            if np.isnan(ci).any() or ci.std() < 1e-9:
                continue
            yield dict(set=f"ba_{kind}", zone=ba, year=2022), ci


def frontier_interp(f):
    """Per zone/h: saving kept at half the delay, and delay needed for 90% / 95% of the saving."""
    rows = []
    for key, g in f.groupby(["set", "zone", "year", "h"]):
        g = g.sort_values("D")
        D0, S0 = g.D0.iloc[0], g.S0.iloc[0]
        d = np.concatenate([g.D.to_numpy() / D0, [1.0]])
        s = np.concatenate([g.S.to_numpy() / S0, [1.0]])
        o = np.argsort(d)
        d, s = d[o], s[o]
        rows.append(dict(zip(["set", "zone", "year", "h"], key),
                         kept_at_half_delay=float(np.interp(0.5, d, s)),
                         delay_for_90=float(np.interp(0.9, s, d)) if s.min() < 0.9 else np.nan,
                         delay_for_95=float(np.interp(0.95, s, d)) if s.min() < 0.95 else np.nan,
                         kept_w1=float(g.loc[g.w == 1.0, "S"].iloc[0] / S0),
                         delay_w1=float(g.loc[g.w == 1.0, "D"].iloc[0] / D0)))
    return pd.DataFrame(rows)


def summarise(z, f, chk):
    fi = frontier_interp(f)
    rows = []
    for (st, h), g in z.groupby(["set", "h"]):
        gi = fi[(fi.set == st) & (fi.h == h)]
        rows.append(dict(set=st, h=h, n=len(g), D_median=g.D.median(), D_p10=g.D.quantile(.1), D_p90=g.D.quantile(.9),
                         price_median=g.price.median(), price_over_A=(g.price / g.A).median(),
                         S_median=g.S.median(),
                         free_delay_cut=float(((g.D_default - g.D) / g.D_default).median()) if "D_default" in g and g.D_default.notna().any() else np.nan,
                         kept_half_delay=gi.kept_at_half_delay.median(), delay_for_90=gi.delay_for_90.median(),
                         delay_for_95=gi.delay_for_95.median(), kept_w1=gi.kept_w1.median(), delay_w1=gi.delay_w1.median(),
                         rho_price_A=g.price.corr(g.A, method="spearman"),
                         rho_price_descent=g.price.corr(g.descent, method="spearman"),
                         rho_price_std=g.price.corr(g["std"], method="spearman"),
                         max_little_gap=float((g.D - g.D_fifo).abs().max()),
                         max_abel_gap=float((g.S - g.S_abel).abs().max()),
                         bound_ok=bool((g.S <= g.S_bound + 1e-6).all())))
    s = pd.DataFrame(rows)
    if chk is not None and len(chk):
        c = chk
        extra = dict(set="check_2022", h=0.42, n=len(c),
                     kept_half_delay=float((c.S_halfdelay / c.S0).median()))
        for sl in (3, 6, 12):
            extra[f"D_slack{sl}"] = float(c[f"D_slack{sl}"].median())
            extra[f"kept_slack{sl}"] = float((c[f"S_slack{sl}"] / c.S0).median())
            extra[f"kept_soft{sl}"] = float((c[f"S_soft_at_slack{sl}"] / c.S0).median())
            extra[f"soft_beats_deadline{sl}"] = float((c[f"S_soft_at_slack{sl}"] >= c[f"S_slack{sl}"] - 1e-6).mean())
        s = pd.concat([s, pd.DataFrame([extra])], ignore_index=True)
    return s, fi


def plot(z, f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    zz = f[(f.set == "zones") & (f.year == 2022)]
    for h, col, lab in ((0.42, "C0", "+42% headroom"), (np.inf, "C3", "uncapped")):
        g = zz[zz.h == h]
        d = g.groupby("w").apply(lambda b: pd.Series({"d": (b.D / b.D0).median(), "s": (b.S / b.S0).median()}),
                                 include_groups=False)
        ax[0].plot(np.r_[1.0, d.d.values], np.r_[1.0, d.s.values], "o-", color=col, label=lab, ms=3)
        for w, rr in d.iterrows():
            if w in (1.0, 4.0):
                ax[0].annotate(f"w={w:g}", (rr.d, rr.s), fontsize=6, xytext=(3, -8), textcoords="offset points")
    ax[0].plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    ax[0].set_xlabel("mean delay / carbon-optimal delay")
    ax[0].set_ylabel("saving / carbon-optimal saving")
    ax[0].set_title("(a) carbon-delay frontier (median zone, 2022)", fontsize=8)
    ax[0].legend(fontsize=7)
    g = z[(z.set == "zones") & (z.h == 0.42)]
    ax[1].scatter(g.A, g.price, s=4, alpha=0.5)
    xs = np.linspace(0, g.A.max(), 50)
    ax[1].plot(xs, xs / 12, "k--", lw=0.8, label="A/12 (sine, uncapped)")
    ax[1].plot(xs, xs / (3 * np.pi), "k:", lw=0.8, label="A/3π (sine max)")
    ax[1].set_xlabel("mean daily swing A (g/kWh)")
    ax[1].set_ylabel("price of patience (g/kWh per h)")
    ax[1].set_title("(b) grams per job-hour, +42%, 123 zones × 3 yr", fontsize=8)
    ax[1].legend(fontsize=6)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "patience_frontier.png", dpi=200)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_patience.pdf")


def main():
    OUT.mkdir(exist_ok=True)
    if "--plot-only" not in sys.argv:
        js = list(jobs())
        with ProcessPoolExecutor() as ex:
            res = list(ex.map(zone_rows, js, chunksize=4))
        z = pd.DataFrame([r for rr, _ in res for r in rr])
        f = pd.DataFrame([r for _, ff in res for r in ff])
        z.to_csv(OUT / "patience_zones.csv", index=False)
        f.to_csv(OUT / "patience_frontier.csv", index=False)
        g = z[(z.set == "zones") & (z.year == 2022) & (z.h == 0.42)]
        cj = [(dict(zone=r.zone), js_ci, r.D, r.S) for r in g.itertuples()
              for (lab, js_ci) in js if lab["set"] == "zones" and lab["year"] == 2022 and lab["zone"] == r.zone]
        with ProcessPoolExecutor() as ex:
            chk = pd.DataFrame([r for rr in ex.map(check_rows, cj, chunksize=4) for r in rr])
        chk.to_csv(OUT / "patience_deadline.csv", index=False)
    z = pd.read_csv(OUT / "patience_zones.csv")
    f = pd.read_csv(OUT / "patience_frontier.csv")
    chk = pd.read_csv(OUT / "patience_deadline.csv")
    s, fi = summarise(z, f, chk)
    s.to_csv(OUT / "patience_summary.csv", index=False)
    fi.to_csv(OUT / "patience_frontier_points.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(s.T.to_string())
    plot(z, f)


if __name__ == "__main__":
    main()
