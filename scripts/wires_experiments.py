"""F72: the wires are a carbon signal.

US balancing authorities with >= 5% fossil generation, 2022-2024 (EIA-930 hourly demand and
fuel mix via PUDL; the F66/F68 panel). Signals as in F68 (GWP100, 1% leakage): average a_t,
short-run marginal m_t, target signal m^T_t. Variable losses l = a D^2 calibrated to a share
lam_v of energy ('transmission' 2%, 'td' 3.5%), so mu_t = 2 a D_t.

(A) Daily water-filling (phi = 0.5, h = 0.2, and uncapped) planned on a, m, m(1 + mu) (loss-aware)
    and on demand alone (a carbon-blind valley filler); each scored consequentially on
    m(1 + mu): signal term + wires term (carbonshift.wires.decompose).
(B) Under a binding clean-energy target set on sales: re-timing term scored on m^T (F68), wires
    term unchanged (the saved generation is fossil at the margin).
(C) Robustness: net load (D - solar - wind) as the flow proxy instead of demand.
(D) Second derivations: E_wires by the covariance identity; the exact quadratic loss change of a
    small fleet (finite difference) vs the first-order formula; break-even fleet size F*.

Outputs: results/wires_*.csv, paper/sigmetrics/fig_wires.pdf.
Run: python scripts/wires_experiments.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import fossilmargin as fm
from carbonshift import horizon as hz
from carbonshift import wires as wr

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "eia930"
YEARS = (2022, 2023, 2024)
PHI, CAP = 0.5, 1.2


def demand(year: int, ba: str, index: pd.DatetimeIndex, dm: pd.DataFrame) -> np.ndarray | None:
    d = dm[dm.ba == ba].drop_duplicates("utc").set_index("utc").demand.astype(float)
    d = d[d > 0].reindex(index)
    if d.notna().mean() < 0.9:
        return None
    d = d.interpolate(limit=6).ffill().bfill()
    # clip gross outliers (EIA-930 spikes): beyond 3x the median
    med = float(d.median())
    return d.clip(upper=3 * med, lower=med / 3).to_numpy()


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    f = hz.factors(*hz.REFERENCE)
    rows, checks = [], []
    for year in YEARS:
        df = hz.fuelmix(year)
        dm = pd.read_csv(DATA / f"demand_{year}.csv.gz", parse_dates=["utc"])
        nb = 0
        for ba in sorted(df.ba.unique()):
            g = hz.ba_hourly(df, ba, year)
            if g is None:
                continue
            tot = g.to_numpy().sum()
            coal = g.coal.sum() / tot
            if (g.coal.sum() + g.gas.sum()) / tot < 0.05:
                continue
            D = demand(year, ba, g.index, dm)
            if D is None:
                continue
            nb += 1
            netl = np.clip(D - g.solar.to_numpy() - g.wind.to_numpy(), 0.05 * D.mean(), None)
            b = hz.margin_shares(g)
            a = hz.intensity(g, f)
            m = hz.marginal_signal(g, f, b)
            eb = fm.displaced_intensity(g, b, f, "vre")
            mT = fm.target_signal(g, b, f, eb)
            n = len(m) // 24 * 24
            hours = g.index.hour.to_numpy()[:n]
            dd = D[:n].reshape(-1, 24)
            mm = m[:n].reshape(-1, 24)
            corr_within = np.nanmedian([np.corrcoef(x, y)[0, 1] for x, y in zip(dd, mm) if x.std() > 0 and y.std() > 0])
            for proxy, L in (("demand", D), ("netload", netl)):
                for cal, lam in wr.CALIBRATIONS.items():
                    mu = wr.marginal_loss_factor(L, lam)
                    for cap, tag in ((CAP, "h0.2"), (np.inf, "uncapped")):
                        plans = {"avg": a, "marg": m, "lossaware": m * (1 + mu), "load": L}
                        r = dict(year=year, ba=ba, proxy=proxy, cal=cal, cap=tag, coal=coal,
                                 demand_mw=float(D.mean()), mu_mean=float(mu.mean()),
                                 mu_p95_over_p5=float(np.quantile(mu, 0.95) / np.quantile(mu, 0.05)),
                                 corr_D_m_within=float(corr_within),
                                 mu_day_range=float(np.median(np.ptp(mu[:n].reshape(-1, 24), axis=1))))
                        for k, s in plans.items():
                            dr = hz.waterfill_draw(s, PHI, cap)
                            dec = wr.decompose(m, dr, mu)
                            r[f"{k}_signal"] = dec["signal"]
                            r[f"{k}_wires"] = dec["wires"]
                            r[f"{k}_total"] = dec["total"]
                            r[f"{k}_energy"] = dec["energy"]
                            r[f"{k}_scale"] = dec["scale"]
                            r[f"{k}_timing"] = dec["timing"]
                            r[f"{k}_target"] = hz.saving(mT, dr)
                            # under a sales-based target: moved energy (incl. average losses) priced at m^T,
                            # the timing part (net generation cut) kept whole at the short-run margin
                            r[f"{k}_target_wires"] = (1 + float(mu.mean())) * r[f"{k}_target"] + dec["timing"]
                            for share in (0.05, 0.25):
                                r[f"{k}_self_{share}"] = float(np.mean(m)) * wr.self_loss(L, dr, lam, share * float(L.mean()))
                            if proxy == "demand" and cal == "transmission" and tag == "h0.2":
                                F = 1e-3 * float(L.mean())
                                checks.append(dict(year=year, ba=ba, plan=k,
                                                   energy=dec["energy"],
                                                   energy_cov=wr.wires_energy_cov(L, dr, lam),
                                                   energy_exact_small=-wr.exact_loss_change(L, dr, lam, F),
                                                   breakeven_share=wr.breakeven_fleet(L, dr) / float(L.mean())))
                        rows.append(r)
        print(year, nb, "BAs")
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "wires_bas.csv", index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(RESULTS / "wires_checks.csv", index=False)

    out = []
    for (proxy, cal, cap), s in res.groupby(["proxy", "cal", "cap"]):
        P = lambda c: s[c].sum()
        tgt_plus = s.marg_target + s.marg_wires
        out.append(dict(proxy=proxy, cal=cal, cap=cap, n=len(s),
                        mu_mean_median=s.mu_mean.median(),
                        marg_signal_median=s.marg_signal.median(), marg_wires_median=s.marg_wires.median(),
                        wires_share_of_total_pooled=P("marg_wires") / P("marg_total"),
                        wires_share_median=(s.marg_wires / s.marg_total).median(),
                        marg_wires_negative=(s.marg_wires < 0).mean(),
                        avg_wires_share_pooled=P("avg_wires") / P("avg_total"),
                        avg_wires_negative=(s.avg_wires < 0).mean(),
                        energy_pct_median=100 * s.marg_energy.median(),
                        lossaware_gain_pooled=P("lossaware_total") / P("marg_total") - 1,
                        load_plan_total_over_marg_pooled=P("load_total") / P("marg_total"),
                        load_plan_wires_over_marg_wires_pooled=P("load_wires") / P("marg_wires"),
                        target_kept_without_wires_pooled=P("marg_target") / P("marg_signal"),
                        target_kept_with_wires_pooled=tgt_plus.sum() / P("marg_total"),
                        wires_share_under_target_pooled=P("marg_wires") / tgt_plus.sum(),
                        wires_share_under_target_median=(s.marg_wires / tgt_plus).where(tgt_plus > 0).median(),
                        corr_D_m_within_median=s.corr_D_m_within.median(),
                        mu_day_range_pp_median=100 * s.mu_day_range.median(),
                        scale_share_of_wires_pooled=P("marg_scale") / P("marg_wires"),
                        timing_share_of_total_pooled=P("marg_timing") / P("marg_total"),
                        timing_share_median=(s.marg_timing / s.marg_total).median(),
                        timing_negative=(s.marg_timing < 0).mean(),
                        energy_negative=(s.marg_energy < 0).mean(),
                        load_energy_pct_median=100 * s.load_energy.median(),
                        load_timing_gpkwh_median=(s.load_total - s.load_signal * (1 + s.mu_mean)).median(),
                        target_kept_with_wires_v2_pooled=P("marg_target_wires") / P("marg_total"),
                        timing_share_under_target_pooled=P("marg_timing") / P("marg_target_wires"),
                        self5_over_total_median=(s["marg_self_0.05"] / s.marg_total).median(),
                        self25_over_total_median=(s["marg_self_0.25"] / s.marg_total).median()))
    su = pd.DataFrame(out)
    su.to_csv(RESULTS / "wires_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(su.T.to_string())
    ck["rel_cov"] = (ck.energy - ck.energy_cov).abs() / ck.energy.abs().clip(lower=1e-12)
    ck["rel_exact"] = (ck.energy - ck.energy_exact_small).abs() / ck.energy.abs().clip(lower=1e-12)
    print("checks: max rel err cov", ck.rel_cov.max(), "median rel err exact(F=0.1% of D)", ck.rel_exact.median(),
          "p95", ck.rel_exact.quantile(0.95))
    print("break-even fleet / BA mean demand (marg plan, positive dividend only):",
          ck[(ck.plan == "marg") & (ck.energy > 0)].breakeven_share.describe().to_string())
    figure(res)


def figure(res: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = res[(res.proxy == "demand") & (res.cap == "h0.2")]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for cal, col in (("transmission", "#2166ac"), ("td", "#b2182b")):
        q = s[s.cal == cal]
        ax[0].scatter(q.corr_D_m_within, q.marg_wires / q.marg_total, s=9, c=col, alpha=0.7, lw=0,
                      label={"transmission": "transmission (2%)", "td": "T&D (3.5%)"}[cal])
    ax[0].axhline(0, color="0.6", lw=0.6)
    ax[0].axvline(0, color="0.6", lw=0.6)
    ax[0].set_xlabel("within-day corr(demand, marginal signal)")
    ax[0].set_ylabel("wires share of saving")
    ax[0].legend(fontsize=7, frameon=False)
    q = s[s.cal == "td"]
    tgt = q.marg_target
    ax[1].axhline(0, color="0.6", lw=0.6)
    ax[1].scatter(q.marg_total, tgt, s=9, c="0.5", alpha=0.7, lw=0, label="re-timing term only (F68)")
    ax[1].scatter(q.marg_total, tgt + q.marg_wires, s=9, c="#b2182b", alpha=0.7, lw=0, label="+ wires (T&D)")
    ax[1].set_xlabel("saving, no target (g/kWh)")
    ax[1].set_ylabel("saving under target (g/kWh)")
    ax[1].legend(fontsize=7, frameon=False)
    for x in ax:
        x.tick_params(labelsize=7)
    fig.tight_layout()
    outdir = ROOT / "paper" / "sigmetrics"
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "fig_wires.pdf")
    fig.savefig(ROOT / "figures" / "wires.png", dpi=150)


if __name__ == "__main__":
    main()
