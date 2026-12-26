"""F66: the carbon signal has a time horizon (GWP20 vs GWP100, methane leakage), and the
carbon-aware schedule depends on it only through the coal-to-gas exchange ratio r.

(A) US balancing authorities with >= 5% fossil generation, 2022-2024 (EIA-930 hourly net
    generation by fuel, via PUDL). Signals: the reference (GWP100, 1.0% leakage, what today's
    signals assume) and alternatives (GWP20 / GWP100, leakage 0-15%). Daily water-filling,
    phi = 0.5, h = 0.2 (and uncapped). Per BA: share of the alternative signal's own optimum
    kept by the reference schedule, share of days whose cleanest hour differs, for the average
    signal and the (Siler-Evans) marginal signal.
(B) Critical leakage per BA: the GWP20 leakage at which the reference schedule keeps half,
    and zero, of the GWP20 optimum (0.25% grid up to 30%).
(C) Variance decomposition of log intensity into a fossil-share term and a coal-gas term,
    within days and across BAs (why time is robust and place less so).
(D) Place: Spearman rank of annual BA intensities and share of BA pairs whose order flips.
(E) Second derivations: saving by the covariance identity (F25) vs direct scoring; the
    marginal signal from margin shares vs a direct emissions regression.

Outputs: results/horizon_*.csv, figures/horizon.png, paper/sigmetrics/fig_horizon.pdf.
Run: python scripts/horizon_experiments.py   (needs data/eia930/fuelmix_<year>.csv.gz)
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from carbonshift import horizon as hz

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
YEARS = (2022, 2023, 2024)
PHI, CAP = 0.5, 1.2
LEAKS = (0.0, 0.005, 0.01, 0.02, 0.0295, 0.04, 0.05, 0.0566, 0.07, 0.0963, 0.12, 0.15)
GRID = np.round(np.arange(0.0, 0.3001, 0.0025), 4)


def bas_for(year: int) -> dict[str, pd.DataFrame]:
    df = hz.fuelmix(year)
    out = {}
    for ba in sorted(df.ba.unique()):
        g = hz.ba_hourly(df, ba, year)
        if g is None:
            continue
        tot = g.to_numpy().sum()
        if (g.coal.sum() + g.gas.sum()) / tot < 0.05:
            continue
        out[ba] = g
    return out


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    fref = hz.factors(*hz.REFERENCE)
    sweep, crit, decomp, place, checks = [], [], [], [], []
    for year in YEARS:
        G = bas_for(year)
        for ba, g in G.items():
            tot = g.to_numpy().sum()
            cs, gs = g.coal.sum() / tot, g.gas.sum() / tot
            b = hz.margin_shares(g)
            ca, ma = hz.intensity(g, fref), hz.marginal_signal(g, fref, b)
            da, dm = hz.waterfill_draw(ca, PHI, CAP), hz.waterfill_draw(ma, PHI, CAP)
            for H in (20, 100):
                for L in LEAKS:
                    f = hz.factors(H, L)
                    cb, mb = hz.intensity(g, f), hz.marginal_signal(g, f, b)
                    for sig, ref, alt, dref in (("average", ca, cb, da), ("marginal", ma, mb, dm)):
                        own = hz.saving(alt, hz.waterfill_draw(alt, PHI, CAP))
                        got = hz.saving(alt, dref)
                        own_u = hz.saving(alt, hz.waterfill_draw(alt, PHI, np.inf))
                        got_u = hz.saving(alt, hz.waterfill_draw(ref, PHI, np.inf))
                        sweep.append(dict(year=year, ba=ba, coal=cs, gas=gs, signal=sig, horizon=H, leak=L,
                                          r=f["coal"] / f["gas"], own=own, got=got, kept=got / own if own > 1e-9 else np.nan,
                                          kept_uncapped=got_u / own_u if own_u > 1e-9 else np.nan,
                                          own_rel=own / alt.mean(), flip_days=hz.day_flip_share(ref, alt)))
            # (B) critical leakage at GWP20
            for sig, ref, dref in (("average", ca, da), ("marginal", ma, dm)):
                half = zero = np.nan
                for L in GRID:
                    f = hz.factors(20, L)
                    alt = hz.intensity(g, f) if sig == "average" else hz.marginal_signal(g, f, b)
                    own = hz.saving(alt, hz.waterfill_draw(alt, PHI, CAP))
                    got = hz.saving(alt, dref)
                    if np.isnan(half) and got < 0.5 * own:
                        half = L
                    if got < 0:
                        zero = L
                        break
                crit.append(dict(year=year, ba=ba, coal=cs, gas=gs, signal=sig, leak_half=half, leak_zero=zero))
            # (C) decomposition of log intensity (reference r)
            r0 = hz.exchange_ratio(*hz.REFERENCE)
            fos = (g.coal + g.gas).to_numpy()
            F = fos / g.to_numpy().sum(axis=1)
            k = np.divide(g.coal.to_numpy(), fos, out=np.zeros_like(fos), where=fos > 0)
            n = len(F) // 24 * 24
            lf = np.log(np.clip(F[:n], 1e-6, None)).reshape(-1, 24)
            lk = np.log(1 + (r0 - 1) * k[:n]).reshape(-1, 24)
            decomp.append(dict(year=year, ba=ba, within_fossil=lf.var(1).mean(), within_coalgas=lk.var(1).mean(),
                               mean_logF=np.log(F.mean()), mean_logK=np.log(1 + (r0 - 1) * g.coal.sum() / max(fos.sum(), 1e-9))))
            # (E) second derivations
            fb = hz.factors(*hz.MEASURED20)
            cb = hz.intensity(g, fb)
            mb_direct = hz.marginal_signal_direct(g, fb)
            checks.append(dict(year=year, ba=ba,
                               cov_vs_direct=abs(hz.saving_cov(cb, da) - hz.saving(cb, da)),
                               mef_lin_vs_direct=np.nanmax(np.abs(hz.marginal_signal(g, fb, b) - mb_direct))))
        # (D) place
        names = list(G)
        for H, L in ((100, 0.01), (100, 0.0295), (20, 0.01), (20, 0.0295), (20, 0.0566), (20, 0.0963)):
            f = hz.factors(H, L)
            ea = np.array([(hz.intensity(G[x], fref) * G[x].sum(axis=1)).sum() / G[x].to_numpy().sum() for x in names])
            eb = np.array([(hz.intensity(G[x], f) * G[x].sum(axis=1)).sum() / G[x].to_numpy().sum() for x in names])
            pairs = list(itertools.combinations(range(len(names)), 2))
            flips = sum(np.sign(ea[i] - ea[j]) != np.sign(eb[i] - eb[j]) for i, j in pairs)
            place.append(dict(year=year, horizon=H, leak=L, r=f["coal"] / f["gas"], n_ba=len(names),
                              spearman=spearmanr(ea, eb)[0], pair_flip_share=flips / len(pairs),
                              level_ratio_median=float(np.median(eb / ea))))
        print(year, len(G), "BAs")

    sw = pd.DataFrame(sweep)
    sw.to_csv(RESULTS / "horizon_sweep.csv", index=False)
    cr = pd.DataFrame(crit)
    cr.to_csv(RESULTS / "horizon_critical_leak.csv", index=False)
    de = pd.DataFrame(decomp)
    de.to_csv(RESULTS / "horizon_decomposition.csv", index=False)
    pl = pd.DataFrame(place)
    pl.to_csv(RESULTS / "horizon_place.csv", index=False)
    ck = pd.DataFrame(checks)
    ck.to_csv(RESULTS / "horizon_checks.csv", index=False)

    # summary
    rows = []
    for (sig, H, L), s in sw.groupby(["signal", "horizon", "leak"]):
        coal = s[s.coal >= 0.1]
        rows.append(dict(signal=sig, horizon=H, leak=L, r=s.r.median(), n=len(s), kept_median=s.kept.median(),
                         kept_p10=s.kept.quantile(0.1), kept_min=s.kept.min(), share_negative=(s.got < 0).mean(),
                         coal_kept_median=coal.kept.median(), coal_kept_p10=coal.kept.quantile(0.1),
                         coal_share_negative=(coal.got < 0).mean(), flip_days_median=s.flip_days.median(),
                         coal_flip_days_median=coal.flip_days.median(), kept_uncapped_median=s.kept_uncapped.median(),
                         saving_ratio_vs_ref=np.nan))
    su = pd.DataFrame(rows)
    ref = sw[(sw.horizon == 100) & (sw.leak == 0.01)].set_index(["year", "ba", "signal"]).own
    for i, rw in su.iterrows():
        s = sw[(sw.signal == rw.signal) & (sw.horizon == rw.horizon) & (sw.leak == rw.leak)].set_index(["year", "ba", "signal"]).own
        su.loc[i, "saving_ratio_vs_ref"] = float((s / ref.reindex(s.index)).median())
    su.to_csv(RESULTS / "horizon_summary.csv", index=False)

    wv = (de.within_coalgas / (de.within_coalgas + de.within_fossil)).median()
    av = de.groupby("year").apply(lambda d: d.mean_logK.var() / (d.mean_logK.var() + d.mean_logF.var()), include_groups=False)
    print("within-day coal-gas variance share (median BA):", round(wv, 4), "| across-BA share by year:", av.round(3).to_dict())
    pd.set_option("display.width", 200)
    print(su[(su.horizon == 20)].round(3).to_string())
    print(pl.round(3).to_string())
    print(cr.groupby("signal")[["leak_half", "leak_zero"]].describe().round(3).to_string())
    print("checks max:", ck[["cov_vs_direct", "mef_lin_vs_direct"]].max().to_dict())
    plot(su, cr)


def plot(su: pd.DataFrame, cr: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for sig, col in (("average", "#2a6fbb"), ("marginal", "#c2552b")):
        s = su[(su.signal == sig) & (su.horizon == 20)].sort_values("leak")
        ax[0].plot(100 * s.leak, s.kept_median, color=col, lw=2, label=f"{sig}: median BA")
        ax[0].plot(100 * s.leak, s.coal_kept_p10, color=col, lw=1, ls="--", label=f"{sig}: worst tenth of coal BAs")
    ax[0].axhline(0, color="0.5", lw=0.8)
    ax[0].axvline(100 * hz.parity_leak(20), color="0.3", lw=0.8, ls=":")
    ax[0].axvline(2.95, color="0.6", lw=0.8, ls=":")
    ax[0].text(100 * hz.parity_leak(20) + 0.2, -0.5, "r = 1", fontsize=8)
    ax[0].text(3.05, -0.75, "Sherwin\n2024", fontsize=8, color="0.4")
    ax[0].set_xlabel("methane leakage, % of production (GWP20)")
    ax[0].set_ylabel("share of GWP20 optimum kept\nby the GWP100 schedule")
    ax[0].set_ylim(-1.1, 1.05)
    ax[0].legend(fontsize=7, loc="lower left")
    c = cr[cr.signal == "average"]
    x = c.coal / (c.coal + c.gas)
    z = 100 * c.leak_half.fillna(30)
    ax[1].scatter(x, z, s=12, color="#2a6fbb", alpha=0.7)
    ax[1].axhline(100 * hz.parity_leak(20), color="0.3", lw=0.8, ls=":")
    ax[1].set_xlabel("coal share of fossil generation")
    ax[1].set_ylabel("leakage at which half the\nGWP20 saving is lost (%)")
    ax[1].set_ylim(0, 31)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "horizon.png", dpi=150)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_horizon.pdf")


if __name__ == "__main__":
    main()
