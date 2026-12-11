"""F51: the bill sets the cap. What a demand charge does to carbon-aware shifting.

For every zone (Electricity Maps average signal, 123 zones, 2022), phi = 0.5, 24 h
slack, Google-real rating +42% (F12):

* carbon-only schedule at the rating (the literature's saving): the demand charge it
  triggers and the implied price per tonne, 12 D h / S;
* the cost-minimising schedule (exact LP with monthly peak variables) over a grid of
  carbon prices p ($/t) and demand charges D ($/kW-month): share of the carbon-only
  saving kept, plus the same share from the water-filling headroom law (no LP);
* hub zones (47) with the Google PowerData2019 fleet-median weekly shape laid on local
  time: the bill-neutral saving (cap = natural monthly peak), the carbon effect of a
  pure bill-minimiser (p = 0: peak shaving), and the carbon-only schedule's cost under
  an all-hours vs a revenue-equal 16-21 local peak-window demand charge.

Outputs: results/demand_charge_{zones,grid,shaped,summary}.csv,
figures/demand_charge.png, paper/sigmetrics/fig_demand_charge.pdf. `--plot-only`
redraws from the CSVs.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import demand_charge as dc
from carbonshift.cooling import HUBS
from carbonshift.data import load_carbon
from carbonshift.facility import capped_shift
from carbonshift.google_power import tile, week_profile
from carbonshift.phase import utc_offset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI, SLACK = 0.5, 24
RATED = 1 / 0.7                 # Google-real median utilisation 70% (F12)
PRICES = [51, 190, 500, 1000]   # $/t: old US SCC, EPA 2023 SCC, two high values
CHARGES = [5, 10, 15, 25, 50]   # $/kW-month (NREL survey: >25% of US C&I customers can face > $15)
D_REF = 15.0
WINDOW = (16, 21)               # local peak window [16, 21)


def _zone_task(args):
    zone, ci, months = args
    ref = capped_shift(ci, PHI, RATED, SLACK)
    S = ref.baseline_g - ref.optimised_g
    peaks = pd.Series(np.ones(len(ci)) * (1 - PHI) + ref.served).groupby(months).max()
    extra_per_D = float((peaks - 1.0).sum())  # $/yr per ($/kW-month) of demand charge
    v0 = capped_shift(ci, PHI, 1.0 + 1e-4, SLACK).annual_marginal_saving
    zrow = {"zone": zone, "save_rated_g": S, "save_rated_pct": ref.facility_reduction_pct,
            "extra_kw_months": extra_per_D, "implied_usd_t_D15": dc.implied_price(S, D_REF * extra_per_D),
            "v0_lp_g_per_kw_yr": v0, "v0_day_g_per_kw_yr": dc.first_kw_value(ci),
            "v_rated_g_per_kw_yr": ref.annual_marginal_saving}
    grid = []
    for p in PRICES:
        for D in CHARGES:
            r = dc.billed_shift(ci, PHI, SLACK, months, p, D, RATED)
            h_law, s_law = dc.optimal_headroom_law(ci, PHI, p, D, RATED)
            grid.append({"zone": zone, "price": p, "D": D, "save_g": r.saving_g, "kept": r.saving_g / S if S > 1e-9 else np.nan,
                         "peak": float(r.draw.max()), "extra_bill": r.extra_bill,
                         "h_law": h_law, "save_law_g": s_law})
    return zrow, grid


def _shaped_task(args):
    zone, ci, idx, months, prof = args
    off = utc_offset(zone)
    load = tile(prof, idx, off)
    local = (idx.hour.to_numpy() + off) % 24
    window = (local >= WINDOW[0]) & (local < WINDOW[1])
    rated = max(RATED * load.mean(), load.max())  # rating at +42% of mean load
    ref = capped_shift(ci, PHI, rated, SLACK, load=load)
    S = ref.baseline_g - ref.optimised_g
    draw = (1 - PHI) * load + ref.served
    neutral = dc.bill_neutral_shift(ci, PHI, SLACK, months, load=load, rated=rated)
    # revenue-equal window charge: both tariffs bill the natural load the same
    nat_all = dc.demand_bill(load, months, 1.0)
    nat_win = dc.demand_bill(load, months, 0.0, 1.0, window)
    Dw = D_REF * nat_all / nat_win
    extra_all = dc.demand_bill(draw, months, D_REF) - D_REF * nat_all
    extra_win = dc.demand_bill(draw, months, 0.0, Dw, window) - D_REF * nat_all
    shaver = dc.billed_shift(ci, PHI, SLACK, months, 0.0, D_REF, rated, load=load)
    win190 = dc.billed_shift(ci, PHI, SLACK, months, 190.0, 0.0, rated, load=load, Dw=Dw, window=window)
    all190 = dc.billed_shift(ci, PHI, SLACK, months, 190.0, D_REF, rated, load=load)
    return {"zone": zone, "offset": off, "natural_peak_over_mean": float(load.max()),
            "save_rated_g": S, "save_rated_pct": ref.facility_reduction_pct,
            "bill_neutral_kept": (neutral.baseline_g - neutral.optimised_g) / S if S > 1e-9 else np.nan,
            "shaver_save_g": shaver.saving_g, "shaver_peak": float(shaver.draw.max()),
            "shaver_bill_cut": -shaver.extra_bill,
            "implied_all_usd_t": dc.implied_price(S, extra_all), "implied_win_usd_t": dc.implied_price(S, extra_win),
            "extra_win_usd": extra_win, "extra_all_usd": extra_all,
            "kept_all_p190": all190.saving_g / S if S > 1e-9 else np.nan,
            "kept_win_p190": win190.saving_g / S if S > 1e-9 else np.nan}


def run() -> None:
    df = load_carbon(2022)
    months = dc.month_index(df.index)
    tasks = [(z, df[z].to_numpy(), months) for z in df.columns]
    with Pool() as pool:
        res = pool.map(_zone_task, tasks)
        zones = pd.DataFrame([r[0] for r in res])
        grid = pd.DataFrame([g for r in res for g in r[1]])
        prof = week_profile(None)
        hubs = [z for z in df.columns if z in HUBS]
        shaped = pd.DataFrame(pool.map(_shaped_task, [(z, df[z].to_numpy(), df.index, months, prof) for z in hubs]))
    zones.to_csv(OUT / "demand_charge_zones.csv", index=False)
    grid.to_csv(OUT / "demand_charge_grid.csv", index=False)
    shaped.to_csv(OUT / "demand_charge_shaped.csv", index=False)

    # Summary (pooled = ratio of sums; median over zones)
    g = grid.merge(zones[["zone", "save_rated_g"]], on="zone")
    rows = []
    for (p, D), x in g.groupby(["price", "D"]):
        rows.append({"price": p, "D": D, "kept_pooled": x.save_g.sum() / x.save_rated_g.sum(),
                     "kept_median": x.kept.median(), "kept_law_pooled": x.save_law_g.sum() / x.save_rated_g.sum(),
                     "zones_no_headroom": int((x.peak <= 1.0 + 1e-6).sum())})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "demand_charge_summary.csv", index=False)
    print(zones.describe().T.to_string())
    print(summ.to_string())
    print(shaped.describe().T.to_string())
    plot()


def _check_task(args):
    zone, ci, months = args
    b = dc.billed_shift(ci, PHI, SLACK, months, 190.0, D_REF, RATED)
    P = pd.Series(b.draw).groupby(months).max().to_numpy()
    inter = (P > 1 + 1e-3) & (P < RATED - 1e-3)
    if not inter.any():
        return []
    c = capped_shift(ci, PHI, np.maximum(P[months], 1.0), SLACK)
    sh = pd.Series(c.shadow).groupby(months).sum().to_numpy()
    return [{"zone": zone, "month": int(k), "peak": P[k], "shadow_g_per_kw_month": sh[k],
             "target_g_per_kw_month": D_REF / 190.0 * 1e6} for k in np.flatnonzero(inter)]


def checks() -> None:
    """Independent re-derivations: per-month envelope condition from the plain capped LP's duals,
    and the bill-neutral share from the closed-form water-filling law over the effective horizon."""
    from carbonshift.waterfill import saving_law

    df = load_carbon(2022)
    months = dc.month_index(df.index)
    with Pool() as pool:
        rows = [r for rs in pool.map(_check_task, [(z, df[z].to_numpy(), months) for z in df.columns]) for r in rs]
    env = pd.DataFrame(rows)
    env["rel_err"] = env.shadow_g_per_kw_month / env.target_g_per_kw_month - 1
    shaped = pd.read_csv(OUT / "demand_charge_shaped.csv")
    law = []
    for _, r in shaped.iterrows():
        ci = df[r.zone].to_numpy()
        S = capped_shift(ci, PHI, RATED, SLACK)
        S = S.baseline_g - S.optimised_g
        if S > 1e-9:
            law.append({"zone": r.zone, "bill_neutral_lp": r.bill_neutral_kept,
                        "bill_neutral_law_flat": saving_law(ci, PHI, r.natural_peak_over_mean, SLACK) / S})
    law = pd.DataFrame(law)
    ratio = 1 + env.rel_err
    out = pd.DataFrame([
        {"check": "envelope: monthly capacity dual / (D/p), interior zone-months", "n": len(env),
         "stat": "median ratio", "value": ratio.median()},
        {"check": "envelope: monthly capacity dual / (D/p), interior zone-months", "n": len(env),
         "stat": "share within 5%", "value": float((ratio.sub(1).abs() < 0.05).mean())},
        {"check": "bill-neutral share, LP with Google shape", "n": len(law),
         "stat": "median", "value": law.bill_neutral_lp.median()},
        {"check": "bill-neutral share, closed-form law (flat, same headroom)", "n": len(law),
         "stat": "median", "value": law.bill_neutral_law_flat.median()},
        {"check": "bill-neutral share, LP vs law", "n": len(law),
         "stat": "Pearson r", "value": float(np.corrcoef(law.bill_neutral_lp, law.bill_neutral_law_flat)[0, 1])},
    ])
    out.to_csv(OUT / "demand_charge_checks.csv", index=False)
    print(out.to_string())


def plot() -> None:
    import matplotlib.pyplot as plt

    from carbonshift import plotting as P

    P.setup()
    zones = pd.read_csv(OUT / "demand_charge_zones.csv")
    summ = pd.read_csv(OUT / "demand_charge_summary.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    x = np.sort(zones.implied_usd_t_D15.clip(upper=1e5).to_numpy())
    ax[0].plot(x, np.arange(1, len(x) + 1) / len(x), color="C0")
    ax[0].axvline(190, color="0.4", ls="--", lw=1)
    ax[0].text(200, 0.05, "US SCC \\$190/t", fontsize=8, color="0.3")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("implied \\$/t of the carbon-only schedule (D = \\$15/kW-month)")
    ax[0].set_ylabel("share of zones")
    for p, x in summ.groupby("price"):
        ax[1].plot(x.D, 100 * x.kept_pooled, marker="o", ms=3, label=f"\\${p}/t")
    ax[1].set_xlabel("demand charge D (\\$/kW-month)")
    ax[1].set_ylabel("% of carbon-only saving kept")
    ax[1].legend(title="carbon price", fontsize=7, title_fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "demand_charge.png", dpi=160)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_demand_charge.pdf")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot()
    elif "--checks" in sys.argv:
        checks()
    else:
        run()
        checks()
