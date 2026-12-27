"""F67: flexible work is not flexible power. The movable share measured in Google's traces
(non-production power / total power, 54 domains, May 2019) replaces the assumed phi = 0.5.

(A) Measurement: per domain phi (strict and lenient flag handling), headroom h = 1/mean - 1,
    whether batch power follows the production clock (hour-of-day correlation).
(B) Saving and marginal products over 120+ zones x 2020-22 (daily water-filling, exact
    order statistics, F21), per domain at measured (phi_i, h_i) vs assumed (0.5, h_i):
    saving kept, shadow price of headroom dS/dh (F7/F8), value of a flexible kW dS/dphi,
    capacity's Euler share h dS/dh / S (F35).
(C) Second derivations: the full rolling-window LP (facility.capped_shift, 24 h slack) at
    the median domain for 20 zones; the sinusoidal sinc law; phi as an energy ratio.

Outputs: results/flexshare_*.csv, figures/flexshare.png, paper/sigmetrics/fig_flexshare.pdf
Run: python scripts/flexshare_experiments.py   (~1 min)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from carbonshift import flexshare as fx
from carbonshift.data import load_carbon
from carbonshift.embodied import per_kw
from carbonshift.facility import capped_shift
from carbonshift.waterfill import HOURS_PER_YEAR, saving_waterfill

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
YEARS = (2020, 2021, 2022)
PHI_ASSUMED = 0.5


def zones(year: int) -> dict[str, np.ndarray]:
    df = load_carbon(year)
    return {z: df[z].to_numpy(float) for z in df.columns if df[z].std() > 1e-6}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    dom = fx.domain_table(strict=True)
    lenient = fx.domain_table(strict=False)
    h_all = fx.hourly(True)
    energy_phi = {d: fx.phi_from_totals(g.total, g["prod"]) for d, g in h_all.groupby("domain")}
    dom["phi_energy"] = pd.Series(energy_phi)
    dom["phi_lenient"] = lenient.phi
    dom.to_csv(RESULTS / "flexshare_domains.csv")
    print("(A) domains", len(dom))
    print(dom[["phi", "phi_lenient", "phi_energy", "h", "clock_corr", "batch_cv", "prod_cv"]].describe().round(3).T)

    rows = []
    for year in YEARS:
        for z, ci in zones(year).items():
            unc = saving_waterfill(ci, 1.0, np.inf) * HOURS_PER_YEAR  # per unit phi, uncapped
            for d, r in dom.iterrows():
                m = fx.marginal_values(ci, r.phi, r.h)
                a = fx.marginal_values(ci, PHI_ASSUMED, r.h)
                rows.append({"year": year, "zone": z, "domain": d, "phi": r.phi, "h": r.h,
                             "S_meas": m["S"], "S_assumed": a["S"],
                             "dSdh_meas": m["dSdh"], "dSdh_assumed": a["dSdh"],
                             "dSdphi_meas": m["dSdphi"], "dSdphi_assumed": a["dSdphi"],
                             "cap_share_meas": m["cap_share"], "cap_share_assumed": a["cap_share"],
                             "euler_gap": max(abs(m["euler_gap"]), abs(a["euler_gap"])),
                             "unc_per_phi": unc})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "flexshare_zones.csv.gz", index=False, float_format="%.5g")

    summ = []
    for year, g in list(res.groupby("year")) + [("all", res)]:
        summ.append({
            "year": year, "n": len(g),
            "kept_pooled": g.S_meas.sum() / g.S_assumed.sum(),
            "kept_median": (g.S_meas / g.S_assumed).median(),
            "unc_kept_meas": (g.S_meas / (g.phi * g.unc_per_phi)).median(),
            "unc_kept_assumed": (g.S_assumed / (PHI_ASSUMED * g.unc_per_phi)).median(),
            "shadow_meas_med": g.dSdh_meas.median(), "shadow_assumed_med": g.dSdh_assumed.median(),
            "shadow_ratio_pooled": g.dSdh_meas.sum() / g.dSdh_assumed.sum(),
            "flex_vs_head_meas": (g.dSdphi_meas / g.dSdh_meas).median(),
            "flex_vs_head_assumed": (g.dSdphi_assumed / g.dSdh_assumed).median(),
            "cap_share_meas": g.cap_share_meas.median(), "cap_share_assumed": g.cap_share_assumed.median(),
            "max_euler_gap": g.euler_gap.max(),
            "grid_payback_lt1_meas": (per_kw("grid_only")[1] * 1000 / g.dSdh_meas < 1).mean(),
            "grid_payback_lt1_assumed": (per_kw("grid_only")[1] * 1000 / g.dSdh_assumed < 1).mean(),
            "backed_payback_med_meas": (per_kw("backed")[1] * 1000 / g.dSdh_meas).median(),
            "backed_payback_med_assumed": (per_kw("backed")[1] * 1000 / g.dSdh_assumed).median(),
            "grid_payback_med_meas": (per_kw("grid_only")[1] * 1000 / g.dSdh_meas).median(),
        })
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "flexshare_summary.csv", index=False)
    print("(B)"); print(summ.round(3).T)

    # (C) second derivation 1: rolling-window LP at the median domain
    med = dom.loc[(dom.phi - dom.phi.median()).abs().idxmin()]
    zs = zones(2022)
    pick = sorted(zs)[:: max(1, len(zs) // 20)][:20]
    lp = []
    for z in pick:
        ci = zs[z]
        out = {"zone": z}
        for tag, phi in (("meas", med.phi), ("assumed", PHI_ASSUMED)):
            r = capped_shift(ci, phi, 1.0 + med.h, 24)
            out[f"lp_{tag}"] = r.baseline_g - r.optimised_g
            out[f"wf_{tag}"] = saving_waterfill(ci, phi, 1.0 + med.h)
            # LP shadow price: grams per unit cap-hour, summed over the year
            out[f"lp_shadow_{tag}"] = float(r.shadow.sum()) * HOURS_PER_YEAR / len(ci) if r.shadow is not None else np.nan
            out[f"wf_shadow_{tag}"] = fx.marginal_values(ci, phi, med.h)["dSdh"]
        lp.append(out)
    lp = pd.DataFrame(lp)
    lp["kept_lp"] = lp.lp_meas / lp.lp_assumed
    lp["kept_wf"] = lp.wf_meas / lp.wf_assumed
    lp["shadow_ratio_lp"] = lp.lp_shadow_meas / lp.lp_shadow_assumed
    lp["shadow_ratio_wf"] = lp.wf_shadow_meas / lp.wf_shadow_assumed
    lp.to_csv(RESULTS / "flexshare_lp_check.csv", index=False)
    print("(C) LP check at median domain", med.name, round(med.phi, 3), round(med.h, 3))
    print(lp[["kept_lp", "kept_wf", "shadow_ratio_lp", "shadow_ratio_wf"]].describe().round(3).T)
    sinc_ratio = (med.phi * fx.sinc_kept(med.phi, med.h)) / (PHI_ASSUMED * fx.sinc_kept(PHI_ASSUMED, med.h))
    print("sinc law kept ratio", round(sinc_ratio, 3), "sinc kept meas/assumed",
          round(fx.sinc_kept(med.phi, med.h), 3), round(fx.sinc_kept(PHI_ASSUMED, med.h), 3))
    pd.DataFrame([{"domain": med.name, "phi": med.phi, "h": med.h, "sinc_saving_ratio": sinc_ratio,
                   "sinc_kept_meas": fx.sinc_kept(med.phi, med.h),
                   "sinc_kept_assumed": fx.sinc_kept(PHI_ASSUMED, med.h)}]).to_csv(
        RESULTS / "flexshare_sinc.csv", index=False)
    plot(dom, res)


def plot(dom: pd.DataFrame, res: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].scatter(dom.phi, dom.h, s=14, color="#1f6f8b", label="54 Google power domains")
    ax[0].axvline(PHI_ASSUMED, color="#b5452b", ls="--", lw=1, label="assumed phi = 0.5")
    ax[0].set_xlabel("measured movable share phi (non-production power)")
    ax[0].set_ylabel("measured headroom h")
    ax[0].set_xlim(0, 0.6)
    ax[0].legend(fontsize=7, frameon=False)
    g = res.groupby("domain")[["dSdh_meas", "dSdh_assumed", "dSdphi_meas", "dSdphi_assumed"]].median() / 1000
    ax[1].scatter(g.dSdh_assumed, g.dSdphi_assumed, s=12, color="#b5452b", label="assumed phi = 0.5")
    ax[1].scatter(g.dSdh_meas, g.dSdphi_meas, s=12, color="#1f6f8b", label="measured phi")
    lim = max(g.max().max(), 1) * 1.05
    ax[1].plot([0, lim], [0, lim], color="grey", lw=0.8)
    ax[1].set_xlabel("value of +1 kW headroom (kg/yr)")
    ax[1].set_ylabel("value of +1 kW flexible work (kg/yr)")
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "flexshare.png", dpi=150)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_flexshare.pdf")


if __name__ == "__main__":
    main()
