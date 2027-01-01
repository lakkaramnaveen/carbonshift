# carbonshift: carbon-aware workload shifting under facility power limits

[![tests](https://github.com/lakkaramnaveen/carbonshift/actions/workflows/tests.yml/badge.svg)](https://github.com/lakkaramnaveen/carbonshift/actions/workflows/tests.yml)

This repository holds a clean-room **reproduction** of Sukprasert, Souza, Bashir, Irwin & Shenoy, *"On the Limitations of Carbon-Aware Temporal and Spatial Workload Shifting in the Cloud"* (EuroSys 2024, [arXiv:2306.06502](https://arxiv.org/abs/2306.06502)). It then asks what the data-centre facility itself allows. The first two **extensions** are:

1. **Power headroom.** All shifted work must fit under the facility's power rating, which is set by the utility service, transformers, UPS and generators. How much of the ideal carbon saving survives?
2. **LLM inference energy against batch size, measured** on an Apple M4 Pro GPU. How many tokens per joule does each extra watt of headroom buy?

Full write-up: **[docs/REPORT.md](docs/REPORT.md)**. Research paper (Word): **[carbonshift_paper.docx](carbonshift_paper.docx)**, generated from the result CSVs by `scripts/build_paper.py`. One-page summary (PDF): **[carbonshift_summary.pdf](carbonshift_summary.pdf)**, from `scripts/build_summary.py`. Workshop paper draft, *Blend, Don't Choose: Average and Marginal Carbon Signals for Power-Capped Data Centres* (two-column PDF): **[carbonshift_workshop.pdf](carbonshift_workshop.pdf)**, from `scripts/build_workshop.py`. Second workshop draft, *Your Data Centre Is Already a Battery: A Closed-Form Theory of Carbon-Aware Shifting under Power Caps* (F21–F23): **[carbonshift_battery_workshop.pdf](carbonshift_battery_workshop.pdf)**, from `scripts/build_workshop_battery.py`.

## Headline results

**Reproduction.** 27 of 30 numeric claims match within about 1 g·CO₂eq, 0.6 percentage points, or 3% (`results/repro_vs_paper.csv`); the "< 10 g" bound also holds. The gaps are explained in the report: one is an internal inconsistency in the paper, one a spatial-metric edge case, and two are statistics whose stated definitions don't match. Examples:

| | Paper | Reproduced |
|---|---:|---:|
| Deferral, 1 h → 168 h jobs, 1-yr slack (g/job-h) | 154 → 70 | 153.9 → 69.9 |
| Deferral, 24 h slack | 57 → 3 | 57.4 → 2.9 |
| Spatial, infinite capacity / 50% idle (g) | 352 / 190 | 352.5 / 189.7 |
| Latency SLO 50 ms at 50% utilisation | 31% | 31.1% |

**Extension 1, facility power headroom.** These are global means over 123 zones, with 50% of the load flexible and 24 h slack:

- The ideal ("uncapped") saving needs the median facility to draw **13× its mean power** in a single hour, and **85×** with weekly slack.
- **20% headroom keeps 36%** of the ideal saving, 50% keeps 58%, and 100% keeps 76%.
- The median zone needs **+34% headroom to keep half** the ideal saving and **+125% to keep 80%**.
- A 10-minute UPS battery, cycled daily, cuts emissions by **0.19%**.

**Extension 2, GPU power against LLM batch size** (Apple M4 Pro, MLX, measured with `macmon`):

| Model | Batch 1 | Batch 32 | Batch 128 |
|---|---:|---:|---:|
| Qwen2.5-1.5B 4-bit: tokens/s, chip mJ/token | 198, 99 | 1,292, **23** | 1,392, 23 |
| Qwen2.5-7B 4-bit: tokens/s, chip mJ/token | 53, 377 | 318, **100** | 326, 101 |

Going from batch 1 to batch 32 raises throughput 6.5× for only 1.5× more power. Past batch 32 the GPU saturates at 31–32 W.

**Extension 3, the carbon price of a kilowatt.** The LP's dual variables give the CO₂ that one more kW of headroom saves each year. For the median zone at 20% headroom that is 228 kg/yr. Embodied-carbon factors derived from manufacturer EPDs show what headroom is worth building:
- **Electrical plant:** repays its embodied carbon within a year in 94–98% of zones.
- **CPU servers bought just to absorb shifted work:** pay back within a server's life in only 23% of zones.

**Build power, not servers.** Tier redundancy (the N+1 or 2N spare) is free carbon headroom. Using it closes 36–73% of the gap to the ideal saving, and maintenance and failures cost under 0.01 percentage points.

**Robustness.** All facility findings hold for 2020, 2021 and 2022. The carbon value of a kW of headroom rose 17% over those years. Every finding is tracked in [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md).

**Further findings** (F11–F66 in the log):

- **A closed-form law replaces the LP (F21).** With 24 h slack, flexible work water-fills each day's cleanest hours. The share of the ideal saving kept depends only on headroom per unit of flexible load, h/φ (an exact theorem). The saving is φ·A·sinc(πφ/(φ+h)), where A is the daily swing (R² 0.968 against 4,680 LP solves). The value of +1 kW is a 'water-level' area (R² 0.981 against LP shadow prices). This derives the 13× peak, the headroom curve and the swing law from first principles.
- **Flexible load under a cap *is* a lossless battery (F22)**, with energy s·φ, discharge power φ and charge power h, which is exact up to boundary terms. It explains why a 10-minute UPS is negligible (1/72 of the virtual energy, plus losses), why tight caps plan beyond the slack (horizon s·φ/h), and why blending signals works for load but not for real batteries: a *lossless* battery blends harmlessly in all 48 BAs.
- **The storage exchange rate (F23).** Priced against a real 4 h, 90%-efficient battery, a half-flexible facility with +20% headroom is worth a median 4.3 kWh of battery per kW of load (11 kWh uncapped), and building that battery would cost 8-55× more embodied carbon than the headroom (16× or more at +20%). A closed-form spread law gives the battery side (R² 0.993).
- **Carbon-aware computing saturates, and power caps stop herding (F24).** Against real CAISO curtailment (2021-2024), the value of carbon-awareness peaks when a new flexible fleet reaches about 0.5-2 GW and vanishes near 8 GW, because only curtailed renewables are free at the margin. Without a power cap, uncoordinated carbon-aware facilities herd into the same hour and *raise* emissions by up to 198 kt/yr; with a +20% cap the herd matches the coordinated optimum (97-100%).
- **The power meter gives carbon-aware scheduling away (F25).** Carbon saved equals −cov(carbon signal, draw), so saving carbon *is* leaving a signature. From one week of meter data and the public signal, an observer detects real-time carbon-aware scheduling with AUC 0.92 on realistic load, and the meter reads out the virtual battery (flexible share, slack, headroom). Adding noise does not hide it; scheduling on a monthly time-of-day profile does (AUC 0.52 at two weeks) and keeps 70% of the saving.
- **Clean hours are hot, so carbon-aware savings are overstated (F26).** Grid draw is IT × PUE, and PUE rises with outdoor temperature. With real 2022 weather at 47 cloud zones, a carbon-only scheduler's claimed saving is 2-3% too high pooled at hyperscale plants and 7-8% at legacy ones, up to 61% in Singapore. A closed form, penalty/claim ≈ −ρ·(c̄/σ_c)·(σ_PUE/P̄), predicts it (R² 0.77-0.98). Scheduling on c·PUE recovers part of it and even saves carbon on flat grids (Hong Kong, Jakarta). It holds for 2020-2022, and last year's law flags 62 of 67 zone-years with a >10% penalty.
- **A chilled-water tank is a weather battery, not a carbon battery (F27).** A 4 h tank cuts facility emissions by 0.2-0.7%. Dispatched on grid carbon alone, as vendors suggest, it keeps 1-26% of that and raises emissions in 9-16 of 47 zones; dispatched on carbon × chiller efficiency it stacks fully on top of IT shifting. One kWh of tank is worth 0.08-0.31 kWh of Li-ion battery.
- **Who bears the cost: location-based carbon savings are mostly moved, not cut (F28).** Location-based accounting sums to the grid total, so a shifter's reported saving = its real effect + emissions moved onto other consumers, with the moved part Σ(m−c)ΔL. On 48 US balancing authorities, 83% (pooled; median 97%) of what an average-signal scheduler reports is transfer, and in 21 the grid emits more. The marginal-optimal plan cuts 11× more real carbon, but location-based books recognise 3% of it and record an increase in 22 of 48 BAs. A two-part rule (marginal charge + residual by annual energy) is just as budget balanced and reports exactly the real effect. California (curtailment at the margin) is the signed exception.
- **Not every knob is a battery: the carbon knob is *when*, not *how fast* (F29).** Deferral is linear in utilisation, so its saving is first order in the grid's swing. Carbon-aware speed scaling (DVFS, GPU power limits) has convex power P = s^α, so its saving is the gap between the arithmetic mean and the power mean of order −1/(α−1) of the day's carbon: second order, ≈ (χ/2)·CV², like a Harberger triangle. On 123 zones × 3 years, α = 3 speed scaling saves a median 0.79% even with unlimited power, against 14.6% for deferring the same work (0.70% vs 2.5% at a +20% cap); savings scale as CV^1.99 vs CV^1.06. Discrete knobs (LLM batch sizes, F14) are piecewise linear and behave like deferral.
- **Hourly matching (24/7 CFE) does not fix it either (F30).** Against an already-built clean portfolio, absorbing your own surplus only stops an export the grid replaces at the marginal rate, so the real effect of a shift is Σ m_t ΔL_t whatever the portfolio. On 48 US BAs with a solar portfolio sized to 100% of annual load, shifting to maximise the hourly CFE score lifts it 15 points and reports a median 68 g/kWh saved (5.6× the location-based claim), but cuts grid emissions by 0.8 g: 94% is moved onto other consumers, and the grid emits more in 21 of 48. A signals-only closed form confirms it (r = 0.94); CAISO, with curtailed surplus, is the exception.
- **Under an emissions cap, shifting moves emissions through the allowance bank (F31).** About 41% of the cloud-region-weighted shifting saving sits in grids under a cap (29% in the EU ETS). Under a binding cap an avoided tonne can be emitted later by another installation (the waterbed). The EU's Market Stability Reserve absorbs it, but only while the allowance surplus (TNAC, 1,023 Mt in 2025) is in the 833-1,096 Mt band. A mechanical simulation of the bank (two derivations that agree in all 1,701 cases) shows a step: about 1 t really cut per tonne avoided up to the year before the TNAC reaches 833 Mt, and 0 t from then on, which arrives within about a year of the market turning short. After that, a European carbon-aware scheduler cuts the allowance price, not emissions.
- **Grid batteries compete with shifting, and win (F32).** A flexible workload is a battery (F22), so on a grid with batteries there are two. No-arbitrage: where grid storage is unconstrained, the marginal rate where it charges is η times the rate where it discharges, so moving a kWh between those hours saves only (1 − η) of today's value. On CAISO, California's 2025 battery build alone (+4.7 GW / 16.5 GWh) leaves 41-45% of the 2024 real saving of carbon-aware shifting; unlimited storage leaves (1 − η) + 0.035. An LP and a greedy closed form agree within 5%. The flexible workload still beats a Li-ion battery by the round-trip loss, so its value turns from carbon into avoided storage.
- **The battery has a standby load: the idle-power wall (F33).** Shifting needs spare servers, and spare servers that stay on draw idle power (SPECpower x86 mean: 25.7% of full load in 2024). Building always-on capacity h for shifting cuts carbon only if the idle share is below p0*(h) = v/(v + c̄), with v = S(h)/h (for a sine day the first unit is worth exactly the amplitude A). On 123 zones the break-even is a median 10% at +42% headroom, so always-on capacity built for shifting **raises emissions in 98% of zones** (median −6.6%). For spare capacity that already exists, switching it off saves 9.7% and shifting into it with the servers on saves 3.1%. Shifting pays only on capacity that sleeps when it is not absorbing work.
- **The price of a shifted tonne (F34).** Priced in money, capacity built for carbon-aware shifting costs a median **$3,558 per tonne of CO2** (data-centre power, Google-real +42% build; GPU capacity $33,000/t), against a US social cost of carbon of $190/t. It passes that test in **no zone of 123** at central costs, and GPU capacity in no zone under any cost, discount rate or SCC, because a horizon-free bound (value per kW ≤ yearly peak minus mean) would need a grid swing of 2,300 g/kWh. Shifting is cheap only on capacity that exists for another reason. It is a by-product of capacity, never a reason to build it.
- **Who produced the saving? (F35).** The capped saving is homogeneous in (flexible load, headroom), so Euler's theorem splits it exactly between the users' flexibility and the operator's capacity (the Aumann-Shapley value). Capacity produces a median **55% at +20% headroom and 43% at the Google-real +42%** (120 zones, exact LP), so per-job "saved by waiting" claims overstate the jobs' counterfactual by about 2x at +20% (1.7x at +42%). The split is set by how clock-like the grid is (Spearman 0.82 with the daily-shape share of variance): on Korea-like grids capacity produces almost all of it, on hydro/wind grids flexibility does.
- **Which signal? The correlation law (F36).** A schedule optimised on one carbon signal keeps **ρ** of another signal's optimum, where ρ is the correlation of the two signals' daily shapes (264 signal pairs, R² 0.93). Two defensible average methodologies for US grids (flow-traced Electricity Maps vs production-based EIA-930) agree on *when* to run (median ρ 0.90, ~90% kept) but disagree on *how much* it saved: by >1.5x in a quarter of balancing authorities, and in four hydro BAs one says shifting saves nothing while the other says 2.5-10.5%. Report carbon savings with ρ to a second signal.
- **The price of patience: users wait half their slack, and the second half buys 7% (F37).** By Little's law the mean delay is the virtual battery's mean charge, and by Abel summation the saving is the backlog-weighted hourly fall of the signal. Waiting earns only the down-ramp. On 123 zones × 3 years, carbon-optimal schedules impose a median 11.8 h of mean delay at any cap (half the 24 h slack, and half the slack at 3-168 h too). Half that delay keeps 92% of the saving. A waiting cost of 1 g/kWh per hour (a tilted signal) keeps 92% for 40% of the delay, and at equal mean delay a priced delay beats a hard deadline in every zone.
- **The signal is an ordering (F38).** The carbon-optimal schedule depends on the signal only through the order of hours (a polymatroid greedy), for any slack and cap. Three bits of fixed gram bands keep 94% of the saving and five bits 99.4%. The intuitive day-relative code ('the greenest hours of today') plateaus at 83%, and a gram forecast with 10% error keeps 81%.
- **Forecast quality is not forecast value (F39).** 48-74% of a day-ahead carbon forecast's squared error is in the daily level, which never changes a schedule. A free 28-day hour-of-day clock has worse MAPE than a fitted model in 98% of zones but more scheduling value in 67%; a forecast with 100% MAPE (no level) keeps exactly what its 8.5%-MAPE twin keeps. Value follows the within-day shape correlation: kept ≈ 0.93ρ + 0.08 (R² 0.95).
- **The counterfactual battery (F40).** Where grid storage is built for profit, a carbon-aware fleet crowds out real batteries: about 3-4.5 MWh of 4 h storage per MW of fleet (F23's exchange rate, now from the investment side). The long-run carbon saving is a median 51-63% of the storage-fixed one (CAISO 2021-24); the rest is storage nobody builds. Identity: LR >= SR - N*ΔK, and a perfect substitute saves no carbon at all.
- **Deadlines are clocks, not durations (F42).** A common deadline ('ready by 8 am') ends every job's window at the same hour. Its *clock phase* matters as much as its length. Across 47 hub zones (2020-22) the best clock keeps 88-90% of the rolling-24 h optimum and the worst 31-33%. 8 am keeps about half uncapped, and 30-33% with +20% headroom, which is below a rolling 6 h slack in every zone. Reach law: a deadline keeps a/(24-w) of the saving, the share of dirty hours that come before the clean window (`scripts/phase_experiments.py`).
- **Goodhart's law for the marginal signal (F44).** A marginal emission factor is a regression estimate, valid only if load changes are uncorrelated with the regression's residual. A fleet following the real-time average signal breaks that by construction (within-bin correlation 0.33). On CAISO 2021-24, at 1-16% of load, it moves the re-estimated MEF by 5-20 g/kWh, and the measured saving has the wrong sign in 11 of 20 cases. Fleets that follow a clock leave the estimate intact.
- **A rate is a subsidy (F45).** Minimising carbon *per unit of work* (the SCI metric) pays, in metric, for every hour cleaner than your own average, so the optimum runs extra work in those hours. With operational SCI at +42% headroom it cuts SCI 5.3% (shifting alone: 3.7%) while raising emissions 3.2% (123 zones, 2022). With idle power and embodied carbon in the metric, as the SCI specifies, it cuts SCI 12.4% against 1.9% for shifting, fills almost every hour (carbon-blind in half the zones) and raises emissions 23.5%. Report absolute emissions next to any rate.
- **The clean hours are taken (F46).** Inside a facility whose provider already shifts flexible work under a power cap, one more kWh in hour t costs max(grid intensity, the day's water level), not the grid intensity (LP duality: a carbon "locational marginal price" in time). A second carbon-aware layer on top (a tenant scheduler) delivers a median 19% of the saving the grid signal promises at +42% headroom (8% at +20%; 13% on US marginal signals), and per-job footprints undercharge clean-hour work. `scripts/internal_signal_experiments.py`.
- **Nervous schedulers (F47).** Re-planning on every forecast revision gains at most twice the revision per kWh it moves (an exact bound), so on 120 zones hourly re-planning recovers 2.2 points of the perfect saving while executing 6.9% of flexible energy off the day-ahead commitment. The common "measured now vs forecast later" rule, even with a perfect reading, is worse than never re-planning in 53% of zones because it mixes levels; anchoring the forecast to the reading fixes it. `scripts/replan_experiments.py`.
- **One kW, two products (F48).** Grids buy large-load flexibility as rare curtailment events; carbon-aware shifting uses it every day, and its value is spread as evenly as the daily swing. On CAISO 2021-24 a 15-day event programme buys only ~2% of the daily carbon saving, and stacking events on the carbon habit costs <1%, so a site should sell both. But the habit is not a reliability resource: in the September 2022 heat wave every hour was dirty, the carbon schedule drew full load in half of the year's 20 tightest hours, and its peak relief fell to 27% of the maximum (−7% on Electricity Maps). `scripts/event_habit_experiments.py`.
- **Crowd-in (F49).** Where solar is built by entry, a carbon-aware fleet makes room for new panels: each flexible kWh crowds in about 0.33 kWh of solar output (CAISO 2021-24, all 165 cases 0.27-0.39; rule: headroom/flexibility × mean/peak-hour solar), so the long-run saving (≈136-190 g per flexible kWh) is 9-16x the short-run one. This reverses F40's storage-only verdict, and no hourly signal sees it.
- **The verification gap (F50).** No carbon-aware saving has been measured on the grid. On CAISO 2021-24 a fleet's real effect is at most ~0.26% of daily grid emissions, against 3% weather-adjusted noise. A randomised switchback trial needs 141 years to detect a 100 MW campus and 15 years for 1 GW on coin-flip days. Pairing adjacent days cuts that about 5x (29 / 3 years), because grid noise is persistent (ρ₁ = 0.89). Before/after comparisons are off by 10-24x the effect. `src/carbonshift/verification.py`, `scripts/verification_experiments.py`.
- **The bill sets the cap (F51).** Existing headroom is not free: a demand charge bills each month's peak, and carbon-aware water-filling raises it to the rating every month. At an ordinary $15/kW-month charge the carbon saving costs a median **$641/t** (under the $190 SCC in 1 of 123 zones), so an operator that pays its own bill keeps a median 7% (pooled 23%) at the SCC; its own load valleys keep 22% for free. The fix is the tariff: a revenue-equal 4-9 pm peak-window demand charge lets **81%** through, against 3% under the all-hours maximum.
- **Slack cuts work (F52).** For superseding work (CI builds of the branch head, cache and index rebuilds, model refreshes), one run serves every pending trigger, so slack's main dividend is skipping runs, not cleaner hours. With daily triggers and 24 h slack, a carbon-blind debounce saves **50%** of emissions against **15%** for the standard carbon-aware scheduler. Running at the cleanest hour of the window saves only 44% and loses to the blind debounce in 82% of zones. The optimum, a Wagner-Whitin lot-sizing DP, uses the debounce's minimum number of runs and adds about 6 pp.
- **Pausing is level-crossing (F53).** The free interruptible bound pauses as often as the hourly signal falls through a quantile (median 3.7 blocks for a day-long job with a day's slack, 33 for a week-long job with a year's slack), and a two-moment Rice formula predicts the count within 7-15%. Most pauses chase jitter: a 15-minute resume cost removes over half of them and keeps 74-80% of the bonus. The overhead that halves it is 4 min for 6 h jobs, 32 min for day-long jobs and 64 min for week-long jobs. Interruptibility is a pause budget (two blocks keep 86-93% for jobs up to a day), not a binary property.
- **Edges and plateaus (F54).** The carbon-optimal schedule is bang-bang, so a facility on an hourly signal moves its whole flexible range at the top of the hour (2.7 full-range steps a day), and a fleet spread over Continental Europe moves 61% of its range in one hour because zones share the sun. At φ = 0.5 and +20% headroom, a 7 GW carbon-aware CE fleet steps by the 3 GW reference incident. The carbon is in the plateaus, not the edges: a 15-minute ramp limit costs 0.39% of the saving and an hour 2.0% (exact LP, 123 zones), the ramp-cost law ΔE = δ²H(A,B)/(4ρr) explains why, and randomly dithering switch minutes is the same fix at fleet level.
- **Beyond a day, slack buys a prophet's saving (F55).** A window of k days contains k daily troughs, so the saving the original paper credits to slack beyond 24 h is the expected minimum of k troughs, an extreme-value statistic that one-day statistics predict (R² 0.92-0.96 up to 3 days). It is a hindsight number: with a perfect day-ahead forecast, the optimal stopping rule reaches only 48% of what a week of slack adds after the first day, and 59-61% for 30-90 days (115 zones, 2022). Weather persistence, which makes carbon forecastable, is what makes the clean spell's bottom unrecognisable.
- **Where the signal is imputed, the saving is the estimator's (F56).** Six of the 123 zones carry no measured hourly signal: three are constant all year and three (IL, IN-UP, KR) sit at one exact value through every local night. There, 80-85% of the deferral saving is escaping that ceiling and a clock schedule keeps 99.6-100% of the oracle (measured median 72%). Five of the twelve Asian zones are affected; dropping them raises Asia's 1-h/24-h reduction from 5.4% to 7.8%.
- **Slack is counted per job, carbon per kWh (F57).** On a real GPU cluster (Philly), 72% of jobs run under an hour but use 0.8% of GPU-hours. A 24 h slack for every job saves 4.6% of fleet emissions, not the 15.5% per-job headline (3.4x less). Deferring only short jobs saves 0.13%. A slowdown bound of 1.25 (81% of jobs never wait) saves as much as 24 h for all. Long jobs' saving is the expected shortfall of the signal at level 1/(1+κ) (R² ≥ 0.98). Per GPU-hour of waiting the ranking flips, so the unit of slack is the choice.
- **Burn in before you shift (F58).** GPU-job failures have a steeply decreasing hazard (Weibull shape 0.37 on Philly). Running the first 10 minutes of every job at once and deferring the rest spends 0.74% of GPU energy, reveals 50% of failures immediately instead of a mean 13.7 h late, and keeps 98% of the carbon saving (123 zones). Slack belongs to a job's tail, not to the job.
- **The target eats the saving (F59).** Under a binding clean-energy target (an RPS share or an IRP emissions target), a carbon-aware fleet that absorbs curtailed solar lets the planner build less solar, so the long-run carbon saving is exactly zero. On CAISO 2021-24 each MWh of gas avoided cancels 1.03 MWh of planned solar at today's build and 2.2-4.8 MWh at twice today's, a procurement saving of $105-489 per claimed tonne. With free entry instead, the same fleet's long-run saving is 9-22x the short-run one (F49). The policy instrument decides.
- **Curtailment is a place, not a time (F60).** CAISO labels each curtailed interval Local (trapped behind a transmission constraint) or System. 78-92% is local (2022-24), so a flexible fleet outside the pocket keeps only 9-22% of the curtailment saving it would claim; in 2024 headline curtailment rose 29% while the part reachable from anywhere fell 54%. An inflexible fleet inside a pocket beats the flexible one outside in every case: the curtailment argument is about siting, not scheduling.
- **Patience is priced by capacity, not carbon (F61).** LLM batch APIs sell 24 h of slack at 50% off; valued at the $190/t social cost of carbon, the same slack is worth a median 0.4% of the price (123 zones), so the market pays ~120x the carbon value (break-even carbon price ≥ $2,300/t in every zone, median ~$22,000/t). Flexibility is bought for capacity, and a provider that spends it filling its own load valleys (the human night) raises emissions vs doing nothing in 74% of hub-zone-years, keeping ≈ ρ(human clock, carbon) of the carbon optimum (Spearman 0.97).
- **The discount is the emission (F62).** Flexibility is bought with a price cut (50% off for a 24 h window) that is 3-8x larger than the carbon it buys, so the induced demand outweighs the shifting saving at a price elasticity of only η* ≈ s/(φd): a median 0.24-0.31 uncapped and 0.11-0.13 at +42% headroom (123 zones, 2020-22), far below Jevons' threshold of 1. At the measured LLM-demand elasticity (~1) the discount raises emissions in 98-100% of zones; the carbon-neutral discount is 6-17%. A revenue-neutral tariff (surcharge inflexible work) removes the first-order rebound.
- **An information battery's efficiency is its hit rate (F63).** Speculative work (precompute, prefetch, cache warming) prepared in a clean hour pays only if it is used with probability above p* = c_eager/c_need: a median 0.94 with a forecast cleanest hour (123 zones, 2020-22), above a Li-ion battery's 90% round-trip efficiency in 69% of zone-years; the overnight 03:00 slot exceeds 1 in 66%. At a 50% hit rate speculation raises emissions everywhere. The carbon-optimal stock is the newsvendor fractile (37% of mean demand at CV 0.5). Only curtailment the load can reach (p* 0.08-0.62 on CAISO, by fleet size) or energy efficiency can pay for speculation.
- **A carbon threshold is a server vacation (F64).** A 'run when the grid is below X' rule makes a random job wait out the rest of the dirty spell it lands in. By the inspection paradox, the mean wait is Σ V(V+1)/2T, set by the second moment of the dirty-spell lengths. At the same 25% of runnable hours, an annual threshold waits a median 61-72 h against 7.1 h for a clock rule, with a p99 of 20-26 days; the longest 5% of spells cause 86-88% of all waiting. At the same mean wait, a deadline saves 1.4x as much (120 zones, 2020-22). Use deadlines, or trailing thresholds with a timeout.
- **The headroom is the oldest hardware (F65).** An energy-aware operator fills its most efficient machines first, so the spare capacity that carbon-aware shifting fills is its oldest hardware. The virtual battery becomes lossy: its round-trip efficiency is the energy gap between the machines emptied and the machines filled. The median day's dirty/clean ratio is only 1.31, so if the spare generation is 25% less efficient, the standard water-filling schedule raises emissions in 78% of zone-years. At GPU-generation gaps (2x or more) it raises them everywhere, and even a vintage-aware schedule keeps almost nothing (123 zones, 2020-22).
- **The carbon signal has a time horizon, and the schedule mostly ignores it (F66).** Judging 'clean' over 20 instead of 100 years, at measured instead of inventory methane leakage, makes every carbon-aware saving about 1.4x larger but barely moves the schedule: it keeps 99.4% of the 20-year optimum (46 US BAs, 2022-24). The horizon only reweighs coal against gas, one number r = f_coal/f_gas, and the day's swing is clean vs fossil. On coal-and-gas grids with no wind or solar the schedule is a bet on methane: past gas-coal parity (5.7% leakage) it raises 20-year warming.
- **Flexible work is not flexible power (F67).** Google's 2019 power traces split production from non-production power: the movable share is 13% (6-25%), not the 50% every model assumes, while headroom is +41%. At that share power is no longer the bottleneck: a kW of headroom is worth 22 instead of 121 kg CO2/yr, a kW of flexible work is worth 10x a kW of headroom, and the saving is 46% of the phi = 0.5 claim. The lever is re-tiering work as deferrable, not building power.
- **Under a clean-energy target, the signal is the fossil margin (F68).** A binding target pins total fossil energy, so a shift can only change *which* fossil fuel burns. On 46 US BAs (2022-24) a marginal-signal schedule keeps 17% of its saving under a target (4% on gas-only grids), an average-signal schedule raises emissions in 59% of coal-bearing BA-years, and the average signal picks the target's cleanest hour no more often than chance.
- **Patience has a longitude (F69).** Users submit flexible work in their own office hours, so under rolling slack a job's wait and saving depend on its time zone relative to the region's clean window. Across 45 zones (2020-22) every time zone waits about half the slack, but the best-served saves a median 2.6x as much per kWh as the worst (CAISO 6.6x), and the worst-served is usually the region's own users, whose working day *is* the clean window. Capping each group's wait at the mean costs 1% of the saving; one delay price keeping 90% of it removes 43% of all waiting, most of it from the low-yield time zones.
- **The margin has a timescale (F70).** Temporal shifting reshapes a day; migration, siting and growth add energy for weeks. On EIA-930 (2022-24) the hydro Northwest's reservoirs answer 59% of a within-day demand change but 28% of a multi-week one, so its margin rises from 131 to 419 g/kWh, about 4x its average signal; moving a persistent load there from Western fossil BAs saves a median 19%, not the 78% the average signal claims. A clean region is clean for the load it already has.
- **Daylight saving time is the grid's own shifting experiment (F71).** The DST switch re-times the clock-bound 85% of the daily load shape by an hour (Arizona, which keeps standard time, shows no shift): 86 GWh a day in the US, more than all US data centres could move. Fossil plants answer 77% of the re-timed load (90% CI 60-91%), as the within-day regression margin says (78%) and not the average mix (58%); and the move is worth 5 g per moved kWh against 38 g for carbon-aware water-filling, 500x below measurement noise. Moving energy is not moving carbon.
- **The wires are not a carbon signal (F72, negative result).** Marginal line losses are twice the average and follow load, the efficiency literature's reason to shift off-peak. Scored with them (44-45 US BAs, EIA-930 2022-24), carbon-aware savings grow 3.5-6%, but all of that is the average loss rate rescaling every kWh: the load-timed part is <0.5% of the saving and negative in 63% of BA-years, a loss-aware plan gains <0.4%, and a loss-minimising valley filler raises marginal emissions. Losses matter only through a big fleet's own I²R under the uncapped ideal (11-19% of the saving at 25% of BA load).
- **Real utilisation.** Google's PowerData2019 domains run at a median 70% of capacity (+42% headroom), which keeps **54%** of the ideal saving. The daily load shape barely matters.
- **Forecast error** (5–15% MAPE) and power caps compound almost independently.
- **What sets the value of capacity is the grid's absolute daily swing, not its level.** Shadow price vs daily std: Spearman 0.993; predictor ≈ 4.83·σ^1.12 kg/kW-yr (R² 0.96). Affine invariance is proved and tested.
- **Marginal signals** (EIA-930, 48 US balancing authorities): a schedule optimised on the *average* signal captures only 7% of the marginal-optimal saving and *raises* marginal emissions in 44% of BAs. **Blending the two signals is nearly free:** scheduling on 0.7·average + 0.3·marginal keeps 78% of the average and 79% of the marginal optimum (F19). Batteries are the exception: on the marginal ledger a 10-min UPS is worth ~5× more (0.50% out-of-sample vs 0.10%), but storage cannot serve both ledgers (F20).
- **Siting.** Spatial and temporal flexibility want capacity in opposite places (rank correlation −0.39 to −0.15 across 32 GCP regions), and under real per-region caps they compete for the same headroom: temporal shifting adds under 1 pp on top of migration.
- **Carbon-aware LLM batching** adds only 1.6–4.8% over static batching at the efficient size, which already cuts CO₂ 41–71% versus batch 1.
- **Uncertainty.** "Build power, not servers" holds in 100% of 5,000 Monte Carlo draws over EPD ranges.

![Facility headroom](figures/facility_retained.png)

## Interactive explorer

Every model in this project has knobs you can turn in the browser:

```bash
.venv/bin/pip install -e ".[web]"
.venv/bin/carbonshift-web            # then open http://127.0.0.1:8000
```

It has eight tabs: **Grid shifting** (job length and slack), **Facility headroom** (flexible share, slack, power cap, a week-by-week schedule, and the closed-form law plotted against the optimiser), **UPS battery** (size, reserve, efficiency), **LLM on GPU** (model, batch, grid region, daily volume), **Build or not?** (design utilisation, N+1 / 2N redundancy, what you would build: value of +1 kW and embodied payback) and **Siting** (32 GCP regions ranked by spatial vs temporal value of capacity), **Which signal?** (47 US balancing authorities: blend average and marginal signals and see what each ledger keeps, plus why batteries cannot serve both) and **Cooling** (47 cloud zones with real weather: claimed vs true saving when PUE follows the weather, the closed-form penalty law, scheduling on carbon × PUE, and a chilled-water tank dispatched on carbon × 1/COP versus on carbon alone).

**Security design.** The service is read-only and compute-only. It stores no user data and needs no secrets.

| Concern | Control |
|---|---|
| Malformed or abusive input | Strict Pydantic models (`extra="forbid"`). Zones are checked against the dataset, and every knob is a bounded range or a fixed set, so no request can trigger an unbounded computation. |
| Resource exhaustion | Per-client token-bucket rate limit (HTTP 429 + `Retry-After`), a cap on concurrent computations (HTTP 503), a 4 KiB body limit including chunked uploads (HTTP 413), and LRU-cached results. |
| XSS and clickjacking | CSP `default-src 'self'` with no inline script or style, `frame-ancestors 'none'`, `X-Frame-Options: DENY`, `nosniff`. The UI writes data only through `textContent`. |
| Host and origin attacks | TrustedHost allow-list (default `127.0.0.1,localhost`). CORS is off unless origins are configured. |
| Information leaks | Generic JSON errors with no stack traces, no `Server` header, OpenAPI docs off by default, `Cache-Control: no-store` on the API, `Referrer-Policy: no-referrer`. |
| GPU abuse | The API serves pre-measured LLM results and never runs inference. |
| Exposure | Binds to `127.0.0.1` by default. To publish it, put it behind a TLS reverse proxy and set `CARBONSHIFT_ALLOWED_HOSTS`. HSTS is sent automatically over HTTPS. |

Settings: `CARBONSHIFT_ALLOWED_HOSTS`, `CARBONSHIFT_CORS_ORIGINS`, `CARBONSHIFT_RATE_PER_MIN` (default 120), `CARBONSHIFT_MAX_CONCURRENT` (4), `CARBONSHIFT_ENABLE_DOCS` (0). These behaviours are covered by `tests/test_web.py`.

## Layout

```
src/carbonshift/
  data.py              load traces + region groupings (preprocessing identical to the artifact)
  temporal.py          deferral / interruption upper bounds (vectorised; tested against the original loop)
  spatial.py           capacity-, latency-constrained migration; 1- vs inf-migration
  facility.py          power-capped shifting LP (cumulative-flow form, hourly caps, shadow prices) + battery LP
  spatial_capacity.py  hourly migration LP under per-region caps; joint spatial + temporal LP
  embodied.py          EPD-derived embodied carbon per kW: transformers, UPS, generators, servers (cited)
  redundancy.py        N+1 / 2N topologies, maintenance + failure windows, carbon-aware maintenance
  forecast.py          MAPE-calibrated AR(1) forecast errors and the regret they cause
  google_power.py      Google PowerData2019 loader (real utilisation and load shapes)
  eia930.py            EIA-930 average and marginal (Siler-Evans) emission signals
  waterfill.py         closed-form water-filling laws (sinc saving, water-level value, homogeneity, peak)
  sidechannel.py       meter side channel: saving = -cov identity, detector, virtual-battery read-out
  cooling.py           cooling penalty: weather-driven PUE, true vs claimed saving, closed-form law
  thermal.py           chilled-water storage LP (cold production priced at carbon x 1/COP)
  curtailment.py       fleet-scale model: curtailed renewables are free, herd vs coordinated fleet, CAISO loader
  exchange.py          storage exchange rate: daily spread law for real batteries, kWh per kW of flexibility
  provenance.py        which signal: cross-evaluation of schedules across carbon signals, correlation law
  incidence.py         who bears the cost: location-based vs two-part attribution, transfer identity
  smoothknob.py        carbon-aware speed scaling (DVFS) vs deferral: power-mean law, second-order (Harberger) law
  hedge.py             average-vs-marginal Pareto frontier via blended objectives
  llm_batching.py      static vs carbon-aware batching under a latency budget (Lagrangian, LP-checked)
  power.py             sudo-free Apple Silicon power sampling via macmon
  plotting.py          shared figure style (colour-blind-validated palette)
  web/                 secure FastAPI explorer API + dependency-free responsive UI (static/)
scripts/
  reproduce.py                 all paper figures/claims -> results/repro_*.csv, figures/repro_*.png
  facility_experiments.py      headroom x flexibility x slack sweep, battery sweep
  llm_power_batch.py           GPU power / throughput / energy per token vs batch size (MLX)
  redundancy_experiments.py    shadow price of capacity, embodied payback, redundancy dividend
  robustness_years.py          re-run facility findings on 2020 / 2021 / 2022 traces
  forecast_experiments.py      forecast error x power cap
  diurnal_load_experiments.py  real Google utilisation and load shapes
  siting_experiments.py        spatial vs temporal value of capacity across GCP regions
  llm_batching_experiments.py  carbon-aware batching across 120 grids
  variability_drivers.py       what drives the value of capacity (swing vs level)
  embodied_uncertainty.py      Monte Carlo over embodied-carbon factors
  marginal_experiments.py      average vs marginal signals (EIA-930)
  joint_experiments.py         spatial + temporal shifting under per-region caps
  hedge_experiments.py         blend average and marginal signals (Pareto frontier)
  battery_marginal_experiments.py  UPS batteries under marginal signals + split-half noise check
  virtual_battery_experiments.py  capped shifting = lossless battery: equivalence, horizon law, blending
  flexshare_experiments.py     measured movable share (Google production split) and which input binds (F67)
  fossilmargin_experiments.py  what survives a binding clean-energy target: the fossil (coal vs gas) margin (F68)
  tzfair_experiments.py        who waits and for what, by user time zone; price of fairness (F69)
  timescale_experiments.py     who answers a demand change by timescale; migration on the multi-week margin (F70)
  dst_experiments.py           daylight saving time as a natural experiment for load re-timing (F71)
  wires_experiments.py         marginal line losses as a carbon signal (F72, negative)
  waterfill_experiments.py     test the closed-form laws against the LP
  sidechannel_experiments.py   detecting carbon-aware scheduling from the power meter
  cooling_experiments.py       cooling penalty of carbon-aware scheduling on 47 zones with real weather
  cooling_years.py             F26 across 2020-2022, and the law predicting next year out of sample
  thermal_experiments.py       chilled-water tank as a third battery: drivers, exchange rate, stacking
  curtailment_experiments.py   saturation and herding of a growing fleet against CAISO curtailment
  incidence_experiments.py     incidence of carbon-aware shifting on other consumers (EIA-930, CAISO exact)
  smoothknob_experiments.py    speed scaling vs deferral on 123 zones x 3 years (F29)
  hourly_matching_experiments.py  24/7 CFE hourly matching: reported vs real saving of shifting (F30)
  waterbed_experiments.py      EU ETS / MSR bank: is an avoided tonne under a cap really avoided? (F31)
  storage_competition_experiments.py  grid batteries vs carbon-aware shifting, CAISO 2021-24 (F32)
  build_bib.py                 generate paper/sigmetrics/refs.bib from the drafts' reference lists
  exchange_experiments.py      flexibility vs real 4 h batteries: exchange rate and embodied carbon
  build_paper.py               generate carbonshift_paper.docx from results/*.csv
  build_summary.py             generate the one-page carbonshift_summary.pdf
  build_workshop.py            generate the two-column workshop paper carbonshift_workshop.pdf
  build_workshop_battery.py    generate the second workshop paper (virtual-battery theory)
  build_workshop_cooling.py    generate the third workshop paper (cooling penalty, chilled-water storage)
  build_workshop_incidence.py  generate the fourth workshop paper (who bears the cost; two-part accounting)
tests/          132 tests: reference-loop and brute-force-LP equivalence, invariants, API behaviour and security
data/           carbon traces + metadata (see data/README.md for sources and licences)
results/        every number in the report, as CSV
figures/        every figure in the report
docs/REPORT.md  the write-up
```

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,web]"
.venv/bin/python -m pytest                              # 132 tests, ~3 s
.venv/bin/python scripts/reproduce.py                   # ~20 s
.venv/bin/python scripts/facility_experiments.py        # ~80 s on 14 cores
.venv/bin/python scripts/redundancy_experiments.py      # ~2 min
# GPU experiment (Apple Silicon only):
brew install macmon && .venv/bin/pip install mlx mlx-lm
.venv/bin/python scripts/llm_power_batch.py             # ~20 min; downloads two Qwen2.5 MLX models
```

## Credits

Method and data: Sukprasert et al., EuroSys'24 and their [artifact](https://github.com/umassos/decarbonization-potential). Carbon data © Electricity Maps (ODbL). The original artifact code was read for reference but not executed; everything in `src/` is a clean re-implementation.
