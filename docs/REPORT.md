# Carbon-Aware Workload Shifting Meets the Facility's Power Limit

**A reproduction of Sukprasert, Souza, Bashir, Irwin & Shenoy, "On the Limitations of Carbon-Aware Temporal and Spatial Workload Shifting in the Cloud" (EuroSys 2024), extended with facility power-capacity and UPS-battery limits and with GPU power measured against LLM batch size.**

Naveen Lakkaram · November 2026 · code and data: this repository (`scripts/reproduce.py`, `scripts/facility_experiments.py`)

---

## 1. Motivation

Sukprasert et al. bound the carbon saved by moving cloud work in **time** (deferring or pausing jobs into low-carbon hours) and **space** (migrating work to greener regions). They use hourly Electricity Maps traces for 123 grid zones. Their central message is that the practical savings are far below the ideal. The spatial analysis already applies capacity limits, but the temporal analysis treats each job alone and so lets every job fall into the same low-carbon hours. The authors name this gap themselves (§5.2.5, "resource constraints that prevent running many jobs during low carbon periods").

A data centre is an electrical facility before it is a computer. Its grid draw is bounded by the utility service, the substation transformers, switchgear, the UPS rating with N+1 or 2N redundancy, and the generator plant sized to back it up. This project asks:

> **How much of the ideal temporal carbon saving survives once all shifted work must fit under the facility's power rating? And can the UPS batteries a facility already owns shift carbon on their own?**

## 2. Reproduction

I re-implemented the analysis from scratch: vectorised NumPy, about 20 s for every figure on a laptop instead of a 50-process loop. I ran it on the authors' released 2022 traces. A unit test checks my temporal code against a line-by-line port of the artifact's loop, so edge handling matches exactly: windows are clipped at the end of the year, and "one-year slack" means "until the end of the year".

**Result: 27 of 30 numeric claims reproduce.** Each lands within about 1 g·CO₂eq, 0.6 percentage points, or 3% of the stated value. The single "< 10" bound is also met (`results/repro_vs_paper.csv`):

| Claim | Paper | Reproduced |
|---|---:|---:|
| Global mean carbon intensity (g/kWh) | 368.39 | 368.38 |
| Deferral, 1 h → 168 h job, 1-year slack (g/job-h) | 154 → 70 | 153.9 → 69.9 |
| Deferral, 1 h → 168 h job, 24 h slack | 57 → 3 | 57.4 → 2.9 |
| Extra from interruption, 168 h job, 1-yr slack | 43 | 42.5 |
| Interruption peak (24 h job, 24 h slack) | 18.4 | 18.4 |
| Equal / Azure / Google job mix, 1-yr slack | 135 / 100 / 112 | 134.9 / 100.6 / 111.9 |
| Spatial, infinite capacity (Global / Europe / Asia) | 352 / 281 / 556 | 352.5 / 281.2 / 555.8 |
| Spatial, 50% idle capacity (Global) | 190 | 189.7 |
| Global reduction at 50% / 99% idle | 51.5% / 95.68% | 51.50% / 95.68% |
| Latency SLO 250 ms, infinite / 50% util. | 92.5% / 45.7% | 92.5% / 45.5% |
| Latency SLO 50 ms, 50% utilisation | 31% | 31.1% |
| 1-migration vs ∞-migration gap | < 10 g | ≤ 7.9 g |

![Temporal reproduction](../figures/repro_temporal.png)

**Three observations from the reproduction:**

1. **Fig. 10d, 1-year slack (127 g)** is the same quantity as Fig. 10a's equal-mix value (135 g). The artifact code computes both identically and gives 134.9, so the 127 likely comes from an earlier run.
2. **Two §1/§4 statistics don't match the stated definitions.** The share of zones with daily CV < 0.1 is 49.6%, not "> 70%"; the threshold CV < 0.15 gives 74%. The max/min mean-intensity ratio is 60× across all zones and 51× across cloud zones, not 40×. Neither changes any conclusion.
3. **Spatial metric for groups whose work all leaves the group.** The artifact computes a group's reduction as its mean intensity minus the mean of member DCs that receive work. When no member receives work, that term becomes 0 (`NaN → 0`), as if the work landed somewhere zero-carbon. For Asia at 50% idle this gives the paper's 556 g. If each origin is instead charged the intensity where its work actually lands (dirtiest origin → greenest spare capacity), Asia gets **387 g** and the Americas at infinite capacity get 364 g instead of 380 g. The global numbers are unaffected, as are the paper's qualitative claims. Both metrics are in `results/repro_spatial.csv`.

## 3. Extension: facility power limits

**Model.** Power is normalised to the facility's mean IT load (= 1):
- Each hour a share φ of the energy is flexible, pre-emptible work that must finish within `slack` hours; the remaining 1 − φ is inflexible.
- Total grid draw in every hour must stay at or below a cap *C*. *C* − 1 is the **power headroom** the electrical plant has above average load.

Minimising Σₜ CIₜ · drawₜ is a transportation LP with one variable per (arrival, hour) pair. Because every arrival has the same slack, earliest-deadline-first equals FIFO. A served profile is therefore feasible exactly when its cumulative sum stays between "arrivals delayed by the slack" and "arrivals so far". That turns the problem into an LP over 8,760 cumulative variables with banded constraints, solved by HiGHS in about 50 ms. Unit tests show:
- it equals the brute-force per-arrival LP on random instances;
- with *C* = ∞ it reproduces the paper's 1-hour-job number (57.4 g per flexible kWh at 24 h slack), so the paper's result is the *C* → ∞ limit of this model.

The sweep covers all 123 zones × φ ∈ {25, 50, 75%} × slack ∈ {24 h, 168 h} × 14 caps (10,332 LPs, 78 s on 14 cores).

*Relation to prior work.* Google's Carbon-Intelligent Compute System already applies hourly capacity caps ("virtual capacity curves") to flexible work in production (Radovanović et al., 2021), and CarbonFlex studies cluster contention for low-carbon hours. This section complements them with a cross-grid map: how much of the ideal saving each level of headroom keeps, in each of 123 grid zones.

**Finding 1: the ideal saving needs an absurd power spike.** With 50% flexible load and 24 h slack, the uncapped optimum crams a day's flexible work into the single cleanest hour. The median facility's peak draw is **13× its mean load**, and **85×** with 168 h slack. No facility is built that way.

**Finding 2: realistic headroom keeps only part of the saving.** These are global means at φ = 0.5:

| Headroom above mean load | 10% | 20% | 50% | 100% | ∞ |
|---|---:|---:|---:|---:|---:|
| Share of ideal kept, 24 h slack | 23% | 36% | 58% | 76% | 100% |
| Facility CO₂ reduction, 24 h slack | 2.3% | 3.5% | 5.4% | 6.8% | 8.8% |
| Share of ideal kept, 168 h slack | 17% | 27% | 44% | 59% | 100% |

The median zone needs **+34% headroom to keep half** its ideal 24 h saving, and **+125% to keep 80%**. With weekly slack, the median zone stays below 80% even at 4× capacity: more slack only helps if there is spare power to use it.

![Share of the ideal saving retained](../figures/facility_retained.png)

**Forecast error under a cap.** Real schedulers act on forecasts. I optimised schedules on noisy forecasts and charged them the true intensity. The forecasts used autocorrelated (AR(1), rho = 0.9) multiplicative errors calibrated to a target MAPE (`src/carbonshift/forecast.py`; 123 zones, 3 seeds).

| Forecast MAPE | 5% | 10% | 15% | 30% |
|---|---:|---:|---:|---:|
| Saving lost, uncapped (% of saving) | 9% | 23% | 36% | 66% |
| Saving lost, uncapped (% of emissions) | 0.8% | 1.9% | 2.9% | 5.3% |
| Saving lost, +20% headroom (% of saving) | 10% | 23% | 33% | 50% |
| +20% headroom, share of uncapped saving kept | 35% | 36% | 38% | 52% |

**Finding 2b: at realistic forecast quality, the power cap and forecast error compound almost independently.** The capped facility keeps about the same share of the uncapped saving (35-38%) as with perfect forecasts (36%). Only with poor forecasts does the cap act as a hedge: capped schedules spread work over many hours instead of betting on the predicted minimum. The absolute cost of forecast error (0.8-2.9% of emissions at 5-15% MAPE) agrees with the paper's estimate of about 3%.

![Forecast error vs cap](../figures/forecast_regret.png)

**Real facilities: Google's power traces.** To ground the headroom axis in real data, I used Google's public PowerData2019 traces: 5-minute power utilisation of 57 power domains in May 2019 (CC-BY; Sakalkar et al., ASPLOS 2020).
- **Utilisation:** domains run at a median **70%** of their power capacity (range 52-78%), so real facilities have about **+42% headroom** above mean load.
- **Saving kept:** at each domain's real headroom, carbon shifting keeps a median **54%** of the ideal saving (44-75%; 120 grids, phi = 0.5, 24 h slack).
- **The daily load shape barely matters.** I laid the real hour-of-week shape over every grid at all 24 daily alignments. With the fleet-median shape, the worst alignment (peak on the cleanest hours) loses 1.4% of the saving; with the most diurnal domain (21% daily swing), 5.9%. Averaged over alignments, the result equals the flat-load model, which validates the flat-load simplification used above.

![Real headroom](../figures/diurnal_headroom.png)

**Finding 3: green, variable grids gain the most from headroom.** South Australia gets 6% from just 5% headroom. India-West has a flat, coal-heavy trace and stays near 5% even with unlimited power.

![Selected zones](../figures/facility_zones.png)

**Finding 4: UPS batteries can't do the job.** A UPS sized for 10 minutes of ride-through, fully cycled once a day with 90% round-trip efficiency, cuts emissions by **0.19% on average** (0.9% in the best zone). Keeping half of it in reserve for ride-through halves that. Even a dedicated 4-hour battery averages 3.5%, less than half-flexible load with 50% headroom (5.4%).

![Battery shifting](../figures/facility_battery.png)

*Update, marginal accounting (Finding 15, Sec. 5).* For battery arbitrage the marginal signal is the right ledger, and there the same UPS is worth about five times more. Section 5 shows this, with the caveat that it does not carry over to the average ledger.

## 4. Extension 2: GPU power vs LLM batch size, measured

AI inference is the fastest-growing flexible load, and batch size is its main efficiency knob. I measured it on real hardware: an Apple M4 Pro (20-core GPU) running MLX 0.32 with two 4-bit Qwen2.5 instruct models (1.5B and 7B).
- **Workload:** B different prompts decoded together, with concurrency forced to B; 128 new tokens each, at least 6 s per point, 3 repeats.
- **Power:** sampled every 100 ms with `macmon`, which reads the same IOReport counters as `powermetrics` but needs no sudo.
- **Headline metric:** chip energy (CPU + GPU + DRAM). Whole-system power drifted upward during the run as the machine warmed, so it is reported as an upper bound only. Raw data: `results/llm_power.csv`.

| Model | Batch | Tokens/s | GPU W | Chip mJ/token |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B | 1 | 198 | 15.3 | 99 |
| | 8 | 604 | 25.4 | 45 |
| | 32 | 1,292 | 28.5 | **23** |
| | 128 | 1,392 | 30.7 | 23 |
| Qwen2.5-7B | 1 | 53 | 18.2 | 377 |
| | 8 | 149 | 28.4 | 194 |
| | 32 | 318 | 31.2 | **100** |
| | 128 | 326 | 32.1 | 101 |

Throughput repeats agree within about 1%; chip power varies by up to 8% between repeats (7B model, batch 1). Error bars are in the figure.

![LLM power vs batch](../figures/llm_power_batch.png)

**Finding 5: batching buys throughput far more cheaply than it costs power.** For the 1.5B model, going from batch 1 to batch 32 raises throughput **6.5×** while chip power rises only **1.5×**. Energy per token falls **4.3×**, and **3.8×** for the 7B model.

**Finding 6: the GPU saturates at batch ≈ 32.** Past it, decode throughput rises under 10% (1,616 → 1,770 tokens/s for 1.5B, decode only) and GPU power levels off at 31–32 W. Bigger batches then add queueing delay without adding efficiency. The steps are uneven: 4 → 8 is nearly flat, then 16 → 32 jumps 1.7–1.9×. That pattern suggests a kernel-selection threshold in MLX's quantised matrix multiplication; I have not verified this.

**Link to Extension 1.** On a power-capped facility, the first lever is to run inference at its efficient batch size, which delivers about 4× more tokens per joule within the same watts. Only work beyond the saturation point should be shifted in time, and that shifting is what draws on headroom. In a California-like grid (264 g/kWh mean), the 1.5B model emits about 7.3 g CO₂ per million tokens at batch 1 and 1.7 g at batch 32. That 4× gap exceeds anything temporal shifting achieved in Section 3.

**Does batch size need to follow the grid?** Using the measured curves, each sequence's time per output token is B / throughput(B). Under a yearly mean latency budget, I compared the best *static* batch mix with a *carbon-aware* hourly mix (small, fast batches in clean hours; large, efficient ones in dirty hours). This is solved exactly by Lagrangian bisection (`src/carbonshift/llm_batching.py`; 120 grids, flat demand).

| Model | Latency budget (ms/token) | Static batching vs batch 1 | Carbon-aware vs static (pooled) | Best grid |
|---|---:|---:|---:|---|
| Qwen2.5-1.5B | 6 | -41% | -1.7% | -12% (UY) |
| Qwen2.5-1.5B | 10 | -57% | -2.2% | -17% (UY) |
| Qwen2.5-1.5B | 15 | -64% | -4.7% | -23% (UY) |
| Qwen2.5-1.5B | 20 | -71% | -4.8% | -16% (DK-BHM) |
| Qwen2.5-7B | 25 | -43% | -1.6% | -9% (UY) |
| Qwen2.5-7B | 50 | -56% | -3.6% | -24% (UY) |
| Qwen2.5-7B | 75 | -64% | -4.8% | -18% (DK-BHM) |

**Finding 7b: batch for efficiency first; following the grid is second-order.** The right static batch size saves 41-71%; carbon-aware timing adds 1.6-4.8%, up to 24% only in very variable grids. The curves also show that batch sizes 8 and 16 are dominated: batch 32 halves energy per token for nearly the same latency, so a scheduler should jump straight from small batches to 32.

![Carbon-aware batching](../figures/llm_batching.png)

## 5. Extension 3: the carbon price of a kilowatt, and the redundancy dividend

Section 3 showed that headroom limits carbon-aware shifting. Two questions follow: **what is one more kW of headroom worth, and is it worth building?**

**Shadow carbon price of capacity.** The dual variables of the capped LP's hourly power constraints give, for each hour, the grams of CO₂ saved by one more kW of capacity in that hour. They are verified against finite differences in `tests/test_facility.py`. Summed over a year, they give the **annual carbon value of one extra kW of headroom**. With half the load flexible and 24 h slack, the median zone saves:
- **346 kg/yr** at 10% existing headroom;
- **228 kg/yr** at 20%;
- **112 kg/yr** at 50%;
- **48 kg/yr** at 100%.

The 90th-percentile zone saves 2.5–3× more. The value falls steeply as headroom grows: the first kilowatts are worth most.

**What headroom costs to build.** I found no published per-kW embodied-carbon factors for data-centre electrical plant, so I derived them from manufacturer EPDs (A1–A3, `src/carbonshift/embodied.py`):
- **Transformers:** 16.3 kg/kVA (Trafo Elettro 2,500 kVA cast resin) and 7.65 kg/kVA (ABB 16/20 MVA).
- **UPS:** 17–74 kg/kW across three products (ABB MegaFlex, ABB DPA 250, Schneider Galaxy VX).
- **Generator sets:** 53 kg/kVA (Cummins QSK95) and 61 kg/kVA (mtu 10V1600).
- **Servers** (product carbon footprints): Dell R650 and R760 for CPU servers, and the NVIDIA HGX H100 baseboard for GPU servers.

Sheddable, deferrable work doesn't need UPS or generator backup, because on a grid outage it is postponed, not lost. So the cheapest headroom for carbon shifting is **grid-only** capacity (transformer + switchgear, about 28 kg/kW). Fully backed capacity costs about 150 kg/kW.

| Headroom build (median zone, 20% existing headroom, 24 h slack) | Embodied kg/kW | Payback | Zones that pay back within service life* |
|---|---:|---:|---:|
| Grid-only electrical (25-yr life) | 28 | **0.1 yr** | 98% |
| Fully backed electrical (25-yr life) | 150 | 0.7 yr | 94% |
| GPU servers (5-yr life) | ~470 | 2.1 yr | 79% |
| CPU servers (5-yr life) | ~2,000 | 8.8 yr | **23%** |

\*With savings shrinking 3%/yr as grids decarbonise.

**Finding 7: build power, not servers.** Extra electrical capacity for carbon shifting repays its embodied carbon within months in almost every zone. Buying CPU servers just to absorb shifted work fails to pay back within a server's life in more than three-quarters of zones. Carbon-aware shifting is therefore worth doing with **idle compute that already exists**, and a power-constrained operator gains most from electrical headroom, not from more servers. The server factors rest on an assumed average draw (0.35 kW per CPU server; a full GPU server at twice the baseboard), and are flagged as assumptions in the code.

**Is this robust to the embodied-carbon uncertainty?** I re-ran the payback 5,000 times, drawing every component from its EPD range, CPU-server draw from 0.25-0.5 kW, the GPU full-server multiplier from 1.5-3x, lifetimes (electrical 20-30 years, servers 4-6) and a 0-5%/yr decline in savings (`scripts/embodied_uncertainty.py`). The ordering CPU servers < GPU servers ≤ backed ≤ grid-only electrical held in **100% of draws**. At +20% headroom, electrical builds repay in 92-98% of zones in every draw. CPU servers repay in a median 23% (90% interval 1-52%), and a majority of zones repays in only 5% of draws. At +50% headroom, CPU servers almost never pay back (median 2%) and GPU servers are a coin flip (median 50%).

![Shadow price of capacity](../figures/redundancy_marginal.png)

**The redundancy dividend.** Tier-rated facilities already own idle electrical capacity: the spare module in N+1, or the whole second path in 2N. Microsoft's Flex (ISCA'21) showed this reserve can host sheddable work and be reclaimed within seconds when a failure occurs. I apply that idea to carbon: put deferrable work on the redundant capacity, and fall back to design capacity during maintenance (2 × 24 h per year) and random failures (0.5 per year, 8 h mean repair).

Results at 65% design utilisation, mean over 123 zones, with half the load flexible and 24 h slack:

| Capacity available to flexible work | Facility CO₂ reduction | Gap to ideal (8.8%) closed |
|---|---:|---:|
| Design capacity only | 5.5% | – |
| + N+1 spare (N = 4) | 6.7% | 36% |
| + 2N spare | 7.9% | 73% |

**Finding 8: redundancy is free carbon headroom, and outages barely matter.** Maintenance and failures cost less than 0.01 percentage points: the dividend survives outages almost intact, and it adds no embodied carbon. Scheduling maintenance in the hours with the lowest shadow price recovers 90–100% of that tiny loss. The effect is real but negligible, an honest negative result for carbon-aware maintenance scheduling.

![Redundancy dividend](../figures/redundancy_dividend.png)

**Robustness across years.** The facility findings are not an artefact of 2022 (`scripts/robustness_years.py`; phi = 0.5, 24 h slack, the 120 zones with non-constant traces).

| Metric | 2020 | 2021 | 2022 |
|---|---:|---:|---:|
| Share of ideal kept, +20% headroom | 36.7% | 36.0% | 35.6% |
| Share of ideal kept, +50% headroom | 58.7% | 58.0% | 58.0% |
| Shadow price of capacity, median (kg/kW-yr) | 198 | 217 | 232 |
| CPU servers repaid within life | 15% | 18% | 23% |
| Gap closed by N+1 / 2N | 35% / 72% | 35% / 72% | 36% / 73% |

Per-zone shadow prices rank-correlate at Spearman 0.93-0.97 between years, so a zone that values capacity highly in one year does so in the next. **Finding 9: the carbon value of capacity is rising.** The median shadow price grew 17% from 2020 to 2022. Three years is too short to call it a trend, but it runs opposite to the paper's observation that the *relative* benefit of carbon-aware scheduling shrinks as grids get greener. As variability grows, headroom becomes worth more.

**Where should the next kW go?** Take a cloud's real regions: the 32 GCP regions whose grids are in the dataset, with measured inter-region latency. Give every region a facility at Google's real 70% utilisation, with half its load flexible. Two shadow prices of capacity follow:
- **spatial:** the annual dual of each region's capacity in an hourly migration LP under a latency limit (`src/carbonshift/spatial_capacity.py`);
- **temporal:** the dual from the capped time-shifting LP.

| | 50 ms | 100 ms | 250 ms |
|---|---:|---:|---:|
| Fleet CO₂ reduction from migration | 14.2% | 18.5% | 21.2% |
| Top-3 regions by spatial value | CA-QC, CA-ON, US-NW-PACW | CA-QC, CA-ON, FR | CA-QC, CA-ON, FR |
| Spearman: spatial value vs mean CI | -0.61 | -0.84 | -0.97 |
| Spearman: spatial vs temporal value | -0.15 | -0.39 | -0.22 |

**Finding 10: spatial and temporal flexibility want capacity in different places.** One extra kW in Quebec is worth 2,943 kg CO₂/yr as a migration destination (100 ms), 22x the median temporal value of 137 kg, yet only 1.5 kg for time shifting because its grid is flat. The best temporal sites (AU-NSW, US-NW-NEVP, US-NW-PACE) are dirty, variable grids that are nearly worthless as migration destinations. Where migration is allowed, siting for carbon means building where the grid is clean. Where data must stay put (latency, residency), it means building where the grid is variable. **Caveat:** this uses average intensity, as the paper does. Extra load in a hydro-exporting region such as Quebec can displace exports, so its marginal emissions may be far higher than its 28 g/kWh average.

![Siting](../figures/siting_spatial_vs_temporal.png)

**What drives the value of capacity? Swing, not level.** In the capped LP, the total work served is fixed and the constraints don't depend on carbon intensity. So for any transform ci' = a + b·ci (b > 0) the optimal schedule is unchanged, and savings and shadow prices scale exactly by b (tested). The *level* of intensity is irrelevant; only its *absolute* swings matter. The data agree (120 zones, 2020-2022):

| Statistic of the grid | Spearman with value of +1 kW (2022) |
|---|---:|
| Daily standard deviation, g/kWh (absolute swing) | **0.993** |
| Mean intensity | 0.55 |
| Daily coefficient of variation (relative swing, the paper's indicator) | 0.48 |

**Finding 11: one public statistic predicts the carbon value of capacity.** Value ≈ 4.83 × (daily std)^1.12 kg CO₂ per kW-year (R² = 0.96). A grid with a 30 g/kWh daily swing gives about 219 kg/kW-yr, so an operator can estimate capacity value without solving an optimisation. It also explains the rising value in the robustness check: from 2020 to 2022 the change in value follows the change in swing (ρ = 0.97), not the change in mean (ρ = -0.01). The median swing grew 15%. **Decarbonisation raises the value of capacity only if it widens swings** (solar and wind); decarbonising with steady sources (nuclear, hydro) lowers it.

![Variability drivers](../figures/variability_drivers.png)

**Do the findings survive a marginal signal?** Average intensity, used throughout, is what the GHG Protocol reports, but shifting load changes *marginal* emissions. I built both signals for 48 US balancing authorities from EIA-930 hourly generation by fuel (`src/carbonshift/eia930.py`). The average is generation-weighted lifecycle factors; it matches Electricity Maps at r = 0.91 (annual means) and 0.88 (hourly). The marginal signal is a Siler-Evans regression of hourly emission changes on generation changes, per season and hour of day.

| Question | Result |
|---|---|
| Swing law (value tracks daily std) under marginal signals | ρ = 0.96 (vs mean: 0.16), **holds** |
| Average-optimised capped schedule, scored in marginal emissions | gets 7% of the marginal-optimal saving (median 1.5%); **raises** marginal emissions in 44% of BAs |
| Siting rank by mean intensity, average vs marginal | ρ = 0.78; reversals such as SRP and DUK |

**Finding 12: the signal choice matters more than the cap.** The structural results (the swing law; clean grids as destinations) survive, but a scheduler tuned to average intensity achieves almost none of the marginal reduction and often increases it. This extends Sukprasert et al. (2024) to power-capped facilities. The marginal factors here are coarse (season × hour bins), so part of their larger swing is estimation noise.

![Marginal signals](../figures/marginal_signals.png)

**Do spatial and temporal flexibility add up?** I extended the cumulative-flow LP to many regions. Each origin's flexible work must still finish within its slack, but in any hour it can run in any region within the latency limit, subject to that region's capacity. The LP is tested to reduce exactly to temporal-only and spatial-only shifting. I solved it for the European and the US GCP regions (100 ms, 24 h slack, 2022, monthly blocks).

| Group, headroom | Temporal alone | Spatial alone | Joint | Temporal's extra on top of spatial |
|---|---:|---:|---:|---:|
| Europe, real (1/0.70) | 5.4% | 24.4% | 25.2% | +0.8 pp |
| Europe, unlimited | 9.4% | 35.9% | 38.9% | +3.0 pp |
| US, real (1/0.70) | 5.1% | 13.4% | 14.1% | +0.7 pp |
| US, unlimited | 9.2% | 28.1% | 34.8% | +6.7 pp |

**Finding 13: under real power caps, the two flexibilities compete for the same headroom.** Migration fills the clean regions' spare capacity, which leaves no room there for time shifting. With Google-real headroom, temporal shifting keeps only 14-15% of its standalone value once migration is allowed; with unlimited capacity it still adds 3-7 pp. For a cloud whose work can migrate, headroom in clean regions is the binding resource, and investing in temporal flexibility pays off mainly for work that cannot move.

**Can one schedule serve both signals?** Finding 12 leaves an operator who reports average emissions but wants to cut marginal ones with a dilemma. I scheduled each BA on the blend w × average + (1 − w) × marginal and scored the result on both signals (`src/carbonshift/hedge.py`; same cap and slack as above). Since the LP is linear, sweeping w traces the Pareto frontier.

| Weight on average, w | 0 | 0.3 | 0.5 | 0.7 | 0.9 | 1 |
|---|---:|---:|---:|---:|---:|---:|
| Share of average optimum kept | 6% | 38% | 58% | **78%** | 96% | 100% |
| Share of marginal optimum kept | 100% | 98% | 92% | **79%** | 46% | 7% |

**Finding 14: hedging is nearly free.** The frontier is strongly concave. Each pure schedule gets 6-7% of the other signal's saving and makes it worse in 43-47% of BAs, but a small weight on the other signal recovers much of it: w = 0.9 gives up 4% of the average saving to lift the marginal one from 7% to 46%. Per BA, the best balanced weight keeps a median 73% of both optima. The reason is that each signal leaves many hours nearly tied, and the other signal breaks those ties at little cost. Schedulers should not pick one signal; they should blend them. The result holds out of sample (marginal factors estimated on even days, scored on odd days, and vice versa): w = 0.7 then keeps 76% of the average optimum and 82% of what the marginal-only plan achieves on held-out days. Blending is not, however, a useful regulariser for the noisy marginal signal: the held-out marginal saving peaks at w = 0 when pooled.

![Hedging frontier](../figures/hedge_frontier.png)

**Batteries under a marginal signal.** A battery's arbitrage is pure incremental load, so marginal accounting is the natural ledger for it. The marginal factors are regression estimates, though: 14 of 53 BAs have negative bins, and an arbitrage LP will exploit noise. So I re-estimated them on even and on odd days separately, dispatched on one half and scored on the other (48 BAs, 90% round trip, median reduction).

| | 10-min UPS | 1 h | 4 h | Capped shifting (F17 setting) |
|---|---:|---:|---:|---:|
| Average signal, dispatched on average | 0.10% | 0.60% | 1.9% | n/a |
| Marginal signal, in-sample | 1.2% | 7.0% | 12.3% | 8.4% |
| Marginal signal, **out-of-sample** | **0.50%** | **3.0%** | **6.2%** | **5.8%** |
| Out-of-sample share of in-sample (pooled) | 51% | 52% | 65% | 74% |

**Finding 15: on the marginal ledger a UPS is worth ~5x more, but storage cannot serve both ledgers.** Dispatching on the average signal raises marginal emissions in 81% of BAs, and dispatching on the marginal signal raises average-ledger emissions in 98%. Unlike load shifting, blending (w = 0.7) does not reconcile them: it still raises the average ledger in 42-65% of BAs. The reason is round-trip loss: every cycle draws more energy than it returns, so a cycle that the average signal did not choose is a net cost on the average ledger. The noise check also shows that the marginal-signal savings above (Finding 12, 14) are upper bounds by roughly a quarter.

![Batteries under marginal signals](../figures/battery_marginal.png)

**Related work and novelty.** Google's Carbon-Intelligent Compute System caps flexible capacity hour by hour with virtual capacity curves (Radovanović et al., 2021), and the UMass group studies contention when many jobs pick the same low-carbon window (CarbonFlex 2025; Hanafy et al. 2026). Flex (Zhang et al., ISCA 2021) reclaims reserved power to deploy more servers. I have not found prior work that does any of the following:
1. derives the shadow carbon price of facility capacity across many grids;
2. compares it with EPD-based embodied carbon of electrical plant and servers;
3. uses tier redundancy as carbon-shifting headroom.

## 5b. A closed-form law for all of the above

The headroom curve (Finding 1), the 13x peak, the value of a kW and the swing law were all computed with an LP. They follow from one picture. With 24 h slack, a day's flexible work (24 φ units) runs at its maximum rate φ + h in the day's cleanest hours, like water filling the lowest parts of the price curve. That gives four closed forms (`src/carbonshift/waterfill.py`), each tested against the LP results (`scripts/waterfill_experiments.py`):

| Law | Formula | Against the LP |
|---|---|---|
| Homogeneity theorem | share kept depends only on **h / φ** | exact: max difference 0.0000 over 1,200 zone-level pairs |
| Uncapped saving | φ · A, where A = mean daily (mean − min) | R² 0.998 |
| Capped saving | **φ · A · sinc(π φ / (φ + h))** | R² 0.968 over 4,680 LP solves; median error 0.9% |
| Value of +1 kW | daily area between the "water level" and the cheaper filled hours | R² 0.981 over 360 zone-years; median ratio 1.002 |
| Peak draw, uncapped | 1 + slack · φ | exact (7x, 13x, 19x for φ = 0.25, 0.5, 0.75) |

**Finding 16: one formula explains the facility results.** *Headroom per unit of flexible load* is the only variable that matters for the share kept: +20% headroom with half the load flexible behaves exactly like +10% with a quarter flexible. The sinc curve gives the shape: half the ideal survives at h ≈ 0.8 φ. For a sinusoidal day the value of a kW is π A q² |sinc′(π q)| with q = φ / (φ + h). It is linear in the daily amplitude A and blind to the mean, which *derives* the swing law found empirically in Finding 10. In practice an operator can estimate both the saving and the value of new capacity from one sort of each day's prices, with no optimiser.

![Water-filling law](../figures/waterfill_law.png)

**Finding 17: flexible load under a power cap *is* a lossless battery.** Write the backlog of deferred work as B = arrivals − served. The cumulative-flow constraints then read 0 ≤ B ≤ s·φ (nothing waits longer than the slack) and −h ≤ ΔB ≤ φ (you cannot defer more than arrives, or catch up faster than the headroom allows). That is a battery of energy **s·φ**, discharge power **φ**, charge power **h** and **100% efficiency**: deferring work "discharges" it, catching up "recharges" it. The LPs agree to a median 0.14% on real grids; they differ only in their boundary condition. Three earlier puzzles follow:

| Puzzle | Explanation from the virtual battery |
|---|---|
| Fixed-block water-filling underestimates at tight caps (−38% at +5% headroom) | The battery refills in s·φ/h hours, so tight caps plan over *longer* than the slack (10 days at +5%). Water-filling over that horizon cuts the bias to −4.6% (24 h slack) and −1.6% (168 h) |
| A 10-minute UPS saves only 0.19% (Finding 4) | Half-flexible load with 24 h slack is a 12-hour lossless battery: 72× the UPS's energy, with no losses |
| Blending signals works for load (Finding 14) but not for UPS batteries (Finding 15) | Losses, not storage, are the obstacle: a *lossless* 1 h battery dispatched on the 0.7 blend worsens neither ledger in any of 48 BAs, while at 90% round trip it worsens the average ledger in 60% |

The last row was a prediction made from the theorem before running the test.

**Finding 18: the storage exchange rate. A kW of headroom for flexible work replaces several kWh of real batteries, for 1/8 to 1/55 of their embodied carbon.** The virtual battery is lossless and free; a real one is not. To price the difference, I compared every zone's capped-shifting saving (the LP above) with a grid-scale Li-ion battery: 4 h duration, 90% round trip, cyclic, optimally dispatched on the same signal (one LP per zone, 123 zones, 2022). The battery's saving per kWh obeys its own closed form, a daily *spread law*: charge in each day's 4 cleanest hours, discharge in the 4 dirtiest, skip days whose spread does not cover the losses (R² 0.993 against the LP, median ratio 0.999).

| Facility (φ = 0.5, 24 h slack) | +5% | +10% | +20% | +50% | no cap |
|---|---|---|---|---|---|
| Battery kWh with the same saving, per kW of mean load (median) | 1.9 | 3.0 | 4.3 | 6.8 | 11.0 |
| Battery embodied carbon ÷ headroom embodied carbon (median) | 55× | 42× | 31× | 19× | — |
| Same, most battery-favourable zone and factors | 22× | 19× | 16× | 8.4× | — |

The exchange rate inherits the homogeneity theorem: X / (24φ) = κ_zone × retention(h/φ), so φ = 0.25 at +5% gives exactly the same per-virtual-kWh rate as φ = 0.5 at +10% (0.248). With no cap, one virtual kWh is worth κ = 0.91 real kWh (median; interquartile 0.78-1.44). In 7 of 123 zones the daily spread never covers 10% losses, so a battery saves nothing while flexible load still does. Chaining the two closed forms (water-filling over the effective horizon ÷ spread law) predicts the LP exchange rate with log-R² 0.91 and a median ratio of 0.94, with no optimiser at all.

**Across years.** Re-running on 2020 and 2021 (120 zones, φ = 0.5, 24 h slack), the median exchange rate at +20% headroom is 4.9, 4.8 and 4.3 kWh/kW for 2020, 2021 and 2022 (12.6, 12.4 and 11.0 uncapped). Zone rankings are stable (Spearman 0.85-0.95 between years), and last year's rate predicts this year's within 25% for 78-84% of zones (median error 9%). The spread law holds every year (R² 0.993-0.994). The slow decline means batteries gained slightly on flexibility as daily spreads widened.

Caveats: embodied factors are LFP 54-69 kg CO2eq/kWh (secondary source) against grid-only headroom (transformer + switchgear, 18-38 kg/kW); batteries also sell grid services this comparison ignores, and their shorter life (about 15 years vs 25) would widen the gap further.

## 5c. Beyond one facility: when carbon-aware computing saturates

Every result above, and the literature it builds on, treats the grid signal as fixed: one more kWh in a clean hour costs that hour's intensity, however many kWh arrive. That cannot hold as data-centre load grows.

**First check: can a herd push up the marginal rate?** I fitted an emissions supply curve, E = a + b·F + c·F², to each U.S. balancing authority and season (EIA-930 2022, 44 BAs, 176 BA-seasons; F = fossil output). The marginal rate dE/dF changes by a median of only 6.6% between low-output and high-output hours (10th vs 90th percentile), and it rises in only 46% of cases. Fossil fleets have no consistent upward slope, so a herd cannot defeat itself by climbing the merit order.

**What is finite is curtailment.** The one supply that is truly zero-carbon at the margin is renewable energy that would otherwise be thrown away. A new fleet of mean load P drawing L_t in hour t emits m·max(0, L_t − C_t), where C_t is the energy curtailed that hour and m = 490 g/kWh for the gas-fired margin. This cost is convex, so a coordinated fleet solves an LP. A *herd* of facilities, each optimising alone on an exogenous signal (average intensity, or 'free when curtailed'), is scored on the same cost. Data: CAISO 5-minute production and curtailment data for 2021-2024 (1.5, 2.4, 2.7 and 3.4 TWh curtailed). Half of the load is flexible, with 24 h slack.

**Finding 19: carbon-aware shifting saturates at about a gigawatt in California, and without a power cap herding makes it backfire.**

| CAISO 2022, new fleet of mean load | 0.1 GW | 0.5 GW | 1 GW | 2 GW | 4 GW | 8 GW |
|---|---|---|---|---|---|---|
| Saving per flexible kWh, coordinated, +20% cap (g) | 51 | 23 | 15 | 8 | 2 | 0 |
| Avoided per year, coordinated, uncapped (kt CO2) | 96 | 229 | 316 | 273 | 57 | 0 |
| Avoided per year, herd, uncapped (kt CO2) | 26 | −2 | −59 | −120 | −135 | −41 |
| Avoided per year, herd = coordinated, +20% cap (kt CO2) | 22 | 50 | 66 | 70 | 32 | 0 |

1. **Saturation.** Per flexible kWh, the saving falls by two-thirds between 0.1 and 1 GW and reaches zero near 8 GW. At that size the fleet absorbs nearly all curtailment just by running, so carbon-awareness adds nothing. Total avoided emissions are hump-shaped in fleet size and peak at 0.5-2 GW in every year (2021: 38 kt at +20% headroom; 2024: 106 kt). For scale, data centres used 4.4% of U.S. electricity in 2023 (LBNL); the same share of CAISO's 25.7 GW mean load is about 1.1 GW.
2. **Uncapped herding backfires.** The uncapped schedule is the paper-style upper bound. Each facility puts its flexible work into the single cleanest hour, a 13× peak (F21). The herd overflows that hour's curtailment and abandons the curtailed hours it would have used by running on arrival. From 0.5 GW (2021-2023) or 1 GW (2024) upward it raises emissions, by up to 71 kt (2021), 135 kt (2022), 120 kt (2023) and 198 kt (2024) per year.
3. **A power cap is an anti-herding device.** With +20% or +50% headroom, the uncoordinated herd achieves 97-100% of the coordinated optimum at every fleet size in all four years. The constraint that limits one facility's saving (Section 3) is what keeps a fleet of them safe. This is not a theorem: a made-up case in the tests shows a capped herd can still overflow small, scattered curtailment, though far less than an uncapped one.
4. **The theory still holds.** Daily water-filling against curtailment, absorbed = min(Σ min(C_t, cap), Σ min(C_t, 1−φ) + 24φ) per day, matches the coordinated LP within 5% (ratio 0.95-1.003 in all 84 cases).

*Sensitivity.* With EIA-930's CISO season × hour marginal factors in place of a constant margin, savings no longer saturate, and the coordinated saving even rises with fleet size. That is exactly the artefact of treating the signal as exogenous: an hour-of-day factor does not know how much clean energy is left. The uncapped herd still captures only 4-26% of the coordinated saving, against 45-72% with a cap.

*Limitations.* The margin is a constant gas rate; imports, hydro and storage dispatch would also respond to new load. Curtailment is taken as observed, though a fleet that shows up would change future curtailment and solar build-out. The fleet is a single new load at CAISO scale, with no transmission limits inside CAISO.

## 5d. The power meter as a side channel

**Finding 20: carbon-aware scheduling is visible on the power meter within a week, and the meter reads out the virtual battery.** With hourly draw d scaled to mean 1, the carbon saved against a flat draw is exactly −cov(c, d) (verified to 10⁻¹¹ g/kWh). So no facility can save carbon without a matching negative covariance between its meter and the public carbon signal. Anyone who sees the meter (the utility, a co-located tenant, an inspector with a clamp meter) and the public signal can test for it.

Setup: 960 simulated facilities on 40 Electricity Maps zones (φ 0.1-0.5, slack 12-24 h, headroom +20-50%) and 1% meter noise. Inflexible load is either flat or a real Google power-domain shape, with day-to-day variability bootstrapped from the May 2019 traces. The observer correlates hour-of-day residuals of meter and signal. An ordinary busy-by-day load that happens to line up with a solar grid is therefore *not* flagged (tested).

| Scheduler (Google load) | AUC, 7 days | 30 days | 90 days | Saving kept |
|---|---|---|---|---|
| Real-time carbon signal | 0.92 | 0.96 | 0.99 | 100% |
| Signal + noise (σ = ½ signal std) | 0.84 | 0.91 | 0.97 | 78% |
| Monthly time-of-day profile | 0.52 | 0.61 | 0.74 | 70% |

- **Dithering does not hide it.** Random noise in the schedule costs 22% of the saving and still leaves AUC ≥ 0.84 after one week.
- **A time-of-day schedule does.** Scheduling on each month's average carbon by hour is indistinguishable from ordinary load for two weeks (AUC 0.52). It is only weakly detectable after 90 days, through month-to-month profile changes, and keeps 70% of the saving. It responds to the predictable part of the grid's cycle and ignores day-to-day weather, which is exactly the part the detector sees.
- **The meter reveals the operator's parameters.** By the virtual-battery theorem (F22), cumsum(1 − d) is the backlog of deferred work. On flat load, 30 days of meter data give the flexible share within 0.015 (all facilities classified correctly), the headroom within 0.025, the virtual battery energy s·φ within 5% (median), and the slack (12 vs 24 h) correctly for 97% of facilities. With real Google load the absolute values are biased, but the flexible shares are still ordered perfectly over a year, and slack is right for 86-87%.

Why it matters: the flexible share and slack describe an operator's workload mix and its customers' deadlines. Carbon-aware scheduling as usually built broadcasts them. Power side channels in data centres are known (e.g. power attacks on oversubscribed facilities), and non-intrusive load monitoring is a mature field; I found no prior work on detecting carbon-awareness, or inferring its parameters, from a facility meter. *Limitations:* simulated facilities with fluid work; an observer with hourly data and the same public signal; no adversarial operator strategies beyond the three tested.

## 5e. The cooling penalty

**Finding 21: carbon-aware schedulers overstate their savings because clean hours are hot, and a closed-form law says where.** A facility draws IT power × PUE, and PUE rises with outdoor temperature because chillers lose efficiency as the heat-rejection temperature climbs. So the carbon cost of an IT kWh is c(t)·PUE(t). Extending F25's identity, the true saving of a draw d (mean 1) is −cov(c·PUE, d), while an operator who multiplies a carbon-only saving by the annual PUE claims −mean(PUE)·cov(c, d). The gap is the *cooling penalty*.

Setup: the 47 Electricity Maps zones that host cloud regions, each with hourly 2022 dry- and wet-bulb temperature at one data-centre hub (Open-Meteo / ERA5, UTC). Two first-principles cooling archetypes: *hyperscale* (warm 18 °C chilled water, cooling tower on wet bulb, water-side economiser; annual PUE median 1.09) and *legacy* (7 °C chilled water, air-cooled condenser on dry bulb, no economiser; median 1.40). Facility as in Section 3: flat IT load, φ ∈ {0.25, 0.5}, slack 24 h, IT headroom +20%, +50% or uncapped.

- **Clean hours are hot.** In 72% of zones the mean daily profiles of carbon and PUE are anti-correlated (ρ < −0.3): solar makes midday both clean and hot.
- **The claim is too high.** Pooled over zones, the carbon-only scheduler's claimed saving exceeds its true saving by 2.2-2.7% (hyperscale) and 6.9-8.3% (legacy). The median zone loses 1.5-1.8% and 4.2-5.0%. The tail is heavy: in 13 of 47 zones a legacy plant loses over 10% of the claim, up to 61% in Singapore, 45% in Johannesburg and 42% in Mumbai.
- **A closed-form law predicts it.** If the schedule moves against the carbon signal, penalty / claim ≈ −ρ · (c̄ / σ_c) · (σ_PUE / P̄), with ρ and the σs of within-day (25 h detrended) hourly variation. Against the LP: R² 0.77-0.98, Spearman 0.83-0.98 across the 12 configurations, median ratio 0.98-1.29. The factor c̄/σ_c is the inverse of the carbon signal's coefficient of variation, so the penalty is largest on dirty grids with a small relative swing (Singapore, Mumbai, Johannesburg). This is the regime where F15 found CV a poor guide to capacity value; here CV is exactly the right indicator.
- **Scheduling on c·PUE recovers part of it, and works where carbon cannot.** The cooling-aware schedule saves 0.5-1.4% (hyperscale) and 2.5-3.6% (legacy) more true carbon pooled; in Singapore (legacy) it raises the true saving 2.5-fold. On the flat-signal grids of Hong Kong and Jakarta, where carbon-only scheduling saves nothing, weather alone saves up to 1.0 (hyperscale) and 3.6 g/kWh (legacy).

*Across years (2020-2022, each year's carbon and ERA5 weather):* the pooled penalty is 1.8-2.7% (hyperscale) and 6.5-8.4% (legacy) every year, with 11-15 zones above 10% for legacy plants; per-zone penalties rank-correlate at Spearman 0.83-0.95 between consecutive years. Out of sample, the law evaluated on *last* year's carbon and weather predicts this year's LP penalty with R² 0.79-0.90 (Spearman 0.75-0.93), and flags 62 of 67 zone-years that exceed 10% (5 misses, 31 false alarms; the law runs slightly high, median ratio 1.0-1.3). So an operator can screen sites for the cooling penalty from public data before scheduling anything. Outputs: `results/cooling_years*.csv`.

Novelty: cooling-aware workload management is established for single sites with on-site renewables (Liu et al., SIGMETRICS 2012, who plan around outside-air cooling and solar). I found no measurement of how much grid-carbon-aware schedulers overstate their savings by ignoring PUE variation, across real grids and weather, nor a closed form for it. *Limitations:* steady-state hourly cooling model with assumed parameters (two archetypes bracket the range); one hub per zone; PUE independent of IT load (fixed losses would make it fall with load); no thermal storage or lag. Outputs: `results/cooling_*.csv`, `figures/cooling.png`.

## 5f. The third battery: chilled-water storage

**Finding 22: a chilled-water tank is a weather battery, not a carbon battery. Dispatched on grid carbon, as vendors propose, it keeps 1-26% of its value and raises emissions in 9-16 of 47 zones.** A tank lets the cooling plant make cold before it is needed. One unit of cold costs m(t) units of electricity (1/COP; zero under free cooling), so its carbon cost is c(t)·m(t), and the tank moves production to hours where that product is low. This is a third storage device beside the virtual battery of flexible IT load (F22) and a real Li-ion battery (F23). Model: cyclic hourly LP per zone, tank of 1-12 h of mean heat load, chiller 1.5× peak, 1%/day standing loss, flat IT load, the 47 zones and two plants of F26 (2022).

- **Small but real.** A 4 h tank cuts facility emissions by a median 0.23% (hyperscale) and 0.72% (legacy), 1.0 and 3.5 g per kWh of IT; 12 h reaches 0.35% and 1.0%. Cooling is only 13% of a legacy facility's emissions (median), which caps what any cooling-side storage can do.
- **Weather drives it.** Dispatching the 4 h tank on the weather alone (mean c × m) keeps 84% (hyperscale) and 64% (legacy) of its value pooled; dispatching on grid carbon alone (c × mean m), which is how chilled-water storage is marketed for data centres ("charge when carbon-free electricity is available"), keeps 1% and 26%. In 16 (hyperscale) and 9 (legacy) zones carbon-only dispatch *raises* emissions, because it makes cold in clean midday hours when chillers are least efficient (F26's clean-hours-are-hot effect). Carbon-led dispatch does best on grids whose clean hours are at night or in cool seasons (Ontario, Switzerland, Denmark: 75-95% kept, legacy).
- **Exchange rate.** Per kWh of capacity, a 4 h tank saves as much carbon as 0.08 (hyperscale) or 0.31 (legacy) kWh of 4 h, 90% Li-ion battery (median; F23 spread law). A thermal kWh is worth roughly m, a fraction of an electric kWh. The exception is grids with a small daily carbon spread (Singapore, Korea, Israel, Hong Kong, Jakarta, Noida, Mumbai): there a battery's losses eat its whole gain (F23), while the tank still saves 2-8 g/kWh (legacy) because its price signal is the weather.
- **It stacks with IT shifting.** Run after cooling-aware IT shifting (φ 0.5, +20%, 24 h slack), the tank adds its full stand-alone saving (pooled ratio 1.00; worst zone 0.93). It is worth 10% (hyperscale) and 30% (legacy) of what shifting the IT load saves.

So the three batteries rank clearly: shifting flexible IT load first (lossless, free, F22), then cooling storage for older plants in hot climates, dispatched on c × COP, then electric batteries (F23). Prior work: TES for data centres is studied for cost and peak shaving (e.g. Zheng et al., HPCA 2014; UMass e-Energy 2016 dispatches on price) and promoted by vendors for carbon; I found no carbon analysis that separates its weather and grid drivers or prices it against electric storage and IT shifting. *Limitations:* tank sized in heat-hours with no embodied carbon counted; chiller capacity and losses assumed; hourly steady-state plant; the economiser is assumed able to charge the tank. Outputs: `results/thermal_*.csv`, `figures/thermal.png`.

## 5g. Who bears the cost? Location-based savings are mostly transfers

Every result above asks how much carbon a schedule saves. This section asks *whose* carbon it saves.

**The identity.** Location-based Scope 2 accounting (the GHG Protocol default) charges each consumer the hour's average intensity c_t = E_t / D_t. Those charges sum to the grid's emissions, so when one load moves work in time, the change in its own attribution plus the change in everyone else's equals the change in real emissions, exactly. For a small load whose extra kWh is served at the marginal rate m_t, the part that lands on others is

    transfer = Σ_t (m_t − c_t) ΔL_t = reported saving − real saving.

So the average rate is a marginal charge plus an *hourly residual* r_t = c_t − m_t. In clean hours with gas at the margin, r_t is strongly negative: the accounting subsidises load that the grid actually serves with fossil energy, and other consumers' inventories pay for the subsidy.

**Finding 23: on most US grids, most of a location-based carbon saving is moved onto other consumers, and the truly beneficial schedule is booked as an increase.** 48 balancing authorities (EIA-930 2022), φ = 0.5, cap 1/0.70, 24 h slack (as F17):

| Average-optimised schedule (what location-based accounting rewards) | Value |
|---|---|
| Reported saving, median BA | 12.1 g/kWh |
| Real cut in grid emissions, median BA | 0.3 g/kWh |
| Share of the reported saving moved onto other consumers, pooled / median BA | **83% / 97%** |
| BAs where the transfer exceeds the claim (grid emissions rise) | 21 of 48 |
| Same, scored on split-half marginal factors (noise check), pooled | 83% |

| Marginal-optimal schedule (held-out MEFs) | Value |
|---|---|
| Real cut, median BA | 19.5 g/kWh (11× the average plan's, pooled) |
| Share of it that location-based books recognise, pooled | **3.4%** |
| BAs where location-based books record the real cut as an increase | 22 of 48 |

![Incidence](../figures/incidence.png)

**A fix borrowed from tariff design.** A two-part rule keeps the marginal charge and allocates the residual by *annual* energy instead of hour by hour: a_i = Σ_t m_t L_it + ρ Σ_t L_it, with ρ = (E − Σ m_t D_t) / Σ D_t. Like location-based accounting, it sums to the grid's emissions (so it answers Electricity Maps' objection that marginal accounting over-counts). Unlike it, an energy-preserving shift changes a consumer's attribution by exactly Σ m_t ΔL_t, its real effect, and leaves every other consumer's inventory unchanged (exact for linear response; tested). It is Coase's two-part tariff applied to carbon: price the margin, recover the rest with a charge the consumer cannot move by rescheduling.

**Independent check on a structural margin (CAISO 2021-2024).** A new fleet is added to CAISO; its load is served first by curtailed renewables and otherwise by gas at 490 g/kWh (the F24 model), and attributions are computed exactly at finite size. The budget identity holds to rounding; two-part claims are within 1.3 g/kWh of the real effect in all 16 cases. The incidence is signed. At 100 MW the average-signal herd *under*-claims (real 22-29 g/kWh, reported 15-20) and others gain, because the clean hours it uses have curtailment (m < c). At 1 GW the curtailment is exhausted, the real cut falls to 4-11 g/kWh and 41-68% of the reported saving is moved onto other consumers. EIA's CISO, with a statistical margin, also shows a small negative transfer (−5%): California is the exception, not the rule.

*Why it matters.* The field's debate is framed as "which signal is right". The identity reframes it: location-based scheduling is not a noisy estimate of a reduction but, on most US grids, a reallocation of who is billed for the same emissions, and it penalises the schedule that does reduce them. *Prior work:* Gorka, Rhodes & Roald (ElectricityEmissions.jl, 2024) show on test systems that average-signal shifting can lower a consumer's allocation while raising system emissions; WattTime's impact accounting and the GHG Protocol's 2025-26 consultation propose marginal charges. New here: the incidence measured on 48 real grids, the hourly-residual decomposition, and a budget-balanced two-part rule. *Limitations:* season × hour MEFs (2022, US only); first order for small loads; imports ignored; the two-part rule needs an agreed marginal signal, and its residual allocation is a policy choice. Outputs: `results/incidence_*.csv`, `figures/incidence.png`.

## 5h. Not every knob is a battery: carbon-aware speed scaling is second order

Everything above shifts *when* work runs. A second family of carbon-aware systems changes *how fast* it runs: DVFS and GPU power limits slow down in dirty hours and speed up in clean ones. Are the two knobs comparable?

**The law.** Fix each day's work and let the server run at speed s_t with dynamic power P(s) = s^α (α ≈ 2-3 for frequency-voltage scaling). The optimal speed is s_t ∝ c_t^(−1/(α−1)) (the KKT condition; cf. speed scaling with time-varying costs, Yao, Demers & Shenker 1995; Antoniadis et al. 2017). The uncapped saving against constant speed has a closed form:

    saving = 1 − M_p(c) / M_1(c),   p = −1/(α−1),

the gap between the day's arithmetic mean carbon intensity and its power mean of order p. As α → 1, M_p → min(c), which is deferral. For small variation the saving is

    saving ≈ (χ/2) · CV²,   χ = P′² / (P · P″)   (= α/(α−1) for a power law),

quadratic in the carbon variation. This is the mathematics of Harberger's deadweight triangle: leaving the efficient constant speed costs energy quadratically, so the carbon gain is second order. Deferral on an energy-proportional server is the linear case (P″ = 0, χ = ∞): its saving is first order in the swing (F15, F21) and is limited by the power cap instead.

**Finding 24 (F29): carbon-aware speed scaling is worth an order of magnitude less than deferring the same work.** 123 zones × 2020-2022, average signal, 24 h windows, fully flexible work (φ = 1):

| Knob | Uncapped | +20% power cap | +50% power cap | Saving ∝ CV^k |
|---|---:|---:|---:|---:|
| Deferral, energy-proportional server | 14.6% | 2.5% | 4.9% | k = 1.06 (+20%) |
| Speed scaling, α = 1.5 | 1.58% | 1.08% | 1.46% | k = 1.97 |
| Speed scaling, α = 2 | 1.05% | 0.84% | 1.03% | k = 1.99 |
| Speed scaling, α = 3 | 0.79% | 0.70% | 0.78% | k = 1.99 |

Medians over 369 zone-years. Even at the same *speed* headroom (+20% speed, i.e. +73% power for α = 3), speed scaling saves a median 0.78%, about a third of deferral at +20% power. The best zone-year (Bornholm, 2020) reaches 16.8% for α = 3 but 54% for deferral; 21% of zone-years exceed 2% for α = 3, against 97% for deferral. Only on the most variable grids (within-day CV above about 0.35) does uncapped speed scaling catch up with deferral at a +20% cap (figure). Three zone-years per year have a constant signal (HK, ID, US-NW-SCL) and save nothing with either knob.

![Speed scaling vs deferral](../figures/smoothknob.png)

Headroom is almost worthless to a smooth knob (0.79% uncapped vs 0.70% at +20%): its optimum rarely reaches the cap, so the shadow price of capacity (F7) is near zero for it.

**Checks.** (1) The bisection solver matches a generic constrained solver (SLSQP) to 1e-12 pp on 200 random zone-days and in the tests. (2) The uncapped power-mean closed form equals the optimiser exactly (max difference 0.000 pp over 369 zone-years). (3) The quadratic law has R² 0.93 / 0.96 / 0.98 for α = 1.5 / 2 / 3 (median ratio 0.99). (4) α → 1 under a speed cap reproduces water-filling deferral (tested). (5) Daily-block deferral underestimates the sliding-window LP at tight caps (F22; e.g. DE at +20%: 3.4% vs 6.7%), so the gap between the two knobs is if anything larger.

**A negative result inside the finding.** We expected the law to explain F14 (carbon-aware LLM batching adds only 1.6-4.8% over static batching). It does not: across zones, F14's gain scales as CV^0.9-1.2, first order. F14's knob is a convex hull of discrete batch sizes, which is piecewise *linear*, so it behaves like deferral between vertices, and its small gain comes from the narrow latency range, not from curvature. The dividing line is the curvature of energy per unit of work at the operating point, not the device.

*Why it matters.* Carbon-aware frequency scaling and GPU power capping are often presented as carbon-aware computing. The law says that on today's grids their carbon-aware part is worth a median under 1% and scales with the square of the grid's variability; most of what they save is time-invariant energy efficiency (running nearer the energy-optimal point; cf. Hanafy et al., HotCarbon 2023), which needs no carbon signal. The carbon knob is *when*, not *how fast*: set a smooth knob for energy, and let the carbon signal drive deferral or on/off decisions. *Limitations:* dynamic power only (static power p0 scales the saving by 1/(1+p0), tested); fixed work per day; no minimum speed; average signal; α is assumed, not measured here. Outputs: `results/smoothknob_*.csv`, `figures/smoothknob.png`, `src/carbonshift/smoothknob.py`, `tests/test_smoothknob.py`.

## 5i. Hourly matching (24/7 CFE) rewards shifting the grid does not see

Section 5g showed that location-based savings are mostly transfers. The proposed stricter standard is hourly matching: the GHG Protocol's Scope 2 revision keeps an hourly-matched market-based method under consideration (status update, October 2026), and Google's 24/7 CFE score is the industry example. A consumer with a contracted clean portfolio P_t is charged only for unmatched load,

    A_hm = Σ_t c_t · max(L_t − P_t, 0),

and surplus earns nothing. Moving a kWh from a deficit hour into a surplus hour of one's *own* portfolio is booked as a full residual-mix kWh saved. But the portfolio is already built and its output does not depend on the schedule: a kWh of surplus absorbed is a kWh not exported, which the rest of the grid replaces at the marginal rate. So the real change is Σ_t m_t ΔL_t, exactly as for a consumer with no portfolio, and hourly market-based accounting, being budget balanced, moves the difference onto other consumers' residual mix. Riepin, Brown & Zavala (2025) conclude that a 24/7 buyer's shifting no longer needs grid signals; for real emissions, only the grid signal matters.

**Finding 25 (F30): hourly matching does not fix the incidence problem; it makes the reward for moving emissions about five times larger.** 48 BAs (EIA-930 2022), φ = 0.5, cap 1/0.70, 24 h slack, solar portfolio (clear-sky shape at each BA) sized to 100% of annual load, exact LP that minimises A_hm:

| Hourly-matching-optimal schedule | Value |
|---|---|
| CFE score, flat → shifted (median) | 43% → +15 pp |
| Reported saving, median BA | **68 g/kWh** (location-based claim in 5g: 12 g) |
| Real cut in grid emissions, median BA | **0.8 g/kWh** |
| Share moved onto other consumers, pooled / median BA | **94% / 99%** |
| BAs where grid emissions rise | 21 of 48 |
| Split-half MEFs; portfolio 50% / 150%; LP tie-break on the marginal signal | 94%; 93% / 93%; 94% |
| Marginal-optimal plan: real cut vs the CFE plan, pooled; its CFE change | 6.4×; −0.2 pp |

![Hourly matching](../figures/hourly_matching.png)

**Second derivation.** If the margin at night and the margin at noon are the same fossil fleet, a moved kWh changes real emissions by m̄_deficit − m̄_surplus while the score credits c̄_deficit. This signals-only closed form tracks the LP's real share across BAs at Pearson 0.94 (Spearman 0.82), pooled 3% against the LP's 6%. A toy-grid test computes everyone's exact hourly residual-mix inventories and checks that others absorb reported − real (to 2%).

**The exception is again California.** With the real 2022 CAISO solar profile (r = 0.95 with the clear-sky shape), 30 of the 55 g/kWh reported are real, because CAISO's surplus hours are curtailed; with a 50/50 solar-wind portfolio, 25 of 43.

*Why it matters.* Hourly matching is a procurement standard: building a portfolio shaped to one's load can cut emissions (Xu et al., Joule 2024). As an *operating* signal for shifting against a portfolio that is already built, it is the wrong signal: it pays operators to absorb clean energy the neighbours would otherwise have used. The fix is F28's two-part rule with the portfolio credited at the margin, a_i = Σ_t m_t (L_it − P_it) + ρ Σ_t L_it, under which the reported change of a shift equals its real effect. *Limits:* clear-sky portfolios (no clouds), the grid average as the residual mix (a true residual mix is dirtier, which would raise the reported saving), first order in the consumer's size, regression MEFs.

## 5j. Under an emissions cap, a saved tonne is moved through the allowance bank

Every saving in this report is a change in power-plant emissions. But much of the cloud runs on grids under a cap-and-trade system: the EU ETS (with Norway, Switzerland by linking, and Northern Ireland's power sector), the UK ETS, California and Quebec (WCI), the US Northeast (RGGI), Washington, Korea. Under a binding cap the cumulative number of allowances is fixed. A tonne a data centre avoids leaves an allowance in the bank, and another installation can emit it later: the emission is *moved*, not cut (the "waterbed effect" of environmental economics). The shift lowers the allowance price instead. Since 2019 the EU has had a Market Stability Reserve (MSR) that partly punctures the waterbed (Perino, Nature Climate Change 2018): if the surplus of allowances in circulation (TNAC) exceeds 1,096 Mt, 24% of it moves into the reserve; between 833 and 1,096 Mt, the excess over 833 Mt moves in; below 833 Mt, nothing does. Reserve holdings above a threshold are invalidated each 1 January. The threshold was 400 Mt; the provisional agreement of 20 October 2026 raises it to 700 Mt, and the Commission's April 2026 proposal would have stopped invalidation altogether.

**Hypothesis, written before building.** An avoided tonne raises the TNAC by exactly one. So its fate is set by the slope of the intake rule, not by the grid: 1 inside the 833-1,096 Mt band, 0.24 a year above it, 0 below it. Because TNAC falls fast once the market is short, the real effect of EU carbon-aware shifting should switch off within a year or two, and that should happen whatever the invalidation threshold, as long as the reserve stays above it.

**Novelty check.** Searches for the waterbed effect or emissions caps in the carbon-aware computing and data-centre demand-response literature found nothing: the closest work (Hanafy et al. on the "stampede effect"; locational marginal CO2 for data centres) treats power-plant emissions as final. The waterbed and its MSR puncture are well studied in environmental economics (Perino 2018; Rosendahl 2019; Perino, Ritz & van Benthem 2019), but not for flexible computing load. The new parts are applying it to carbon-aware computing, measuring how much of the field's headline saving sits under caps, and the timing result under the 2026 rules.

**Method.** `src/carbonshift/waterbed.py` simulates the bank mechanically from the published TNACs: 2022 1,134.5; 2023 1,110.8; 2024 1,148.0; 2025 1,023.5 Mt. The intake runs Sep-Aug, i.e. 4/12 of it in the next calendar year and 8/12 in the one after; this reproduces the Commission's published intakes of 275.5 and 190.5 Mt exactly. The net supply before the MSR is backed out of the published TNACs: 307.6 Mt in 2024 and 145.0 Mt in 2025. It is projected as d_y = d2026 − decline·(y − 2026) on a grid of 63 paths (d2026 0-200 Mt, decline 0-60 Mt/yr), under three rule sets, to 2039. Emissions are held fixed, as in the mechanical MSR literature. An avoided tonne is split three ways: destroyed by invalidation, locked in the reserve at the end, or leaked back to the market (the waterbed). **Two independent derivations** are used: re-simulating with a 0.001 Mt perturbation, and forward-mode differentiation along the baseline path. They agree to 10⁻⁶ in all 1,701 path × rule × year cases.

**Finding 26 (F31).** Results from `results/waterbed_fate_by_lag.csv` and `waterbed_summary.csv`:

| | Value |
|---|---|
| Share of the cloud-region-weighted temporal-shifting saving (24 h slack, 2022) under a cap | **41%** (EU ETS 29%, UK ETS 5%, WCI 5%, K-ETS 1.5%) |
| Same, zone-equal (123 zones) | 45% (EU ETS 37%) |
| Share of the US marginal saving (F17, 48 BAs) in WCI / RGGI / Washington BAs | 14% |
| EU: real cut per tonne avoided in the year before TNAC first reaches 833 Mt (median, 52 paths) | **1.00** |
| EU: same, from the crossing year on | **0.00** (90th percentile 0.61-0.87, only on paths that re-enter the band) |
| EU: transients 2-6 years before the crossing | 0.60-1.67 |
| Crossing year vs the year net supply first turns negative | within 0-2 years in 43 of 51 paths |
| 2023 law (400 Mt) vs October 2026 deal (700 Mt) | identical at the margin on every path |
| April 2026 proposal (no invalidation) | 0 destroyed; the absorbed tonne is only *locked* in the reserve |

![Waterbed](../figures/waterbed.png)

**Why the fate can exceed one.** Intake years overlap calendar years. A tonne added to the TNAC in year y raises the intake by 1/3 in y+1 and by 2/3 in y+2. But the TNAC of y+1 still counts the 2/3 not yet taken in, so the band rule takes it again. In a stationary band the perturbation follows e_t = e_{t−1} − e_{t−1}/3 − 2e_{t−2}/3. Its roots have modulus √(2/3), a damped oscillation whose limit is exactly 1, checked in `tests/test_waterbed.py`. If the band is left mid-oscillation, up to 5/3 t is absorbed.

**Second, independent reading of the timing.** Inside the band, the reserve pulls the TNAC toward 833 Mt each year. The TNAC therefore leaves the band downwards only when net supply turns negative, i.e. when emissions exceed new allowances. In 43 of 51 paths the crossing year is 0-2 years before net supply first turns negative. So the waterbed returns when the EU allowance market turns short. Analysts project that for 2026-27 (ABN AMRO 2026; Carbon Pulse 2024 reported a fundamental deficit of up to 300 Mt in 2027).

*Why it matters.* The field's question has been "how much does shifting cut at the power plant?" Under a cap, the binding question is "does the regulator's supply rule absorb the allowance it frees?" In the EU today it does: the published 2025 TNAC of 1,023 Mt is in the absorbing band, so a tonne avoided in 2025 is fully real. Within a year or two it will not be. From then on a European carbon-aware scheduler lowers the allowance price, and other ETS sectors emit what it saved. This is F28's "moved, not cut" again, now through the allowance bank instead of the grid's average. Read the other way, new demand under a short cap adds no ETS emissions, only a higher price. That matters for the debate on AI data-centre growth in Europe. *Limits:* mechanical bank with exogenous emissions (no price feedback or intertemporal arbitrage, which the economics literature shows can change the size of the puncture); the July 2026 ETS review proposal makes the MSR thresholds dynamic and is not modelled; non-EU regimes are classified as brackets (for example, a binding WCI auction floor makes the cut real), not simulated; the ETS covers fuel use, so a shift's saving is assumed to fall on ETS installations; the 2027 ETS2 (buildings and transport) is a separate market.

## 5k. Two batteries on one grid: grid storage erases most of the carbon value of shifting

F22 showed that a flexible workload under a power cap is a lossless battery. Grids are now filling with real batteries that arbitrage the same daily swing. California's fleet grew from about 0.5 GW (2020) to about 13 GW (December 2024, CAISO DMM), and 2025 added a record 4.7 GW / 16.5 GWh (Modo Energy). Two batteries on one grid compete for the same resource: the midday clean surplus.

**Theorem (no-arbitrage, carbon version).** If an emission-minimising storage fleet with round-trip efficiency η charges in hour a and discharges in hour b, and none of its power or energy limits binds, the marginal emission rates satisfy m_a = η·m_b. Moving one kWh of load from b to a then cuts emissions by only (1 − η)·m_b. The kWh moved displaces battery charging, the battery returns η kWh less in b, and the marginal generator fills the gap. On a storage-rich grid the saving of carbon-aware shifting is the battery's round-trip loss, not the hourly swing. (Tested: the LP duals equal η exactly in the interior case.)

**Finding 27 (F32).** CAISO, F24 model (curtailed renewables are free, otherwise a 490 g/kWh gas margin). The observed curtailment is already net of the existing fleet, so the battery we add is *extra*, dispatched to minimise emissions. New data-centre fleet: φ = 0.5, cap 1/0.70, 24 h slack, η = 0.85. Daily LP, with storage re-optimised in both the flat baseline and the shifted case. Real saving per flexible kWh, share kept vs no extra storage:

| Extra storage | 2021 (0.1 / 1 GW) | 2022 | 2023 | 2024 |
|---|---|---|---|---|
| none (g/kWh) | 90 / 17 | 103 / 30 | 114 / 30 | 122 / 44 |
| +1 GW, 4 h | 51% / 66% | 61% / 78% | 67% / 75% | 69% / 79% |
| **+4.7 GW / 16.5 GWh (CAISO's 2025 build)** | 24% / 29% | 37% / 45% | 47% / 46% | **41% / 45%** |
| +10 GW, 4 h | 17% / 15% | 23% / 22% | 40% / 33% | 22% / 19% |
| +20 GW, 4 h | 16% / 15% | 20% / 22% | 35% / 22% | 18% / 15% |

With unlimited storage (2024, 0.1 GW fleet) the share kept is 0.31 / 0.22 / 0.175 / 0.13 / 0.08 / 0.035 for η = 0.70 / 0.80 / 0.85 / 0.90 / 0.95 / 1.00. That is (1 − η) plus at most 0.035, the surplus a battery that empties daily cannot return the same day.

![Storage competition](../figures/storage_competition.png)

**Second, independent method.** A greedy closed form without an LP: each day the data centre takes surplus first (efficiency 1), and the extra battery charges the remainder up to its power and energy and returns η of it. It ignores timing, so it bounds the LP from below. In 2024 it agrees within 5% (0.5% for the 1 GW fleet). It is looser in 2023 (as low as 0.43×), which has more night and late-day surplus that a daily-cycled battery cannot use.

*Why it matters.* The field measures the value of shifting against today's hourly swing. On grids that are building storage fastest, the swing a scheduler sees is increasingly arbitraged by batteries, and the real saving tends to the round-trip loss. One year of California's battery build halves it. The data centre's flexibility is still useful: it is a lossless battery, better than a Li-ion battery by exactly the loss. But its value moves from carbon to avoided storage capex (F23 gives the exchange rate). A provider that keeps reporting hourly-swing savings on such a grid is counting carbon the grid's batteries would have saved anyway. *Prior work:* storage cannibalisation and the falling value of extra flexibility are known in power-systems economics (López Prol & Schill 2021); storage can raise emissions (Hittinger & Azevedo 2015); Carbon Explorer (Acun et al. 2023) notes that demand response reduces the battery a data centre needs. New here: the marginal-emission no-arbitrage identity applied to carbon-aware computing, and its size on a real grid. *Limitations:* the counterfactual holds each year's solar fixed (solar also grew in 2025); more than 70% of CAISO curtailment is local congestion (Next 10, 2026), which neither a remote battery nor a remote data centre can reach; constant gas margin; daily storage cycle. Outputs: `results/storage_competition_*.csv`.

## 5l. The battery has a standby load: the idle-power wall

F22 showed that a flexible workload under a power cap is a lossless battery, and every result since has priced the spare capacity h that makes it work as if servers were energy proportional. They are not. An idle x86 server draws a fraction p0 of its full-load power: the SPECpower_ssj2008 mean is reported at 15.7% in 2017 (its best year) and 25.7% in 2024 (Tröpgen et al., IEEE Cluster Workshops 2024). One 2024 result we checked by hand, an HPE ProLiant DL365 Gen11, draws 144 W idle against 890 W at full load (16%).

**Model.** Capacity 1 + h, power per unit of capacity 1 at full load. If the spare servers stay powered, P_t = p0(1 + h) + (1 − p0)W_t, where W_t is the work served. Moving work moves only the dynamic part, and the spare capacity draws p0·h in every hour whether or not it is used. In battery terms: the virtual battery has a standby load, like a real battery's own cooling and electronics.

**Proposition (idle-power wall).** Building h of always-on capacity for shifting changes emissions by (1 − p0)S(h) − p0·h·c̄, so it cuts carbon iff p0 < p0*(h) = v/(v + c̄), with v = S(h)/h the average carbon value of a unit of headroom. For a sinusoidal day with one-day planning, v(0+) = A exactly (sinc′(π) = −1/π), for every φ. For any horizon, p0* ≤ 1 − c̄/max c. The same inequality decides whether, for spare capacity that already exists, powering it down (saving p0·h·c̄) beats shifting into it with the servers on (saving (1 − p0)S(h)).

**Finding 28 (F33).** 123 zones × 2020-2022, φ = 0.5, 24 h slack, exact LP:

| Build h (always on) | +1% | +5% | +10% | +20% | **+42% (Google-real)** | +100% |
|---|---|---|---|---|---|---|
| median break-even idle share p0* (2022) | 26.7% | 19.3% | 16.8% | 13.4% | **10.0%** | 5.8% |
| zones where the build raises emissions at p0 = 25.7% | 47% | 69% | 83% | 91% | **97.6%** | 100% |
| zones where the build raises emissions at p0 = 15.7% | 24% | 37% | 47% | 60% | 85% | 97% |

- At the 2024 SPECpower mean (25.7%), always-on +42% built for shifting raises emissions in 97.6-98.4% of zones in 2020-2022, by a median 6.6-7.2% of facility emissions. At the 2017 best year (15.7%) it raises them in 85-90%.
- Capacity that already exists (+42%, p0 = 25.7%, 2022): powering the spare down saves 9.7% (the same in every zone: p0h/(1 + p0h)), shifting into it with servers on saves a median 3.1%, and doing both saves 14.0%. Sleep beats shift in 97.6% of zones.
- 53 US balancing authorities (EIA-930 2022): on the marginal signal p0*(+42%) is a median 13.9% and the build raises emissions in 79% of BAs at 25.7% (55% at 15.7%); on the average signal in 100%.
- The zones where always-on capacity still pays at +42% have huge relative swings: South Australia, Southern Norway (NO-NO2), Ontario.

![Idle-power wall](../figures/idle_wall.png)

**Second, independent derivation.** A direct hourly simulation of P_t from the LP's served profile gives the same 97.6% and the same median 3.14% to machine precision. The daily water-filling law, which needs no optimiser, gives 100%: it is conservative because it cannot plan across days. On a pure sine the LP's dual at a 0.1% build equals A within 2% (tested), and the LP's p0* never exceeds the bound 1 − c̄/max c in any of the 369 zone-years.

*Why it matters.* The field asks *when* flexible work should run. On real servers the first-order question is whether the capacity it would run on is *switched off* the rest of the time. Spare capacity kept warm for clean hours costs more carbon in idle power than shifting into it saves, almost everywhere. So shifting and power management are complements, not substitutes: shifting pays only on capacity that sleeps when it is not absorbing work, and then it adds its full value S(h), 1/(1 − p0) more than with servers on. This also changes F12's reading: Google's +42% spare is worth 9.7% of emissions if powered down, three times what shifting into it is worth with the servers on. *Prior work:* Barroso & Hölzle (2007) made energy proportionality the goal; Bashir et al. (SoCC'24) count the *embodied* carbon of idle servers in carbon-aware scheduling metrics. New here: the operational standby cost of capacity used for shifting, its break-even law, and its size across 123 grids. *Limitations:* sleep is idealised (fleet level, no wake-up latency or energy); spare kept for failover (F9) cannot sleep; idle shares are x86 CPU servers (GPU servers differ); one φ and slack. Outputs: `results/idle_{zones,bas,summary}.csv`, `scripts/idle_experiments.py`.

## 5m. The price of a shifted tonne: shifting is a by-product, never a reason to build

Every earlier finding counted carbon-aware shifting in grams: per kWh, per kW of headroom (F7), per kg of embodied carbon (F8, F16), per kWh of battery (F23). An abatement option is judged in **money per tonne** against the social cost of carbon (SCC; US EPA 2023: $190/t at a 2% discount rate, $120-340 over 2.5-1.5%). Shifting needs capacity, so its abatement cost is the cost of that capacity divided by the tonnes it moves.

**Law.** A kW of headroom with carbon value v = S(h)/h (g per kW-hour, from the capped LP) saves t = 8.76·10⁻³·v tonnes a year; at annualised cost κ ($/kW-yr) its abatement cost is MAC = κ / (8.76·10⁻³·v). **Horizon-free floor:** with d_t = served − arrivals, Σd_t = 0 and d_t ≤ h, so S = (1/L)Σ(c_max − c_t)d_t ≤ h(c_max − c̄), i.e. v ≤ c_max − c̄ for any slack, any φ and any schedule. Headroom passes an SCC test only where the grid's yearly peak sits at least κ/(8.76·10⁻³·SCC) g/kWh above its mean: **607 g/kWh** for data-centre power capacity at central cost, and **2,300 g/kWh for GPU capacity even at the cheapest cost, a 3% discount rate and SCC $340**. No grid has a swing like that.

**Costs** (`src/carbonshift/abatement.py`; secondary coverage of the reports, accessed 2026-11-26): data-centre power capacity $6.7 / 10.7 / 15.2 k per kW (KPMG Spain; CBRE North America 2025; Turner & Townsend Tokyo), 20 years; GPU capacity = a DGX H100 ($300-400k reseller prices, 10.2 kW) over 5 years plus the facility power it needs; a 4 h battery $110 / 220 / 400 per kWh (BNEF 2025 survey, global 4 h and US turnkey; an assumed installed cost), 15 years. Central κ at 7%: facility $1,010/kW-yr, GPU capacity $9,379/kW-yr, battery $24/kWh-yr.

**Finding 29 (F34).** 123 zones × 2020-2022 (Electricity Maps average signal) and 53 US balancing authorities (EIA-930 2022, average and marginal), φ = 0.5, 24 h slack, exact LP:

| Abatement cost, $/t (central cost, 7%) | first 1% of headroom | Google-real +42% build | share of zones under SCC $190 |
|---|---|---|---|
| facility power, 123 zones (2022) | 1,015 | **3,558** | 0% (both builds) |
| facility power, 53 BAs, marginal signal | 694 | 1,963 | 0% |
| GPU capacity, 123 zones (2022) | 9,423 | 33,043 | 0% |
| 4 h battery (for comparison), 123 zones / 53 BAs marginal | 1,455 / 384 | | 0% / 26% |

- **Stable across years**: the +42% facility median is $4,189 / $3,810 / $3,558 per tonne in 2020 / 2021 / 2022; first-kW medians $1,134 / $1,129 / $1,015.
- **Break-even capex**: at SCC $190 a +42% build is worth a median **$571 per kW** (2022; $470 for BAs on the average signal, $1,036 on the marginal signal), i.e. **4-9% of what data-centre capacity costs** ($6.7-15.2k/kW). Even the first 1% is worth only $2,003/kW (19% of central).
- **Sensitivity** (3 cost levels × 3 discount rates × 3 SCC values × 5 data sets = 135 cases): a +42% facility build passes the SCC test in **no zone in 134 of the 135 cases**; the exception is 9% of BAs on the marginal signal with the cheapest capacity, a 3% rate and SCC $340. GPU capacity passes in **no zone in any case**, even for its first kW, and its horizon-free floor is at least $2,099/t in every zone (2022; $1,148 on marginal BAs).
- **Electricity bills do not rescue it**: a +42% build would have to earn a median **$209 per moved MWh** (net of SCC-valued carbon) to pay for itself; each kW of headroom moves only 4.6 MWh a year. No price data are in the repository, so this is a requirement, not an estimate.
- **Batteries vs headroom**: on the average signal headroom is the cheaper tonne in 71-79% of zones (first kW), but on the marginal signal a grid battery is the cheaper tonne in **83% of BAs**, reversing F23's carbon-only ranking once money is counted.

![Abatement cost of carbon-aware shifting](../figures/abatement_mac.png)

**Second, independent derivations.** (1) The value v(h) was recomputed with a separately written LP (cumulative constraints over the served profile, generic HiGHS call): identical to 3 decimals on five zones (DE, US-CAL-CISO, GB, AU-SA; h = 0.01 and 0.42). (2) Three estimates of the first kW's tonnes agree in order: the primal average (median 0.995 t/kW-yr), the LP dual for the *next* kW (0.703 t) and the one-day closed form D (0.403 t, conservative because it cannot plan across days); the primal never exceeds the floor c_max − c̄ in any zone-year (max ratio 1.00). (3) By hand: κ = 10,700 × CRF(7%, 20) = 10,700 × 0.0944 = $1,010/kW-yr; 1,010 / 0.995 t = $1,015/t, as reported.

*Why it matters.* The carbon-aware computing literature sells shifting as free, and F8 found that electrical headroom repays its *embodied carbon* in under a year. Both are true and both mislead: priced in money, capacity built for shifting is one of the most expensive ways to abate carbon in the economy, 5-22× the US SCC for facility power and 50-200× for GPUs, in every grid and every year. The only capacity on which shifting is cheap is capacity that exists for another reason (growth, redundancy: F9) and whose cost is sunk, and F33 adds that it must sleep when idle. Shifting is a by-product of capacity, never a reason to build it. *Prior work:* Carbon Explorer (Acun et al., ASPLOS'23) trades extra servers against operational carbon in *carbon* units; Bashir et al. (SoCC'24) argue that embodied carbon of owned servers is sunk; Lindberg et al. (e-Energy'21) report cost changes of geographical shifting. We found no dollar-per-tonne analysis of carbon-aware shifting. *Limitations:* capex figures come from trade-press summaries of industry reports; one φ and slack; electricity-price savings bounded by a requirement, not measured; the SCC is a US federal estimate whose federal use was withdrawn in 2025 (Executive Order 14154); EU ETS prices (about €70-80/t) are lower still, which strengthens the result.

## 5n. Who produced the saving? Euler splits it between flexibility and capacity

Carbon-aware tools credit a saving to the *workload*: a job "saved" its grams by waiting. The virtual battery (F22) has two inputs, though: the users' flexible work φ (its energy) and the operator's headroom h (its charge power). Who produced the saving?

**Law.** The capped saving S(φ, h) is concave and homogeneous of degree one (F21), so Euler's theorem (Wicksteed-Flux product exhaustion, 1894) splits it exactly into marginal products, **S = φ·∂S/∂φ + h·∂S/∂h**, for every supergradient (so also for LP duals at a degenerate basis), and this split is the Aumann-Shapley value of the two inputs. With capacity share σ_h = h·∂S/∂h / S: the counterfactual savings of all jobs (each job's flexibility removed in turn) sum to only (1 − σ_h)·S, so per-job claims at the average rate overstate them by 1/(1 − σ_h); flexibility and headroom are complements. For a sine day σ_h = (1 − q)(1 − πq·cot πq), q = φ/(φ + h): 1 when headroom is scarce, 0 in the uncapped world of the EuroSys'24 bounds.

**Finding 30 (F35).** 120 zones × 2020-2022, φ = 0.5, 24 h slack, exact LP (`src/carbonshift/attribution.py`, `scripts/attribution_experiments.py`):

| capacity share σ_h (median, 2022) | +20% headroom | Google-real +42% |
|---|---|---|
| exact LP, 120 zones (10-90%) | **0.55** (0.40-0.80) | **0.43** (0.30-0.76) |
| zones where capacity is the larger input | 77% | 33% |
| per-job overclaim 1/(1 − σ_h) | 2.2× | 1.7× |
| sine closed form / calendar-day water-filling | 0.80 / 0.73 | 0.56 / 0.59 |
| US BAs, average / marginal signal | 0.57 / 0.67 | 0.45 / 0.58 |
| slack 6 h / 168 h | 0.48 / 0.60 | 0.28 / 0.49 |

- **Stable across years**: 0.55 / 0.56 / 0.55 (+20%) and 0.42 / 0.42 / 0.43 (+42%) in 2020 / 2021 / 2022.
- **The grid's clock, not its swing, sets the split.** σ_h rank-correlates with the share of hourly variance in the average daily shape at **0.82-0.85** (2022; 0.73-0.79 in 2020-21), and with the daily standard deviation (the F15 statistic) at only 0.35-0.40. Top-quartile clock-like zones: 0.73-0.79; bottom quartile: 0.37-0.48. On clock-like grids (Korea, India, Israel, Kansai) the battery is power-limited and capacity produces 90-100%: in Korea at +20% a tenant's flexibility is worth nothing at the margin. On weather-driven grids (Nordic hydro, Tasmania, Pacific Northwest) it is energy-limited and flexibility produces 75-95%.
- **The closed form overstates capacity's share** because the LP stores work across days; multi-day weather variation is what makes flexible *energy* valuable.
- **Hypothesis outcome: mixed.** Capacity is the majority input at +20% (held) but not at the Google-real +42% (failed).

![Capacity share of the shifting saving](../figures/attribution_shares.png)

**Second, independent derivations.** (1) Analytic order-statistic marginals equal central finite differences (tests). (2) Sine closed form, water-filling and LP agree within 0.015 (tests). (3) LP cap duals vs finite differences in h: median relative gap 0.08%; Euler residual at most 0.44% of S in every 24 h zone-year. (4) Discrete tenants on DE, CAISO, GB, KR, SE-SE4: removing each of 10 equal tenants' flexibility, and each tenth of the headroom, in turn gives tenant sums 0.00-0.81·S and headroom sums 0.21-1.00·S, totals 1.00-1.04·S (finite steps of a concave function over-count slightly), matching σ_h zone by zone.

*Why it matters.* A job's "saved by waiting" is half someone else's: the operator's idle capacity, the same input whose standby load (F33) and price (F34) bound the theory. Carbon dashboards, SDKs and per-job reports that credit the whole saving to the job overstate its counterfactual about 2×, more on solar/clock-like grids; incentive schemes that pay users for declaring flexibility pay for the abundant input there. *Prior work:* Shapley attribution of cloud *emissions* among workloads (Fair-CO2, ISCA'25; Han et al., HotCarbon'24); dependence of reported savings on the accounting method (The Green Mirage, e-Energy'24). We found no attribution of a shifting *saving* between the inputs that jointly produce it. *Limitations:* fluid work; one φ; the job-level counterfactual assumes the job would still run (inflexibly) inside the same cap; slack-6 h Euler residuals reach 11% in one zone (a finite difference across a kink of the piecewise-linear LP).

## 5o. Which signal? The correlation law

Every carbon-aware number, including every number above, is measured on one carbon signal and reported on the same one. But the signal is a methodology, not a measurement: for the same US grid-hour, a **production-based** average (the balancing authority's own generation mix, built here from EIA-930) and a **consumption-based, flow-traced** average (Electricity Maps, the EuroSys'24 data) are both defensible, and the marginal signal is a third.

**Law.** Within a day the saving of a schedule x is S_c(x) = -T⁻¹ Σ δc_t (x_t - φ), the covariance of the signal's within-day deviations with the flexible draw (F25). If the deviations of signal B regress linearly on A, E[δB | A] = β δA with β = ρ σ_B/σ_A, then the schedule optimised on A saves **E S_B(x^A) = β S_A(x^A)** under B (the optimiser's curse, Smith & Winkler 2006, in regression form), and when the two standardised shapes have the same distribution it keeps **ρ of B's optimum**. ρ, the correlation of the two signals' daily shapes, needs no optimiser.

**Evidence** (44 US BAs with a daily shape on both signals, 2022, φ = 0.5, 24 h slack; `scripts/provenance_experiments.py`):

| | +20% | +42% | uncapped |
|---|---|---|---|
| median ρ (within-day shapes) | 0.90 | 0.90 | 0.90 |
| schedule on EM, share of EIA optimum kept | 0.91 | 0.90 | 0.89 |
| schedule on EIA, share of EM optimum kept | 0.87 | 0.90 | 0.90 |
| BAs where either keeps < 1/2 | 4 | 4 | 2 |
| reported saving EM ÷ EIA, median (10-90%) | 1.10 (0.78-2.0) | 1.10 (0.84-1.8) | 1.14 (0.87-1.8) |
| BAs with reported saving off by > 1.5x | 11 | 11 | 11 |

- **Agree on when, disagree on how much.** The schedule transfers (sliding-window LP: 0.90 kept); the magnitude does not (PSEI 0.41x, SPA 3.3x). In four hydro BAs (CHPD, DOPD, GCPD, TPWR) the production signal is constant, so shifting saves nothing, while the flow-traced signal credits it with 2.5-10.5%.
- **One law for every signal pair.** Over the three signals (EM average, EIA average, EIA marginal), both directions, 264 pairs at +20%: **kept = 1.01 ρ + 0.002, R² = 0.93**. Average vs marginal (F17) is the ρ ≈ 0 case: a schedule on one keeps about nothing of the other's optimum.
- **Rankings.** Across BAs the two averages rank level at Spearman 0.87, swing at 0.77, and the saving at 0.74, so methodology matters more for *where shifting pays* than for *which grid is dirty*.

**Why it matters.** The quantity the scheduler acts on (the ranking of hours) is robust to methodology; the quantity sustainability reports publish (grams saved) is not, and its error (a quarter of BAs off by 1.5x) exceeds the cost of realistic forecast error (F11, 0.8-2.9% of emissions). A carbon-aware result should be reported with ρ to a second signal. This is a different gap from The Green Mirage's location- vs market-based one (Maji et al., e-Energy'24): it sits inside the location-based family. Caveats: US only, 2022; both averages use lifecycle factors, so the measured gap is flow tracing and data processing, not the emission-factor choice.

## 5p. The price of patience: who bears the delay

Every carbon-aware result reports the slack users grant. None reports the delay the optimal schedule actually imposes on them, or what the last hours of it buy. Users are the one party whose cost was not yet counted (F28: other consumers; F31: future emitters; F35: the operator's capacity).

**Two identities** (`src/carbonshift/patience.py`). Let B_t be the virtual battery's charge (F22): flexible work that has arrived but not been served by the end of hour t.
- *Little's law.* Under any service order, total waiting is Σ_t B_t job-hours, so the mean delay is **D = Σ B_t / Σ a_t**. The users' delay *is* the battery's mean state of charge divided by φ. It depends on the power schedule alone, not on the queue discipline.
- *Abel summation.* With B = 0 at both ends, the saving is **S = T⁻¹ Σ_t B_t (c_t − c_{t+1})**. Each job-hour of waiting earns the signal's hourly drop, the way inventory earns a price change, so S ≤ T⁻¹ Σ_t B_t (c_t − c_{t+1})⁺.
- *A waiting cost is a tilted signal.* Adding w·Σ B_t to the objective is the same as scheduling on c_t + w·t: impatience is a grid that gets dirtier by w every hour. Work waits only while the grid falls faster than w.
- *Sine day.* D = 12(1 − q) h and S/(φD) = A sinc(πq)/(12(1 − q)), which lies between A/12 (both limits) and A/3π (q = ½).

**Evidence** (exact LP with least-delay tie-break, 123 zones × 2020-22, φ = 0.5, 24 h slack; `scripts/patience_experiments.py`):

| | +20% | +42% | uncapped |
|---|---|---|---|
| mean delay, median (h) | 11.8 | 11.8 | 12.0 |
| price of patience, g/kWh per job-hour | 1.6 | 2.3 | 4.0 |
| price / daily swing A | 0.034 | 0.048 | 0.085 |
| saving kept at half the delay | 0.93 | 0.92 | 0.85 |
| share of delay needed for 90% of the saving | 0.42 | 0.44 | 0.58 |
| w = 1 g/kWh/h: saving kept / delay kept | 0.87 / 0.27 | 0.92 / 0.40 | 0.97 / 0.74 |

- **The half-slack law.** Whatever the cap, optimal schedules make work wait a median **half the slack**: 1.5, 3.0, 5.9 and 11.8 h at 3, 6, 12 and 24 h slack (+42%), and 67-90 h at 168 h (10 zones). That is twice the sine law's 5.5 h. The law is exact for an exchangeable signal, where the window's minimum is uniformly placed: a shuffled signal gives 12.0 h. The cap does not shorten the wait. Once the clock-like part of the signal has been harvested, the schedule keeps holding work to chase hour-to-hour noise.
- **The second half of the wait buys 7-8%.** Half the delay keeps 92% of the saving (10th percentile 0.87; 0.92-0.93 in each of 2020, 2021 and 2022). An ε-constraint LP (minimum carbon subject to mean delay ≤ D/2), an independent route, gives 93%.
- **Price delay, don't cap it.** At equal mean delay, a waiting cost beats a hard deadline **in 120 of 120 zones**: deadlines of 3, 6 and 12 h keep 45, 70 and 88% of the 24 h optimum, and the priced schedule with the same mean delay keeps 61, 80 and 94%. A deadline forbids the long, steep waits that pay and allows the flat ones that do not; a price does the reverse.
- **What sets the price.** Across zones it tracks the daily swing A (Spearman 0.97) better than the mean hourly descent (0.95) or the std (0.89). On real grids it is about half the sine law's value, again because half the wait is spent on noise.
- **US BAs.** On the average signal: 11.7 h, 2.1 g/kWh/h, and half the delay keeps 94%. On the marginal signal (season × hour MEF bins): 5.9 h. There, the solver's default optimum imposes 36% more delay than needed at identical carbon, because piecewise-constant MEFs create ties. On the zones the tie-break is worth only 0.3%.

**Checks.** Little's law equals explicit FIFO cohort tracking, and the Abel sum equals the LP saving, with zero gap in all 1,368 cases. The ε-constraint frontier agrees with the weighted-sum frontier. The sine closed forms and the tilted-signal equivalence are unit-tested (`tests/test_patience.py`). Caveats: fluid work, one slack and one flexible share. Delay is valued in grams, not dollars: 2.3 g per kWh-job-hour is about $0.0004 per kW-hour of waiting at $190/t.

**Why it matters.** Slack is what users offer; delay is what they pay, and optimal schedulers spend half the slack whatever the facility allows. The last half of that wait is nearly worthless. Carbon-aware schedulers should carry an explicit waiting price (a tilt of the signal) instead of, or alongside, a deadline. Sustainability reports should state the mean delay next to the grams.

![Carbon-delay frontier and price of patience](../figures/patience_frontier.png)

## 5q. The signal is an ordering: how many bits does a scheduler need?

Carbon signals are sold, forecast and disputed in grams (F36), and forecasts are scored by MAPE. The decision needs much less, and something different.

**Theorem (ordinal invariance).** For any slack, cap and arrivals, the schedules that serve all work on time form the base polytope of a polymatroid (max-flow rank of a bipartite transportation network). Edmonds' greedy, visiting hours in increasing carbon, is optimal, so every strictly increasing transform of the signal gives the same schedule. Quantising a monotone code into 2^b bands only creates ties: capped, a tie at the boundary band costs (φ+h) g m²/12 per day (m hours per band, slope g), so loss falls as **4^-b**; uncapped, the decision is the single cleanest hour, an extreme, so loss falls only as **2^-b**.

**Evidence** (120 zones with a varying signal, 2022, φ = 0.5, 24 h rolling slack, random tie-break, scored on the true signal; `scripts/ordinal_experiments.py`). Share of the optimum kept, median zone:

| code | bits | +20% | +42% | uncapped |
|---|---|---|---|---|
| log c, c³, rank(c) | exact | 1.000 | 1.000 | 1.000 |
| fixed gram bands | 1 / 3 / 5 | 0.54 / 0.93 / 0.99 | 0.52 / 0.94 / 0.99 | 0.42 / 0.85 / 0.97 |
| 30-day percentile | 1 / 3 / 5 | 0.58 / 0.94 / 0.99 | 0.58 / 0.95 / 0.99 | 0.47 / 0.85 / 0.96 |
| ±24 h percentile | 1 / 3 / 5 | 0.56 / 0.85 / 0.86 | 0.82 / 0.91 / 0.92 | 0.53 / 0.90 / 0.96 |
| rank within the day | 1 / 3 / exact | 0.51 / 0.75 / 0.76 | 0.76 / 0.82 / 0.83 | 0.47 / 0.84 / 0.91 |
| gram forecast, 10% iid error | full | 0.81 | 0.81 | 0.75 |

- **Day-relative codes plateau.** The within-day rank keeps 83% at +42% (76% at +20%, worst FI 62%) however fine it is. Its ceiling equals the daily-block optimum over the rolling optimum, computed independently from order statistics (median gap 0.002): a code re-scaled each day erases exactly the work that should move from a calm day to a windy one.
- **But at one bit they win** (76-82% vs 52% for one fixed threshold, which leaves whole days on one side). The families cross between two and three bits.
- **Order beats grams.** Two bits of exact order keep as much as a full-precision gram forecast with 10% hourly error; three fixed bands beat that forecast in 84% of zones.
- Stable: 2020 and 2021 agree to two decimals. Closed-form day-rank loss vs Monte Carlo tie-breaks: max gap 0.004.

**Why it matters.** A public control signal can be a few bits per hour (one bit relative to the day; three or more fixed in grams, never re-scaled daily); forecasts should be scored on order across the slack window (LiteCast, arXiv:2511.06187, made the empirical case for ranking); and the contested quantity, the grams, is needed only for the claim, so decision and report can use different signals without loss.

![bits](../figures/ordinal_bits.png)

## 5r. Forecast quality is not forecast value: most forecast error is in the level

Carbon forecasters are ranked by MAPE. A scheduler with a day of slack never uses the forecast's level.

**Decomposition (exact).** Split a day-ahead error e_t = f_t - c_t into the day's level error ē_d and the shape error e_t - ē_d. They are orthogonal within each day, so MSE = mean(ē_d²) + mean((e_t - ē_d)²). By ordinal invariance (F38) a per-day constant cannot change a within-day decision, so the level part costs nothing; by the correlation law (F36, forecast as signal A, truth as B) the share kept is ≈ ρ, the correlation of within-day shapes. This is Murphy's (1993) *quality vs value* distinction made exact.

**Evidence** (120 zones, six day-ahead forecasters issued at 00:00 UTC from past data only, trained on 2020, scored on 2021-22, φ = 0.5, daily blocks; `scripts/forecast_value_experiments.py`). Medians:

| forecaster | MAPE | level share of MSE | ρ | kept, +42% | kept, uncapped |
|---|---|---|---|---|---|
| yesterday (persist24) | 9.1% | 0.48 | 0.59 | 0.61 | 0.59 |
| last week (persist168) | 13.3% | 0.70 | 0.56 | 0.58 | 0.55 |
| 28-day hour-of-day mean (a clock) | 12.2% | 0.74 | 0.70 | **0.73** | 0.70 |
| least squares on the above (MSE-trained) | **8.5%** | 0.52 | 0.67 | 0.71 | 0.68 |
| same inputs fitted to within-day deviations | 8.5% | 0.60 | 0.71 | 0.72 | 0.70 |
| that shape forecast with level 0 | **100%** | 0.99 | 0.71 | 0.72 | 0.70 |

- **48-74% of squared error is level error**, which never changes a schedule.
- **The clock beats the fitted model**: worse MAPE in 98% of zones, more value in 67%. The lowest-MAPE forecaster is the most valuable in only 29% of zones.
- **A 100%-MAPE forecast keeps exactly what its 8.5%-MAPE twin keeps** (level invariance, exact to machine precision).
- **The value law**: kept = 0.93 ρ + 0.08 (R² 0.95, Spearman 0.98); Spearman with MAPE -0.56, with RMSE -0.32.
- Second split (train 2021, score 2022): every median within 0.03. Independent check with the rolling 24 h-slack LP on 24 zones: clock 0.60 ≈ least squares 0.61 > yesterday 0.49 > last week 0.41; but there the level-free forecast (0.59) beats the levelled one (0.55), because work crosses midnight and the level jump between consecutive forecasts matters: level invariance is a within-window property.

**Why it matters.** Most of what forecast papers improve when they lower MAPE is the level, which the scheduler never uses. Forecasts for carbon-aware scheduling should be trained on and scored by shape (ρ, or a within-slack concordance as LiteCast proposes), and a free hour-of-day clock is the baseline to beat. Prior work: LiteCast (arXiv:2511.06187) argues for ranking over MAPE; a Nordic zone study (arXiv:2608.29717) reports a concordance index; decision-focused forecasting for data centres (PES GM 2026). New here: the exact level/shape split of real forecasters' error, exact level invariance, and the closed-form value law kept ≈ ρ across 120 zones.

![forecast value](../figures/forecast_value.png)

## 5s. The counterfactual battery: where storage is built for profit, shifting replaces batteries more than it cuts carbon

F32 held the grid's storage fleet fixed. In the long run storage is built while the next unit pays, so a data-centre fleet that starts shifting (a virtual battery, F22) causes less real storage to be built. The right counterfactual for its saving is a grid that built the storage it makes unnecessary.

**Identity.** Let free entry build storage until its last MWh displaces N* MWh of fossil output a year, i.e. minimise W(K) = gas(K) + N*·K, at K*_f (flat fleet) and K*_s (shifted fleet). With SR = gas_f(K*_f) - gas_s(K*_f) (storage fixed, F32) and LR = gas_f(K*_f) - gas_s(K*_s):

    LR = [W_f(K*_f) - W_s(K*_s)] - N*·ΔK  >=  SR - N*·ΔK,   ΔK = K*_f - K*_s,

with equality to first order (envelope theorem). A perfect substitute (gas_s(K) = gas_f(K + B)) has LR = 0 exactly: its whole value is storage nobody builds.

**Finding 35 (F40).** CAISO 2021-24, F24/F32 model, fleets 0.1 and 1 GW (φ = 0.5, cap 1/0.70, 24 h slack), 4 h storage, N* ∈ {10, 20, 40, 60} cycles/yr (free-entry builds of 0.5-36 GWh), exact daily LPs on a 50-250 MWh grid of K (`scripts/crowding_experiments.py`). Medians over years and N* (corner cases with no storage built, 2, or at the grid top, 6, excluded):

| | 0.1 GW fleet | 1 GW fleet |
|---|---|---|
| LR / SR, η = 0.85 | **0.63** (0.41-0.78) | **0.51** (0.39-0.75) |
| storage not built per MW of fleet | 4.5 MWh | 3.0 MWh |
| N*ΔK / SR (crowding share) | 0.38 | 0.60 |
| (LR + embodied carbon of storage not built) / SR | 0.75 | 0.72 |
| LR / SR, lossless storage (η = 1) | 0.34 | 0.38 |
| LR / SR, independent greedy model (no LP) | 0.52 | 0.44 |

- **About half of the short-run saving survives** once storage investment responds; the rest becomes batteries not built.
- **The crowd-out re-derives F23's exchange rate** (4.3 kWh of 4 h storage per kW of mean load) from the investment side: 3.0-4.5 MWh per MW.
- **The embodied carbon of the avoided batteries** (LFP 54-69 kg/kWh over 15 years) closes only part of the gap.
- **Lossless storage leaves less**: 34-38%, negative in 3 of 30 cases. The residual is the virtual battery's poor fit to a 4 h battery's shape (charge power capped at h, 24 h horizon), not only its lack of losses.
- Checks: identity gap never negative (median 3.6% of SR); greedy vs LP Spearman 0.61-0.78; unit tests for the perfect-substitute corollary and the identity.

**Why it matters.** Carbon-aware computing reports savings against a grid that does not react. On a grid where storage is built for profit the honest long-run claim is about half of the short-run one, plus a line item for storage avoided. Where storage is procured by mandate (fixed GW targets) there is no crowding and F32 applies instead, so the reporting rule depends on how the grid buys its batteries. *Prior work:* Knittel, Senga & Wang (NBER w34065, 2025; GenX) find data-centre flexibility crowds out battery investment; long-run marginal emission rates (Gagnon & Cole, iScience 2022). New here: the crowding identity for carbon-aware computing, its perfect-substitute corollary and the long-run/short-run ratio measured on a real grid. *Limitations:* one value stream (fossil displacement at a constant gas margin); N* swept, not estimated from prices; solar fixed per year; 4 h daily-cycling storage. Outputs: `results/crowding_*.csv`.

![crowding](../figures/crowding.png)

## 5t. Coarse public signals tame the herd: two bits beat a precise signal at fleet scale

F24 showed that an uncapped fleet of independent carbon-aware schedulers following one precise public signal piles into the same hour and raises emissions once it is large. F38 showed that a few bits of fixed gram bands keep almost all of one scheduler's saving. Joining them: publish a b-bit code and let each facility break ties inside a band with its own random key (a hash of its id).

**Mean-field identity (exact).** With independent tie-break keys, arrival s is served uniformly over the lowest-level hours M_s of its window, so the uncapped fleet's expected flexible draw is E[y_t] = Σ_{s: t∈M_s} a_s / |M_s|. A precise signal has |M_s| = 1 and puts a whole window's work in one hour; a coarse code spreads it, so **coarseness is a soft power cap** (peak ≤ φ(slack+1)/min_s|M_s|) that needs no coordination.

**Finding 36 (F41).** CAISO 2021-24, F24 model (curtailed energy free, gas margin 490 g/kWh, φ = 0.5, 24 h slack, uncapped), fleets 10 MW to 8 GW, codes on the CAISO average signal (`scripts/herding_experiments.py`). Share of the coordinated LP's saving, fleets ≥ 0.5 GW (32 year × fleet cases):

| public signal | median | worst | cases raising emissions |
|---|---|---|---|
| precise average signal | **-44%** | -1,896% | 20 / 32 |
| 1 bit, random tie-break | 34% | 16% | 0 |
| **2 bits, random tie-break** | **70%** | **60%** | **0** |
| 3 bits, random tie-break | 62% | -203% | 3 |
| 4 bits, random tie-break | 43% | -953% | 6 |
| 2 bits, common (earliest) tie-break | -0.4% | -19% | 10 |
| 1-bit 'curtailed now' flag, random | 52% | 37% | 0 |

- **Two bits is the robust precision.** It is the max-min code over 0.1-8 GW in every year (worst case 58%, vs 16% for 1 bit and below zero for 3 or more), and the best code in 11 of 12 year × fleet cells checked.
- **Randomisation is the active ingredient.** The same 2-bit code with a common tie-break herds again.
- **It costs almost nothing where it is not needed.** At 10 MW (no herding) the code still beats the precise proxy (0.88-0.90 vs 0.64-0.83 of optimum); under a +20% cap it keeps 98.7% vs 98.9%.
- **Peak draw**: p99 hourly draw at 1 GW falls from 13.0× to 3.6× mean load.
- **Checks**: sampled fleets of 200 facilities match the mean field within 2.7% of the saving (error falls as 1/√N). Sensitivity with EIA-930 hourly marginal rates (2022): median 18% vs 5%, smaller because the average-signal code does not see marginal-rate variation, but the ordering holds.

**Why it matters.** Carbon-intensity APIs compete on precision, and schedulers break ties deterministically. At fleet scale both are wrong: the precision that helps one scheduler is what synchronises a fleet. A public signal should be coarse (four bands) and consumers should randomise within a band. That is one design rule for signal providers that needs no coordination and no power cap. Prior work: herding under common price signals in demand response (Gottwalt et al. 2011; Sioshansi 2012; Kaspar et al. 2022) and randomised group rates; 'stampede' effects noted for carbon-aware shifting (UMass, toc26). New here: quantised carbon codes with random tie-breaks, the exact mean-field identity, and a finite max-min precision.

![herding](../figures/herding.png)

## 5u. Deadlines are clocks, not durations: the phase law

Every shifting study here and in the literature gives each job a *relative* slack: finish within 24 h of arrival. Real batch deadlines are *anchored* to the clock: "ready by 8 am", "done by end of day". Under an anchored deadline at local hour D, work arriving t hours after D must be done by the next D. Mean slack is 12 h whatever D is and the longest window is 24 h, so D changes *only the phase* (`src/carbonshift/phase.py`).

**Theory.** One block (D to D) is a polymatroid (nested prefix constraints plus a box), so filling hours in order of increasing carbon is exact (checked against an independent per-arrival transport LP to 1e-9). Uncapped, the saving per flexible kWh is the mean gap between the carbon curve and its *suffix minimum* taken from the deadline backwards. For a day that is clean for w consecutive hours starting a hours after the deadline, the **reach law** gives the share of the rolling-24 h saving kept: **a / (24 - w)**, the share of the dirty hours that come *before* the clean window. A deadline at the end of the clean window keeps everything. A deadline at its start keeps nothing.

**Finding 37 (F42).** 47 cloud-hosting hub zones, 2020-22, φ = 0.5, flat arrivals, solar time from hub longitude (`scripts/phase_experiments.py`). Share of the rolling-24 h optimum kept (median over zones, range over years):

| | best phase | worst phase | 8 am | rolling 12 h (same mean slack) |
|---|---|---|---|---|
| uncapped | 88-90% | 31-33% | 53-56% | 73% |
| +50% headroom | 75-79% | 28-29% | 33-38% | 87-88% |
| +20% headroom | 68-72% | 27% | **30-33%** | 88-90% |

- **Phase is worth as much as length.** Uncapped, the best phase beats a rolling 12 h slack in 91-93% of zones and the worst falls far below it. The best/worst ratio is a median 2.4-2.8x and up to 10x (Israel). CAISO 2022: a 6 am deadline keeps 18%, 8 am 53%, 2 pm 97%.
- **The business deadline is near the worst.** The worst phase is 5-9 h local in 25-30 of 44 zones. Under +20% headroom the 8 am deadline is in the bottom quarter of the 24 phases in 62-70% of zones and is **beaten by a rolling 6 h slack in every zone**.
- **Where the clean hours are sets the best clock.** The best phase is 11-17 h in 23-28 zones (solar grids: the deadline falls just after the midday trough) and 0-5 h in 10-12 (ERCOT, MISO, PJM, Ireland, Finland, NZ, Ontario: clean nights). Under a cap the best phase moves 3-6 h later (CAISO 14 h -> 18 h) because the backlog needs time to drain at the capped rate after the trough.
- **A cap makes anchoring itself costly.** With a common deadline every user's virtual battery (F22) must be empty at the same instant, so the clean hours must absorb a whole day's work at once. With +20% headroom even the best phase keeps 68-72%, against 88-90% for a rolling slack of the same mean.
- **The average day is enough.** The zone's mean daily profile predicts the phase curve (R² 0.86-0.88), and choosing the deadline from it loses a median 0.6-1.1% (90th percentile 3.3-4.7%) against hindsight.
- **The clean phase costs waiting.** Uncapped, the best phase imposes a median 8.5 h mean wait against 3.4 h at the worst (Little's law, F37).
- **Workday arrivals** (all flexible work submitted 09-17, uncapped): best/worst ratio 3.7x.

**Why it matters.** Flexibility is reported in hours of slack. This finding says the hours are the wrong unit: the same "by tomorrow" deadline is worth 18% or 97% of the ideal in CAISO depending only on the clock hour it names. Moving a pipeline's deadline from 8 am to mid-afternoon costs no hardware, no forecast and no extra mean slack, and in solar grids it is worth more than doubling the slack. For SLA design this is the transport economist's point about bottlenecks (Vickrey 1969): *when* people want to arrive matters more than how long the trip is. **Limitations:** solar time, not civil time or DST; flat arrivals in the main table; average (Electricity Maps) signal only.

![phase](../figures/phase_clock.png)

## 5v. Accounting decides the herd: which signal will facilities choose?

F41's coarse code tames the herd if everyone uses it. But a facility can always compute the precise signal itself. Which signal will facilities choose, if each picks the one that minimises its own reported carbon?

**Theorem.** Let a share w_k of the fleet follow menu item k (precise signal, b-bit codes, a 'curtailed now' flag; each with random tie-breaks, mean-field profile X_k).
- *Location-based accounting* (charged the exogenous average signal): an item's cost does not depend on what others do, and the precise item minimises it. It is dominant, so the equilibrium is the herd.
- *Marginal (consequential) accounting* (charged p_t = m_t·1[L_t > C_t], the emissions its load actually causes): the game has potential Φ(w) = fleet emissions, because ∂Φ/∂w_k is proportional to item k's cost (Monderer & Shapley 1996; Sandholm 2001). Φ is convex, so every equilibrium is an emission-minimising mixture of the menu, one LP. With an unrestricted strategy space it is the coordinated optimum.

**Finding 38 (F43).** CAISO 2021-24, F41 model, fleets 0.1-4 GW, 24 year × fleet cases (`scripts/signal_game_experiments.py`). Share of the coordinated saving:

| regime | median, ≥0.5 GW | worst, ≥0.5 GW |
|---|---|---|
| location-based accounting (equilibrium: all precise) | **-38%** | -613% |
| everyone on the 2-bit code (F41, not an equilibrium) | 70% | 60% |
| **marginal accounting (equilibrium mix)** | **73%** | **64%** |

- The equilibrium mix is mostly coarse: 2- and 3-bit codes hold a median 85% of facilities, and precise at most 23%.
- F41's code is not self-enforcing: from an all-2-bit fleet, one facility gains a median 14 g per flexible kWh by switching to the precise signal (21 of 24 cases). Under marginal accounting the switchers then herd among themselves, which caps how many switch.
- Checks: LP exploitability ≤ 0.12% of cost; replicator dynamics from a uniform and a 94%-precise start reach the LP within 0.05 pp at ≤ 1 GW (within 9 pp at 4 GW after 20k steps).

**Why it matters.** The herd is not caused by too much precision. It is caused by charging facilities a cost that ignores the herd. Location-based (average) accounting, the GHG Protocol default and the basis of most carbon-aware tools, makes the precise signal dominant and the herd the equilibrium. Consequential (marginal) accounting makes each facility's choice an improvement step on the fleet's own emissions. This ties the fleet result to the incidence result (F28): the same accounting rule that moves emissions onto others also synchronises the herd.

![signal game](../figures/signal_game.png)

## 5w. Goodhart's law for the marginal signal: the fleet that follows a signal corrupts its estimate

Average signals are accounting identities. Marginal signals are *regression estimates* (Holland & Mansur 2008; Siler-Evans et al. 2012): in each season × hour bin, the hour-to-hour change in emissions is regressed on the change in a load variable. The slope is the margin only if load changes are uncorrelated with everything else that moves emissions. Carbon-aware load is designed to violate that: it moves *because* the grid's state changed. Once it is in the data, the provider's re-estimate stops being the margin (performative prediction; the Lucas critique; Goodhart's law).

**Identity (exact).** With bin intercepts, clean slope m_b, clean residual r, fleet shift F and its true emissions g (tildes: within-bin demeaned first differences):

m'_b − m_b = [Σ F̃ r + Σ (x̃ + F̃)(g̃ − m_b F̃)] / Σ (x̃ + F̃)²

The first term is endogeneity, the second a real change of the margin. A clock (schedule set by the bin alone) leaves m_b exactly unchanged.

**Finding 39 (F44).** CAISO 2021-24, emissions = 490 g × thermal + 428 g × imports. Truth: the clean net-load MEF (median 435 g/kWh, 356-565), so any change in the re-estimate is artefact. Fleets of 250 MW-4 GW (1-16% of load), φ = 0.5, +20%, 24 h (`scripts/performative_experiments.py`). Medians over years:

| signal the fleet follows | corr(signal change, residual), net-load / demand regression | MEF change, net-load regression | saving error vs truth |
|---|---|---|---|
| real-time average | 0.33 / 0.93 | 5-20 g/kWh | 0.07-0.51 pp (true saving −0.12 to +0.25%; wrong sign in 11/20) |
| real-time net load | 0.00 / 0.66 | 1-11 g | ≤ 0.17 pp |
| average, clock | 0 / 0 | ≤ 5 g | ≤ 0.10 pp |
| MEF, clock | 0 / 0 | ≤ 3.5 g | ≤ 0.19 pp |

- The textbook demand regression is already confounded by solar ramps before any fleet arrives (bins from −546 to 1,468 g/kWh). It credits renewable-following fleets with 1.5-7.8% savings where the truth is −1.2 to +0.4%, and a state-following fleet moves it by a further 14-120 g/kWh.
- Check: the identity equals brute-force least squares with bin dummies to 1e-12 g.

**Why it matters.** The field's answer to "average or marginal?" (F17, F28, F43 here) is "marginal". But the marginal signal is an estimate whose identifying assumption is the one thing carbon-aware load breaks. The common industry combination, following the real-time *average* signal and reporting with a *marginal* factor, is exactly the one whose saving cannot be verified afterwards. A clock (F39, F42) is both the cheaper forecast and the schedule an econometrician can still evaluate. Rule: MEF providers should publish the within-bin correlation of known flexible load with their residual (or exclude or instrument that load).

![Goodhart MEF](../figures/performative.png)

## 5x. A rate is a subsidy: optimising carbon per unit of work adds emissions

The field's standard software metric is a *rate*: the Green Software Foundation's Software Carbon Intensity, SCI = (E·I + M)/R (ISO/IEC 21031:2024), in grams per request, job or token, with embodied carbon M amortised over the functional unit R. Carbon-aware scheduling is promoted as a way to lower it. Environmental economics has a classic result about rate standards (Helfand 1991; Holland, Hughes & Knittel 2009, low-carbon fuel standards): an intensity standard taxes output dirtier than the standard and *subsidises output cleaner than it*. F45 carries that result into carbon-aware computing.

**Model.** Capacity 1 + h, base work 1 per hour (half of it flexible within the day, φ = 0.5), optional *filler* work that the operator may run or not (speculative training, pre-computation, low-priority batch), idle share p0 of full-load power (F33), sunk embodied carbon e per kW of capacity per hour. Emissions E = Σ c_t P_t + eKT with P_t = p0K + (1 − p0)L_t; work R = Σ L_t; SCI = E/R.

**Theorem (marginal = average; Dinkelbach 1967).** The SCI optimum runs every hour with (1 − p0)c_t < λ* at full capacity, where λ* is the SCI it then reports. For flat base load λ* solves T(p̄ − λ) + eKT = h Σ (λ − (1 − p0)c_t)⁺, a water level. Corollaries: (i) its emissions are never below the emission optimum's (equal only when shifting already fills the clean hours); (ii) induced filler always adds emissions on a varying grid; (iii) the implicit subsidy is λ* − (1 − p0)c_t per kWh; (iv) the optimum fills *every* hour, i.e. ignores the carbon signal, iff (1 − p0)·max c < c̄ + e.

**Finding 40 (F45).** 123 zones, 2022, +42% headroom (`scripts/ratemetric_experiments.py`). Medians:

| metric definition | SCI change, shifting only | SCI change, SCI optimum | hours filled | work added | emissions vs doing nothing | emissions vs emission optimum |
|---|---|---|---|---|---|---|
| operational only (E·I/R) | −3.7% | −5.3% | 41% | +10% | **+3.2%** (74% of zones) | +7.9% |
| + idle power (p0 = 25.7%) | −2.5% | −9.9% | 96% | +39% | +25.1% (100%) | +28.2% |
| + embodied (CPU, 45.7 g/kW-h) | −2.8% | −7.0% | 73% | +25% | +12.8% (97%) | +16.7% |
| full SCI (idle + embodied) | −1.9% | **−12.4%** | **99.99%** | +42% | **+23.5%** (100%) | +26.0% |

- Under the full SCI the optimum is a utilisation maximiser: it cuts SCI 6.6× more than shifting does, and in 48% of zones it runs flat-out in every hour (carbon-blind). The closed-form condition (iv) picks exactly these zones (123/123).
- Filler alone (no shifting) cuts operational SCI 2.9% while raising emissions 14.5%; it beats shifting on SCI in 20% of zones (operational) and 100% (full SCI).
- At +100% headroom (full SCI): SCI −25%, emissions +48%. At +20% (operational): +0.8%.
- Marginal view, 53 US BAs (schedules chosen on the average signal): shifting changes marginal emissions by −0.09%; the SCI optimum raises them by 7.9% (operational, 77% of BAs) and 28% (full SCI, 100%).
- Checks: bisection on Dinkelbach's F, the closed-form water level, an exhaustive threshold scan and a Charnes-Cooper LP agree to 5e-10 (`results/ratemetric_checks.csv`).

**Why it matters.** "Lower your SCI" and "lower your emissions" are different instructions. A team that minimises a per-unit metric is paid, in metric, for every hour cleaner than its own average, and with idle power and embodied carbon in the numerator (as the specification asks) the cheapest way to lower SCI is to run more, not to run cleaner. The metric cannot tell induced work from displaced work; only an absolute ledger (or an intensity target paired with an absolute cap) can. Carbon-aware claims should report absolute emissions next to any rate.

![Rate metric](../figures/ratemetric.png)

## 5y. The clean hours are taken: the internal carbon signal of a carbon-aware facility

Every carbon-aware tool reads the grid's hourly intensity c_t as the carbon cost of one more kWh in hour t: per-job footprint tools charge it, and tenant-level schedulers (a Kubernetes plugin, a carbon-aware SDK) shift against it. Inside a facility whose provider already shifts flexible work under a power cap, that is no longer true. Power-systems economics prices a constrained network with locational marginal prices, the duals of its constraints; the same duality applied in *time* inside one facility gives the internal signal.

**Theorem (internal marginal carbon).** With a flat inflexible base 1 − φ, flexible work φ per hour movable within the day and a cap 1 + h, the flexible work fills the k = 24φ/(φ + h) cleanest hours (F21). Let λ be the day's water level (intensity of the cheapest hour with room left). One more kWh of any work in hour t changes the facility's emissions by

m_t = max(c_t, λ),

because in a filled hour it displaces flexible work to the water-level hour (c_t + (λ − c_t)). This is the LP dual of hour t's demand. Corollaries: (i) a second carbon-aware layer that moves work from hour s to t saves m_s − m_t, never more than E[mean m − λ], instead of the E[mean c − min c] the grid signal promises; it never does harm, but it gets only the dirty half's swing above λ; (ii) per-job footprints at c_t understate the marginal carbon of work in clean hours by λ − c_t; (iii) charging every kWh its internal marginal (inflexible work at m_t, flexible work at λ) over-collects exactly (1 + h) Σ_t (λ − c_t)⁺ per day: the capacity's congestion rent, i.e. the cap times the carbon value of a marginal unit of headroom (F7), the same rent that makes capacity the producer of much of the saving (F35). The share kept by the second layer depends only on the filled fraction q = φ/(φ + h) (homogeneity, F21); for a sinusoidal day it is (1 − q)cos πq + sin(πq)/π.

**Finding 41 (F46).** 123 zones, 2020-2022, 24 h day windows (`scripts/internal_signal_experiments.py`). Second layer's saving as a share of the grid-signal promise, medians (10-90%):

| provider's flexible share φ | +20% headroom | +42% (Google-real) | +100% |
|---|---|---|---|
| 0.13 (Google non-production power share, PowerData2019 median) | 0.36 (0.28-0.46) | 0.62 (0.55-0.73) | 0.84 |
| 0.25 | 0.19 | 0.42 | 0.70 |
| 0.5 (the paper's default) | **0.08** (0.02-0.13) | **0.19** (0.07-0.28) | 0.42 |

- At φ = 0.5 and +42%: 96% of below-mean hours are owned by the provider's flexible work; the second layer keeps under half of its promise in 96% of zones and under a quarter in 82%. Per zone: CAISO 7.7% (85 g/kWh promised, 6.5 delivered), India-West 8.5%, Poland 14%, Germany 16%, GB 18%, France 19%. Per-job footprints at the grid intensity understate inflexible work's marginal carbon by a median 5.1% (CAISO 16%). Same medians in 2020 and 2021 (0.186, 0.186, 0.189).
- 53 US BAs (EIA-930 2022): 0.18 on the average signal and **0.13 on the marginal signal** (+42%); understatement 3.9% and 9.7%.
- Real weekly base-load shape (Google fleet-median profile, solved by LP duals): 0.20, unchanged.
- The sinusoidal law is an upper envelope (0.24 vs 0.19 at q = 0.54; close, 0.07 vs 0.08, at q = 0.71): real days have sharper troughs, so the promise (mean − min) is larger than for a sine.
- Checks (`results/internal_signal_checks.csv`, 12 zones × 3 settings): LP duals (HiGHS) equal the closed form to 6e-14; a finite-difference re-solve of the facility with a small tenant job equals the closed-form second-layer saving to 4e-7 g/kWh; the rent identity holds to 4e-12.

**Why it matters.** Once one layer of a stack is carbon-aware under a cap, the clean hours belong to it, and the grid's hourly intensity stops being the carbon cost of compute for everyone else in the building. Stacking carbon-aware schedulers (provider plus tenant, cluster plus job) mostly double-counts: at the paper's default the second layer delivers about a fifth of what it reports. Per-job carbon footprints that use the hourly grid intensity give urgent work in clean hours credit for energy that, at the margin, came from displacing flexible work. The fix is a price, not a better grid signal: publish the internal signal max(c_t, λ) to tenants (an internal locational marginal carbon), which is exact, never larger than the grid's swing, and whose over-collection is the capacity's rent. Limitations: day windows and a flat base in the closed form (the LP with a real shape agrees), a single provider layer that re-optimises after the tenant acts, average and regression-marginal signals only.

![Internal signal](../figures/internal_signal.png)

## 5z. Nervous schedulers: fresh information is not fresh value

The textbook carbon-aware scheduler re-optimises whenever the signal is revised, and the common run-time rule compares the intensity measured *now* with the forecast for *later*. A large load that commits its consumption day-ahead (Google's VCC does) turns every re-plan into energy the grid must re-balance. What does a re-plan buy?

**Proposition (re-planning yield).** If x_f is optimal for forecast f (any linear constraints) and x_g for the revised forecast g, then 0 <= g.x_f − g.x_g <= ||g − f||_∞ · ||x_f − x_g||_1. Proof: g.(x_f − x_g) = (g − f).(x_f − x_g) + f.(x_f − x_g), the second term is <= 0 by optimality of x_f under f, Hölder bounds the first. A re-plan gains at most twice the largest forecast revision per kWh it moves. For a revision of size δ only hours within δ of the water level swap, so moved energy is O(δ) and gain O(δ²) (manufacturing planning calls this nervousness and damps it with frozen horizons).

**Splice effect.** A forecast's level error is free because all hours of the day share it (F38, F39). Splicing a measured present onto a forecast future gives them different levels, so the level error, which was free, decides whether to run now.

**Finding 42 (F47).** 120 zones, damped-anomaly forecaster (28-day clock + current anomaly decayed by a lead-dependent factor fitted on 2020), scored 2021-22, φ = 0.5, +42%, daily blocks (`scripts/replan_experiments.py`). Medians:

| policy | gain over day-ahead (points of perfect saving) | worse than day-ahead | energy off the day-ahead commitment | churn |
|---|---|---|---|---|
| day-ahead plan (keeps 76% of perfect) | 0 | n/a | 0 | 0 |
| hourly re-plan on the re-issued forecast | **+2.2** (IQR 0.4-6.0) | 14% of zones | 6.9% | 15% |
| perfect hourly reading + forecast ("now vs later") | **−0.3** | **53%** | 13.9% | 30% |
| same, clock forecast | −3.3 | 68% | 29.9% | 42% |
| perfect reading, forecast anchored to it | +2.6 | 13% | 7.6% | 17% |
| perfect 6 h nowcast (oracle) | +15.4 | 2% | 18.5% | 46% |
| re-plan with deadband 10 g/kWh | +0.5 | 10% | 1.2% | 1.2% |

- Re-planning yield: 4.8 g per kWh moved, against 32 g/kWh for the day-ahead plan itself (median per-zone ratio 3.1); mean hourly revision 5.7 g/kWh.
- The bound holds in every re-plan of every zone; perturbing the truth by δ gives gain ∝ δ^1.95 and moved energy ∝ δ^0.93 (12 zones); the water-fill equals a HiGHS LP to 4e-16 on 200 random re-plans.
- Train 2021 / score 2022: +2.4 (MPC), −0.3 (splice, worse in 56%), +2.5 (anchored). A +20% cap: +2.4, −0.7, +2.7.
- Mechanism: on 12 zones the splice loss is 5.6x larger on the quarter of days with the largest current-hour forecast error than on the quarter with the smallest (2.9% vs 0.5% of swing × work), although the linear correlation is weak (0.01; heavy tails); the anchored control (same information, one level) is the cleaner test.
- Independent re-implementation (own forecaster and greedy rule, 30 random zones): splice −0.30, anchored +1.98 points vs −0.25 / +2.00 here.

**Why it matters.** Fresh carbon information buys little unless it carries new *shape*: persistence-type intraday updates are small, and the yield bound caps what they can buy per kWh moved, so continuous re-optimisation mostly converts forecast noise into load the grid must re-balance. Worse, the most common real-time rule, comparing a measured present with a forecast future, is wrong in kind, not just noisy: a perfect reading makes the schedule worse in half the zones. The practical rules are to commit day-ahead, re-plan only above a deadband in g per kWh moved, and re-anchor the forecast to any measurement before comparing. Limits: one forecaster family (a weather-driven intraday model could carry real shape; the 6 h oracle bounds that at +15 points), daily blocks, imbalance counted in energy rather than priced.

![Re-planning](../figures/replan.png)

## 5aa. One kW, two products: reliability is an event, carbon is a habit

Grids now buy large-load flexibility as *events*: curtail for a few hours on a few days a year (flexible interconnection and emergency demand response; Norris et al., Duke 2025, size it at 0.25-1% of hours). Carbon-aware scheduling uses the same flexibility as a *habit*: every day. Are these one product or two, and does a carbon-aware data centre already deliver the grid's product?

**Time support.** Under daily water-filling a day's carbon saving is proportional to that day's swing (F15, F21), so the saving is spread over the year as evenly as the swing is: the Gini of daily savings equals the Gini of the daily standard deviation (Spearman 0.985 across 123 zones x 3 years, median gap 0.010). The best 15 days carry a median 8.6% (average signal) and 5.0% (EIA-930 marginal) of the annual saving; half of it needs 34% / 43% of the days. A reliability event, by contrast, lives in the year's top net-load hours. The supports barely overlap, so the products should stack.

**Finding 43 (F48).** CAISO 2021-24 (public production workbooks), φ = 0.5, +20% headroom. Event days are the n days with the highest daily peak net load (load − solar − wind); each sheds the flexible share in a 4 h window around the peak and recovers the energy the same day in the cleanest hours (the best case for carbon). Signals: CAISO-derived average (thermal 490, imports 428 g/kWh), Electricity Maps US-CAL-CISO (2021-22) and EIA-930 CISO marginal (2022).

| | CAISO-derived avg (2021-24) | Electricity Maps (2021-22) | EIA-930 marginal (2022) |
|---|---|---|---|
| 15-day event programme, carbon (% of daily habit) | 1.8-2.5% | 1.7-1.9% | **−1.7%** |
| habit + 15 events, carbon kept | 99.2-99.4% | 98.7-98.8% | 94.9% |
| habit alone, relief in the 20 tightest hours (% of max φ) | 76-85%, **27% in 2022** | 36%, **−7% in 2022** | **−40%** |
| habit + 15 events, relief in the 20 tightest hours | 72-100% | 65-93% | 65% |

- With 30 event days the event programme buys 3.8-5.1% and stacking keeps 97.4-98.6%.
- The 2022 failure: the September heat wave made every hour of the day dirty, so the year's 20 tightest hours ranked anywhere from 10th to 23rd cleanest of their day, and a scheduler that fills the 17 cleanest hours (+20% headroom) drew full load (1.2x mean) in 10 of them. With +50% headroom (12 hours filled) relief is 70%.
- On the marginal signal the season x hour regression rates the evening ramp as clean, so the habit adds load at the peak and the event programme raises marginal emissions; weighted low, because those coefficients are estimates (F44).
- Checks: the sum of daily savings equals the hourly profile (1e-13); every stacked event day equals a HiGHS LP (1e-12); the event saving re-derived by a hand-sorted refill (2e-17); stacked kept >= 1 − (event days' share of the saving) on the average signals.

**Why it matters.** The two products are complements in time, not substitutes: the flexibility deals now being signed buy about 2% of a site's carbon value, and adding them on top of a carbon-aware scheduler costs about 1%. But the carbon habit is not a reliability resource: the carbon signal is a ranking within the day, and on the days the grid most needs relief the whole day is dirty, so the ranking says nothing about the peak. A site that wants to claim both must run the event override explicitly; a 'grid-friendly because carbon-aware' claim is not safe on exactly the days that matter.

![Event or habit](../figures/event_habit.png)

## 5ab. Crowd-in: the counterfactual panel

F40 let grid storage respond to a carbon-aware fleet and found it crowds batteries out. Solar responds the other way. A panel built where the midday is already oversupplied is worth little, because its marginal output is curtailed (solar value deflation; Hirth 2013, Mills & Wiser 2013). A carbon-aware fleet fills exactly those hours, so it raises the value of the *next* panel.

**Identity.** With solar built by free entry until its last unit of output displaces u* units of fossil output, the long-run saving satisfies LR = [W_f(k*_f) − W_s(k*_s)] + u*·ΔSOL ≥ SR + u*·ΔSOL, and with storage also free, LR ≥ SR + u*·ΔSOL − N*·ΔK (the mirror image of F40). Rule: crowd-in per flexible kWh ≈ (h/φ) × (mean solar ÷ mean solar in the hours where marginal solar is curtailed).

**Model.** CAISO 2021-24 with a net-load floor: thermal plus net imports can be displaced down to the year's 1st percentile (0.5% and 2% as checks), and observed curtailment is a free surplus. The F24 model cannot be used here: it treats every hour with any curtailment as fossil-free, and 95-98% of CAISO solar output falls in such hours. u* is calibrated so that today's solar is exactly at the margin without the fleet (0.89-0.93), then swept over 0.6-0.9. Fleets of 0.1, 0.3 and 1 GW, φ = 0.5, cap 1/0.70, 24 h slack.

**Finding 44 (F49).**

| | value |
|---|---|
| crowd-in, solar kWh per flexible kWh (median; range over 165 cases) | **0.33** (0.27-0.39) |
| 1 GW fleet: extra average solar output | ≈ 165 MW (~0.6-0.7 GW installed) |
| short-run saving (solar fixed), g per flexible kWh | 10-18 |
| long-run saving (solar by entry), g per flexible kWh | **136-190** |
| long run / short run, calibrated u* | **9.3-16x** |
| long run / short run, u* swept 0.6-0.9 | 2.3-11x |
| crowd-in at +18 / +43 / +82% headroom (rule) | 0.13 / 0.33 / 0.61 (0.14 / 0.35 / 0.67) |

**Joint free entry (LP).** With solar and 4 h storage (η = 0.85, N* = 40) both built by entry (2022 and 2024, 1 GW): the solar term is 150-152 g per flexible kWh, the storage crowd-out is zero at the 2 GWh grid resolution, and LR/SR = 10.1-10.3. With solar fixed, storage alone gives 0.45-1.0 in this model (the F40 direction). At N* = 20 storage reaches the grid top, so those rows are flagged as indicative only.

- Checks: the closed form equals the HiGHS daily LP to 1e-15. LR − SR re-derived by integrating the marginal useful fraction of solar from k*_f to k*_s agrees to 2e-5. The bisection free-entry point agrees with a fine-grid argmin. The identity gap is never negative.

**Why it matters.** "Moved, not cut" (F28) and "claim half" (F40) both hold the generation fleet fixed. Once panels are built by entry, most of the long-run carbon value of carbon-aware shifting lies in *what it gets built*. That value is set by headroom, and no hourly operational signal, average or marginal, can see it, because it happens in the generation mix and not in the hours the fleet moves. Where solar is procured to a fixed target, there is no crowd-in. The closest prior work is Knittel, Senga & Wang (NBER w34065, 2025), a capacity-expansion model in which flexibility steers investment toward renewables and away from batteries; this section adds the accounting identity, the crowd-in rate and the measurement on observed grid data.

![Crowd-in](../figures/crowd_in.png)

## 5ac. Can anyone measure it? The verification gap

Every carbon-aware saving in this report, and in the literature, is a model output: a schedule's draw multiplied by a signal. Nobody has observed the grid's emissions actually fall. F44 showed the observational route (re-estimating the MEF from data the fleet produced) is biased by the fleet itself. Causal inference has a standard design for one unit whose treatment can be switched on and off: the **switchback experiment** (Bojinov, Simchi-Levi & Zhao, Management Science 2023). Randomise whole days between carbon-aware and flat operation. Randomisation removes the confounding behind F44, so the difference in mean daily grid emissions is unbiased. Its precision is limited only by the grid's own day-to-day emission noise.

**Laws (exact).** With N days, assignment probability 1/2 and residual sd σ after controls, the 80%-power, 5%-level minimum detectable effect is MDE = 2.80·2σ/√N. A true daily effect τ needs N* = 7.84·4σ²/τ² days. The shift is energy-neutral within each day, so daily load is a valid control. Grid noise is persistent (lag-1 autocorrelation ρ₁). A **paired** switchback treats one random day of each consecutive pair, which replaces σ² by σ²(1 − ρ₁).

**Model.** CAISO 2021-24 (1,457 days): real daily emissions (490 g × thermal + 428 g × imports, mean 147 kt/day). Fleets of 0.1-8 GW (φ = 0.5, +42% cap) place each day's flexible work within that day, so there is no carryover. True effect: curtailed output is free, then the clean net-load MEF of the season × hour bin (F44), or a flat 490 g/kWh gas margin. The schedule follows either the real-time average signal (what tools do) or the true margin (oracle).

**Finding 45 (F50).**

| | value |
|---|---|
| daily emission noise after calendar + load/solar/wind controls, fitted within each year | **4.6 kt/day** (3.1% of emissions; ρ₁ = 0.89) |
| same, paired design (σ√(1 − ρ₁)) | 2.1 kt/day |
| 1-year MDE, i.i.d. / paired days | **1,356 / 617 t/day** |
| largest true saving of an average-signal fleet (2 GW, 8% of load) | **375 t/day** (0.26% of grid emissions) |
| years to detect at 80% power, 100 MW campus, i.i.d. / paired | **141 / 29** |
| years to detect, 1 GW (4% of load), i.i.d. / paired | **15 / 3.0** (Monte Carlo 1-yr power 0.12 / 0.38) |
| fewest years at any size, average-signal fleet, i.i.d. / paired | 13 / 2.7 |
| gas margin: true saving at 8 GW (curtailment exhausted) | 4 t/day, never detectable |
| only cell detectable within a year | oracle fleet at 8 GW (32% of CAISO load), paired: 0.36 yr |
| year-to-year weather-adjusted drift (a before/after comparison's bias) | 3.7-8.9 kt/day = **10-24x** the largest effect |
| claimed (average-signal ledger) / true, 0.1 / 1 / 8 GW | 0.62 / 2.0 / 18 |

- Checks: the analytic standard errors match Monte Carlo trials on 400 random one-year windows of real days (MC/analytic median 1.05, max deviation 11%). The 1 GW power (analytic 0.11 / 0.36) matches its Monte Carlo value (0.12 / 0.38). The paired estimator is unbiased (|bias| ≤ 5 t/day against an SE of 210-230 in 3 × 1,500 reps). `waterfill_days` equals the daily HiGHS LP, and the paired-variance law σ²(1 − ρ) is tested on synthetic AR(1) noise.

**Why it matters.** A carbon-aware fleet's grid effect is about 0.1-0.3% of the grid's daily emissions. After the best weather and load controls, the grid's unexplained daily noise is 3%. So at the sizes where savings are claimed (one campus up to a few percent of load), the real saving cannot be confirmed or refuted by any one-year trial. It takes decades for a single campus. Without randomisation it is hopeless: year-to-year drift is 10-24x the effect. The saving is real in the model, but **unfalsifiable at the scale it is claimed**, and the claims disagree with the truth by 0.6-18x depending on fleet size. Three design lessons follow. (i) Randomise in **adjacent-day pairs**: persistent grid noise makes pairing about 5x cheaper than coin-flip days. (ii) Pool trials **across independent grids**, since operators on the same grid share one noise draw. (iii) Treat any reported saving as a model claim with the model named, not a measurement. *Prior work:* switchback designs (Bojinov et al. 2023); randomised electricity-pricing trials measure household *load* responses (Fowlie et al., REStud 2021), not grid emissions; equilibrium analyses question whether shifting cuts emissions (Jiang, Huber, Ferris & Roald, arXiv:2504.07248, 2025). I found no power analysis of measuring a carbon-aware fleet's grid effect. *Limitations:* CAISO only. Emissions use fixed factors, so real plant-level noise may be larger. Controls are limited to load, solar, wind and calendar: richer controls (hydro, nuclear availability, unit-level models) would shrink σ, and verifying 1 GW in a year needs σ about 3.8x smaller (i.i.d.) or 1.7x smaller (paired). Day windows only. Outputs: `results/verification_*.csv`.

![Verification](../figures/verification.png)

## 5ad. The bill sets the cap: demand charges and existing headroom

Every capped result in this report treats the electrical rating as the cap and the spare headroom under it as free. A large customer's tariff does not. Commercial and industrial tariffs charge D dollars per kW-month on the highest (15-minute) demand of the billing month, and more than a quarter of US commercial customers can face D > $15 (NREL survey, McLaren et al. 2017). Water-filling (F21) uses headroom by drawing 1 + h in the clean hours, so it raises every month's billed peak one for one.

**Law (envelope theorem).** With carbon price p ($/t) and an all-hours demand charge D, the cost-minimising monthly peak P_m satisfies D·10⁶/p ∈ ∂v_m(P_m), where v_m is the month's carbon value of capacity (the sum of the capped LP's hourly capacity duals, F7). Headroom is used only up to where it is worth D/p grams per kW-month; the carbon-only schedule buys its headroom at an average 12·D·h / (8.76·10⁻³·S(h)) dollars per tonne.

**Model.** `carbonshift.demand_charge`: the capped LP of `facility.capped_shift` plus one peak variable per month (and optionally one per month for a peak window), objective p·carbon + D·Σ_m P_m, then an exact carbon re-solve with the billed peaks fixed. 123 zones (2022), φ = 0.5, 24 h slack, Google-real rating (+43%). For 47 hub zones, the Google PowerData2019 fleet-median weekly shape is laid on local mean solar time.

**Finding 46 (F51).**

| | value |
|---|---|
| carbon-only schedule, extra billed peak | the full +43% in every month (5.14 kW-months per kW of mean load per year) |
| its price per tonne at D = $15/kW-month, median (IQR) | **$641/t** ($410-1,297) |
| zones where it is under the $190 SCC, D = $15 / $5 | **1** / 52 of 123 |
| share of carbon-only saving kept by a bill + carbon minimiser at $190/t, D = 5 / 10 / 15 / 25 (pooled) | 72 / 41 / **23** / 6% |
| same, zone median | 53 / 18 / **7** / 2% |
| at the old $51/t SCC, D ≥ $10 | ≤ 2% |
| bill-neutral share (Google shape, cap = natural monthly peak, 1.039 × mean), median | **22%** (closed-form law: 22%, r = 0.99) |
| pure bill minimiser (p = 0): peak 1.039 → 1.017, bill −$7.06/kW-yr, emissions | up in **35 of 47** zones |
| kept at $190/t under a revenue-equal 16-21 h peak-window charge vs the all-hours maximum | **81%** vs 3% (median; higher in 45 of 45) |

- Checks: in 805 zone-months with an interior peak, the plain capped LP's monthly capacity dual at the chosen peak is a median 0.99 of D/p (69% within 5%; the rest sit on kinks of the piecewise-linear value curve, and a unit test checks the subgradient bracket). The bill-neutral share from the LP (Google shape) and from the water-filling law over the effective horizon (flat load, same headroom) agree at 22.1% vs 22.1%, r = 0.99.
- By-product: the cost-optimal LP arbitrages month lengths. The virtual battery (F22) carries up to s·φ of backlog over a month boundary, which lowers a short month's billed peak by s·φ/672.

**Why it matters.** F34 showed that capacity *built* for shifting is one of the most expensive ways to abate carbon. F51 shows that capacity that already exists is not free either: using it costs a demand charge, and at ordinary tariffs that is several times the social cost of carbon. A carbon-aware scheduler run by an operator who pays its own bill will mostly stay under its natural monthly peak, which keeps about a fifth of the saving. The fault lies with the tariff, not with shifting: an all-hours maximum bills a midday peak as if it were the evening one. Peak-window or coincident-peak demand charges collect the same revenue and let about four fifths of the saving through. Germany's AgNes reform of the 7,000-hour band-load discount is the same question. Limits: one swept demand charge, not real per-utility tariffs; hourly, not 15-minute, demand; no ratchets or TOU energy rates; one weekly load shape.

![Demand charges](../figures/demand_charge.png)

## 5ae. Slack cuts work: coalescing superseding work (F52)

Every model in this report, like Sukprasert et al., treats a job's energy as fixed: slack can only move it in time. Much data-centre work is *superseding*. A CI build of the branch head, a cache or index rebuild, a model refresh on the latest data and a dashboard recompute all process the *current* state, so one run serves every trigger that arrived before it. Slack then has two dividends: cleaner hours (timing) and fewer runs (coalescing).

**Model.** A trigger in hour a must be covered by a run in [a, a+s]. A run costs e0 (the superseding part) plus e1 per trigger served (the additive part), with e0 + e1 = 1. The offline optimum is a Wagner-Whitin lot-sizing dynamic programme with the grid's carbon intensity as a time-varying setup cost. It matches an independent MILP to 1e-15 on 200 random instances.

**Laws.**
1. The carbon-blind debounce (run s hours after the oldest pending trigger) is the greedy rule for minimum interval stabbing, so it uses the fewest runs.
2. Its energy share is 1/(λ(s+1/p)) with p = 1 - e^-λ (renewal law), which tends to 1/(1+λs). It matches 20-year simulations within 1.3%.
3. Coalescing beats a timing saving τ(s) iff λs > τ/(1-τ).

| Electricity Maps, 123 zones, 2020-22, superseding work (medians) | timing only | debounce (carbon-blind) | greedy carbon-aware coalescing | optimum |
|---|---|---|---|---|
| triggers daily, s = 24 h | 14.8% | 50.3% | 43.6% (worse than debounce in 82% of zones) | 56.1% |
| triggers hourly, s = 4 h | 4.9% | 82.1% | 68.8% (worse in 100%) | 82.5% |
| triggers weekly, s = 24 h | 14.7% | 13.3% | 21.4% | 25.4% |

The intuitive carbon-aware coalescer runs at the cleanest hour of the window. That forfeits every trigger arriving after the run: it keeps 66% of runs where the debounce keeps 50%. The optimum uses exactly the debounce's minimum number of runs and adds 0.03-6 pp of timing once triggers are at least daily.

Timing beats coalescing only for triggers rarer than every 77 h (s = 4) or 139 h (s = 24) on the average signal. On the EIA-930 marginal signal (47 BAs, 2022) the thresholds are 17 h and 36 h, because timing is worth up to 40% there. Even so, daily triggers with 24 h slack give debounce 49% against timing 39%, with an optimum of 66%. Robustness:
- workday-clustered triggers: 54% vs 13%;
- half-superseding work: optimum 55% vs timing 15% at hourly triggers.

**Rule.** For superseding work, debounce first. Let the carbon signal choose only among minimum-run schedules, and never let a clean hour pull a run earlier. Coalescing is a real cut in energy, so it escapes the incidence critique (F28) and storage competition (F32) that limit temporal shifting.

Files: `results/coalesce_*.csv`, `figures/coalesce.png`, `src/carbonshift/coalesce.py`, `tests/test_coalesce.py`.

## 5af. Pausing is level-crossing: suspend/resume with a checkpoint cost (F53)

Sukprasert et al. value interruptibility with free, unlimited suspend/resume: a J-hour job runs in the J cleanest hours of its window (J + S hours), and the paper reports an extra 43 g per job-hour over deferral for a 168 h job with a year's slack. Real pauses cost a checkpoint, a restore and a warm-up. The free optimum is a *threshold set* {t : c_t ≤ θ}, so the number of blocks it runs in is the number of times the hourly signal falls through θ inside the window, a level-crossing count.

**Laws.**
1. *Rice law.* For a stationary Gaussian signal with lag-1 correlation ρ, the free optimum's expected block count is q + (W-1)·P(X_t > u ≥ X_{t+1}), with q = J/W and u = Φ⁻¹(q) (discrete Rice formula, 1944).
2. *Envelope law.* If each resume after the first start costs κ hours of the job's power at the resume hour, the optimal emissions C*(κ) are a minimum of affine functions of κ. They are therefore concave, with slope equal to the optimum's resume emissions. The bonus over deferral is convex and decreasing in κ, and the first minutes of overhead remove the cheapest pauses.

| 123 zones, 2022 | 6 h job, 24 h slack | 24 h, 24 h | 24 h, 168 h | 168 h, 168 h | 168 h, 1 year |
|---|---|---|---|---|---|
| bonus over deferral (pooled, % of baseline) | 0.8% | 5.0% | 8.1% | 6.6% | 11.5% (42.5 g/job-h) |
| blocks of the free optimum (median) | 1.9 | 3.7 | 5.9 | 16.8 | 33.4 |
| Rice prediction (median) | 1.6 | 3.5 | 5.7 | 18.5 | n/a |
| bonus kept at 5 / 15 / 60 min overhead (pooled) | 44 / 15 / 2% | 89 / 74 / 36% | 89 / 74 / 39% | 92 / 80 / 52% | 93 / 82 / 57% |
| overhead that halves the bonus (median) | 4 min | 32 min | 32 min | 64 min | over 1 h |
| bonus kept with at most 2 / 4 blocks (median) | 93 / 100% | 86 / 99.5% | 68 / 97% | 48 / 73% | n/a |

Most pauses chase hour-to-hour jitter: a 15-min overhead removes 53-61% of the resumes and keeps 74-80% of the bonus for 24-168 h jobs. Linearising the bonus at κ = 0 underestimates its half-life 2.5-4x, which is the convexity of the envelope law. The Rice formula uses only the window variance and lag-1 correlation, and is within a median 7-15% of the exact count per zone (cross-zone correlation 0.63-0.71).

**Checks.** The DP's limits reproduce temporal.py's interruptible (κ = 0) and deferral (K = 1, κ → ∞) bounds to 5e-8. The DP matches a MILP and brute force in the tests, and forward and backward DPs agree. A finite difference confirms the envelope slope (median relative error 1.7e-12). Sukprasert's 43 g reproduces as 42.5 g.

**Rule.** Interruptibility is a *pause budget*, not a binary property. Give jobs of up to a day one extra block per daily trough (two blocks keep 86-93%), and give jobs of a few hours none: their bonus is under 1% and disappears at minutes of overhead. The long-slack bonus is robust: 57% survives a 1 h overhead, with 6 blocks instead of 33. *Limitations:* the overhead is a swept parameter, not a measured one. Lost work between checkpoints is not modelled. The signal is the average signal on uncapped single jobs.

Files: `results/pause_*.csv`, `figures/pause.png`, `src/carbonshift/pause.py`, `tests/test_pause.py`, `scripts/pause_experiments.py`.

## 5ag. Edges and plateaus: the ramp a carbon-aware fleet puts on the grid (F54)

Every carbon-aware result here, and in Sukprasert et al., is an *energy* result: it counts kWh per hour and does not see how the draw moves between hours. The optimum it produces is bang-bang. Under a power cap the flexible work runs at its full rate r = φ + h in the day's cleanest hours and not at all in the rest (water-filling, F21). A facility that follows an hourly signal therefore moves its whole flexible range at the top of an hour, and every facility that follows the same signal moves in the same minute. Grid operators already treat this as a reliability problem. NERC's 2025 Level 2 alert on large loads asks for operational load ramp limits. Continental Europe's hourly schedule steps already cause deterministic frequency deviations (DFDs) at the top of each hour (ENTSO-E; Kruse et al. 2021).

**Laws.**
1. *Ramp-cost law.* A step δ between hours with intensities c_L, c_R becomes, under a ramp limit ρr per hour, a ramp of duration τ = δ/(ρr). Let A = |c_L − λ_L| and B = |c_R − λ_R| be the two hours' distances to their day's water level, the marginal cost of energy on each side. Start the ramp a fraction a of τ early. It then removes δa²τ/2 from one hour and adds δ(1−a)²τ/2 to the other, and both are re-balanced at the water level. The best placement is a = B/(A+B), and it costs **ΔE = (δτ/2)·AB/(A+B) = δ²·H(A,B)/(4ρr)**, where H is the harmonic mean. The cost is linear in τ on the hourly step signal and zero for steps into the marginal hour. On a smooth signal both sides start at the water level and the centred cost is δc′τ²/24, which is second order.
2. *Dithering law.* Suppose each facility of a fleet on one signal shifts its switch times by an independent uniform offset in [−τ/2, τ/2]. The fleet aggregate is then exactly the centred linear ramp of duration τ. Because emissions are linear in draw, each facility's expected extra emission is δτ|c_R − c_L|/8 (≥ ΔE). Randomising switch minutes is the fleet-level twin of a ramp limit.

| 123 zones, 2022, φ = 0.5, +20% | 15 min | 30 min | 1 h | 2 h | 4 h |
|---|---|---|---|---|---|
| saving lost, hourly step signal (exact LP, median / p90) | 0.39 / 0.65% | 0.93 / 1.53% | 2.0 / 3.2% | 4.5 / 6.7% | 10.8 / 15.1% |
| saving lost, smooth signal (median) | 0.11% | 0.35% | 1.1% | 3.4% | 9.7% |
| saving lost at +50% headroom (median) | 0.41% | 0.89% | 1.8% | 4.0% | 9.8% |
| closed-form law / LP (median) | 1.08 | 0.93 | 0.87 | 0.78 | 0.65 |

Column = time allowed for a full on/off swing of the flexible load.

| largest top-of-hour step, share of the fleet's flexible range (+20%) | 2020 | 2021 | 2022 | fleet mean load for a 3 GW step |
|---|---|---|---|---|
| one zone (DE) | 100% | 100% | 100% | 4.3 GW |
| CE hubs DE / NL / FR, equal | 100% | 100% | 100% | 4.3 GW |
| Continental Europe, 26 zones, equal | 62% | 65% | 61% | 7.0 GW |
| US Eastern Interconnection, 22 BAs, equal | 54% | 49% | 50% | 8.6 GW |

The hourly optimum makes a median 4.7 steps a day, 2.7 of them full-range, and every zone has full-range steps. The steps do not average out across a synchronous area, because the zones share the sun: 99th-percentile CE step 34% of the range. The EU's data-centre load was about 70 TWh in 2024 (IEA, via the European Commission), about 8 GW mean. At φ = 0.5 and +20%, a carbon-aware fleet of that size spread over CE would therefore step by more than Continental Europe's 3 GW reference incident.

**Checks.** The hourly schedule reproduces the water-filling saving to 4e-5. An hourly LP (n = 1, no sorting) gives the same 61% CE step. The ramp-limited LP respects the limit, its cost is monotone in ρ, and the single-step law matches the LP to 5% in the tests. The law tracks the LP across zones (Spearman 0.86-1.00 up to 1 h) and under-predicts once ramps overlap their neighbours. Dithering: 4,000 simulated facilities with uniform ±30 min offsets reproduce the centred 1 h ramp within 2.4% of the range and cut the largest one-minute aggregate change from 100% to 2.2%. They cost 0.262 ± 0.003 g per hour of mean load, against 0.265 for the centred ramp computed directly and 0.266 from the closed form.

**Rule.** The carbon is in the plateaus and the grid risk is in the edges, so the two can be separated almost for free. A 15-minute ramp limit costs under half a percent of the saving and an hour costs about 2%. A published carbon signal should come with randomised switch minutes, and a carbon-aware scheduler without a ramp limit is an unpriced frequency event.

*Limitations.* The signal is hourly, so its sub-hour shape is modelled two ways (step, interpolated) rather than measured. Fleet weights are equal or hub-only, not real siting weights. The 3 GW comparison counts the step only, not the grid's frequency response. Ramps are limited within one-week blocks.

Files: `results/ramp_*.csv`, `figures/ramp.png`, `src/carbonshift/ramp.py`, `tests/test_ramp.py`, `scripts/ramp_experiments.py`.

## 5ah. Beyond a day, slack buys a prophet's saving (F55)

Sukprasert et al. measure the value of slack with hindsight: a job that arrives with a window of W hours runs in the window's cleanest hour, and the saving grows from 24 h of slack to a year. Beyond the daily cycle, what extra slack buys is a better draw from the weather. This section asks how much of that a real scheduler can reach.

**Laws.**
1. *Block decomposition (exact).* For a 1-hour job and a window of k days, the window's minimum is the minimum of its k daily troughs m_t, m_{t+24}, ..., where m_u = min c[u, u+24). The saving is therefore the one-day saving plus E[m_t − min_j m_{t+24j}]. The second term is an extreme-value statistic of the trough sequence.
2. *Extreme-value law.* If troughs are Gaussian AR(1) (std σ_m, day-to-day correlation ρ), the beyond-day saving is σ_m · E[max of k AR(1) standard draws]. By Slepian's inequality, persistence pushes it below the iid value σ_m·e(k) ≈ σ_m√(2 ln k). So one-day statistics predict multi-day slack.
3. *Prophet gap.* A causal scheduler with a perfect forecast of the next 24 h must still decide, each day, whether today's trough is the one. That is optimal stopping (Moser 1956). For AR(1) troughs the optimal rule is one threshold per remaining day, found by backward induction. What it reaches, as a share of the hindsight (prophet) value, falls as persistence rises.

| 2022, 115 zones (2021 in brackets) | 2 d | 3 d | 7 d | 14 d | 30 d | 90 d |
|---|---|---|---|---|---|---|
| hindsight saving beyond the first day (median g/kWh; day: 53) | 11 | 19 | 36 | 48 | 63 | 89 |
| beyond-day share kept, perfect 1-day forecast, optimal stopping (pooled) | 37% [36%] | 41% [39%] | **48% [45%]** | 54% [51%] | **59% [55%]** | **61% [60%]** |
| same, with in-sample (oracle) AR(1) parameters | 39% | 43% | 51% | 56% | 60% | 63% |
| beyond-day share kept, perfect 7-day forecast (heuristic rule) | – | – | – | 82% | 74% | 70% |
| total hindsight saving kept, perfect 1-day forecast | 89% | 84% | 79% | 78% | 78% | 76% |
| extreme-value law (AR(1)), R² / median ratio | 0.96 / 1.09 | 0.95 / 1.11 | 0.87 / 1.21 | 0.76 / 1.30 | 0.62 / 1.33 | 0.55 / 1.31 |

Synthetic AR(1) troughs (Monte Carlo, optimal rule): the reachable share is 0.80 / 0.74 / 0.67 / 0.56 / 0.47 / 0.35 at ρ = 0 / 0.3 / 0.5 / 0.7 / 0.8 / 0.9 for a week, and 0.88 → 0.67 (ρ = 0.8) for 30 days. The median zone's trough correlation is 0.79, which gives 0.47; the real data give 0.48.

**Checks.** The split reproduces `temporal.shift_one_zone`'s deferral bound to 4e-11 (DE, CAISO, IN-WE, GB; 7 and 30 days). The stopping recursion matches Moser's closed recursion for iid troughs and beats every two-level constant-threshold rule in the tests. The k = 2 AR(1) expected maximum matches √((1−ρ)/π). Spearman between law and exact is 0.90-0.99 at every window. The extreme-value law is good to a week but over-predicts longer windows by 19-33%, because real troughs have longer memory than AR(1) (weather regimes, seasons). The cruder effective-sample shortcut k_eff = 1 + (k−1)(1−ρ)/(1+ρ) does better there (R² 0.80-0.85), but under-predicts short windows by half. Treating days as iid fails (R² < 0.42).

**Rule.** Report slack beyond a day as a range: the one-day saving is reachable with a day-ahead forecast, and the extra is roughly half reachable. Persistence, which makes carbon forecastable, is what hides the bottom of a clean spell. A scheduler cannot tell a good day from the start of a better week. Selling multi-day slack (flex SKUs with days of deadline) buys much less carbon than hindsight bounds say. Its value grows with forecast horizon, not with the slack itself.

*Limitations.* Forecasts are perfect, so real errors widen the gap. Policies with a lookahead longer than a day are heuristic lower bounds, not the exact optimum. Jobs are 1 h and uncapped. Under a cap (F22) the virtual battery's horizon s·φ/h already makes long slack worth little.

Files: `results/prophet_*.csv`, `figures/prophet.png`, `src/carbonshift/prophet.py`, `tests/test_prophet.py`, `scripts/prophet_experiments.py`.

## 5ai. Where the signal is imputed, the saving is the estimator's (F56)

Electricity Maps fills zones without measured hourly generation with model output. Two fingerprints separate such zones from measured ones: runs of identical consecutive values, and mass at the month's maximum (one hour a month in a measured trace). Over 2020-22, three zones are **flat** (HK, ID, US-NW-SCL: one value all year) and three are **clipped** (IL, IN-UP, KR): half of all hours sit at one exact monthly value, in 14-hour runs, and 88-90% of those hours are local night. In the clipped zones 80-85% of the paper's 1-hour/24-hour deferral saving comes from escaping that ceiling (0.4% in measured zones), and a schedule that reads only the clock keeps 99.6-100% of the oracle daily saving (measured median 72%). Five of the paper's twelve Asian zones are flat or clipped; dropping them raises Asia's deferral reduction from 5.4% to 7.8% (2022). Rule: test a signal for hourly information before reporting a saving on it.

`scripts/forensics_experiments.py`, `results/forensics_*.csv`, `figures/forensics.png`.

## 5aj. Slack is counted per job, carbon per kWh (F57)

Every carbon-aware evaluation, including the reproduced paper, gives each job the same *absolute* slack (24 h, a week) and reports savings per job. Queueing theory counts waiting relative to service time (*slowdown*). On the Microsoft Philly GPU trace (111,846 jobs), 72% of jobs run under an hour and use 0.8% of GPU-hours, while jobs over a day are 6% of jobs and 89% of GPU-hours.

**Slowdown law.** An interruptible job of length L much longer than a day, given slack s = κL, keeps the cleanest 1/(1+κ) of its window. Its saving per kWh is therefore the lower expected shortfall (CVaR) of the de-trended signal at level 1/(1+κ). It depends on κ only, so under absolute slack the saving of long jobs vanishes as L grows. Against the exact bound on 123 zones the law has a median ratio of 0.97-1.00 and R² 0.98-0.997 for L ≥ 48 h.

| Policy (2022, interruptible, median of 123 zones) | Fleet saving (energy-weighted) | Per-job headline | Mean slack per job | Jobs delayed | GPU-hour-weighted slack |
|---|---|---|---|---|---|
| 24 h for every job | 4.6% | 15.5% | 24 h | 100% | 24 h |
| 168 h for every job | 13.1% | 28.0% | 168 h | 100% | 168 h |
| 24 h for jobs under 1 h only | 0.13% | 11.8% | 17 h | 72% | 0.2 h |
| slowdown ≤ 1.25 | 4.5% | 0.6% | 2.2 h | 19% | 67 h |
| slowdown ≤ 2 | 11.4% | 3.1% | 9.6 h | 100% (hourly rounding) | 267 h |

The per-job headline overstates the fleet saving 3.4x. Deferring short jobs, which is common practice, is nearly worthless. Per job, a slowdown bound dominates: bound 2 beats 24 h in 120 of 123 zones. Per GPU-hour, absolute slack is as good or better, so the unit of waiting decides the ranking. For jobs that cannot pause, small bounds lose (1.25: 1.5% vs 2.2%), but bound 2 still wins (4.7%). 2020 and 2021 give the same ordering.

Replaying the real arrival stream in 12 zones is a second code path with real lengths. It realises 0.92-1.05 of the pooled bound. The peak GPU demand is 1.89x the cluster under 24 h and 1.16x under bound 1.25, so the tight bound also herds less, while bound 2 puts demand over the cluster in 19% of hours.

A side test was negative: Google PowerData2019 PDUs within a cell peak together (diversity factor 1.001-1.011). Carbon-aware synchronisation therefore has no oversubscription dividend to destroy.

`src/carbonshift/slowdown.py`, `scripts/slowdown_experiments.py`, `results/slowdown_*.csv`, `figures/slowdown.png`.

## 5ak. Burn in before you shift (F58)

Every carbon-aware model defers a job as a block. A job is not homogeneous in time: its first minutes carry the information (does it run at all?), its remaining hours carry the energy. On the Microsoft Philly GPU trace a third of GPU-hours end in failure, and the failure hazard falls steeply with age:

| Job age | Failures per job-hour | Conditional failure probability in band |
|---|---|---|
| 0-1 min | 2.77 | 4.4% |
| 1-5 min | 0.55 | 3.0% |
| 5-10 min | 0.14 | 1.1% |
| 1-4 h | 0.041 | 8.0% |
| 1-7 days | 0.004 | 24% |
| > 7 days | 0.0016 | 38% |

(right-censored Weibull shape 0.37: infant mortality). Reliability engineering answers a decreasing hazard with *burn-in*.

**Proposition (burn-in).** With N(p) failures revealed by age p and X(p) = Σ min(L_j, p) the exposure spent, dN/dX = h(p). If the hazard is non-increasing, N is concave in X, so the share of failures revealed by a burn-in of length p is at least the share of exposure it spends, for every p. Running the first p at arrival and deferring the remainder keeps ≈ 1 - e_r(p) of the saving, e_r the burn-in's share of *saving-weighted* energy.

| Burn-in p | GPU energy spent | Failures revealed at once | Saving kept (median / worst of 123 zones, 2022) |
|---|---|---|---|
| 2 min | 0.18% | 37% | 99.5% / 99.2% |
| 5 min | 0.40% | 45% | 98.9% / 98.2% |
| 10 min | 0.74% | 50% | 98.1% / 96.7% |
| 30 min | 1.9% | 55% | 95.2% / 91.9% |
| 60 min | 3.2% | 63% | 92.3% / 87.3% |

Under whole-job deferral (24 h slack) a failure is seen a mean 13.7 h later than if the job had run at once (median zone). With a 10-minute burn-in, 51% of failures are seen at once and the mean falls to 8.0 h (5.8 h with an hour). The naive closed form 1 - e(p) (99.3% at 10 min) overstates what is kept; the saving-weighted form is within 0.7 points of the per-job bound in every zone-year, because burn-in hours sit on short jobs, which save most per kWh. The Lorenz inequality holds at every p on the real trace even though the hazard has a bump at 30-60 minutes. 2020 and 2021 give no lower kept shares.

**Negative part.** Burn-in reveals only 0.09% of the *failed GPU-hours*: most wasted energy is in long jobs that fail late. Burn-in buys users time, not energy; the failed energy is a checkpointing problem.

**Rule.** Start every job at once, checkpoint after a few minutes, defer the tail. Slack belongs to the job's tail, not to the job.

`src/carbonshift/burnin.py`, `scripts/burnin_experiments.py`, `results/burnin_*.csv`, `figures/burnin.png`.

## 5al. The target eats the saving: shifting under a binding clean-energy target (F59)

**Question.** F49 found that where solar is built by free entry, carbon-aware shifting crowds solar *in*, and the long-run saving is 9-16x the short-run one. But most clean capacity is built to meet a quantity target: a renewable portfolio standard (a share of annual load), an integrated resource plan sized to an emissions target (the CPUC's 2023 Preferred System Plan targets 25 MMT for the electric sector in 2035), or a national share (EU RED III). What does a binding target do to the saving?

**Law (target waterbed).** Let the planner build the least solar k (today's profile x (1 + k)) with fossil output gas(k) <= Gamma, Gamma the flat world's output at the mandated build k_m. With load unchanged by shifting, an RPS share and an emissions target are the same constraint. If the target binds with and without the fleet, then LR = gas_f(k_m) - gas_s(k_T) = Gamma - Gamma = 0 exactly. The fleet crowds solar *out*: SR = ∫_{k_T}^{k_m} nu_s(k) SOL dk, so the cancelled solar output is dSOL = SR / nu_bar >= SR, where nu_s is the uncurtailed share of the marginal panel. Each claimed tonne becomes a procurement saving of LCOE / (nu_bar x m_gas).

**Evidence (CAISO 2021-24, F49 net-load-floor model).**

| | today's solar mandated (k_m = 0) | twice today's (k_m = 1) |
|---|---|---|
| short-run saving, 1 GW fleet (g / flexible kWh) | 5.6-11.0 | 90-126 |
| long-run saving | 0 (|LR/SR| < 5e-4) | 0 |
| solar cancelled per gas MWh avoided | 1.03-1.06 MWh | 2.2-3.9 MWh (up to 4.8 at 0.1 GW) |
| procurement saving per claimed tonne (LCOE $50) | $105-108 | $223-398 ($489 at 0.1 GW) |

With target and free entry together (today's solar mandated, merchant entry threshold swept over 0.85-1.15 x today's break-even), the long-run multiplier is 9-22x where the last panel is merchant and exactly 0 where it is mandated, and it collapses within 1-3% of the solar cost (`figures/mandate.png`). Two independent derivations agree: the integral of nu_s reproduces SR to 1e-4, and bisection on the daily LP gives the same cancelled build to 1e-5.

**Why it matters.** F40 (merchant storage, about 0.5x), F49 (merchant solar, 9-22x) and F59 (binding target, 0x) together say that the long-run carbon value of a carbon-aware shift is set by the policy instrument that builds the marginal clean MWh, not by the grid's hourly swing or by the choice of signal. Under a target, the honest claim is a cost saving to the planner, which becomes carbon only if the target is tightened in response. No hourly signal, average or marginal, can tell these regimes apart.

**Caveats.** There is one fossil fuel. With several fuels at different rates, the heat-rate part of a shift survives a binding target and only the curtailment part is undone. Real targets bind with a planning lag (CPUC IRP cycles are about two years) and are partly met by merchant entry, so real grids sit between the regimes. Congestion is ignored.

`src/carbonshift/mandate.py`, `scripts/mandate_experiments.py`, `results/mandate_*.csv`, `tests/test_mandate.py`, `figures/mandate.png`.

## 5am. Curtailment is a place, not a time (F60)

**Question.** Every curtailment-absorption result here (F24, F32, F40, F49, F59) and the "free energy in clean hours" argument in general treat curtailed renewable energy as a *system* resource that any flexible load reaches by drawing power in the right hour. CAISO labels every curtailed 5-minute interval with a reason: **System** (the balancing area is oversupplied) or **Local** (a transmission constraint traps the energy inside a pocket of the network). How much of the curtailment story survives once only reachable curtailment counts?

**Law (reachability).** With a pocket exporting over a line at its limit, one more MWh of load outside the pocket cannot raise the flow, so it is met by the marginal unit of the unconstrained remainder; one more MWh inside is met by a curtailed unit. Free energy reachable at location k in hour t = C_sys(t) + 1[k in pocket] C_loc(t). Outside every pocket the F24 model holds with C = C_sys, and timing buys nothing in a local-only hour (the nodal-pricing logic of Schweppe et al. 1988).

**Evidence (CAISO, labelled months: Apr-Dec 2022, 2023, 2024; F24 model with phi = 0.5, cap 1/0.70, 24 h slack, gas margin 490 g/kWh).**

| | 2022 (Apr-Dec) | 2023 | 2024 |
|---|---|---|---|
| curtailed (TWh) | 1.67 | 2.66 | 3.42 |
| local share | 78% | 78% | 92% |
| system (reachable anywhere, GWh) | 363 | 589 | 271 |
| hours with curtailment that have reachable curtailment | 55% | 48% | 50% |
| realised / claimed saving, flexible fleet outside pockets (0.1-2 GW) | 19-22% | 17-18% | 9-19% |
| inflexible fleet in a pocket with 10% of local curtailment beats the flexible fleet outside | 5/5 | 5/5 | 5/5 |

The 2024 split reproduces CAISO's own year-to-date report of 14 Dec 2024 (92.1% local). From 2023 to 2024 headline curtailment rose 29% while the reachable part fell 54%; the trapped part grew 52% (batteries absorb the system surplus, F32). At 1 GW in 2024 the part of the saving that timing adds is 1.3 g per kWh of load against a claimed 21.9; an inflexible fleet inside a pocket saves 27.9 (pocket holding 10% of local curtailment) to 95 g/kWh (all of it), against 12.5 for the flexible fleet outside. A herd following a "curtailment now" flag realises the same share of its claim as the coordinated fleet. Second derivation: the closed-form daily absorption bound (`curtailment.absorbable_daily`) equals the LP to within 0.5% for both reachable and total curtailment in every case.

**Why it matters.** The curtailment argument for carbon-aware computing, the one channel on which critics and advocates of marginal signals agree that the saving is real, is a siting argument, not a scheduling one. A scheduler cannot reach trapped energy at any hour, a system-wide carbon signal cannot tell trapped from reachable energy, and as batteries clear the system surplus the reachable share shrinks while headline curtailment grows. Claims should be made against the reachable (nodal) quantity; the lever is to put load behind the constraint (Next 10, *Curtail to Compute*, 2026; Chien et al.'s Zero-Carbon Cloud, 2015).

**Caveats.** CAISO's "Local" label does not say where the pocket is or how large it is, so the in-pocket share s is swept (1, 0.25, 0.1), not measured, and adding load in a pocket relieves the constraint (an in-pocket fleet's value falls as it grows, as in the s sweep). 2022 Q1 is unlabelled and dropped. The gas margin is constant (F24). Local-only hours are scored as having zero reachable curtailment, the lemma's case of one binding export constraint; meshed networks can make some local curtailment partly reachable from outside.

`src/carbonshift/congestion.py`, `scripts/congestion_experiments.py`, `results/congestion_*.csv`, `tests/test_congestion.py`, `figures/congestion.png`, `data/caiso/caiso_curtail_reason_{2022..2024}.csv.gz`.

## 5an. Patience is priced by capacity, not carbon (F61)

**Question.** Every result here takes the users' slack as given. Who buys slack, at what price, and what do they do with it?

**Law (price wedge).** With batch discount δ, compute price P per wall kWh and S grams saved per flexible kWh by 24 h of slack, carbon alone pays for the discount only at p* = δP/S; the wedge δP/(p_C S) factors as (P / electricity price) × (electricity price / carbon value). **Second law (who spends it).** A provider that sells slack for capacity water-fills its own load valleys (minimum Σ draw², any convex cost of load); that is a schedule optimised on the signal I (its own load), so by the F36 correlation law it keeps ≈ ρ(I, c) of the carbon optimum, ρ the within-day correlation of the human clock and the carbon signal.

**Evidence.**

| | 2020 | 2021 | 2022 |
|---|---|---|---|
| 24 h slack value, median zone (g per flexible kWh) | 43 | 46 | 48 |
| carbon value at $190/t (median, $/kWh) | 0.0082 | 0.0088 | 0.0091 |
| wedge at $3/GPU-h, median (min) | 130 (43) | 122 (29) | 118 (25) |
| break-even carbon price, median at $3/GPU-h; min at $1.5/GPU-h ($/t) | 24,700; 4,100 | 23,300; 2,800 | 22,300; 2,300 |
| hub zones where valley filling raises emissions | 30/45 | 35/46 | 36/46 |
| valley fill: pooled share of the carbon optimum kept | -0.20 | -0.29 | -0.35 |
| Spearman(kept, ρ); median abs(kept - ρ) | 0.98; 0.11 | 0.97; 0.12 | 0.97; 0.11 |

Model for the second half: inflexible load (1 - φ) I_t, I a raised cosine peaking 15:00 local with trough/peak 0.5, φ = 0.5, flexible work arrives on the same clock, local-day 24 h slack, cap = the carbon-blind peak. Valley filling raises emissions in solar and day-clean grids (CAISO keeps -0.49 to -0.63) and helps only where night is clean (Ontario, MISO, PJM, NZ, GB, IE, ERCOT). Sensitivity (2022): the share of zones raised is 70-78% for clock peaks at 12-17 h, any trough/peak in 0.3-0.8 and φ in {0.25, 0.5}; an evening clock peaking at 19 h flips it (26%). Re-derivation of S with the rolling 24 h LP (`facility.capped_shift`, 20 zones): 54.6 vs 53.1 g/kWh median (3%).

**Why it matters.** Patience is a market good, and carbon cannot buy it: at the social cost of carbon the slack the field assumes is worth well under 1% of the compute price, while the market pays 50% for it. Flexibility will therefore exist only as a by-product of capacity pricing (Steiner 1957; Boiteux 1960), and its carbon sign is decided by whether the provider's load valleys are the grid's clean hours: ρ(I, c), a number any provider can compute from its own load. On most grids they are not, and batch-style valley filling is the data-centre version of off-peak EV charging, which raises emissions wherever the night is dirtier (Weis et al. 2016; Miller et al. 2020).

**Caveats.** The human clock is a raised cosine, not a measured provider load; a global API serves users from many time zones, which flattens I and shrinks ρ toward 0 (and the harm with it). The batch discount may include price discrimination as well as capacity value, so it bounds the provider's value of slack from above only in a revealed-preference sense; the carbon value is the uncapped upper bound, so the wedge is a lower bound. Average (location-based) signal only.

`src/carbonshift/patience_price.py`, `scripts/patience_price_experiments.py`, `results/patience_price_*.csv`, `tests/test_patience_price.py`, `figures/patience_price.png`, `paper/sigmetrics/fig_patience_price.pdf`.

## 5ao. The discount is the emission: flexibility rewards and the rebound effect (F62)

**Question.** Every result here (and in Sukprasert et al.) holds the amount of work fixed. But slack is bought with a price cut (F61: 50% off for a 24 h window), and demand for compute is price elastic. Does the work induced by the discount emit more than shifting saves?

**Law (break-even elasticity).** Mean load 1, flexible share φ offered discount d, constant-elasticity demand Q = (1 - φd)^(-η), induced work in the same mix. The capped-shifting LP is homogeneous in load (F21), so emissions after the offer are Q times the claimed shifted emissions, and the offer cuts emissions iff

η < η* = ln(1/(1 - s)) / ln(1/(1 - φd)) ≈ s / (φd),

with s the relative saving the scheduler claims. The largest carbon-neutral discount at elasticity η is d_max = (1 - (1 - s)^(1/η))/φ. Classic Jevons backfire needs η > 1 because the price falls by the efficiency gain itself; a flexibility discount is decoupled from the carbon gain (φd = 25% vs s = 4-8%), so backfire starts at η ≈ 0.1-0.3. **Remedy (market design):** a revenue-neutral tariff, rebate d on flexible work and surcharge φd/(1 - φ) on inflexible work, keeps the average price and so first-order demand unchanged while keeping the price gap that buys flexibility.

**Evidence** (123 zones, φ = 0.5, d = 0.5, daily water-filling, proportional demand; batch-only demand in the last rows).

| | 2020 | 2021 | 2022 |
|---|---|---|---|
| claimed saving, median: uncapped; +42% headroom | 6.7%; 3.2% | 7.3%; 3.3% | 8.5%; 3.8% |
| η*, median (max): uncapped | 0.24 (1.10) | 0.27 (0.93) | 0.31 (1.08) |
| η*, median (max): +42% headroom | 0.11 (0.57) | 0.12 (0.46) | 0.13 (0.51) |
| zones that backfire at η = 1: uncapped; +42% | 99%; 100% | 100%; 100% | 98%; 100% |
| net change at η = 1, median: uncapped; +42% scaled; +42% fixed | +4.6%; +29%; +32% | +4.2%; +29%; +32% | +3.6%; +28%; +32% |
| rebound ratio at η = 1, median: uncapped; +42% scaled | 4.6; 10.1 | 4.2; 9.7 | 3.6; 8.5 |
| carbon-neutral discount at η = 1, median: uncapped; +42% | 13%; 6.4% | 15%; 6.7% | 17%; 7.6% |
| batch-only demand: η*, median, uncapped; +42% | 0.21; 0.09 | 0.23; 0.10 | 0.27; 0.11 |

Marginal accounting (48 US BAs with both signals, EIA-930, 2022): a schedule on the average signal saves 0.7% of marginal emissions, η* = 0.02 (98% of BAs below 1); a schedule on the marginal signal saves 23%, η* = 0.84 (half the BAs below 1). Measured LLM-API elasticities: ~1 short run (Demirer et al. 2025), 1.2-5.4 quarterly on OpenRouter.

**Second derivation.** The closed-form η* matches a bisection on the full water-filling schedule to 5e-8 (2022, uncapped and +42%). The claimed saving recomputed with the rolling-window Sukprasert deferral bound (1 h job, 24 h slack) gives a median η* of 0.302 vs 0.308 for day blocks (Spearman 0.998 across zones).

**Why it matters.** The carbon case for flexibility programmes is evaluated at fixed demand; the programmes themselves pay with price cuts several times larger than the carbon they buy. At any elasticity above about a quarter (an eighth with realistic headroom), the discount's induced work outweighs the shifting, so a carbon-aware batch tier sold at half price is, in carbon terms, a demand subsidy. The fix is in the price structure, not the scheduler: reward flexibility without lowering the average price (revenue-neutral tariff), or cap the discount at d_max (~7-17% at η = 1). This also corrects the reading of the AI-Jevons evidence: an elasticity near 1 leaves 'little room for Jevons' for efficiency gains (Demirer et al.), but it is 3-8x above the backfire threshold for flexibility discounts.

**Caveats.** Constant-elasticity demand and a single elasticity for all work; elasticities are from LLM APIs; part of the discounted demand may be diverted from other providers (leakage, which lowers the global rebound) or may displace synchronous use the model already counts; capacity built for induced demand carries embodied carbon not counted here (it would raise the rebound); location-based signal for the headline.

`src/carbonshift/rebound.py`, `scripts/rebound_experiments.py`, `results/rebound_*.csv`, `tests/test_rebound.py`, `figures/rebound.png`, `paper/sigmetrics/fig_rebound.pdf`.

## 5ap. An information battery's efficiency is its hit rate (F63)

Every model above defers known work. Work can also be *advanced*: precomputed, prefetched or cached in a clean hour in case it is needed later. Switzer and Raghavan call this an information battery. Speculation wastes the results nobody uses, so it is a battery whose round-trip efficiency is the hit rate p. A result prepared at intensity c_e and used with probability p costs c_e/p per used result, against c_l for computing it on demand. Speculation pays iff p > p* = k·E[c_e]/E[c_l], where k is the eager/lazy energy ratio. With an uncertain number D of needed results, the carbon-optimal stock is the newsvendor fractile F_D^{-1}(1 - p*). Preparing the mean backfires once CV(D) > (1 - p*)√(2π).

| 123 zones, 2020-22, human need clock | median p* | 10-90% | share p* > 0.90 (Li-ion) | share p* > 1 |
|---|---|---|---|---|
| cleanest hour, hindsight | 0.86 | 0.72-0.96 | 34% | 0% |
| cleanest hour, causal forecast | 0.94 | 0.85-0.99 | 69% | 2% |
| overnight 03:00 | 1.03 | 0.90-1.15 | 90% | 66% |

At a 50% hit rate, speculation raises emissions in every zone-year (median +87%). At 70% it raises them in 98%. In the median zone, with demand CV 0.5, the optimal stock is 37% of mean demand and saves 1.8%; preparing the mean emits 13% more than lazy computation. Speculation can pay only where energy is close to free. On CAISO in 2022, eager work run on the previous day's system-wide curtailment breaks even at p* = 0.08, 0.36 and 0.62 for 10, 100 and 1,000 MWh a day (0.76 on the grid signal); inside a congestion pocket (F60) the threshold falls to 0.002-0.16. On the marginal signal (53 US BAs) the median p* is 0.62. A Monte Carlo simulation of hit/miss items reproduces p* to 0.0015 in every zone. Rule: the carbon clock pays for at most about 6% of wasted work, so defer rather than prefetch, and speculate only on curtailment the load can reach or for energy efficiency (k < 1).

Files: `src/carbonshift/infobattery.py`, `scripts/infobattery_experiments.py`, `results/infobattery_*.csv`, `figures/infobattery.png`.

## 5aq. A carbon threshold is a server vacation (F64)

The commonest carbon-aware interface is a threshold: run when the grid is below X g/kWh. Under a threshold the grid's dirty spells are server vacations. A job arriving at a random hour lands in a spell with probability proportional to the spell's length (the inspection paradox), and waits out the rest of it. On hourly slots the exact mean wait is E[W] = Σ V_i(V_i+1)/2 / T, where V_i are the dirty-spell lengths. It is set by the second moment of the spell lengths, not by the share of clean hours. A clock rule with the same share q of runnable hours has one spell of 24(1-q) hours a day, so it waits 7.1 h at q = 25%.

| 120 zones, 2020-22, q = 25% | median mean wait | median p99 wait | median saving | saving per hour waited |
|---|---|---|---|---|
| annual threshold (hindsight quantile) | 61-72 h | 20-26 days | 18-19% | 0.21-0.26% |
| annual threshold, 24 h timeout | 13 h | 24 h | 5% (30-34% of the threshold's) | 0.36-0.46% |
| trailing-week threshold (causal) | 18-20 h | 5.4-5.5 days | 10-13% | 0.57-0.64% |
| 24 h deadline, persistence forecast (causal) | 11.5 h | 23 h | 6-8% | 0.52-0.70% |
| clock rule (cleanest 6 hours of day) | 7.1 h | 18 h | 6-7% | 0.86-1.05% |

The annual threshold waits 9-11x as long as the clock rule (10-90% of zones: 2-77x). Its p99 wait exceeds a week in 86-88% of zones. The longest 5% of dirty spells cause 86-88% of all waiting, and log wait tracks log(1 + CV² of spell length) at ρ = 0.93-0.94. Two thirds of the threshold's saving is bought with waits beyond a day, so an annual threshold is a seasonal shifter. With the same hindsight, a deadline rule (run in the cleanest hour of the next D hours) at the same mean wait saves 1.40-1.44x as much, beats the threshold in 92-95% of zones, and caps the wait at D - 1 hours. The exception is the EIA-930 marginal signal (48 BAs, 2022). Its regression MEFs are season x hour tables, so it is a clock by construction, and its spells are short (CV² 0.53, mean wait 4.5 h). The second derivation is a direct count of every arrival's wait, which matches the renewal identity exactly. A continuous-time Monte Carlo matches its closed form Σ V²/2T to 1.4%. Rule: give flexible work a deadline, not a threshold. If a threshold is kept, make it trailing (a week, not a year) and add a timeout, and report the p99 wait next to the saving.

Files: `src/carbonshift/vacation.py`, `scripts/vacation_experiments.py`, `results/vacation_*.csv`, `figures/vacation.png`.

## 5ar. The headroom is the oldest hardware: a mixed-vintage fleet makes the battery lossy (F65)

F22 treats a capped flexible workload as a lossless battery. That holds only if every unit of compute costs the same energy wherever it runs. Real fleets mix hardware generations, and an energy-aware operator fills its most efficient machines first, as a grid dispatches generators in merit order. The hourly energy E(L) = ∫₀ᴸ e(x)dx is then convex. The spare capacity that carbon-aware shifting fills is the oldest hardware, while the work it removes from dirty hours ran on newer machines. Moving one unit from hour d to hour c saves c_d e(x_d) − c_c e(x_c), so the battery's round-trip efficiency is η = e(x_d)/e(x_c), and a shift pays only if c_c/c_d < η. With two tiers (load up to 1 on the new generation, headroom h on one k times less efficient), η = 1/k. The vintage-aware optimum is economic dispatch: c_t e(L_t) is equal across interior hours.

| 123 zones, 2020-22, φ = 0.5, h = 0.2 | k = 1.1 | k = 1.25 | k = 1.5 | k = 2 | k = 3 |
|---|---|---|---|---|---|
| vintage-aware optimum, share of homogeneous saving kept (median) | 54% | 21% | 4% | 0.1% | 0% |
| F21 water-filling on the mixed fleet, share kept (median) | 36% | −59% | −218% | −536% | −1172% |
| zone-years where water-filling raises emissions | 31% | 78% | 96% | 100% | 100% |
| extra energy of water-filling | 1.4% | 3.5% | 7.1% | 14% | 28% |

Five yearly vintages, each r times less efficient than the next newer one: at r = 1.1 the aware optimum keeps 64% and water-filling 16%, which raises emissions in 42% of zone-years; at r = 1.2 the figures are 54% and −85% (82% raise). The aware optimum keeps about half here because shifting within one vintage band stays lossless. The median day's max/min intensity ratio is 1.31 (IQR 1.17-1.53); above that gap, even the aware optimum finds nothing to shift on the median day. Placing load pro rata on every machine makes the fleet homogeneous again, but that costs more energy than shifting saves (worse than the flat efficiency-first schedule in 88% of zone-years at k = 1.25). On the EIA-930 marginal signal (39 BAs, 2022), which swings more, the aware optimum keeps 46% at k = 1.25 and water-filling raises emissions in 56% of BAs. The second derivation is a closed-form pairing of the dirtiest removable units with the cleanest addable ones while c_d > k c_c. It matches the greedy to 1.8e-13 g, and a HiGHS LP matches on 40 real zone-days to 1e-15. Rule: before shifting, ask which machines the shifted work will run on. Shift only when the day's clean/dirty ratio beats the energy gap between the machines emptied and the machines filled. A carbon-aware fleet should keep its spare capacity homogeneous with its base, not old.

Files: `src/carbonshift/vintage.py`, `scripts/vintage_experiments.py`, `results/vintage_*.csv`, `figures/vintage.png`.

## 5as. The carbon signal has a time horizon, and the schedule mostly ignores it (F66)

Every carbon signal prices a kWh with a 100-year metric and an inventory-level methane leakage rate. Over 20 years methane warms 2.8x more per tonne (AR6), and measured US leakage is about three times the inventory (2.95%, Sherwin et al. 2024), so gas moves toward coal. Does the carbon-aware schedule depend on that choice? Emission factors are built from heat rates, combustion CO2, upstream CO2, leaked methane (gas) and coal-mine methane; at GWP100 and 1% leakage gas is 479 g/kWh (IPCC median 490) and coal 1,047; at GWP20 and 2.95%, 781 and 1,115.

**Exchange-ratio lemma.** With clean lifecycle factors set to zero, the intensity is f_gas x (gas share + r x coal share + ...), so any schedule that is linear in the signal depends on the horizon and leakage only through r = f_coal/f_gas. With no coal, they only rescale savings (F15). The OLS marginal signal is linear in the factors (MEF = sum f_f beta_f, beta_f the fuel's share of the margin), so the same holds. Parity r = 1 is at 5.7% leakage (GWP20) and 13% (GWP100).

| 46 US BAs x 2022-24 (138 BA-years), phi = 0.5, h = 0.2 | GWP20, 1% | GWP20, 2.95% (measured) | GWP20, 5.7% (parity) | GWP20, 9.6% (Permian) |
|---|---|---|---|---|
| r = f_coal / f_gas | 2.02 | 1.43 | 1.00 | 0.68 |
| GWP20 optimum kept by the GWP100 schedule, median (average signal) | 100% | 99.4% | 97.3% | 94.3% |
| same, worst tenth of coal BA-years (coal >= 10%) | 99.9% | 96.1% | 41% | -80% |
| BA-years where the GWP100 schedule raises 20-year warming | 0 | 0 | 1 | 13 |
| days whose cleanest hour differs (median) | 3% | 14% | 26% | 35% |
| saving in g CO2e vs the reference (median ratio) | 1.11 | 1.38 | 1.83 | 2.58 |
| BA pairs whose annual intensity order flips | 1% | 7-8% | 16-17% | 25-28% |

Why time is robust: within a day the coal-gas term carries a median 3% of the variance of log intensity (the rest is the fossil share, i.e. clean output), while across BAs it carries 18-29%. The 13 reversals are all in five coal-and-gas BAs with almost no wind or solar (JEA, SEC, LGEE, FMPP, SC), where the only within-day signal is which fossil fuel runs. The marginal signal agrees (99.5% kept at measured leakage; 1.46x larger savings). Second derivations: covariance identity vs direct scoring (5e-14 g), linear MEF vs direct regression (1.5e-12 g). The prediction that the schedule flips at measured leakage is rejected.

Takeaway: the controversy over gas methane does not reach *when* to compute; it reaches *how much* a shift is worth (in 20-year terms a third to a half more) and, more strongly, *where*. A scheduler on a grid with no clean output to chase is betting on methane and should not claim a saving.

Files: `src/carbonshift/horizon.py`, `scripts/horizon_experiments.py`, `results/horizon_*.csv`, `figures/horizon.png`, `data/eia930/fuelmix_{2022..2024}.csv.gz`.

## 5at. Flexible work is not flexible power (F67)

Every model here fixes a flexible share phi (0.5) and treats it as power a scheduler can move. What moves when work is deferred is only the power attributed to that work: servers keep their idle draw (F33) and the inflexible work keeps its cooling. Google's PowerData2019 traces report, per power domain, total power and the power attributed to production work ("estimated with interpolation of cpu utilization and idle / busy machine power"); the remainder is the power of non-production (batch, best-effort) work, an upper bound on the movable share.

| 54 Google power domains, May 2019 | median | IQR |
|---|---|---|
| movable share phi (non-production / total power) | 0.132 | 0.111-0.167 (max 0.253) |
| headroom h = 1/mean utilisation - 1 | 0.41 | 0.36-0.57 |
| h / phi | 3.2 | min 1.1 |
| coefficient of variation, batch vs production power | 0.25 vs 0.024 | |
| hour-of-day correlation of batch with production | +0.55 | > 0 in 72% of domains |

By homogeneity (F21), S(phi, h) = phi S(1, h/phi), so with h/phi near 3 the cap barely binds. Over 123 zones x 2020-22 (daily water-filling at each domain's measured phi and h, 19,440 zone-domain-years):

| | assumed phi = 0.5 | measured phi |
|---|---|---|
| saving, share of the phi = 0.5 claim (pooled) | 1 | **0.46** |
| share of its own uncapped ideal kept | 0.46 | 0.80 |
| value of +1 kW headroom (kg CO2/yr, median) | 121 | **22** |
| value of +1 kW flexible work / value of +1 kW headroom | 0.67 | **10.3** |
| capacity's Euler share of the saving (F35) | 55% | 24% |
| grid-only headroom repays its embodied carbon within 1 yr (F8) | 88% | 42% |
| backed headroom payback (median) | 1.2 yr | 6.8 yr |

Every year (2020, 2021, 2022) gives the same numbers to within 0.01. Second derivations: phi as an energy ratio equals the mean ratio; lenient flag handling gives 0.133; the full rolling-window LP at the median domain (20 zones) keeps 38% (day blocks 41%, sinc law 36%) and cuts the LP shadow price of headroom to 13% (day blocks 16%). Negative result on the way: the PDUs in a cell are already synchronised (diversity factor 1.001-1.018), so carbon-aware synchronisation spends no PDU-to-cell oversubscription diversity.

Takeaway: power is not what real carbon-aware shifting is short of; flexible work is. The facility results of F4/F7/F8/F12 hold for a fleet whose movable share is 0.5; in the one fleet that publishes the split, a kW of headroom is worth a fifth of what they say, and the lever is turning production work into deferrable work (re-tiering), not building power.

Files: `src/carbonshift/flexshare.py`, `scripts/flexshare_experiments.py`, `results/flexshare_*.csv`, `figures/flexshare.png`.

## 5au. Under a clean-energy target, the carbon signal is the fossil margin (F68)

F59 showed that a binding clean-energy target (an RPS or clean-energy standard that a planner builds to) undoes the clean part of a shift on a one-fuel grid: absorbing curtailment lets the planner build less solar. Real grids burn coal and gas, and a target pins how much clean energy is delivered, not which fossil fuel burns.

**Target lemma.** Hold total load fixed (a pure shift dL) and let a planner keep delivered clean energy fixed by scaling its marginal clean resource (output w_t). With beta_f the fuels' shares of the margin (Siler-Evans, season x hour), phi_t the fossil share of the margin, mu_t the intensity of the marginal fossil MWh and e_bar = sum w_t mu_t / sum w_t the intensity of the fossil the compensating clean MWh displaces,

    dE = sum_t dL_t m^T_t,   m^T_t = sum_fossil (F_f - e_bar) beta_ft = phi_t (mu_t - e_bar).

Total fossil energy is pinned, so the 'how much fossil' term, which is most of every signal's daily swing (F66: 97% of within-day log variance), drops out. On a gas-only grid m^T = 0 (F59's theorem).

46 US BAs x 2022-24 (138 BA-years, EIA-930 fuel mix, GWP100 factors, phi = 0.5, h = 0.2):

| | all | coal >= 10% (74) | coal < 10% (64) |
|---|---|---|---|
| marginal schedule: saving kept under a target (pooled) | **17%** | 23% | 4% |
| average schedule: share of BA-years where it *raises* emissions under a target | 47% | **59%** | 33% (all tiny) |
| best target-aware schedule / short-run marginal optimum (pooled) | 31% | 41% | 10% |

Out of sample (margins estimated on alternate weeks, scored on the others): 13% kept, 48% negative, 25% reachable. Within a day the average and target signals are uncorrelated in coal BAs (median r = -0.02) and choose the same cleanest hour on 3% of days (chance 4%): under a target, the average signal carries no information. Uncapped, the marginal schedule keeps 8%.

Second derivations: the lemma against an explicit merit-order grid with the target re-solved after each shift (200 synthetic grids: median relative error 1.5e-7, p95 3.7e-6; the short-run signal has the wrong sign on 21%); m^T from margin shares vs a direct per-bin regression (2e-13); covariance identity (3e-15); e_bar weighted by solar, wind or the annual fossil average (45-47% negative).

Takeaway: whether carbon-aware shifting saves anything depends on what builds the grid. Where a target binds, the signal to follow is the fossil margin (coal vs gas), not the clean share, and on a one-fossil-fuel grid there is nothing to follow. Threats: fleet-average factors per fuel (peaker vs combined-cycle switching would add to the surviving term), the target is assumed to bind, VRE is the planner's marginal resource.

Files: `src/carbonshift/fossilmargin.py`, `scripts/fossilmargin_experiments.py`, `results/fossilmargin_*.csv`, `figures/fossilmargin.png`, `tests/test_fossilmargin.py`.

## 5av. Patience has a longitude: who waits, and for what, by user time zone (F69)

A provider region serves users in many time zones, and users submit flexible work in their own office hours. Under a rolling slack a job's wait and its saving depend only on its submission hour relative to the region's clean window, so both are allocated by longitude. Model: 24 user groups (09-17 local, offsets -11..+12 h from the region's mean solar time), rolling 24 h slack, uncapped (F67).

45 hub zones x 2020-22 (135 zone-years), medians (IQR):

| | value |
|---|---|
| fleet mean wait | 12.0 h |
| longest / shortest group wait | 1.6x (1.3-2.3) |
| best / worst group saving per kWh | **2.6x** (1.8-3.9); CAISO 6.6x, AU-NSW 4.5x, JP-TK 4.4x |
| best / worst carbon per hour waited | 3.1x (1.7-5.6) |
| worst-served group is the region's own time zone (0/+1 h) | 53% of zone-years |
| cap every group's wait at the fleet mean: saving lost / waiting removed | 1% / 7-8% |
| one delay price keeping 90% of the saving: waiting removed (all / worst group / best group) | **43%** / 67-70% / 27-30% |

In CAISO 2022 local users wait 12.5 h to save 20 g/kWh; users 9 h east (Europe) wait 7.7 h and save 134. Delay is a flat tax, carbon a longitude dividend: on a solar grid the region's own working day is its clean window, so its own users have nothing to gain from waiting, yet the schedule makes them chase tomorrow's clean window about half the time.

Second derivations: the delay-capped schedule (Lagrangian with mixing at the breakpoint) equals an explicit HiGHS LP to 4e-14; the clock law (mean-day profile over a group's office hours minus the day's minimum, no schedule) ranks the groups' savings with Spearman 1.00. The clock law for delays fails (3-20 h sawtooth predicted, 8-17 h realised): jitter sets the wait, the clock sets the saving.

Takeaway: the carbon value of a user's patience is a property of (user longitude - region longitude). Set batch windows by submission hour, price delay instead of capping it, and do not ask the users whose working day is the clean window to wait. Threats: office hours and equal group weights assumed; uncapped; mean solar time.

Files: `src/carbonshift/tzfair.py`, `scripts/tzfair_experiments.py`, `results/tzfair_*.csv`, `figures/tzfair.png`, `tests/test_tzfair.py`.

## 5aw. The margin has a timescale: a clean region is clean for the load it already has (F70)

Temporal shifting reshapes a day and keeps its energy; spatial migration, siting and fleet growth add energy every day. Both are scored on one hourly signal, which assumes the generator answering a change does not depend on how long the change lasts. An energy-limited reservoir breaks that: it follows load within the day but cannot release extra water across days. Method: EIA-930 (via PUDL) hourly demand and net generation by fuel, 2022-24; net imports = demand - local generation (the reported interchange does not balance for BPAT); linear timescale bands (within the day; 1-7 days; 1-4 weeks; beyond a month); OLS response shares of each fuel and of imports, which sum to 1 exactly; consequential margin = lifecycle factors x shares + imports x the interconnection's margin in the same band.

| Hydro Northwest (10 BAs, hydro 68%, average 100 g/kWh) | < 1 day | 1-7 days | 1-4 weeks | > 1 month |
|---|---|---|---|---|
| hydro share of a demand change | 0.59 | 0.45 | 0.28 | 0.16 |
| net-import share | 0.34 | 0.43 | 0.66 | 0.70 |
| consequential margin, g/kWh | 131 | 284 | **419** | (772, snowmelt-confounded) |
| emissions regression (no import pricing) | unidentified | 300 | 445 | |
| first differences: hydro share | 0.76 | 0.44 | | |

Across 48 load-serving BAs the margin rises from the within-day to the days band in 81% (weeks 79%), median ratio 1.19 (1.27). Western interconnection 264 / 433 / 517 (average 314); Eastern 495 / 541 / 575 (average 382). The drop in hydro's share from the within-day to the weeks band grows with the hydro share of generation (Spearman 0.56). Each year separately the NW weeks margin is 397 / 447 / 525 against averages 85 / 99 / 129.

Consequence for spatial shifting: moving a persistent load from each of 11 large Western fossil BAs into the NW saves a median **78%** (358 g/kWh) on the average signal, 40% (189) on the days margin and **19%** (99) on the weeks margin, and nothing or less for 3 of 11 origins.

Takeaway: a clean region is clean for the load it already has. Score temporal shifting on the within-day margin and migration, siting and growth on a multi-week margin; no carbon API publishes one. Threats: shares are co-movements, not causal responses (weather moves neighbours' demand too); the beyond-a-month band carries snowmelt; 2024's import residual is large even for the whole West, so its levels are less reliable than the gradient, which holds every year; within-interconnection dispersion of the margin is only 10-20% smaller than the average's in the West, so this is a level shift and re-ranking, not a collapse of spatial differences; Canada and the Nordics are not in EIA-930.

Files: `src/carbonshift/timescale.py`, `scripts/timescale_experiments.py`, `results/timescale_*.csv`, `figures/timescale.png`, `tests/test_timescale.py`, `paper/hotcarbon/timescale.tex`.

## 5ax. Daylight saving time is the grid's own carbon-aware shifting experiment (F71)

Every carbon-aware saving is scored with a modelled signal, and no fleet's own shift is large enough to measure (F50). Twice a year, though, every clock-bound load moves one hour in UTC, by law and independent of the weather; Arizona keeps standard time. We compare the UTC-hour profiles of the 7 days before and after each of the six 2022-24 US transitions (EIA-930 via PUDL), subtract the same difference at placebo Sundays 2-4 weeks on both sides (a linear seasonal drift cancels exactly), and project the demand change on the one-hour shift of the pre-transition profile (the clock-bound share kappa). With that shift as the instrument, every source's response share is beta_s = <dG_s, T>/<dD, T>, and the shares sum to one by the balance identity.

| 13 large DST balancing authorities, 2022-24 | value |
|---|---|
| clock-bound share kappa (projection; second estimator: aligning lag) | **0.85** (0.84); IQR 0.61-0.98 |
| Arizona (no DST), 5 events | 4 of 5 with \|kappa\| <= 0.17; AZPS Nov 2024 an outlier |
| energy re-timed per day, all DST BAs | **86 GWh** (all US data centres could move at most 63) |
| fossil share of the response: DST instrument (90% CI) | **0.77** (0.60-0.91) |
| fossil share: within-day co-movement regression (F70 band) | 0.78 |
| fossil share of generation (what the average signal assumes) | 0.58 |
| solar + wind + nuclear share of the response | 0.09 |
| average-signal value of the re-timing, per moved kWh | **4.9 g** (water-filling: 38 g) |
| claimed effect / placebo SD of measured daily emissions | 0.003% / 5.3% (~500x) |

Takeaways. (1) The daily load shape every carbon-aware study shifts against is mostly a social clock, not the sun; California is the exception (0.35), consistent with behind-the-meter solar. (2) The regression margin, the basis of every marginal signal here, passes its first natural-experiment test; the average mix understates the fossil content of a moved MWh by a quarter. (3) Moving energy is not moving carbon: the largest re-timing in the economy moves more energy than all US data-centre flexibility and is carbon-invisible, because an hour is too short a distance against the clean window. Threats: six events; one-hour, within-day moves only; the hour-specific causal margin (and so the sign of DST's carbon effect) is not identified; EIA-930 hydro may include pumped storage for some BAs.

Files: `src/carbonshift/dst.py`, `scripts/dst_experiments.py`, `results/dst_*.csv`, `figures/dst.png`, `tests/test_dst.py`; `paper/hotcarbon/timescale.tex` (section 'A Natural Experiment').

## 5ay. The wires are not a carbon signal (F72, negative result)

**Question.** Carbon signals price a kWh at the generator; schedulers count kWh at the meter. Resistive losses are quadratic in load, so the marginal loss rate is about twice the average and follows load: the energy-efficiency literature's reason to shift load off-peak (Lazar & Baldwin 2011). Does scoring carbon-aware schedules with marginal losses change their value, their ranking of hours, or their fate under a clean-energy target?

**Model.** Variable losses l = a D², calibrated so they are lam_v of energy (2% for transmission-connected data centres, 3.5% for the full T&D system net of no-load losses). One more kWh at hour t costs 1 + mu_t kWh of generation, mu_t = 2 a D_t. The consequential saving splits exactly into the signal term, a *scale* term (mu_bar × signal saving: every kWh costs the average loss, so the schedule does not change) and a *timing* term mean m_t (mu_t − mu_bar)(1 − x_t), the only part that is a signal. A fleet of size F adds its own I²R, a F mean(x² − 1) ≥ 0.

**Evidence.** EIA-930 (PUDL) demand and fuel mix, 44-45 US BAs with ≥5% fossil, 2022-24 (133 BA-years), F68 signals, φ = 0.5, +20% headroom (`scripts/wires_experiments.py`, `results/wires_*.csv`):

| | transmission (2%) | T&D (3.5%) |
|---|---|---|
| wires share of the marginal-plan saving (pooled) | 3.5% | 5.9% |
| of which scale (average losses) | 106% | 106% |
| timing share of the saving (pooled) | −0.2% | −0.35% |
| BA-years where timing is negative | 63% | 63% |
| gain from a loss-aware plan | +0.16% | +0.39% |
| valley filler (schedule on demand): saving vs marginal plan | −11% | −9% |
| kept under a sales-based target: with wires / without | 17.6% / 17.8% | 17.5% / 17.8% |
| fleet's own I²R, uncapped ideal, fleet = 25% of BA load | 11% of saving | 19% of saving |
| same at +20% headroom | 1.0% | 1.6% |

Within a day the marginal signal and demand are weakly *negatively* correlated (median −0.14): the margin is cleanest, in these signals, when load is higher, so chasing the clean margin slightly raises losses (61% of BA-years), and the loss-minimising valley filler raises emissions (the night-time coal margin of Graff Zivin, Kotchen & Mansur 2014). Net load instead of demand as the flow proxy gives the same picture. Second derivations: the covariance identity (2e-12) and the exact quadratic loss change of a small fleet (median 0.4%).

**Takeaway.** The off-peak line-loss dividend does not carry over to carbon-aware computing. Losses scale all savings by the average loss rate and almost never re-rank hours; they matter only through a large fleet's own I²R when it concentrates its draw, i.e. in the uncapped ideal that F3 already rules out. Nodal loss factors (LMP loss components) are the open check.

## 6. Takeaways

1. The EuroSys'24 temporal upper bounds are also **power** upper bounds: reaching them assumes a facility can draw many times its average load. A useful practical bound is the **saving-vs-headroom curve**, which depends on the electrical design.
2. Headroom is the real currency. Stranded power capacity is common because facilities are provisioned for peak and redundancy. Carbon-aware schedulers should treat the *remaining electrical headroom* as the scarce resource. The marginal gram saved per extra kW of headroom falls steeply after about 50%.
3. The headroom curve sets operational savings against **embodied carbon and cost** of extra electrical plant. That trade-off connects to Ecovisor's idea of exposing power and energy to applications, and to CarbonScaler's elasticity.

## 7. Limitations

- Grid **average** carbon intensity is used, as in the paper. Marginal intensity can change conclusions.
- Forecasts are perfect. The paper estimates about a 3% loss at CarbonCast-level errors.
- Inflexible load is flat in the main model. Google's real load shapes change the result by at most 1.4% (fleet median) to 5.9% (most diurnal domain) of the saving, even in the worst alignment (Section 3).
- Flexible work is modelled as fluid and pre-emptible; long, non-parallel jobs would retain less. Migration and checkpoint overheads are ignored.
- Batteries are charged at grid average intensity, and degradation and the embodied carbon of extra headroom are not counted.
- The embodied factors come from a small number of EPDs: one or two per component, and switchgear has none. Server factors rest on assumed average power draws. The redundancy model treats failures as fleet-average events and ignores partial-module failures and cooling redundancy.
- The GPU numbers come from one laptop-class Apple chip running two small 4-bit models. They show the shape of the batch curve, not data-centre accelerator numbers. Background apps were running during the measurement, which is why whole-system power is reported only as an upper bound.

## 8. Next steps

1. Use a real facility load shape and per-cluster power caps, such as the Google power-trace data, in place of the flat base load.
2. Add a joint spatial-temporal model in which each region has its own power cap, so that low-carbon regions saturate.
3. Make the trade-off explicit: the embodied carbon of extra transformer, UPS and generator capacity against the operational carbon saved, giving a carbon-optimal headroom.
4. Model facility-aware control in an Ecovisor-style virtual energy system that exposes "power budget" alongside "carbon signal" to applications.
5. Repeat the batch-size study on a data-centre GPU (an A100 or H100 with `nvidia-smi` power capping), adding a power-cap sweep. The question is whether "batch first, then shift" holds when the chip itself is capped.

## 9. Interactive explorer

`carbonshift-web` serves a small app for experimenting with every model in this report: pick a grid region and slide the job length, slack, flexible share, power headroom, battery size or LLM batch, and the results update live. See the README for its security design.

## Reproducing

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest              # 124 tests
.venv/bin/python scripts/reproduce.py   # ~20 s; results/repro_*.csv, figures/repro_*.png
.venv/bin/python scripts/facility_experiments.py  # ~80 s; results/facility_*.csv, figures/facility_*.png
.venv/bin/python scripts/llm_power_batch.py       # ~20 min, Apple Silicon + `brew install macmon`
.venv/bin/python scripts/redundancy_experiments.py # ~2 min; shadow prices, embodied payback, redundancy dividend
```
