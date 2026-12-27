# Phase 6 forecast scenarios and uncertainty evaluation

The seed 42 demonstration generated **160 stochastic scenarios** and **24 deterministic scenarios** across two issue times and four nominal demand levels. The held-out July check measured **87.29%** coverage for pooled demand, **89.22%** for delivered energy, and **90.72%** for elapsed duration against nominal 90% interval targets. B1 and B2 each accepted the same yielded synthetic requests in eight compatibility cases, with **zero constraint violations** in all 16 runs. The eight frozen pipeline and metadata files matched their original checksums.

## Inputs and information boundaries

The production generator uses the frozen calendar-only A2 forest for pooled counts and the frozen B and C regressors for delivered energy and elapsed recorded duration. A1 remains a historical one-step forecaster. Phase 6 used the A1 July file for residual diagnostics only. No realised virtual-station future requests or August–September test records entered calibration, scaling, forecast generation or parameter choices.

| Calibration input | Rows | Fields verified and used |
| --- | ---: | --- |
| A2 demand | 2,976 | `timestamp`, `actual`, `predicted`, `residual`, `absolute_error`, task/model labels and July selection flags |
| A1 demand | 2,976 | Same observation grid and actual targets as A2 |
| Energy and duration | 989 each | `session_start`, integer `source_row_id`, `actual`, `predicted`, `residual`, `absolute_error`, venue and charger metadata |
| Matched energy–duration | 989 | Shared source ID, start time and category fields, and paired `residual_energy` and `residual_duration` with their corresponding observations and predictions |

CSV timestamps are text parsed as timezone-naive clock times. Demand observations and source IDs are integers. Predictions, signed residuals, absolute errors and both session targets are numeric. Metadata carries string venue labels and integer charger-type and operator codes. The loader checked every residual as **observed minus predicted** and cross-checked both saved session residual files against the paired file. It joined the cleaned sessions by source row ID, verified the shared start and observed outcomes, and required the recorded session end to precede 1 August. It checked the July A2, B and C predictions against the frozen models. [Phase 5 models and calibration](ml_model_evaluation.md).

The API accepts an issue time, horizon, nominal demand, station configuration, development seed and scenario count. It supplies only the eight future arrivals boundaries `t+15` through `t+120` minutes in the default configuration. The scenario interface stays independent of the Phase 3 actual generator. Already-arrived waiting and connected vehicles remain in the live station state with their declared attributes. The generator creates a separate forecast bank that can be held fixed when comparing decisions. Its RNG uses a forecast namespace and separate streams for demand blocks and vehicle attributes, independently of the realised demand generator and candidate policy choices.

## Pooled-to-virtual demand and uncertainty

The complete training grid contained **6,034 pooled starts over 243 days**, including zero-count intervals and intervals before lag warm-up. The historical daily mean was **24.8313 starts**. For each interval, both the point forecast and the sampled deviation are mapped through the resulting linear scale after clipping the adjusted pooled count at zero.

| Virtual demand level | Nominal arrivals/day | Multiplier |
| --- | ---: | ---: |
| Low | 15 | 0.60408 |
| Normal | 25 | 1.00680 |
| High | 40 | 1.61087 |
| Stress | 60 | 2.41631 |

The nominal level is an external demand assumption. It sets the profile’s scale and does not impose an exact daily or horizon total. The statistical demand reference uses the complete training mean for the same weekday and interval, and falls back to the overall training interval mean for an unseen slot. Its deterministic mode receives no residual adjustment.

For every forecast day, the stochastic generator draws one complete July calibration day with the same day of week if at least **three** are available. Otherwise it tries the same weekday/weekend group with that minimum, then all July days. It uses the requested time-of-day slots in their original order. A forecast crossing midnight draws a separate block for the next date. For each slot, it uses `max(0, pooled prediction + July residual) × multiplier`. Stochastic rounding takes the floor and adds one with probability equal to the fractional part. It preserves the expectation conditional on the scaled input. There is no second noise layer. Point configurations round cumulative expected arrivals half-up and difference the rounded sequence, keeping horizon rounding error within 0.5 arrivals.

## Paired session errors and vehicle requests

The hypothetical site uses **public area**, charger speed class **0**, and operator category **1**. Category 1 was the modal operator among training sessions with that venue and speed class. This supplies ML feature values for the assumed site. Power ratings and efficiency come from the existing station configuration.

Each stochastic vehicle receives both errors from **the same sampled July session**. Sampling uses the vehicle’s six-hour clock band if it contains at least **30** pairs, with the full paired pool as fallback. The production July pool has 989 pairs. The energy floor is **0.01 kWh** and the duration-proxy floor is **1 minute**. Large positive residuals remain in the pool. Synthetic power is sampled from **3.7, 7 and 11 kW** for stochastic vehicles and cycled through that order for point vehicles. The latest eligible departure is the arrival plus `max(elapsed-duration proxy, minimum feasible charging time) + 30 minutes`, rounded upward to the next interval. Feasible charging time accounts for vehicle, point and site limits and efficiency. This allows individual completion with immediate solo charging while leaving competing requests subject to shared capacity. Deadlines after the arrivals horizon stay in the bank and the compatibility runs continue through them.

| Mode | Demand | Vehicle attributes |
| --- | --- | --- |
| `RAW_POINT` | Unadjusted A2 expected counts, scaled and cumulatively rounded | Frozen B/C point values with positive floors and deterministic power cycling |
| `CALIBRATED_POINT` | Expects the nonnegative count over matching July day-slot residuals, then scales and cumulatively rounds | Expects the floored adjusted values over the eligible paired pool and cycles power |
| `UNCERTAINTY_AWARE` | Twenty equally weighted day-block paths, scaled and stochastically rounded | One matched residual row per vehicle and random draws from configured power options |
| `STATISTICAL_REFERENCE_POINT` | Training weekday-and-slot mean, scaled and cumulatively rounded | Same B/C and power assumptions as `RAW_POINT` |

The synthetic requested-energy attribute is derived from predicted **delivered** energy. The duration proxy is derived from **elapsed recorded session time**. The simulator-facing deadline is a separate constructed attribute.

## July diagnostics

| Residual | July rows | Mean | SD | P5 / median / P95 |
| --- | ---: | ---: | ---: | --- |
| A2 pooled starts per interval | 2,976 | +0.0606 | 0.5841 | −0.450 / −0.110 / +1.461 |
| A1 pooled starts per interval | 2,976 | +0.0525 | 0.5829 | −0.491 / −0.108 / +1.434 |
| Delivered energy, kWh | 989 | +1.487 | 13.687 | −15.855 / −1.449 / +30.738 |
| Elapsed duration, min | 989 | +8.864 | 135.110 | −158.860 / −19.671 / +294.368 |

Positive means indicate underprediction on average, while the negative medians and long positive tails show why a single shift would miss the observed error shape. The paired session errors had Pearson **r = 0.8850**. A2 residual autocorrelation was **0.0115** at 15 minutes, **0.0060** at one hour, **0.0205** at two hours, and **0.0596** at one day. These are weak linear correlations. Day blocks preserve the empirical within-day patterns and time-of-day variation without assuming independence or claiming strong persistence. The [ACF export](../outputs/results/uncertainty/demand_residual_autocorrelation.csv) covers lags 1–96 for both demand models.

### Historical interval coverage

The diagnostic used the first **21 July days** to form residual pools and **July 22–31** to evaluate intervals. It used 2,016 early demand bins and **651 paired early sessions** with ends before midnight on July 22. Four early-starting sessions crossed that outcome cutoff and were excluded. The evaluation used 960 later bins and 334 later sessions. Intervals take the inclusive empirical 5th and 95th inverse-CDF quantiles of the floored adjusted draws in the eligible pool. Demand coverage uses **pooled historical counts** before virtual scaling and stochastic rounding. The scenario-bank plot shows separate nominal bands for **synthetic integer arrivals**. These bands have no measured coverage at a physical station and are pointwise rather than joint horizon intervals.

| Historical target | Covered / evaluated | Observed coverage | Mean interval width | Median width |
| --- | ---: | ---: | ---: | ---: |
| Pooled starts per 15 minutes | 838 / 960 | 87.29% | 0.702 starts | 1.000 starts |
| Delivered energy | 298 / 334 | 89.22% | 40.642 kWh | 38.605 kWh |
| Elapsed duration | 303 / 334 | 90.72% | 392.903 min | 359.512 min |

The observed duration coverage comes with a mean width of about 6.55 hours. Coverage near the nominal target alone says little about the usefulness of these intervals for decisions. Each historical interval uses a small eligible sample from one month, and dependence among observations reduces the effective information. The production bank used the full July pool after the method was fixed. [Held-out interval results](../outputs/results/uncertainty/heldout_july_intervals.csv).

## Demonstration results and compatibility

The synthetic issue date was Monday **6 January 2025**, at **07:00 and 17:00**. Each stochastic entry summarises 20 scenarios. Point entries are rounded counts within the same 120-minute horizon.

| Issue | Nominal level | Raw point | Calibrated point | Weekday-slot point | Stochastic mean ± SD | Stochastic range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 07:00 | Low | 2 | 3 | 2 | 2.15 ± 2.08 | 0–7 |
| 07:00 | Normal | 3 | 4 | 3 | 3.45 ± 2.58 | 1–9 |
| 07:00 | High | 5 | 7 | 5 | 5.70 ± 4.69 | 1–16 |
| 07:00 | Stress | 8 | 10 | 8 | 8.50 ± 6.82 | 2–24 |
| 17:00 | Low | 3 | 4 | 2 | 3.85 ± 1.60 | 2–8 |
| 17:00 | Normal | 5 | 7 | 4 | 6.15 ± 1.81 | 4–10 |
| 17:00 | High | 7 | 11 | 6 | 10.00 ± 2.68 | 7–16 |
| 17:00 | Stress | 11 | 16 | 9 | 14.90 ± 3.86 | 11–23 |

Across all stochastic banks, **272 of 1,280** adjusted interval values fell below zero before clipping (**21.25%**). Clipping raised the summed scaled fractional count from **1,074.79** to **1,087.14**. Stochastic rounding yielded **1,094** synthetic vehicles, a realised difference of **+6.86** from that fractional total. Four scenarios had zero arrivals. In the point banks, raw, calibrated and reference generated **44**, **62** and **39** vehicles, respectively. Each point scenario stayed within 0.5 of its fractional horizon total. The calibrated increase includes both the residual distribution and the effect of the zero floor.

The 1,094 stochastic vehicles had mean requested energy **18.09 kWh**, with median **14.94** and P5–P95 **2.31–43.77 kWh**. The mean duration proxy was **176.49 minutes**, with median **157.31** and P5–P95 **14.22–388.16 minutes**. The energy and duration floors affected **23** and **33** vehicles respectively (**2.10%** and **3.02%**). The sampled paired errors had Pearson **r = 0.901** across the exported stochastic vehicles. Conditional clock bands and repeated draws explain why that value differs from the correlation of the full July pool. **1,069** stochastic deadlines exceeded their arrival forecast horizon. All exported deadlines were preserved. The latest among all modes was **15:30 on 7 January**.

B1 and B2 ran on the identical first stochastic draw in each of the eight banks. The stress draws each contained 23 requests. B1 and B2 completed 10 and 11 in the morning draw, and 11 and 13 in the evening draw. These results establish that both policies accept the same generated requests and satisfy the simulator’s structural checks. They do not measure the benefit of using a forecast to choose decisions or establish a policy ranking. [Matched compatibility results](../outputs/results/uncertainty/simulator_compatibility.csv).

## Verification, outputs and next phase

All **77 tests** passed, including 14 new tests. Checks cover paired sampling, block order, the midnight boundary, strictly future arrivals, positive floors, seeded count conversion, physical feasibility, and compatibility. Two complete seed 42 runs reproduced all 11 result files byte-for-byte. The source models were used for inference only.

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m scripts.generate_forecast_scenarios --seed 42
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

- Scenario outputs include the [profiles](../outputs/results/uncertainty/forecast_profiles.csv), [synthetic requests](../outputs/results/uncertainty/synthetic_vehicle_requests.csv), [scenario metrics](../outputs/results/uncertainty/scenario_metrics.csv), [bank statistics](../outputs/results/uncertainty/bank_summary.csv) and [interval bands](../outputs/results/uncertainty/scenario_interval_bands.csv).
- Evaluation outputs include the [residual summaries](../outputs/results/uncertainty/residual_summary.csv), [ACF](../outputs/results/uncertainty/demand_residual_autocorrelation.csv), [historical intervals](../outputs/results/uncertainty/heldout_july_intervals.csv), [coverage and widths](../outputs/results/uncertainty/heldout_july_coverage.csv), [compatibility runs](../outputs/results/uncertainty/simulator_compatibility.csv) and [configuration and hash metadata](../outputs/results/uncertainty/generation_metadata.json).
- Figures show [A2 point demand](../outputs/figures/uncertainty/01_calendar_point.png), [raw versus calibrated demand](../outputs/figures/uncertainty/02_raw_calibrated_demand.png), [arrival trajectories](../outputs/figures/uncertainty/03_demand_trajectories.png), [scenario interval bands](../outputs/figures/uncertainty/04_scenario_interval.png), [paired errors](../outputs/figures/uncertainty/05_paired_residuals.png), [synthetic requested energy](../outputs/figures/uncertainty/06_synthetic_request_energy.png), [duration proxies](../outputs/figures/uncertainty/07_synthetic_duration_proxy.png) and [July interval coverage](../outputs/figures/uncertainty/08_july_heldout_coverage.png).

The bank API is ready for controlled optimisation comparisons. Keep observed vehicle state separate, generate one forecast bank per decision context, and evaluate all candidate decisions on that same bank. Compare the four forecast modes against matched realised requests using independent demand and forecast seeds. One pooled July residual month and 20 draws per bank provide limited evidence about tail behaviour, seasonality and small-site demand. Check sensitivity to the scaling and the deadline buffer before interpreting comparative results. Seeds **1000–1019** remain reserved for final simulation evaluation.
