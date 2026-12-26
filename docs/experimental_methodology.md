# Experimental methodology

## Research question and unit of comparison

The study asks how forecasting and simulation-based policy search change charging service as demand rises. The primary Phase 9 endpoint is the realised composite cost of G5 versus B1 on stress-demand days. One paired unit is one held-out seed at one demand level. Each method faces the identical synthetic request set and observation window for that seed and level. Interval observations and forecast-bank cases are components of a run. [Frozen protocol](../reports/final_evaluation_protocol.md)

## Protocol

| Part | Fixed design |
| --- | --- |
| Required runs | 20 final seeds, 1000–1019, × 4 demand levels × 12 methods = 960 |
| Demand | 15, 25, 40 or 60 realised requests per synthetic day |
| B1–B6 | FCFS, earliest deadline first and least slack time, each paired with capped equal share or deadline-based power |
| G0–G3 | Rolling GA with observed-only, statistical point, raw ML point or calibrated ML point inputs |
| G4–G5 | Rolling GA with the same stochastic forecast settings. G4 uses mean cost and G5 uses risk-weighted mean and tail. |
| Separate comparator | 20 stress-only rolling random-search runs on the same realised requests. Shadow GA unique-evaluation budget matched per context. |
| Search preset | Population 8, generations 3, elites 2, tournament size 3, 120-minute forecast horizon and 10 stochastic cases when future slots are available |
| Seed isolation | A separate realised seed samples training pairs. The final engine derives the forecast context seed with the documented offset; forecast and evolution streams are separate. Development interfaces guard seeds 1000–1019. |

Forecast banks are keyed by issue time, mode and applicable horizon and count within a case. G4 and G5 use matching banks at common issue times. New arrivals are hidden until the simulator clock reaches their scheduled boundary. Running a forecast candidate neither advances the realised simulator nor replaces known requests with estimates. [Final configuration](../config/final_evaluation_config.json) · [Integration report](../reports/integration_evaluation.md)

## Measures and analysis

- **Service.** The analysis reports mean and P95 waits, satisfaction, energy shortfall and the composite service cost. Wait to departure is counted for an unadmitted vehicle. Satisfaction uses all realised requests as the denominator. Energy shortfall uses all requested kWh.
- **Safety.** The per-run audit checks charging-point occupancy, power caps, deadline eligibility and energy accounting. Run and request identities are checked before analysis. A confirmed failed audit does not enter the archived completed results.
- **Cost of computation.** The analysis records trigger counts, unique fitness evaluations, scenario rollouts and wall time. Median wall times help contextualise spikes observed during parallel execution. Forecasts and searches take place only when their policy and state require them.
- **Statistics.** Compute candidate minus reference inside each matched seed. Summarise the mean and median difference and seed-level win, tie and loss counts. Resample paired seed differences 10,000 times using the frozen bootstrap seed, then take the 2.5th and 97.5th percentiles. Secondary comparisons are exploratory and have no multiplicity adjustment. [Statistical analysis](../src/statistical_analysis.py) · [Final report](../reports/final_evaluation_report.md)

## Frozen findings

| Stress result | B1 | G5 |
| --- | ---: | ---: |
| Mean realised service cost | 0.370112 | 0.365431 |
| Fully satisfied | 71.50% | 77.58% |
| Mean wait | 42.375 min | 41.300 min |
| P95 wait | 152.550 min | 163.875 min |
| Mean unmet energy | 91.51 kWh | 79.70 kWh |

G5 won 12 of 20 matched stress days on the primary metric. The mean paired difference was **−0.004681**, with a 95% interval of **[−0.012320, +0.003112]**. The interval includes zero. The service metrics show a trade-off, with more satisfied customers and less unmet energy alongside longer P95 waits. Risk-neutral G4 recorded the lowest observed mean stress cost, **0.360912**. The separate random-search comparison had a mean R5 minus G5 difference of **−0.003430** and a 95% interval of **[−0.009866, +0.002261]**. All 960 primary and 20 comparator runs passed the physical constraint audit. [Primary results and audits](../outputs/results/final/) · [Separate random-search comparison](../outputs/results/final/random_comparator/)

The predictive results and realised control outcomes answer different questions. Historical A2 errors are modest improvements over the weekday-slot reference in MAE, with slightly higher RMSE. The stress-day ablation intervals for raw forecasting versus observed-only and statistical point forecasting include zero. The evidence therefore supports service comparisons in this virtual station and leaves the reliability of forecast gains uncertain.

## Reproduction and artifact boundaries

Use the existing frozen archive for the dashboard and the demonstration. The [README's Phase 9 commands](../README.md#reproduce-phase-9-final-evaluation) document validation, checkpoint resume and analysis. The final runner verifies saved input and configuration SHA-256 hashes, plus its 960-run case inventory. The separate development dashboard uses its own output directory. See the [demonstration guide](demonstration_guide.md) for the Phase 10C verification and known limits.
