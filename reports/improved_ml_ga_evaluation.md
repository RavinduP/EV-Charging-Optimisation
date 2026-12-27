# Phase 12C · Independent comparison of versioned ML–GA systems

The evaluation completed all **280** policy runs across **40** synthetic realised request sets. The primary comparison is G5-E minus G5-R for stress-demand realised weighted cost.

The mean paired difference was **-0.000205** with a 95% interval of **[-0.008535, +0.008561]**. The interval crosses or touches zero. The study does not establish a reliable difference in mean realised cost.

## Research question and frozen design

Phase 11 compared feasible prediction features and configurations. Their historical accuracy differences were small and varied by target. Phase 12A recalibrated the forecast residual pools of the refitted models. This experiment tests if those changes affect realised station service under fresh simulation seeds. The earlier pilot uses seed 42 and remains separate. [Historical refits](ml_final_model_evaluation.md) · [Calibration](ml_uncertainty_comparison.md) · [Pilot](ml_ga_integration_report.md)

| Version | Demand A2 | Energy B | Duration C | Residual pool |
| --- | --- | --- | --- | --- |
| O · original_phase9 | Archived calendar forest | Archived boosting | Archived boosting | Phase 6 July |
| R · refitted_control | A2-03 | B-02 | C-02 | Phase 12A July, original configurations refitted through June |
| E · experimental_ml | A2-11 | B-07 | C-07 | Phase 12A July, experimental configurations refitted through June |

B1 is first-come, first-served with capped equal-share power. G4-O, G4-R and G4-E minimise mean forecast rollout cost. G5-O, G5-R and G5-E use the same GA with 75% mean forecast cost and 25% upper-tail forecast cost. The forecast tail averages the worst ceil(0.10 × N) scenarios, one for a ten-scenario bank.

Seeds 2000–2019 were used for high (40 arrivals) and stress (60 arrivals) demand. Each matched group shared one fingerprinted realised request set, generated on the synthetic date 1 January 2025 from the original training-only calibration. Every policy started from an empty station, with a 24-hour admission window and an observation window through the last deadline. Generating the forecast and evolving the GA uses distinct deterministic namespaces. Bank generation receives the public issue context. Known requests stay in the observed snapshot, and future actual requests enter the station only at arrival.

The fixed station has eight 11 kW ports, a 50 kW site limit, 15-minute intervals, 100% charging efficiency and vehicle limits of 3.7, 7 and 11 kW. The GA uses six weights, eight candidates, three generations, two elites and a tournament of three. Forecast banks have up to 120 minutes of future arrivals and ten stochastic scenarios while arrivals remain possible. The existing contention rule controls search frequency.

Realised cost is 0.25 × mean wait / 120 + 0.15 × P95 wait / 120 + 0.40 × unmet energy fraction + 0.20 × unsatisfied vehicle fraction. The realised cost scores the executed day. Forecast fitness scores candidate actions on synthetic rollouts. Historical accuracy and forecast interval coverage measure separate targets.

[Frozen protocol and fingerprints](../outputs/results/ml_experiments/phase12c/experiment_protocol.json) · [Scenario fingerprints and windows](../outputs/results/ml_experiments/phase12c/scenario_fingerprints.csv)

## Realised operational outcomes

Each table entry is the mean across 20 runs at its demand level. Full means, medians, sample SDs, ranges and intervals are available for all operational and workload metrics.

| Demand | Policy | Cost | Mean wait (min) | P95 wait (min) | Satisfied (%) | Unmet (kWh) | Port use (%) | Peak (kW) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| high | B1 | 0.09645 | 8.38 | 52.12 | 95.00 | 6.87 | 44.68 | 49.82 |
| high | G4-O | 0.08311 | 7.63 | 45.41 | 96.12 | 4.89 | 44.78 | 49.82 |
| high | G5-O | 0.08329 | 7.69 | 45.56 | 96.25 | 5.08 | 44.77 | 49.82 |
| high | G4-R | 0.08367 | 7.67 | 46.16 | 96.38 | 4.96 | 44.76 | 49.82 |
| high | G5-R | 0.08324 | 7.67 | 45.52 | 96.25 | 5.15 | 44.77 | 49.82 |
| high | G4-E | 0.08267 | 7.65 | 46.12 | 96.75 | 4.60 | 44.79 | 49.82 |
| high | G5-E | 0.08123 | 7.61 | 44.77 | 96.62 | 4.73 | 44.79 | 49.82 |
| stress | B1 | 0.36212 | 41.48 | 148.05 | 71.83 | 94.09 | 59.51 | 50.00 |
| stress | G4-O | 0.35385 | 40.15 | 157.12 | 78.25 | 83.40 | 59.92 | 50.00 |
| stress | G5-O | 0.35308 | 40.26 | 154.20 | 77.00 | 83.76 | 59.85 | 50.00 |
| stress | G4-R | 0.35209 | 40.14 | 154.95 | 77.83 | 83.74 | 59.91 | 50.00 |
| stress | G5-R | 0.35416 | 40.14 | 154.99 | 77.00 | 84.72 | 59.86 | 50.00 |
| stress | G4-E | 0.34878 | 40.00 | 152.96 | 78.08 | 83.65 | 59.94 | 50.00 |
| stress | G5-E | 0.35396 | 39.98 | 157.12 | 78.00 | 83.30 | 59.89 | 50.00 |

[Run metrics](../outputs/results/ml_experiments/phase12c/final_run_metrics.csv) · [Full summary](../outputs/results/ml_experiments/phase12c/final_summary.csv) · [Figures](../outputs/figures/ml_experiments/phase12c/)

## Primary matched stress contrast

| Pairs | G5-E mean | G5-R mean | Mean difference | Median difference | Difference SD | 95% interval | Wins / ties / losses | Relative cost reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 0.353960 | 0.354165 | -0.000205 | -0.002772 | 0.019810 | [-0.008535, +0.008561] | 12 / 2 / 6 | +0.06% |

Differences are candidate minus reference. Negative realised cost differences favour the candidate. The percentile interval uses 10,000 resamples of paired scenario seeds, with bootstrap seed 4607. The relative reduction uses the reference mean as denominator. Whole seed pairs are the units of inference. Individual EVs and forecast rollouts do not supply extra independent observations.

[Primary statistics and the 20 differences](../outputs/results/ml_experiments/phase12c/primary_comparison.json)

## Secondary comparisons and realised risk

These cost intervals and the additional operational comparisons are exploratory. Satisfaction differences use percentage points. A positive cost difference favours the reference.

| Demand | Policy | Reference | Mean cost difference | 95% interval |
| --- | --- | --- | --- | --- |
| high | G5-E | G5-R | -0.002016 | [-0.008729, +0.002662] |
| high | G5-E | G5-O | -0.002063 | [-0.008732, +0.002571] |
| high | G5-R | G5-O | -0.000047 | [-0.000210, +0.000117] |
| high | G4-E | G4-R | -0.001006 | [-0.008714, +0.004021] |
| high | G4-E | G4-O | -0.000447 | [-0.007946, +0.004926] |
| high | G4-R | G4-O | +0.000559 | [-0.000155, +0.001830] |
| high | G5-O | G4-O | +0.000175 | [-0.000031, +0.000428] |
| high | G5-R | G4-R | -0.000430 | [-0.001816, +0.000398] |
| high | G5-E | G4-E | -0.001440 | [-0.003893, +0.000258] |
| high | G4-O | B1 | -0.013331 | [-0.021196, -0.006311] |
| high | G5-O | B1 | -0.013156 | [-0.020920, -0.006242] |
| high | G4-R | B1 | -0.012772 | [-0.020822, -0.005397] |
| high | G5-R | B1 | -0.013203 | [-0.020939, -0.006324] |
| high | G4-E | B1 | -0.013779 | [-0.022739, -0.005580] |
| high | G5-E | B1 | -0.015219 | [-0.024056, -0.006973] |
| stress | G5-E | G5-O | +0.000881 | [-0.004901, +0.007465] |
| stress | G5-R | G5-O | +0.001086 | [-0.005199, +0.009682] |
| stress | G4-E | G4-R | -0.003308 | [-0.008347, +0.001296] |
| stress | G4-E | G4-O | -0.005074 | [-0.012405, +0.001463] |
| stress | G4-R | G4-O | -0.001766 | [-0.007200, +0.003020] |
| stress | G5-O | G4-O | -0.000774 | [-0.009502, +0.005466] |
| stress | G5-R | G4-R | +0.002077 | [-0.003878, +0.007913] |
| stress | G5-E | G4-E | +0.005181 | [-0.000689, +0.012845] |
| stress | G4-O | B1 | -0.008262 | [-0.016469, -0.000731] |
| stress | G5-O | B1 | -0.009036 | [-0.018492, -0.000784] |
| stress | G4-R | B1 | -0.010028 | [-0.021049, -0.000229] |
| stress | G5-R | B1 | -0.007950 | [-0.017002, -0.000022] |
| stress | G4-E | B1 | -0.013336 | [-0.023843, -0.003502] |
| stress | G5-E | B1 | -0.008155 | [-0.015845, -0.000913] |

| Demand | Version | G4 worst two mean | G5 worst two mean | G5 minus G4 |
| --- | --- | --- | --- | --- |
| high | O | 0.22190 | 0.22229 | +0.00039 |
| high | R | 0.22190 | 0.22229 | +0.00039 |
| high | E | 0.22190 | 0.22229 | +0.00039 |
| stress | O | 0.59442 | 0.59861 | +0.00420 |
| stress | R | 0.59719 | 0.59834 | +0.00115 |
| stress | E | 0.59912 | 0.59914 | +0.00002 |

G5 had a lower realised tail mean in 0 of the six comparisons and a higher mean in 6, with 0 ties at the recorded tolerance. The realised tail contains only two seeds per condition and method. The identities of those seeds may differ between policies. The P90, maximum, and worst seed’s waiting time, satisfaction and unmet energy are reported separately. This empirical tail describes realised outcomes. The forecast upper tail is used inside each decision.

[Paired seed differences](../outputs/results/ml_experiments/phase12c/paired_comparisons.csv) · [All effect estimates](../outputs/results/ml_experiments/phase12c/confidence_intervals.csv) · [Realised tails and worst cases](../outputs/results/ml_experiments/phase12c/risk_tail_analysis.csv)

## Matched decisions, constraints and runtime

The forecast audit verified 2,887 equivalent G4/G5 contexts with identical banks within a version. All 280 completed runs had a per-run audit and recorded 0 physical violations. Site and port limits, vehicle rates, occupancy, request and energy accounting, admission windows, deadlines and final outcomes were checked. Earlier results and models remained within the protected snapshot covering 3,048 files.

| Demand | Policy | Searches | Unique candidates | Forecast rollouts | Forecast time (s) | GA time (s) | Mean simulation time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| high | B1 | 0 | 0 | 0 | 0.00 | 0.00 | 0.02 |
| high | G4-O | 259 | 5030 | 45188 | 28.68 | 457.65 | 24.40 |
| high | G5-O | 257 | 4978 | 45055 | 0.15 | 664.82 | 33.32 |
| high | G4-R | 260 | 5020 | 45088 | 29.27 | 456.46 | 24.37 |
| high | G5-R | 258 | 4991 | 45185 | 0.12 | 463.34 | 23.25 |
| high | G4-E | 259 | 4973 | 44609 | 30.99 | 603.28 | 31.79 |
| high | G5-E | 257 | 4972 | 44986 | 0.00 | 458.29 | 22.99 |
| stress | B1 | 0 | 0 | 0 | 0.00 | 0.00 | 0.02 |
| stress | G4-O | 747 | 14398 | 120661 | 85.14 | 1650.93 | 86.95 |
| stress | G5-O | 726 | 14022 | 117369 | 2.83 | 1631.06 | 81.84 |
| stress | G4-R | 743 | 14373 | 119538 | 231.65 | 1406.61 | 82.06 |
| stress | G5-R | 731 | 14054 | 117995 | 2.79 | 1672.25 | 83.89 |
| stress | G4-E | 736 | 14245 | 119140 | 87.40 | 1882.15 | 98.62 |
| stress | G5-E | 735 | 14165 | 119312 | 2.32 | 1370.25 | 68.77 |

Summed simulation wall time across worker processes was 13246.08 s. This execution session reached export in 4.66 s. Parallel timings include CPU contention. Bank-generation time is charged to the policy that builds it. Cache reuse and search triggers affect the workload even under the same nominal GA budget.

[Constraint audit](../outputs/results/ml_experiments/phase12c/constraint_audit.csv) · [Forecast bank audit](../outputs/results/ml_experiments/phase12c/forecast_bank_audit.csv) · [Runtime analysis](../outputs/results/ml_experiments/phase12c/runtime_analysis.csv) · [Execution summary](../outputs/results/ml_experiments/phase12c/execution_summary.json) · [Run completeness](../outputs/results/ml_experiments/phase12c/run_completeness.json) · [Protected artifacts](../outputs/results/ml_experiments/phase12c/artifact_integrity.json)

## Interpretation and limits

For high demand, G5-E minus G5-O averaged -0.00206 in cost, -0.79 min in P95 wait, +0.38 pp in satisfaction and -0.35 kWh in unmet energy. G5-E cost differences against G5-R and B1 were -0.00202 and -0.01522. Against B1, G5-E had -7.35 min P95 wait and -2.14 kWh unmet energy.
For stress demand, G5-E minus G5-O averaged +0.00088 in cost, +2.92 min in P95 wait, +1.00 pp in satisfaction and -0.46 kWh in unmet energy. G5-E cost differences against G5-R and B1 were -0.00020 and -0.00815. Against B1, G5-E had +9.07 min P95 wait and -10.79 kWh unmet energy.

The held-out seeds are independent synthetic realisations from the same generator and calibration. Recorded delivered energy and elapsed duration act as inputs to synthetic request and deadline construction. The data contain no observed station queue or declared driver deadline. The station represents one capacity, date and admission regime, with forecast uncertainty calibrated from one historical month. The 20 paired seeds per level limit precision, especially for worst-case estimates.

Use the matched-control comparison to assess the selected model package and the archived comparison to assess the combined change in training period and recalibration. Keep B1 as the service and runtime benchmark, and retain the risk-neutral methods for any larger tail study. Both waiting time and energy shortfall matter to the interpretation of realised cost.

Retain the original provider as the operational default while the stress-cost comparison remains uncertain.

## Reproduce in Windows CMD

~~~cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -W error -m scripts.run_ml_ga_final_evaluation --smoke
.venv\Scripts\python.exe -W error -m scripts.run_ml_ga_final_evaluation --workers 8
.venv\Scripts\python.exe -W error -m unittest discover -s tests
~~~

The runner resumes verified checkpoints and records failed attempts. Use `--retry-failed` only for a transient failure under the same protocol. The primary and secondary settings were frozen before reserved seed execution.
