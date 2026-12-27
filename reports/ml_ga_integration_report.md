# Phase 12B · Versioned rolling ML–GA pilot

This implementation pilot used seed 42 on the two original development demand levels. Each level reused one saved synthetic realised request set across the seven policies and scheduled every interval through the final deadline. The three model versions change the forecasts and calibrated residual pools. Known requests, remaining demand and declared deadlines enter the optimiser through the existing detached station snapshot.

## Methods and shared protocol

| Pilot ID | Original controller ID | Model version |
| --- | --- | --- |
| B1 | B1_FCFS_EQUAL | Baseline |
| G4-O | G4_GA_UNCERTAINTY_NEUTRAL | original_phase9 |
| G5-O | G5_GA_UNCERTAINTY_AWARE | original_phase9 |
| G4-R | G4_GA_UNCERTAINTY_NEUTRAL | refitted_control |
| G5-R | G5_GA_UNCERTAINTY_AWARE | refitted_control |
| G4-E | G4_GA_UNCERTAINTY_NEUTRAL | experimental_ml |
| G5-E | G5_GA_UNCERTAINTY_AWARE | experimental_ml |

B1 uses FCFS with capped equal share. All GA variants reuse the same six DEAP genes in this order `queue_wait, queue_urgency, queue_fast_completion, power_urgency, power_remaining_fraction, power_near_completion`. Bounds, repair, normalisation, tournament selection, crossover, mutation, elites, policy decoding and tie-breaking come from the frozen implementation. The forecast cache injects the versioned provider without a change to the original controller or simulator.

The station uses 8 ports, 50 kW site capacity, 11 kW point capacity, 15 min intervals, 1 charging efficiency and vehicle limits 3.7, 7, 11 kW. The search uses population 8, 3 generations after initialisation, 2 elites, tournaments of 3, 10 stochastic cases and a maximum arrival horizon of 120 minutes. The existing admission cutoff shortens that horizon and produces an observed-only bank after arrivals are closed. Searches still require contention.

Realised cost is 0.25 × mean wait / 120 + 0.15 × P95 wait / 120 + 0.40 × unmet energy fraction + 0.20 × unsatisfied vehicle fraction. G4 minimises mean forecast rollout cost. G5 minimises 0.75 × mean + 0.25 × tail, where the tail averages the worst ceil(0.10 × N) rollout costs. With ten scenarios the tail uses the single worst case. Forecast objectives are conditional search scores. The realised cost uses the actual synthetic day.

| Demand | Requests | Admission closes | Simulation closes | Tail (min) |
| --- | --- | --- | --- | --- |
| high | 40 | 2025-01-02 00:00:00 | 2025-01-02 09:15:00 | 555 |
| stress | 60 | 2025-01-02 00:00:00 | 2025-01-02 09:45:00 | 585 |

[Matched request fingerprints](../outputs/results/ml_experiments/phase12b/scenario_fingerprints.csv)

## Realised results

| Demand | Policy | Cost | Mean / P95 / max wait (min) | Satisfied | Incomplete / unadmitted | Requested / delivered / unmet (kWh) | Port use | Peak kW / queue |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| high | B1 | 0.05657 | 4.9 / 30.7 / 120.0 | 39 (97.5%) | 1 / 0 | 715.2 / 709.8 / 5.3 | 43.6% | 50.0 / 3 |
| high | G4-O | 0.05242 | 4.1 / 30.7 / 90.0 | 39 (97.5%) | 1 / 0 | 715.2 / 714.5 / 0.7 | 44.1% | 50.0 / 3 |
| high | G5-O | 0.05242 | 4.1 / 30.7 / 90.0 | 39 (97.5%) | 1 / 0 | 715.2 / 714.5 / 0.7 | 44.1% | 50.0 / 3 |
| high | G4-R | 0.05242 | 4.1 / 30.7 / 90.0 | 39 (97.5%) | 1 / 0 | 715.2 / 714.5 / 0.7 | 44.1% | 50.0 / 3 |
| high | G5-R | 0.05242 | 4.1 / 30.7 / 90.0 | 39 (97.5%) | 1 / 0 | 715.2 / 714.5 / 0.7 | 44.1% | 50.0 / 3 |
| high | G4-E | 0.05242 | 4.1 / 30.7 / 90.0 | 39 (97.5%) | 1 / 0 | 715.2 / 714.5 / 0.7 | 44.1% | 50.0 / 3 |
| high | G5-E | 0.05242 | 4.1 / 30.7 / 90.0 | 39 (97.5%) | 1 / 0 | 715.2 / 714.5 / 0.7 | 44.1% | 50.0 / 3 |
| stress | B1 | 0.21993 | 25.5 / 90.7 / 120.0 | 48 (80.0%) | 9 / 3 | 1031.3 / 996.8 / 34.5 | 63.1% | 50.0 / 5 |
| stress | G4-O | 0.23360 | 27.2 / 105.0 / 150.0 | 49 (81.7%) | 11 / 0 | 1031.3 / 1008.3 / 23.0 | 63.4% | 50.0 / 5 |
| stress | G5-O | 0.22211 | 25.8 / 105.7 / 150.0 | 52 (86.7%) | 8 / 0 | 1031.3 / 1006.5 / 24.8 | 63.6% | 50.0 / 5 |
| stress | G4-R | 0.23134 | 27.8 / 105.0 / 195.0 | 50 (83.3%) | 9 / 1 | 1031.3 / 1008.2 / 23.1 | 63.7% | 50.0 / 5 |
| stress | G5-R | 0.23667 | 28.2 / 105.0 / 150.0 | 49 (81.7%) | 11 / 0 | 1031.3 / 1005.7 / 25.5 | 63.5% | 50.0 / 5 |
| stress | G4-E | 0.23080 | 27.5 / 105.0 / 195.0 | 50 (83.3%) | 9 / 1 | 1031.3 / 1008.3 / 23.0 | 63.7% | 50.0 / 5 |
| stress | G5-E | 0.23536 | 28.2 / 105.0 / 150.0 | 49 (81.7%) | 11 / 0 | 1031.3 / 1009.1 / 22.1 | 63.6% | 50.0 / 5 |

| Demand | Policy | Reference | Cost difference | Relative difference |
| --- | --- | --- | --- | --- |
| high | G5-E | G5-O | +0.000000 | +0.00% |
| high | G5-E | G5-R | +0.000000 | +0.00% |
| high | G5-R | G5-O | +0.000000 | +0.00% |
| high | G5-O | G4-O | +0.000000 | +0.00% |
| high | G5-R | G4-R | +0.000000 | +0.00% |
| high | G5-E | G4-E | +0.000000 | +0.00% |
| high | G4-O | B1 | -0.004149 | -7.34% |
| high | G5-O | B1 | -0.004149 | -7.34% |
| high | G4-R | B1 | -0.004149 | -7.34% |
| high | G5-R | B1 | -0.004149 | -7.34% |
| high | G4-E | B1 | -0.004149 | -7.34% |
| high | G5-E | B1 | -0.004149 | -7.34% |
| stress | G5-E | G5-O | +0.013255 | +5.97% |
| stress | G5-E | G5-R | -0.001309 | -0.55% |
| stress | G5-R | G5-O | +0.014563 | +6.56% |
| stress | G5-O | G4-O | -0.011495 | -4.92% |
| stress | G5-R | G4-R | +0.005334 | +2.31% |
| stress | G5-E | G4-E | +0.004565 | +1.98% |
| stress | G4-O | B1 | +0.013675 | +6.22% |
| stress | G5-O | B1 | +0.002180 | +0.99% |
| stress | G4-R | B1 | +0.011409 | +5.19% |
| stress | G5-R | B1 | +0.016743 | +7.61% |
| stress | G4-E | B1 | +0.010869 | +4.94% |
| stress | G5-E | B1 | +0.015434 | +7.02% |

For high demand, G5-E minus G5-R had cost +0.00000, P95 wait +0.00 min, satisfaction +0.00 pp and unmet energy +0.00 kWh.
For stress demand, G5-E minus G5-R had cost -0.00131, P95 wait +0.00 min, satisfaction +0.00 pp and unmet energy -3.37 kWh.

This is one synthetic realisation per level. Differences are descriptive and may change with other request sets. The expanded fit and recalibration both differ between the refitted and archived versions.

[Run metrics](../outputs/results/ml_experiments/phase12b/pilot_run_metrics.csv) · [All paired effects](../outputs/results/ml_experiments/phase12b/paired_policy_comparisons.csv) · [Figures](../outputs/figures/ml_experiments/phase12b/)

## Decisions, rollout work and verification

Across the pilot, 276 searches used verified banks. 126 shared G4/G5 contexts agreed on the bank fingerprint within a model version. Forecast and evolution seeds came from the existing separate namespaces. Only the chosen first-step admissions and power were applied. Each trace records the controller's power map and the validated map applied by the simulator.

| Demand | Policy | Searches | Unique candidates | Rollouts | Forecast (s) | GA (s) | Simulation (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| high | B1 | 0 | 0 | 0 | 0.00 | 0.00 | 0.02 |
| high | G4-O | 8 | 158 | 1580 | 0.68 | 9.32 | 10.05 |
| high | G5-O | 8 | 147 | 1470 | 0.00 | 8.92 | 8.98 |
| high | G4-R | 8 | 155 | 1550 | 0.90 | 10.77 | 11.73 |
| high | G5-R | 8 | 156 | 1560 | 0.00 | 9.60 | 9.65 |
| high | G4-E | 8 | 164 | 1640 | 1.06 | 11.85 | 12.98 |
| high | G5-E | 8 | 160 | 1600 | 0.00 | 12.05 | 12.12 |
| stress | B1 | 0 | 0 | 0 | 0.00 | 0.00 | 0.02 |
| stress | G4-O | 40 | 786 | 6879 | 4.45 | 55.66 | 60.24 |
| stress | G5-O | 33 | 648 | 5499 | 0.27 | 43.27 | 43.65 |
| stress | G4-R | 40 | 765 | 6669 | 3.88 | 50.72 | 54.72 |
| stress | G5-R | 37 | 727 | 6289 | 0.21 | 50.16 | 50.48 |
| stress | G4-E | 39 | 755 | 6569 | 4.59 | 54.60 | 59.32 |
| stress | G5-E | 39 | 758 | 6599 | 0.43 | 53.78 | 54.35 |

Forecast time is charged to the policy that builds a bank. Later uses can reuse that bank, so a lower forecast time alone does not imply faster inference. Total simulation time excludes archive preparation and figure export. Unique chromosome counts vary because the authoritative GA caches exact repeated candidates.

There are 6 changed G5 actions in comparisons that share the same observed-state fingerprint. Only exact matches at the pre-admission boundary were eligible for these examples.

- At 2025-01-01 16:45:00 under high demand, G5-E versus G5-O selected admissions `['high-030']` versus `['high-030']`. The largest power change was -2.267 kW for `high-010`.
- At 2025-01-01 14:30:00 under stress demand, G5-E versus G5-R selected admissions `[]` versus `[]`. The largest power change was +1.100 kW for `stress-018`.
- At 2025-01-01 09:00:00 under high demand, G5-E versus G5-R selected admissions `['high-006']` versus `['high-006']`. The largest power change was -0.800 kW for `high-013`.
- At 2025-01-01 08:45:00 under stress demand, G5-E versus G5-R selected admissions `['stress-021', 'stress-003', 'stress-005']` versus `['stress-021', 'stress-003', 'stress-005']`. The largest power change was +0.219 kW for `stress-013`.

The 14 run audits recorded 0 violations. Original-version checks compared 669 decision rows and 97 bank uses across 7 regression records. The checks include B1, G4-O and G5-O on both archived development days and an independent high-demand production-default G5 replay. Timing and cache hit order are excluded from equality checks.

[Decision trace](../outputs/results/ml_experiments/phase12b/ga_decision_trace.csv) · [Forecast audit](../outputs/results/ml_experiments/phase12b/forecast_bank_audit.csv) · [Constraint audit](../outputs/results/ml_experiments/phase12b/constraint_audit.csv) · [Original behaviour checks](../outputs/results/ml_experiments/phase12b/original_regression_check.csv)

## Proposed independent evaluation

The local reservation audit inspected 2,309 JSON files and 67 CSV files with seed columns. It found 0 prior record files containing reserved seeds in the inspected scope. The primary Phase 12C contrast is G5-E minus G5-R for realised cost under stress, with paired bootstrapping over seeds. The proposed study has 280 runs. [Independent protocol](../docs/ml_ga_independent_protocol.md).

The protected artifact snapshot covers 2,926 files. [Integrity record](../outputs/results/ml_experiments/phase12b/artifact_integrity.json) · [Reservation audit](../outputs/results/ml_experiments/phase12b/reserved_seed_audit.json)

## Reproduce in Windows CMD

~~~cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -W error -m scripts.run_ml_ga_pilot --smoke
.venv\Scripts\python.exe -W error -m scripts.run_ml_ga_pilot
.venv\Scripts\python.exe -W error -m unittest discover -s tests
~~~

Completed policy runs are checksum-verified on resumption. Per-policy attempts record failures and interrupted runs. Use `--retry-failed` for a retry under the identical saved protocol.
