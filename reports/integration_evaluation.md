# Phase 8 — Rolling integration development evaluation

The prototype combines frozen forecasts, the Phase 7 Genetic Algorithm and the existing station simulator. This development pilot uses the same synthetic realised day for every method at each demand level. The comparison measures service delivered by the simulator and leaves Phase 9 seeds 1000–1019 held out.

## Integrated controller

The simulator closes the preceding charging interval, processes departures, and reveals scheduled arrivals for the current boundary. The controller receives a detached pre-admission snapshot containing only vehicles that have arrived and are still waiting or connected. Its queue callback starts at most one search. The selected six-gene policy is decoded through the existing admission and power validation functions. The controller returns the first admissions and stores the first power allocation. At the power callback it checks the timestamp, charger assignments and connected IDs before returning the corresponding allocation. The simulator uses these decisions for one interval and repeats with a new snapshot. Existing connections, known requirements, remaining energy and deadlines are preserved.

| Phase 8 module | Responsibility |
| --- | --- |
| `src/rolling_controller.py` | Detects competition, coordinates the two callbacks and records each decision and its search history. |
| `src/rolling_optimizer.py` | Defines ablations and budgets, builds immutable forecast banks on demand, derives the local seeds and invokes the existing GA or optional comparator. |
| `src/integration_experiments.py` | Generates a shared realised day per demand level, runs the original policies and rolling controllers, computes matched metrics and exports the experiment data. |
| `src/integration_reporting.py` | Plots realised outcomes, stress-day traces, timing and the separate forecast-bank benchmark. |

### When a search runs

1. Search for **queue competition** if at least one port is free and eligible waiting vehicles outnumber free ports.
2. Otherwise project admissions in first-come, first-served order and add their usable grid power caps to those of vehicles already connected. Each cap uses the vehicle and port limits and remaining energy divided by effective interval hours. Search for **power competition** if the sum exceeds the site limit by more than the existing floating-point tolerance. This rule also applies with an empty queue.
3. Otherwise admit in first-come, first-served order and use capped equal share. The log records whether the station was empty or the allocation was unambiguous and unconstrained.

Every rollout resumes a copy of the same observable state with the original simulator and the candidate's decoded policies. Each chromosome uses the same fixed bank during a search. The existing fitness cache reuses evaluations of duplicate chromosomes within that search. Fresh caches are used for new decision contexts. Candidate rollouts follow a fixed policy and require no nested searches.

### Forecasts and ablations

| ID | Queue and power policy or forecast input |
| --- | --- |
| B1 | First-come, first-served with capped equal share |
| B2 | Earliest deadline first with capped equal share |
| B3 | Least slack time first with capped equal share |
| B4 | First-come, first-served with deadline-aware power |
| B5 | Earliest deadline first with deadline-aware power |
| B6 | Least slack time first with deadline-aware power |
| G0 | GA, one observed-only rollout through current deadlines |
| G1 | GA, one historical time-slot statistical reference forecast |
| G2 | GA, one raw ML point forecast |
| G3 | GA, one calibrated ML point forecast |
| G4 | GA, stochastic forecasts and mean scenario cost |
| G5 | GA, same stochastic forecasting as G4 and 25% weight on the worst tail |
| R5 | Optional random search, same representation and fitness as G5 |

The runner loads the frozen forecast artifacts once. The realised requests come from the existing training-calibrated synthetic generator and its own local seed. The forecast and evolution seeds are derived in separate namespaces from the development seed, issue time and public nominal demand. Random search uses its own deterministic stream. The controller receives the nominal demand and the public arrival window. Realised future requests stay inside the simulator's event scheduler.

A bank is keyed by issue, mode, case count and the public effective horizon within a matched case. G4 and G5 share the same stochastic bank and evolution seed whenever both trigger at the same issue time. Their earlier actions may lead to different snapshots or later trigger times. The 120-minute arrival horizon shrinks near midnight so that the last possible new request is at 23:45. Forecast deadlines can extend beyond that horizon. At and after 23:45 the controller can still search using an observed-only bank because there are no future arrival slots.

### Objective

For each forecast case, the Phase 7 cost is `0.25 × mean_wait/120 + 0.15 × p95_wait/120 + 0.40 × unmet_energy_fraction + 0.20 × unsatisfied_vehicle_fraction`. Waits are in minutes. An unadmitted customer is counted as waiting from arrival to deadline. The worst tail averages the largest `ceil(0.10 × N)` costs. G5 gives the tail 25% weight and the mean 75%. A singleton has identical mean and tail. Full-day realised cost uses the same base formula once on all realised arrivals, including unadmitted vehicles.

## Budget benchmark

| Profile | Population | Generations | Stochastic cases | Elites | Tournament size |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quick | 4 | 1 | 3 | 1 | 3 |
| Rolling | 8 | 3 | 10 | 2 | 3 |
| Full Phase 7 | 24 | 12 | 20 | 2 | 3 |

The 08:00 and 17:00 snapshots were fixed in advance using the Phase 7 stress fixture, with all snapshot times shifted for the morning. Each budget searched a prefix of the same bank and its winner was scored again on the common 20-case bank. Lower fitness is better. Search times and rollout counts exclude forecast construction and the post-search rescoring.

| Context | Profile | Common-bank fitness | Gap from full | Unique evaluations | Rollouts | Search seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 08:00 | Quick | 0.492009 | +0.041833 | 5 | 15 | 0.13 |
| 08:00 | Rolling | 0.474541 | +0.024364 | 20 | 200 | 1.69 |
| 08:00 | Full | 0.450176 | 0 | 197 | 3940 | 32.98 |
| 17:00 | Quick | 0.502031 | +0.021529 | 6 | 18 | 0.22 |
| 17:00 | Rolling | 0.496630 | +0.016127 | 24 | 240 | 2.73 |
| 17:00 | Full | 0.480502 | 0 | 173 | 3460 | 37.44 |

The rolling budget was about 19.5× faster in the morning and 13.7× faster in the evening. For its fixed winner, the absolute difference in worst-tail cost between the two 10-case halves was 0.080 in the morning and 0.302 in the evening. With ten scenarios, the worst tail consists of one outcome. The full-search winner also had a 0.315 evening difference between halves, which indicates substantial tail variation in these development draws. These two contexts jointly change population, generations and scenario count, so they cannot isolate the effect of any one setting. The rolling settings were carried into the pilot to limit runtime. [Benchmark data](../outputs/results/integration/budget_benchmark.csv) · [Trade-off figure](../outputs/figures/integration/11_budget_tradeoff.png)

## Matched realised methodology

The smoke test ran 24 configurations on low and stress demand before the 48-run pilot. Both used seed 42. The pilot includes all 12 methods for each of low, normal, high and stress demand, with 15, 25, 40 and 60 requests respectively. Every method receives a fresh station state and the same immutable request set and observation window per level. Requests represent a synthetic arrival day followed by a deadline-completion period. The date provides calendar features and does not identify an observed charging day. Real input data supplied historical charging proxies and July calibration residuals. Station capacity, vehicle limits and simulated deadlines are assumptions. The standard deviation columns are blank because each scenario–method pair has only one realised run.

## Realised pilot results

Lower composite cost indicates better performance under the stated weights. Bold values mark the best method or tie for high and stress demand.

| Method | Low | Normal | High | Stress |
| --- | ---: | ---: | ---: | ---: |
| B1 | 0.000000 | 0.002500 | 0.056567 | **0.219928** |
| B2 | 0.000000 | 0.002500 | 0.053969 | 0.259021 |
| B3 | 0.000000 | 0.002500 | 0.053650 | 0.242102 |
| B4 | 0.000000 | 0.002500 | 0.056567 | 0.238287 |
| B5 | 0.000000 | 0.002500 | 0.053969 | 0.277510 |
| B6 | 0.000000 | 0.002500 | 0.053650 | 0.253434 |
| G0 | 0.000000 | 0.002500 | **0.052087** | 0.229772 |
| G1 | 0.000000 | 0.002500 | **0.052087** | 0.227271 |
| G2 | 0.000000 | 0.002500 | 0.052417 | 0.232340 |
| G3 | 0.000000 | 0.002500 | 0.052417 | 0.231268 |
| G4 | 0.000000 | 0.002500 | 0.052417 | 0.233603 |
| G5 | 0.000000 | 0.002500 | 0.052417 | 0.222108 |

Low and normal demand produced identical service metrics across methods. All customers were satisfied at both levels. High demand produced 39 fully satisfied customers out of 40 for every method. G0 and G1 reduced mean wait from 4.875 to 4.125 minutes compared with B3 and B6, the best conventional policies by composite cost. These four methods each left 0.100 kWh unmet. The other four GA methods had the same 4.125-minute mean wait but left 0.690 kWh unmet.

| Stress method | Fully satisfied | Mean wait (min) | P95 wait (min) | Unmet (kWh) | Left without admission |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 | 48/60 | 25.50 | 90.75 | 34.46 | 3 |
| B2 | 52/60 | 24.25 | 135.75 | 31.32 | 0 |
| G0 | 50/60 | 27.50 | 105.00 | 20.36 | 0 |
| G1 | 50/60 | 26.25 | 105.00 | 20.62 | 0 |
| G2 | 49/60 | 26.50 | 105.00 | 23.76 | 1 |
| G3 | 50/60 | 27.75 | 105.00 | 22.88 | 1 |
| G4 | 49/60 | 27.25 | 105.00 | 22.99 | 0 |
| G5 | 52/60 | 25.75 | 105.75 | 24.77 | 0 |

B1 achieved the lowest stress cost. G5 cost 0.002180 more, or about 1.0%, chiefly because its P95 wait was 15 minutes longer. G5 fully satisfied four more customers, admitted three more and left 9.69 kWh less energy unmet than B1. Compared with B2, G5 fully satisfied the same number of customers, lowered P95 wait by 30 minutes and left 6.55 kWh less energy unmet. Its mean wait was 1.50 minutes longer.

- **ML and calibration.** On the stress day G2 scored 0.002568 higher than G0 and 0.005069 higher than G1. Calibrating the point forecasts improved the score by 0.001072 relative to G2, but G3 remained above G0 and G1. On the high day raw and calibrated point forecasts tied and both were slightly above the observed-only GA.
- **Stochastic forecasts.** On the stress day G4 cost 0.002335 more than G3, whereas G5 cost 0.009160 less than G3. The G3–G5 gap combines the change in forecast representation and the change in objective. On the high day all three tied.
- **Tail risk.** In stress, G5 cost 0.011495 less and satisfied three more customers than G4, even though its P95 wait rose by 0.75 minutes and unmet energy rose by 1.79 kWh. Across demand levels G4 and G5 shared the same bank and evolution seed at all 40 jointly triggered issue times. The realised difference describes this one paired day, and the two policies' differing decisions can change later states.

[Run metrics](../outputs/results/integration/integrated_run_metrics.csv) · [264 matched differences](../outputs/results/integration/paired_comparisons.csv) · [Composite cost figure](../outputs/figures/integration/05_realised_cost.png) · [Stress power](../outputs/figures/integration/06_stress_power.png) · [Stress queue](../outputs/figures/integration/07_stress_queue.png)

### Optional matched-budget random search

On the predetermined seed-42 stress day under the quick profile, G5 scored 0.220910 and R5 scored 0.235606. R5 satisfied 49 customers to G5's 48 and left 0.78 kWh less energy unmet. Its P95 wait was 14.25 minutes longer. The two controllers followed separate trajectories. For a direct search comparison, each of R5's 42 decisions used a shadow GA on R5's exact snapshot and bank. Both evaluated 221 unique chromosomes across 615 rollouts on those contexts. Random search had lower, equal and higher forecast fitness in 6, 31 and 5 searches respectively. The operational G5 run had 223 evaluations and 621 rollouts on its own trajectory. The day-level cost comparison is descriptive because the trajectories and total budgets differed. Shadow GA overhead is separately recorded. [Random comparator outputs](../outputs/results/integration/quick_42_9cd19ce9c0/)

## Runtime, verification and scope

The rolling pilot skipped 2,711 of the 3,000 GA decision boundaries (90.4%). It searched at 289 boundaries, including 30 power triggers with no vehicles waiting. By demand level, the six GA methods collectively triggered 0, 6, 48 and 235 searches. Baselines ran their original policies at each interval. Their search and skip columns are zero because those counters apply to rolling controllers.

The pilot took 190.3 seconds on the project machine, including 166.6 seconds inside the optimisers, 11.6 seconds constructing used forecasts, about 1.1 seconds of residual realised simulation and 9.2 seconds exporting figures. Forecast setup and inputs took 0.73 seconds, metric calculation took 0.15 seconds and CSV export took 0.46 seconds. The optimiser callback and other experiment overhead explain the remaining time. On the stress day, G5 searched 33 of 135 boundaries, carried out 648 unique evaluations and 5,499 scenario rollouts, and spent 51.0 seconds in the optimiser. Its mean search took 1.55 seconds and its maximum took 3.56 seconds. G0's one-case searches averaged 0.096 seconds. G5 reused 31 cached banks in this run order, so its recorded construction time reflects cache reuse. Different scenario counts lead to different per-search and per-day costs. [Runtime breakdown](../outputs/results/integration/runtime_summary.csv) · [Trigger counts](../outputs/figures/integration/08_optimisation_triggers.png) · [Search runtimes](../outputs/figures/integration/09_optimiser_runtime.png) · [Selected weights](../outputs/figures/integration/10_selected_weights.png)

All **109 automated tests passed** with Python warnings treated as errors. The suite covers ordering and coordination of callbacks, no hidden actual requests, local seed reproducibility, shared immutable stochastic banks, trigger logic, first-step application, energy accounting, non-preemption, caps, deadlines, empty operation, realised metrics, random-search matching and rejection of reserved seeds. The Phase 8 baseline regression reproduces the saved seed-42 Phase 3 and Phase 4 outcomes. The previous Phase 3–7 tests still pass. All 48 rolling pilot runs, 24 smoke runs and two optional random-comparator runs recorded zero constraint violations. Export checks reconciled arrivals, admissions, satisfaction and energy totals, checked the midnight cutoff and recalculated realised costs from the saved metrics.

The main experiment covers one synthetic seed per demand level, with demand informed by historical sessions and uncertainty calibrated on one month of residuals. It cannot establish broad performance or statistical significance. The forecast arrival horizon is two hours, and the fixed policy used after the first step in each rollout is an approximation to subsequent reoptimisation. The 10-case tail is sensitive to individual simulated outcomes. The optional extra seed-100 and seed-101 repeats were deferred. Frozen models and Phase 3–7 artifacts were left in place.

For Phase 9, pre-specify the primary metric and comparison set, then freeze the rolling profile before using seeds 1000–1019. Include B1, G0, G1, G3 and G4 alongside G5 to retain the strongest development comparisons, and keep the six conventional policies for consistency. Report scenario-stratified paired effects and their uncertainty for cost, P95 wait, satisfaction and unmet energy. Measure rollouts and wall time alongside service outcomes. If the tail stability needs further development, vary only the scenario count at several development snapshots before locking the final protocol.

## Reproduce from Windows CMD

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m scripts.benchmark_rolling --seed 42
.venv\Scripts\python.exe -m scripts.run_integrated_simulation --seed 42 --scenarios low stress --quick
.venv\Scripts\python.exe -m scripts.run_integrated_simulation --seed 42 --scenarios low normal high stress
.venv\Scripts\python.exe -m scripts.run_integrated_simulation --seed 42 --scenarios stress --quick --methods G5 R5
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

The commands use `config/rolling_config.json` and the existing station, uncertainty and GA configurations. The [pilot metadata](../outputs/results/integration/experiment_metadata.json) records the effective settings. [Actual synthetic requests](../outputs/results/integration/actual_requests.csv), [forecast cases](../outputs/results/integration/forecast_bank_cases.csv), [forecast requests](../outputs/results/integration/forecast_bank_requests.csv), [decisions](../outputs/results/integration/decision_log.csv) and [search history](../outputs/results/integration/optimisation_history.csv) support traceability. The representative matched stress day has [interval traces](../outputs/results/integration/stress_intervals.csv) and [individual outcomes](../outputs/results/integration/stress_vehicle_outcomes.csv). The smoke outputs and plots are in their own [results](../outputs/results/integration/quick/) and [figures](../outputs/figures/integration/quick/) folders.
