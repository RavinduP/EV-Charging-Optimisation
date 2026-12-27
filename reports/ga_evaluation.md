# Phase 7 Genetic Algorithm evaluation

The standalone DEAP optimiser lowered the risk-weighted forecast-bank cost for one congested decision boundary. The full seed 42 run achieved **0.507313**, compared with **0.509637** for matched random search and **0.525300** for the strongest conventional baseline in this demonstration. Both searches evaluated **228 unique chromosomes** on the same **20 future scenarios**. These are forecast-bank scores for the selected context. Realised station performance requires later evaluation.

## Decision context and simulator continuation

The decision boundary is **17:00 on Monday, 6 January 2025**, the evening time used in Phase 6. The manually defined synthetic snapshot has seven connected vehicles, four waiting vehicles and one free port. The connected vehicles carry **21.55 kWh** of previous delivery and keep their original admission times and ports. The waiting vehicles have already waited between 15 and 90 minutes. The sum of individual power caps exceeds the site's 50 kW supply after admission. The eight-port, 11 kW per-port station and the 15-minute interval come from the existing configuration.

The simulator hands the queue policy a detached snapshot after closing the preceding interval, processing deadlines and adding new arrivals to the waiting list. This is the pre-admission boundary. It then assigns the queue policy's choices to free points and hands a fresh snapshot to the power policy. `resume_simulation` starts at this same boundary. It copies the vehicle and port states, preserves prior delivery for the energy audit, and uses the same event, admission and charging functions as an uninterrupted run. An already completed vehicle holding a port may still occupy it according to station configuration. It is outside the objective's unresolved population. Waiting time uses original arrival and admission times. Neither the snapshot nor its request records change during evaluation.

The full run generates one seed 42 stress forecast bank for nominal demand of 60 arrivals per day. The 20 equally weighted cases contain **298 synthetic future arrivals**, with **11–23** per case in the 120-minute arrival horizon ending at 19:00. The longest rollout ends at **15:30 on 7 January** to preserve the latest forecast deadline. Identical case-specific windows apply to every method. Policies see forecast requests only when they arrive within an individual rollout. The optimiser receives the forecast bank and observable snapshot. The realised demand generator and future actual requests stay outside it. No chromosome calls the prediction models or generates a new bank during fitness evaluation.

## Six genes and policy decoding

| Genes | Decision | Features in order |
| --- | --- | --- |
| G1–G3 | Rank the current waiting list | Waiting time, charging urgency, fast completion |
| G4–G6 | Share power across connected vehicles | Charging urgency, remaining requested energy fraction, near completion |

Each gene is continuous in `[0, 1]`. A chromosome defines a reusable scoring rule. It can act on different vehicles across the bank and on later arrivals when their requests become visible. A fixed allocation vector would depend on vehicle identities and demands that are currently unknown. Queue and power weights are normalised separately by their sums. An all-zero queue group gives FCFS with vehicle-ID ties. An all-zero power group gives capped equal sharing. If every remaining vehicle has a zero power score after higher-score vehicles reach their caps, it receives an equal share of the spare power.

Let `w` be minutes waited, `a` minutes until departure and `m` the minimum feasible individual charging time in minutes. The urgency feature is `min(1, m / max(a, 1e-9))`. Feasible individual charging uses the minimum of vehicle, point and station grid power times efficiency. Queue scoring uses `w / (w + 120)`, urgency and `1 / (1 + m / 60)`. It uses the fastest free point for this estimate. Points are uniform in the demonstration. Ranking breaks score ties by earlier arrival, then lexicographic ID. Expired vehicles are ineligible, and an existing connection is never displaced. Urgency tops out at one, so a request that cannot finish on time can still be favoured and can consume capacity.

Power scoring uses urgency, `remaining kWh / requested kWh`, and `1 / (1 + m / 60)` with the actual occupied point. The algorithm divides usable grid power in proportion to the scores and redistributes spare power after reaching a cap. Caps reflect vehicle and point limits, remaining energy and the usable interval times efficiency. The simulator applies its existing validated transition and energy accounting. Every rollout is checked for site power, exclusive occupancy, eligible charging windows and cumulative energy. Invalid allocations raise an error. Fitness cannot trade away any physical constraint.

## Minimise service cost and worst-case exposure

For one rollout, let `W` be all-arrival mean wait divided by 120 minutes, `T` the all-arrival P95 wait divided by 120 minutes, `U` unmet energy divided by requested energy, and `S` unsatisfied vehicles divided by total vehicles. The cost is `0.25 W + 0.15 T + 0.40 U + 0.20 S`. The P95 uses linear interpolation. The population comprises the currently unresolved vehicles and the case's forecast arrivals. Unadmitted vehicles contribute their waiting until departure and their full requested energy. Requests already partially charged retain their original requested energy in the denominator and only their final unmet amount in the numerator. Zero denominators contribute zero. Waits longer than 120 minutes continue to increase cost.

The worst-tail term averages the largest `ceil(0.10 × N)` scenario costs, which is two cases in the 20-case bank. Fitness is `0.75 × mean cost + 0.25 × worst-tail cost`. With one case, the mean and tail coincide. Set `risk_weight` to zero for a risk-neutral ablation. The objective weights, wait scales and tail fraction come from [ga_config.json](../config/ga_config.json) and are separate from the genes.

## DEAP search and matched comparison

DEAP **1.4.4** provides minimising fitness objects, the toolbox, best-individual selection, the hall of fame and generation statistics. The full population starts with one balanced chromosome `[0.5, 0.5, 0.5, 0.5, 0.5, 0.5]` and 23 uniformly sampled chromosomes. It evolves for 12 generations using tournaments of size three and preserving two elites. Arithmetic crossover mixes each pair of real genes with an independently sampled mixing coefficient, with probability 0.8 per pair. Gaussian mutation uses probability 0.2 per individual and 0.2 per gene, and a standard deviation of 0.15. Crossover and mutation repair any numeric excursions by clipping to `[0, 1]`. DEAP keeps the best chromosome seen, so best-so-far fitness cannot increase on the fixed bank.

Each search owns its local seeded random stream. The forecast generator has a separate stream and is called once. Exact gene tuples are cached within one decision context. Random search independently evaluates the same initial population, then uses fresh uniform samples until it matches the GA's number of unique evaluations. Cache hits consume no extra rollout budget. The fixed comparisons are B1 (FCFS and equal share), B2 (EDF and equal share), B5 (EDF and deadline-aware power) and the initial balanced chromosome. Every method uses the same scoring and forecast cases.

## Measured results

| Method | Fitness ↓ | Mean scenario cost ↓ | Worst-tail cost ↓ | Mean wait, min | Mean P95 wait, min | Mean unmet kWh | Mean unsatisfied vehicles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 0.535578 | 0.442424 | 0.815039 | 56.04 | 131.48 | 58.87 | 14.20 |
| B2 | 0.525300 | 0.429387 | 0.813037 | 51.92 | 148.61 | 53.79 | 11.60 |
| B5 | 0.535580 | 0.440148 | 0.821875 | 55.84 | 153.68 | 51.52 | 11.45 |
| Initial weights | 0.546440 | 0.444938 | 0.850945 | 57.43 | 148.54 | 47.64 | 13.10 |
| GA | **0.507313** | **0.415904** | **0.781540** | 52.78 | 145.09 | 50.53 | 10.55 |
| Random search | 0.509637 | 0.415942 | 0.790721 | 52.51 | 145.58 | 50.12 | 10.65 |

During evolution, best fitness fell from **0.515258** in the shared generation-zero population to **0.507313**. Mean fitness fell from **0.539682** to **0.508127**. The winner's raw genes in order were **`[0.092519, 0.184772, 0.641534, 0.507907, 0.027605, 0.723006]`**. Its first action admitted `waiting-02` and assigned **8.479 kW** to that request. It left every current connection in place. The eight allocations total **50 kW**. [First-step decisions](../outputs/results/ga/first_step_decisions.csv).

The GA's fitness advantage over matched random search was **0.002323**, mostly from the worst-tail term. Random search had a slightly lower mean wait and mean unmet kWh. B2 had the lowest mean wait, B1 had the lowest mean P95 wait, and the initial chromosome had the lowest mean unmet kWh. The GA had the fewest unsatisfied requests on average. The composite-objective ranking depends on the chosen service priorities. In the quick run on three scenarios, the two searches tied at **0.562118** after **22 unique evaluations and 66 rollouts each**.

### Runtime and cost of evaluation

The full searches each performed **4,560 audited rollouts**. On the timing repeat, the GA used **43.116 s wall time / 42.000 s CPU time** and random search used **45.839 s wall time / 44.531 s CPU time**. The quick searches each took about **0.57 s** wall time. The initial full run recorded an anomalous random-search wall time of **970.902 s**. The repeat produced the same objective scores and budget with substantially lower wall time. These timings describe individual runs on this machine. Search timings exclude forecast setup and output writing. [Runtime summary](../outputs/results/ga/runtime_summary.csv).

Rollouts dominate the workload. With `U` unique candidates, `N` scenarios and `H` simulated intervals per case, evaluation runs roughly `U × N × H` station intervals. Each interval sorts waiting vehicles and may redistribute power repeatedly across the occupied charging points. Long deadlines can extend the compute cost far beyond the eight arrival forecast intervals. Cache hits reuse both mean and tail costs without rerunning the event loop.

## Verification and next phase

All **93 automated tests passed**, including 16 new GA or continuation tests. Resumed interval power and outcomes matched an uninterrupted fixed-policy run. Tests also covered previously delivered energy, occupied completed ports, duplicate detection, no exposure to hidden realised requests, fairness of the search budget, capacity and deadlines, and the explicit tail formula. All 80 saved Phase 3 B1 metrics still match exactly. Each completed Phase 7 rollout passed the constraint audit. Frozen models and existing Phase 3–6 outputs were preserved. Development used seed 42. Seeds **1000–1019** remain reserved.

Phase 8 should capture the actual pre-admission state at each decision and apply only the winning first-step action. Subsequent realised arrivals must enter independently. Use one bank across candidates for each decision context and matched realised cases across policies. Profile the full decision loop before choosing a rolling search budget. The current study uses one manually constructed context, one development seed and a forecast bank from one month's residuals. The score is sensitive to objective weights, uncertain deadlines, and the chosen rollout policy after the first step. A benefit on realised operation remains to be tested.

## Files and reproduction

- Configuration and algorithms are in `config/ga_config.json`, `src/ga_policies.py`, `src/fitness.py`, `src/rollout.py`, `src/genetic_algorithm.py` and `src/ga_reporting.py`. The shared simulator and constraint audit were extended in `src/simulation.py` and `src/metrics.py`.
- The command is `scripts/run_ga_demo.py`, with tests in `tests/test_ga.py` and `tests/test_rollout.py`. The README and dependency list document Phase 7.
- The full run saves [best_chromosome.json](../outputs/results/ga/best_chromosome.json), [convergence_history.csv](../outputs/results/ga/convergence_history.csv), [fitness_comparison.csv](../outputs/results/ga/fitness_comparison.csv), [scenario_costs.csv](../outputs/results/ga/scenario_costs.csv), [first_step_decisions.csv](../outputs/results/ga/first_step_decisions.csv), [runtime_summary.csv](../outputs/results/ga/runtime_summary.csv), [evaluation_progress.csv](../outputs/results/ga/evaluation_progress.csv), [forecast_requests.csv](../outputs/results/ga/forecast_requests.csv) and [experiment_metadata.json](../outputs/results/ga/experiment_metadata.json). The metadata stores the full issue snapshot, fixed bank ID, seeds, settings and rollout windows.
- The figures show [generation fitness](../outputs/figures/ga/01_generation_fitness.png), [matched-budget convergence](../outputs/figures/ga/02_matched_search_convergence.png), [gene weights](../outputs/figures/ga/03_chromosome_weights.png), [method fitness](../outputs/figures/ga/04_fitness_comparison.png), [first-interval power](../outputs/figures/ga/05_first_interval_power.png) and [scenario cost distributions](../outputs/figures/ga/06_scenario_costs.png). The quick run keeps equivalent files in separate `quick/` subfolders.

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m scripts.run_ga_demo --seed 42 --quick
.venv\Scripts\python.exe -m scripts.run_ga_demo --seed 42
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```
