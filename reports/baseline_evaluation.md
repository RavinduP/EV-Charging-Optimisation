# Phase 4 baseline evaluation

Across 240 pilot runs, EDF with equal sharing (B2) had the lowest mean wait and unmet energy under high and stress demand. EDF with deadline-aware power (B5) had the highest stress satisfaction rate. Under both high and stress demand, FCFS with equal sharing (B1) had the shortest longest waits on average. All 80 seed 42 regression checks matched Phase 3, and all 264 Phase 4 runs recorded zero constraint violations.

## Policies and experimental design

| Baseline | Queue selection | Power allocation |
| --- | --- | --- |
| B1_FCFS_EQUAL | First come, first served (FCFS) | Capped equal share |
| B2_EDF_EQUAL | Earliest deadline first (EDF) | Capped equal share |
| B3_LSTF_EQUAL | Least slack time first (LSTF) | Capped equal share |
| B4_FCFS_DEADLINE | FCFS | Deadline-aware |
| B5_EDF_DEADLINE | EDF | Deadline-aware |
| B6_LSTF_DEADLINE | LSTF | Deadline-aware |

FCFS orders waiting vehicles by arrival, then by vehicle ID. EDF uses the earliest departure deadline and breaks ties by arrival and vehicle ID. LSTF uses `minutes until departure − minimum charging minutes`, with the same tie-breakers. Minimum charging time uses remaining kWh and the feasible solo kW after vehicle, point and station limits and efficiency. The station has identical points, so all available points yield the same point limit. Negative-slack requests rank ahead of nonnegative requests. They cannot be completed from that decision time even with immediate solo service, so allocating a point to one can deliver useful partial energy while delaying vehicles whose requests could still be completed. All queues select from currently waiting vehicles and leave existing connections in place.

Capped equal share divides grid power equally and redistributes power unused at individual caps. Deadline-aware power first requests `remaining kWh / (hours to deadline × efficiency)`, limited by the vehicle rating, point rating and remaining energy over the usable interval. It shares spare capacity equally subject to residual caps or scales the requested amounts proportionally when they exceed site capacity. This targets currently connected deadlines with the information available at the grid boundary. It is a heuristic for the current interval, with no guarantee of an optimal schedule across future arrivals and deadlines.

For each of the four demand levels and each seed, the runner drew **one** set of synthetic requests from the Phase 2 training-only calibration file and preserved it with calibration source-row IDs. Every method received the same immutable requests, eight points, 50 kW supply, 11 kW point limit, 15-minute intervals and observation window. Each run started with a fresh station state. The observation window covers the synthetic arrival day and continues through the last generated deadline. Count, power and deadline settings come from the virtual station configuration. The [Phase 3 simulation report](simulation_summary.md) describes the generator, calibration proxies and base metrics.

Seed 42 supplied the 24 regression runs and the predetermined stress trajectory. The main pilot used **seeds 100–109**, giving **40 matched request sets and 240 runs**. The seeds are for development comparisons. Seeds **1000–1019** are reserved for evaluation after the Genetic Algorithm is finalised and were excluded from Phase 4. A shared seed gives the larger demand cases additional draws from the same sequence, so comparisons across demand levels are related. Each baseline comparison is paired within demand level and seed.

## Metric definitions and verification

Arrival-to-admission time, or arrival-to-deadline time for those leaving the queue, contributes to the all-arrival waiting metrics. The 95th percentile uses linear interpolation within each run, then the report averages those run percentiles across seeds. The admitted-only mean divides by the number admitted. Satisfaction divides completed requests by all arrivals. Unmet energy includes the full request for anyone leaving without admission. The unmet proportion divides total unmet energy by total requested energy within each run, and a zero denominator reports zero. The report averages these run-level proportions. Point utilisation is occupied point-intervals divided by possible point-intervals. Mean power includes idle intervals. Power and queue peaks use the interval records, after admissions for queue length.

Runtime measures the wall-clock time of `simulate`, including event recording and excluding metrics and file I/O. The across-seed `std` is the sample standard deviation (`n − 1`). The figures’ error bars show that spread. Paired differences are **challenger minus B1** in original units. Satisfaction deltas therefore use percentage points, and the experiment makes no divisions by a baseline value when computing differences.

**Regression:** B1 matched every saved Phase 3 metric for low, normal, high and stress at seed 42. The maximum absolute difference was **0.0**, within the `1e-9` absolute tolerance. The stress check reproduced 48 of 60 satisfied, 25.5 minutes mean waiting, and 34.458333 kWh unmet. The representative trace uses this preselected stress case for all six methods. [Seed 42 regression checks](../outputs/results/baselines/seed42_regression.csv).

**Tests and constraints:** All **51 tests passed**, including 16 new baseline tests. Across the regression and pilot runs, the maximum connected count was eight, the highest power allocation was 50 kW and the constraint audit recorded **zero violations**. The training calibration, raw dataset and existing Phase 3 output files matched their pre-experiment checksums.

## Pilot results

Each cell gives mean **waiting time among all arrivals (min) / satisfaction (%) / unmet energy (kWh)** across the ten paired seeds.

| Baseline | Low (15) | Normal (25) | High (40) | Stress (60) |
| --- | --- | --- | --- | --- |
| B1 | 0.00 / 100.00 / 0.00 | 1.92 / 99.20 / 2.15 | 14.40 / 93.25 / 21.02 | 48.85 / 70.67 / 112.65 |
| B2 | 0.00 / 100.00 / 0.00 | 2.10 / 99.60 / 0.59 | 13.43 / 93.75 / 17.69 | 44.33 / 79.33 / 98.84 |
| B3 | 0.00 / 100.00 / 0.00 | 2.04 / 100.00 / 0.00 | 14.81 / 92.75 / 20.71 | 50.75 / 69.00 / 119.82 |
| B4 | 0.00 / 100.00 / 0.00 | 1.86 / 99.20 / 2.04 | 14.93 / 93.00 / 21.42 | 49.93 / 70.67 / 113.49 |
| B5 | 0.00 / 100.00 / 0.00 | 2.10 / 99.60 / 0.50 | 13.99 / 93.50 / 17.91 | 45.95 / 80.00 / 99.36 |
| B6 | 0.00 / 100.00 / 0.00 | 2.10 / 99.60 / 0.03 | 15.26 / 92.50 / 20.73 | 51.68 / 69.17 / 118.68 |

The following extrema use across-seed means. In low demand, all methods tied on these operational outcomes. Arrival counts and requested energy were fixed within each paired case. The method with the lowest unmet energy also had the highest delivered energy because requested energy was shared across methods.

| Metric | Normal | High | Stress |
| --- | --- | --- | --- |
| Shortest all-arrival mean wait | B4, 1.86 min | B2, 13.43 min | B2, 44.33 min |
| Highest satisfaction | B3, 100% | B2, 93.75% | B5, 80.00% |
| Lowest unmet energy and unmet proportion | B3, 0.00 kWh and 0% | B2, 17.69 kWh and 2.25% | B2, 98.84 kWh and 8.92% |
| Most admitted / fewest left queue | All, 25 / 0 | B2 and B5, 39.8 / 0.2 | B2 and B5, 59.8 / 0.2 |
| Fewest incomplete departures after admission | B3, 0.0 | B1, 2.2 | B5, 11.8 |
| Shortest admitted-only mean wait | B4, 1.86 min | B1, 13.02 min | B1, 43.70 min |
| Lowest P95 wait | B4, 11.40 min | B1, 75.60 min | B1, 161.40 min |
| Lowest maximum wait | B1, B2, B4 and B5, 18.0 min | B1, 100.5 min | B1, 196.5 min |
| Lowest peak queue | B1 and B4, 0.3 | B1, B2 and B3, 3.4 | B2 and B5, 8.8 |
| Highest point utilisation | B6, 29.88% | B6, 45.04% | B6, 61.05% |
| Lowest peak station power | All, 44.55 kW | B3 and B6, 49.75 kW | All, 50.00 kW |
| Lowest mean station power | B1, 13.50 kW | B4, 20.15 kW | B3, 26.86 kW |

B2, B3, B2 and B1 had the shortest measured mean runtime in low, normal, high and stress respectively. Mean runtimes across the scenario–baseline groups ranged from about 11 to 22 ms on this machine. Timing includes the deterministic execution order and machine variability, so small runtime differences do not establish a persistent speed advantage. Higher occupancy or lower grid power can coincide with larger shortfalls or slower turnover, so these remain descriptive rather than selection objectives.

### Paired effects and fairness

- **Stress:** Compared with B1, B2 changed mean wait by **−4.525 minutes**, satisfaction by **+8.667 percentage points**, and unmet energy by **−13.812 kWh**. B2 lowered wait and increased satisfaction in all ten pairs, and reduced unmet energy in six. B5 improved satisfaction by **9.333 percentage points** and reduced unmet energy by **13.298 kWh** on average. B5 satisfied more requests in all ten pairs.
- **Waiting tail:** Under stress, B1 had the lowest mean P95 wait at **161.40 minutes**, compared with **194.93** for B2 and **201.53** for B5. B1’s mean maximum wait was **196.50 minutes**, compared with **352.50** and **363.00**. EDF improved completion and admission while some vehicles with later deadlines waited substantially longer. These results describe waiting distribution and access to a charger, without evidence about fairness across demographic groups.
- **High:** B2 reduced mean wait by **0.975 minutes** and unmet energy by **3.335 kWh** versus B1. Satisfaction increased by **0.500 percentage points** on average, with improvements on two of ten seeds. B1 had the shorter admitted-only mean and shorter waiting tail.
- **Normal and low:** B3 completed every normal request, while B4 had the shortest mean and P95 wait. B3’s average improvement over B1 was driven by one normal seed. Under low demand all vehicles were served without waiting, and the methods had identical operational outcomes.
- **Deadline-aware power and LSTF:** Adding deadline-aware power to FCFS did not raise stress satisfaction and increased mean waiting and unmet energy slightly. Adding it to EDF raised stress satisfaction from **79.33%** to **80.00%**, while mean wait rose from **44.33** to **45.95 minutes**. Under stress, both LSTF variants had lower satisfaction and higher wait and shortfall than B1. The results are consistent with the risk of giving scarce connections to vehicles that have already lost slack. Isolating the effect of negative slack would require a controlled policy variant.

Stress variation was material. The sample standard deviations for all-arrival mean wait were **20.28, 20.41 and 20.28 minutes** for B1, B2 and B5, respectively. Their corresponding unmet-energy deviations were **91.96, 73.42 and 71.75 kWh**. The fixed seed 42 trajectory also illustrates metric conflict. B6 delivered the most energy at that seed, while B2 and B5 satisfied the highest number of requests. The pilot averages support carrying several baselines forward. [Paired comparisons](../outputs/results/baselines/paired_comparisons.csv), [seed 42 run metrics](../outputs/results/baselines/seed42_run_metrics.csv).

## Reproduction and artifacts

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m scripts.run_baselines --scenarios low normal high stress --seed-start 42 --num-seeds 1
.venv\Scripts\python.exe -m scripts.run_baselines --scenarios low normal high stress --seed-start 100 --num-seeds 10
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

- **Pilot:** [240 run metrics](../outputs/results/baselines/baseline_run_metrics.csv), [means, sample deviations, medians and extrema](../outputs/results/baselines/baseline_summary.csv), [200 matched B1 comparisons](../outputs/results/baselines/paired_comparisons.csv), [shared synthetic requests](../outputs/results/baselines/pilot_scenario_requests.csv), and [pilot settings](../outputs/results/baselines/pilot_settings.json).
- **Regression and fixed stress case:** [metric checks](../outputs/results/baselines/seed42_regression.csv), [24 run metrics](../outputs/results/baselines/seed42_run_metrics.csv), [shared synthetic requests](../outputs/results/baselines/seed42_scenario_requests.csv), [seed 42 settings](../outputs/results/baselines/seed42_settings.json), [stress intervals](../outputs/results/baselines/stress_seed42_intervals.csv), and [stress vehicle outcomes](../outputs/results/baselines/stress_seed42_vehicles.csv).
- **Figures:** [mean waiting](../outputs/figures/baselines/01_mean_wait.png), [satisfaction](../outputs/figures/baselines/02_satisfaction.png), [mean unmet energy](../outputs/figures/baselines/03_mean_unmet_energy.png), [waiting variability](../outputs/figures/baselines/04_wait_variability.png), [unmet-energy variability](../outputs/figures/baselines/05_unmet_energy_variability.png), [wait–energy trade-off](../outputs/figures/baselines/06_wait_energy_tradeoff.png), and [fixed-seed power and queue traces](../outputs/figures/baselines/07_stress_seed42_trajectories.png).

## Limitations and Phase 5 recommendations

These results describe ten development seeds per demand level at one simulated site. Synthetic arrivals and deadline windows draw on pooled historical session timing and energy. They cannot establish real-queue performance. Connections remain non-preemptive, admission happens on a 15-minute grid, and vehicles declare their requests and deadlines when they arrive. No universal policy ranking follows from these comparisons.

For Phase 5, keep B1 as the tail-wait reference and carry B2 and B5 as strong comparisons for mean wait, energy delivery and completion. Evaluate predictions with chronological splits. Preserve delivered energy, elapsed duration and pooled session starts as the label definitions supported by the historical data. For later policy comparisons, predefine how to balance completion and tail waiting, then use matched requests and preserve the final seed set for the finalised method.
