# Phase 9 final comparative evaluation

The primary analysis used all **960 runs**. Across the 20 stress pairs, the proposed G5 method averaged **0.365431**, and FCFS with capped equal share (B1) averaged **0.370112**. G5 minus B1 was **-0.004681 [-0.012320, +0.003112]** with a 95% paired bootstrap interval. The paired interval includes zero, leaving the direction of the average effect uncertain.

## Research objectives and final design

The study tests whether evolutionary search, machine learning forecasts, forecast calibration, stochastic scenarios and worst-tail risk weighting improve realised service under constrained charging. Seeds 1000–1019 were used once for each of four demand levels and every method received the same 15, 25, 40 or 60 actual requests for a given seed and level. All cases use 1 January 2025 as a synthetic calendar date. The arrival day ends at midnight and charging continues through the latest deadline. Each method starts from a fresh empty station. The frozen protocol specifies G5 versus B1 on stress composite cost as the sole primary comparison. [Protocol](final_evaluation_protocol.md) · [Checksums and settings](../outputs/results/final/experiment_metadata.json).

## Dataset, forecasting and simulator assumptions

The South Korean data contain historical charging sessions. Recorded starts, delivered energy and elapsed duration inform synthetic inputs. The data contain no observed real-world waiting queues or driver departure deadlines. The study evaluates a historically informed virtual station with eight 11 kW ports, 50 kW grid supply, 15-minute intervals and non-preemptive sessions. Vehicle caps are 3.7, 7 or 11 kW, efficiency is 1.0 and the deadline calculation adds a 30-minute buffer to the greater of the duration proxy and feasible solo charging time.

The Phase 5 held-out historical test MAE/RMSE were 0.4067/0.6073 starts per interval for calendar A2, 9.831/13.643 kWh for delivered energy, and 104.489/149.339 minutes for elapsed duration. The weekday-slot reference reached A2's target with MAE 0.4108 and RMSE 0.6008. The historical-lag A1 model achieved MAE 0.4084 and RMSE 0.6045. Rolling demand forecasts use A2. The learned models underpredicted high targets. July residuals supplied forecast calibration, with 989 paired energy-duration rows. These forecast scores describe recorded sessions. [Historical ML results](ml_model_evaluation.md) · [Uncertainty calibration](uncertainty_evaluation.md).

## Genetic Algorithm and information boundaries

B1, B2 and B3 pair first-come, first-served, earliest deadline and least slack, respectively, with capped equal share. B4, B5 and B6 use the same three queue rules with deadline-aware power. G0 runs with observed requests only. G1 uses statistical arrivals, G2 raw point forecasts, G3 calibrated point forecasts, and G4 and G5 stochastic forecasts.

The GA uses six continuous policy weights, eight individuals, three generations, two elites and tournament size three. Crossover, mutation and per-gene mutation probabilities are 0.8, 0.2 and 0.2, with Gaussian sigma 0.15 and the existing bounded repair. G0–G3 use one forecast case. G4 and G5 use ten stochastic cases while future arrivals remain possible. They used the same bank at all 989 jointly searched issue times. Only the first decoded queue and power action reaches the actual station. Trigger checks skip search whenever there is no choice over queue slots or capped grid power. Actual demand uses its own seed, bank construction and evolution have separate streams, and the models stay frozen.

The realised base cost uses weights 0.25 for mean wait divided by 120, 0.15 for P95 wait divided by 120, 0.40 for unmet energy fraction and 0.20 for unsatisfied fraction. G4 minimises mean forecast cost. G5 assigns 25% to the worst forecast tail and 75% to the mean. The worst 10% of a ten-case bank contains a single draw. This makes the risk contribution sensitive to an individual simulated future.

## Final comparative results

Mean realised composite cost by demand follows. Lower values correspond to better service under the frozen weights.

| Method | Low | Normal | High | Stress |
| --- | --- | --- | --- | --- |
| B1 | 0.000000 | 0.000875 | 0.089222 | 0.370112 |
| B2 | 0.000000 | 0.000875 | 0.091667 | 0.373092 |
| B3 | 0.000000 | 0.000875 | 0.106519 | 0.410035 |
| B4 | 0.000000 | 0.001187 | 0.095607 | 0.376677 |
| B5 | 0.000000 | 0.001187 | 0.095792 | 0.380875 |
| B6 | 0.000000 | 0.001187 | 0.110495 | 0.412696 |
| G0 | 0.000000 | 0.000875 | 0.090231 | 0.363450 |
| G1 | 0.000000 | 0.000875 | 0.086141 | 0.363859 |
| G2 | 0.000000 | 0.000875 | 0.083829 | 0.362187 |
| G3 | 0.000000 | 0.000875 | 0.086443 | 0.362986 |
| G4 | 0.000000 | 0.000875 | 0.088782 | 0.360912 |
| G5 | 0.000000 | 0.000875 | 0.088524 | 0.365431 |

The lowest observed mean costs were 0.083829 for G2 at high demand and 0.360912 for G4 at stress. The ordering is descriptive and uses the sample means. Satisfaction and fulfilment percentages use the original vehicle and energy denominators within each day.

| Method | Satisfied (%) | Mean wait (min) | P95 wait (min) | Unmet (kWh) | Energy fulfilment (%) | Left without port |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 71.50 | 42.38 | 152.55 | 91.51 | 91.46 | 3.95 |
| B2 | 80.75 | 38.54 | 178.35 | 83.57 | 92.16 | 0.15 |
| B3 | 71.50 | 44.84 | 180.11 | 92.86 | 91.38 | 3.65 |
| B4 | 71.17 | 43.64 | 154.91 | 92.34 | 91.39 | 4.40 |
| B5 | 80.67 | 39.90 | 182.02 | 84.09 | 92.11 | 0.25 |
| B6 | 71.42 | 45.84 | 180.37 | 93.12 | 91.36 | 3.70 |
| G0 | 78.75 | 42.71 | 162.56 | 77.17 | 92.81 | 0.80 |
| G1 | 77.50 | 41.73 | 162.75 | 76.45 | 92.88 | 1.00 |
| G2 | 77.25 | 42.02 | 160.42 | 76.72 | 92.85 | 0.90 |
| G3 | 77.58 | 41.94 | 161.14 | 78.75 | 92.66 | 1.00 |
| G4 | 77.42 | 41.40 | 159.64 | 80.31 | 92.51 | 1.20 |
| G5 | 77.58 | 41.30 | 163.87 | 79.70 | 92.57 | 0.95 |

## Paired statistical analysis

The primary comparison had 12 wins, 0 ties and 8 losses for G5 across 20 stress seeds. Its median paired difference was -0.007671. Mean signed relative improvement was +1.26% against mean B1 cost. Compared with B1, G5's stress differences were +6.08 [+4.75, +7.25] percentage points in satisfaction, -1.07 [-1.65, -0.45] minutes in mean wait, +11.32 [+6.26, +16.31] minutes in P95 wait and -11.81 [-16.10, -7.70] kWh of unmet energy, all with 95% paired intervals. Waiting includes customers who leave unserved, for whom the measured wait extends to the deadline.

The intervals use 10,000 percentile resamples of seed outcomes or paired seed differences. Secondary intervals are exploratory and lack multiplicity adjustment. The repeated unit is a simulated day within one demand level. Vehicle records and quarter-hour intervals are dependent observations inside those days. The four demand levels use common seed labels and are reported separately. [Paired comparisons](../outputs/results/final/paired_comparisons.csv) · [Confidence intervals](../outputs/results/final/confidence_intervals.csv).

## Ablations and comparisons with conventional methods

| Question | Comparison | Mean difference [95% interval] | Wins / ties / losses |
| --- | --- | --- | --- |
| RQ1 | G0 vs B1 | -0.006662 [-0.016350, +0.003129] | 14 / 0 / 6 |
| RQ1 | G0 vs B2 | -0.009642 [-0.022214, +0.002752] | 13 / 0 / 7 |
| RQ1 | G0 vs B5 | -0.017426 [-0.030531, -0.005021] | 15 / 0 / 5 |
| RQ2 | G2 vs G0 | -0.001263 [-0.007529, +0.004322] | 9 / 0 / 11 |
| RQ3 | G2 vs G1 | -0.001672 [-0.007379, +0.003709] | 11 / 0 / 9 |
| RQ4 | G3 vs G2 | +0.000799 [-0.004825, +0.006253] | 11 / 0 / 9 |
| RQ5 | G4 vs G3 | -0.002075 [-0.009910, +0.005918] | 13 / 0 / 7 |
| RQ6 | G5 vs G4 | +0.004520 [+0.000619, +0.008589] | 7 / 1 / 12 |
| RQ7 | G5 vs B1 | -0.004681 [-0.012320, +0.003112] | 12 / 0 / 8 |
| RQ7 | G5 vs B2 | -0.007661 [-0.021050, +0.005460] | 12 / 0 / 8 |
| RQ7 | G5 vs B3 | -0.044604 [-0.062397, -0.028992] | 19 / 0 / 1 |
| RQ7 | G5 vs B4 | -0.011245 [-0.019672, -0.002840] | 14 / 0 / 6 |
| RQ7 | G5 vs B5 | -0.015444 [-0.029026, -0.002005] | 13 / 0 / 7 |
| RQ7 | G5 vs B6 | -0.047265 [-0.066497, -0.030467] | 18 / 0 / 2 |

- **RQ1, Search without forecasting.** G0's stress cost differences by reference were B1 -0.006662 [-0.016350, +0.003129], B2 -0.009642 [-0.022214, +0.002752], B5 -0.017426 [-0.030531, -0.005021].
- **RQ2, Adding raw ML forecasts.** G2 minus G0 was -0.001263 [-0.007529, +0.004322] on stress. The paired interval includes zero, leaving the direction of the average effect uncertain.
- **RQ3, ML versus a statistical forecast.** G2 minus G1 was -0.001672 [-0.007379, +0.003709] on stress. The paired interval includes zero, leaving the direction of the average effect uncertain.
- **RQ4, Calibrating the point forecast.** G3 minus G2 was +0.000799 [-0.004825, +0.006253] on stress. The paired interval includes zero, leaving the direction of the average effect uncertain.
- **RQ5, Modelling multiple possible futures.** G4 minus G3 was -0.002075 [-0.009910, +0.005918] on stress. The paired interval includes zero, leaving the direction of the average effect uncertain.
- **RQ6, Adding tail risk.** G5 minus G4 was +0.004520 [+0.000619, +0.008589] on stress. The paired interval lies above zero, favouring the reference for this endpoint.

RQ7 includes all six baselines. Its comparisons contextualise the primary result and show which service metrics drive a cost difference. In RQ5 the forecast distribution and number of rollouts both change. RQ6 changes the risk objective under common banks at matching issue times. Later realised decisions can send the methods along different trajectories.

## Robustness and waiting tails

| Demand | Method | Mean cost | Worst observed cost | Mean of worst two |
| --- | --- | --- | --- | --- |
| Low | B1 | 0.000000 | 0.000000 | 0.000000 |
| Low | G4 | 0.000000 | 0.000000 | 0.000000 |
| Low | G5 | 0.000000 | 0.000000 | 0.000000 |
| Normal | B1 | 0.000875 | 0.017500 | 0.008750 |
| Normal | G4 | 0.000875 | 0.017500 | 0.008750 |
| Normal | G5 | 0.000875 | 0.017500 | 0.008750 |
| High | B1 | 0.089222 | 0.284681 | 0.280015 |
| High | G4 | 0.088782 | 0.276415 | 0.268660 |
| High | G5 | 0.088524 | 0.275411 | 0.270472 |
| Stress | B1 | 0.370112 | 0.634276 | 0.563515 |
| Stress | G4 | 0.360912 | 0.664018 | 0.580469 |
| Stress | G5 | 0.365431 | 0.664031 | 0.588047 |

| Demand | G5 minus B1 [95% paired interval] | Wins / ties / losses |
| --- | --- | --- |
| Low | +0.000000 [+0.000000, +0.000000] | 0 / 20 / 0 |
| Normal | +0.000000 [+0.000000, +0.000000] | 0 / 20 / 0 |
| High | -0.000698 [-0.008117, +0.006801] | 8 / 6 / 6 |
| Stress | -0.004681 [-0.012320, +0.003112] | 12 / 0 / 8 |

The mean of the worst two realised days is a descriptive worst-decile estimate. It uses only two observations per method and demand level and has considerable sampling uncertainty. The long-wait tail and unsatisfied requests jointly inform the service-cost ordering. On stress demand, G5 had a higher realised worst-decile cost than both B1 and G4. This observed tail gives no indication that risk weighting improved the worst realised days. Relative improvements on near-zero low-demand reference costs are sensitive to floating-point roundoff. [All method rankings and worst deciles](../outputs/results/final/algorithm_rankings.csv) · [Cross-seed distributions](../outputs/figures/final/07_cross_seed_cost.png).

## Computational efficiency

The primary run span was 20.7 minutes from the first to the last persisted attempt. Per-run wall time includes simulation and forecast/search work on the chosen worker pool. Summed run times over concurrent workers can exceed elapsed time. Mean per-search cost pools searches within a demand level and method. Baseline search columns are zero because baselines use direct policies.

| Method | Mean run (s) | Median run (s) | Mean per search (s) | Max per search (s) | Mean triggered (%) | Rollouts over 20 days |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 0.026 | 0.026 | 0.000 | 0.000 | 0.0 | 0 |
| B2 | 0.025 | 0.025 | 0.000 | 0.000 | 0.0 | 0 |
| B3 | 0.026 | 0.025 | 0.000 | 0.000 | 0.0 | 0 |
| B4 | 0.026 | 0.025 | 0.000 | 0.000 | 0.0 | 0 |
| B5 | 0.027 | 0.026 | 0.000 | 0.000 | 0.0 | 0 |
| B6 | 0.027 | 0.027 | 0.000 | 0.000 | 0.0 | 0 |
| G0 | 42.178 | 7.083 | 1.141 | 238.052 | 25.1 | 14,938 |
| G1 | 10.324 | 8.545 | 0.260 | 33.388 | 24.4 | 14,162 |
| G2 | 9.240 | 9.243 | 0.213 | 0.436 | 25.1 | 14,490 |
| G3 | 9.765 | 9.382 | 0.222 | 0.473 | 24.9 | 14,294 |
| G4 | 72.512 | 68.681 | 1.973 | 36.505 | 23.9 | 108,082 |
| G5 | 68.831 | 67.255 | 1.927 | 35.423 | 24.2 | 109,674 |

On average, G5 searched at 0.0%, 1.3%, 9.6% and 24.2% of boundaries from low to stress. Stochastic rollouts cover several futures per unique candidate. Recorded search costs also depend on how many boundaries trigger and when the arrival window closes. [Runtime analysis](../outputs/results/final/runtime_analysis.csv).

The timing series contains large concurrent wall-clock spikes. G0 recorded about 238 seconds for a search on each of stress seeds 1002, 1003 and 1004, despite a median stress run of about seven seconds. These values are included in the summary. The logs do not separate operating-system delays from search work, so rollouts and median run time better characterise the usual computational load than the maximum wall time alone.

### Optional random-search comparison

Across 20 stress days, R5 averaged 0.362001 realised cost and G5 averaged 0.365431. R5 minus G5 was -0.003430 [-0.009866, +0.002261] with a 95% paired interval. The paired interval includes zero, leaving the direction of the average effect uncertain. R5's mean satisfaction difference was +0.17 [-1.00, +1.33] percentage points. On R5's 713 actual decision contexts, random search and its shadow GA each evaluated 13,811 distinct candidates across 110,300 scenario rollouts. Random search had lower, tied and higher forecast fitness at 269, 208 and 236 contexts respectively. The random optimiser took 1397.0 s summed over runs, with 1395.2 s of separate shadow computation. The full-day comparison is paired on actual requests. Both controllers follow their own realised trajectory, so the exact budget match applies to R5's shadow contexts. [Random-search results](../outputs/results/final/random_comparator/).

## Constraints and software verification

All 121 preflight tests passed. After a Windows checkpoint sharing fix, all 122 tests passed before resuming. The final 123-test suite also covers the older reference simulator's held-out seed guard. Serial and spawned workers agreed on development traces and outcomes. All 960 final runs passed checks for matching requests and windows, deadlines, occupancy, individual and station power, and energy accounting. The manifest records 0 failed and 0 interrupted primary attempts. A Windows file-sharing conflict stopped the first coordinator after 125 completed checkpoints. Their checksums were verified, and the resumed run used the same scientific protocol after introducing bounded file-access retries. All vehicle outcomes and representative stress seed-1000 traces are available for inspection. [Infrastructure incident](../outputs/results/final/infrastructure/windows_sharing_incident.json) · [Audits](../outputs/results/final/constraint_audit.csv) · [Progress](../outputs/results/final/progress_manifest.json) · [Power trace](../outputs/figures/final/11_stress_power.png) · [Queue trace](../outputs/figures/final/12_stress_queue.png).

## Discussion, limitations and supported conclusions

The primary contrast isolates realised service under the fixed cost weights for the chosen virtual station and stress distribution. Effects on satisfaction, fairness to customers with long waits and net energy delivered can differ, so a lower composite mean alone cannot establish uniform benefit. The forecasting ablations measure the downstream effect of each forecast choice on simulated service.

The simulation models one station with fixed capacity, one historically informed request generator, assumed driver deadlines, and a fixed date for calendar features. The forecast bank is calibrated with one month of residuals and the full results use 20 repetitions per demand level. The charging allocation and queue state are simulated. The outcomes therefore support conclusions about the tested virtual setting and provide no field deployment evidence.

## Reproduction in Windows CMD

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
.venv\Scripts\python.exe -m scripts.run_final_evaluation --preflight
.venv\Scripts\python.exe -m scripts.run_final_evaluation --resume
.venv\Scripts\python.exe -m scripts.run_final_evaluation --resume --random-comparator
.venv\Scripts\python.exe -m scripts.analyse_final_results
```

Add --workers 8 to use the parallel mode validated in development, or --batch 1 through --batch 4 to run a predetermined five-seed batch. Resuming requires matching checksums. [Metrics and request sets](../outputs/results/final/) · [PNG and SVG figures](../outputs/figures/final/).
