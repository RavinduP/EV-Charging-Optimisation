# Algorithm methodology

## Prediction tasks and model versions

The labels come from pooled public slow-charging records, not from the observed queue of a physical station. The common calendar block is hour, minute, weekday, month, weekend, and sine/cosine of fractional hour and weekday. B and C add recorded venue, charger class and operator. Forecasts use the configured virtual context for these categories. Elapsed duration can include idle time, and delivered energy can reflect previous service limits.

| Task and target | Input beyond common calendar | Original Phase 9 pipeline | Refit control | Selected experimental pipeline |
| --- | --- | --- | --- | --- |
| A1, starts per 15 minutes | Lags 1, 4, 96 and 672 and shifted means over 4 and 96 bins. The selected model also uses past sums over 2 and 8, past SD and zero share over 8, EWM span 8 and recent trend. | Random Forest `rf_deeper`, 100 trees, depth 12, leaf minimum 30 | A1-04, same settings | A1-09 Extra Trees, 64 trees, depth 8, leaf minimum 15 |
| A2, starts per 15 minutes | Calendar only. Selected adds hour-by-weekend and cyclic month. | Random Forest `rf_shallow`, 80 trees, depth 7, leaf minimum 20 | A2-03, same settings | A2-11, same forest settings and expanded calendar |
| B, delivered kWh | Venue, charger class and operator at the session start | Gradient Boosting `gb_absolute` on raw kWh | B-02, same settings | B-07, same estimator with log1p target and inverse expm1 |
| C, elapsed minutes | Same context as B, independently fitted | Gradient Boosting `gb_absolute` on raw minutes | C-02, same settings | C-07, same estimator with log1p target and inverse expm1 |

The B and C estimators use absolute-error loss, 120 trees, depth 3, leaf minimum 12 and learning rate 0.04. Seed 42 and the full schemas are recorded in the [original model metadata](../models/), [refitted metadata](../models/experiments/refitted_controls/) and [frozen selection](../models/experiments/selected_models.json). The inference adapter returns energy and duration on their original scales.

**Original split.** Training starts on 1 October 2021 and stops before 1 June 2022. June selects configurations, July calibrates errors, and the August–September historical window is evaluated separately. For session regression, starts before 30 September are included only if the endpoint is observable before 1 October. See the [original configuration](../config/ml_config.json) and [model evaluation](../reports/ml_model_evaluation.md).

**Phase 11 selection and refit.** The four expanding-window validation folds cover March through June 2022. RMSE selects A1/A2 and MAE selects B/C. Matched original configurations and selected variants are then fitted before 1 July. The subsequent August–September comparison uses a previously inspected historical partition. The selected configurations had small validation gains. Relative to the refitted controls, historical A1/A2 RMSE rose and B/C MAE fell slightly. MAE and RMSE are in target units, R² is unitless, and signed prediction bias means predicted minus observed. [Development and historical results](../reports/ml_final_model_evaluation.md)

Timestamp splits, predictor allowlists, shifted count histories, training-only transformations and strict session completion cutoffs limit leakage. Zero-count demand bins remain in the grid. A1 requires observed incoming counts and is a one-step diagnostic with cold-start lag requirements. A2 uses future calendar values known at issue time. The experimental A2 validation evaluates complete 15–120 minute issue blocks. A2 estimates pooled timing patterns and cannot observe a future surge. B and C estimate session proxies using context available at prediction, so errors and incomplete historical labels carry into the scenario assumptions.

`original_phase9` is the operational default with the original July pools. `refitted_control` pairs the original configurations refitted through June with their own July errors. `experimental_ml` pairs the selected refits with their own July errors. Operational generation uses A2/B/C only. [Versioned forecast interface](../src/ml_experiments/forecast_provider.py)

## Residual calibration and forecast scenarios

Residuals are observed minus predicted. Phase 12A uses 2,976 complete July demand bins and 989 eligible paired session rows per version. Its chronological diagnostic estimates pools from July 1–21, using 2,016 bins and 651 session pairs completed strictly before July 22. Four earlier starts with later completions are excluded from the early pool. The late diagnostic uses 960 bins and 334 later completed pairs. The separate operational demand check uses 952 late targets from complete issue blocks. The rolling provider uses full eligible July pools.

The generator samples one analogue day per forecast date and retains the order of the relevant slots. It prefers the same weekday with at least three days, falls back to weekday/weekend with at least three days, then uses all days. Energy and duration residuals are sampled together from a six-hour arrival band containing at least 30 pairs, with a full-pool fallback. The adjusted values are floored at zero for demand, 0.01 kWh for energy and one minute for duration. Virtual count scaling uses nominal daily arrivals divided by the frozen pooled training daily mean. Stochastic rounding adds one to the floor with probability equal to the fractional part. Deterministic modes use cumulative half-up rounding.

Each synthetic request receives a supported power cap and a feasible deadline. Raw, statistical, calibrated and stochastic modes use the same public inputs. The rolling maximum is 120 minutes of future arrivals and ten equally weighted stochastic cases. The original Phase 6 demonstration uses 20 cases. The bank is fixed during each search, and rollouts can extend past the future-arrival horizon to honour case and visible-request deadlines. [Residual implementation](../src/uncertainty.py) · [Scenario implementation](../src/forecast_scenarios.py)

Nominal 90% intervals use empirical inverse-CDF 5th and 95th quantiles of adjusted draws. Coverage is the proportion of observed labels inside the inclusive bounds. Width is upper minus lower in the target's own units.

| Version | Demand coverage / mean width (starts per 15 min) | Energy (kWh) | Duration (min) |
| --- | ---: | ---: | ---: |
| Original | 87.29% / 0.702 | 89.22% / 40.64 | 90.72% / 392.90 |
| Refitted | 87.29% / 0.702 | 90.42% / 40.77 | 90.42% / 397.51 |
| Experimental | 87.29% / 0.702 | 89.82% / 40.22 | 90.72% / 400.69 |

Coverage describes pointwise late-July predictions under this diagnostic. Dependence across bins, broad session intervals and the one-month calibration period limit extrapolation to joint future paths. [Coverage data](../outputs/results/ml_experiments/phase12a/july_interval_coverage.csv) · [Uncertainty comparison](../reports/ml_uncertainty_comparison.md)

## Chromosome and decision decoding

![Six genes split into normalized queue and power triplets and decoded into admission and power decisions.](diagrams/final-chromosome.svg)

The six real-valued genes lie in [0, 1]. Normalise each triplet by its own sum if positive. Queue features are waited minutes divided by waited minutes plus 120, urgency, and fast completion. Let m be feasible remaining charging time in minutes. Urgency is m divided by available deadline time, capped at 1. Fast completion is 1/(1 + m/60). Power uses urgency and near completion with the assigned port, plus remaining divided by original requested energy. Queue eligibility requires an arrived, unexpired waiter. Rank descending by score and break ties by arrival time then vehicle ID. Admit to free ports without displacing current occupants. Power is shared proportionally to the second triplet's scores, redistributing spare capacity after each cap. Zero remaining score sum falls back to equal share over the remaining eligible caps. [Policy decoder](../src/ga_policies.py)

## Search and service cost

| Preset | Population | Generations after initial evaluation | Forecast cases | Elites | Tournament size |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived Phase 7 full single decision | 24 | 12 | 20 | 2 | 3 |
| Frozen rolling evaluation | 8 | 3 | 10 while future arrivals are possible | 2 | 3 |
| Dashboard quick rolling development | 4 | 1 | 3 while future arrivals are possible | 1 | 3 |

The initial population contains the balanced all-0.5 chromosome and seeded uniform draws. The DEAP toolbox uses tournaments with replacement, arithmetic crossover with probability 0.8 per pair and Gaussian mutation with probability 0.2 per individual and 0.2 per gene, with sigma 0.15. Applied operators repair genes by clipping to bounds. Elites carry forward. Exact gene tuples cache evaluation within one context because the snapshot and bank are fixed. Search stops at the generation budget and returns the best evaluated chromosome from the Hall of Fame. The Phase 7 quick single-decision demonstration has its own archived preset. [Search](../src/genetic_algorithm.py) · [GA settings](../config/ga_config.json) · [Rolling presets](../config/rolling_config.json)

**C = 0.25 × W/120 + 0.15 × T/120 + 0.40 × U + 0.20 × S**, where W and T are mean and P95 wait in minutes, U is total unmet energy divided by total requested energy, and S is the fraction of requests that do not complete. Wait runs to admission or to queue departure for unadmitted vehicles. Empty denominators contribute zero. The waiting terms can exceed 1.

G4 minimises the mean forecast scenario cost M. G5 minimises 0.75 M + 0.25 R, where R averages the highest ceil(0.10 N) costs in an N-case bank. At N = 10 this is one case. The realised evaluation applies C to the actual simulated day. Observed worst-decile cost is calculated across realised runs by method and demand level, not inside the search. [Fitness](../src/fitness.py) · [Realised metric adapter](../src/integration_experiments.py)

## Feasibility and state updates

Let Δt = 0.25 hours, η = 1, rᵢ be remaining kWh, and cᵢ and cₚ the vehicle and port rates. For each eligible connected vehicle require 0 ≤ pᵢ ≤ min(cᵢ, cₚ, rᵢ/(ηΔt)). The site requires Σpᵢ ≤ 50 kW. There are eight ports at up to 11 kW each, with unique simultaneous vehicle assignments. Power is zero outside an admitted session and at or after departure. Over one interval the simulator delivers up to pᵢηΔt, deducts energy from remaining demand and records actual delivery. Completion can release the port at the next boundary. Deadlines remove waiting and incomplete connected vehicles. Decoding respects these capacity rules and the simulator validates them directly, rather than adding fitness penalties for illegal actions.

For each synthetic request, sample the vehicle cap from 3.7, 7 and 11 kW. The deadline is arrival plus the maximum of the duration proxy and feasible solo charging time, plus 30 minutes, rounded up to the 15-minute grid. Realised arrivals are confined to one admission day. Observation continues through midnight or the latest deadline, whichever is later. [Station settings](../config/station_config.json) · [Actual request generator](../src/scenario_generator.py) · [Simulation checks](../src/simulation.py)

## Why evolutionary search fits this formulation

Free ports create a combinatorial admission choice. Continuous power is shared, arrivals and energy and deadline proxies are uncertain, and each action changes later queue and occupancy states. Ranking, completion boundaries and P95 wait can produce discontinuous objective changes. Searching six policy weights through the existing simulator offers a bounded, derivative-free way to compare those coupled effects and the competing service objectives.

FCFS is cheap and interpretable. Deadline and slack heuristics prioritise time pressure with little overhead. Deterministic continuous optimisation is feasible with fixed admissions and known windows, and mixed-integer optimisation can model admission and occupancy explicitly. A stochastic numerical formulation can represent uncertainty but needs a specified scenario tree and event and objective formulations. Random search provides a valuable derivative-free comparator and was evaluated with matched unique-evaluation budgets. The GA incurs extra computation and gives no global optimality guarantee. [Original algorithm discussion](algorithm_explanation.md) · [Comparative evidence](experimental_methodology.md)
