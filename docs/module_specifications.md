# Module specifications

## A. Dataset preprocessing and feature engineering

![Raw session fields pass through validation and cohort rules into demand, session and calibration tables.](diagrams/final-preprocessing.svg)

The pipeline parses recorded wall-clock starts and ends, removes exact duplicates, flags end-time and energy anomalies and selects public-area or public-parking-lot speed-class-0 sessions. The cleaned source has 72,843 rows after removing 13 exact duplicates. The selected cohort has 9,891 rows before task cutoffs and eligibility checks. A complete 15-minute grid preserves zero arrival bins. Time of day, calendar cycles and strictly past lags feed demand tasks. Start calendar, venue, charger class and operator feed session tasks. The model tables and the 6,029 training-only simulation calibration rows go to separate downstream consumers. User identifiers are excluded from exports. [Preprocessing code](../src/preprocessing.py) · [Export script](../scripts/prepare_dataset.py) · [Configuration](../config/data_config.json) · [Audit](../reports/preprocessing_summary.md)

## B. Machine learning training and inference

![Four historical prediction tasks branch from chronological feature tables, with A2/B/C feeding operational inference.](diagrams/final-ml.svg)

A1 uses recent observed counts to measure one-step demand performance. A2 uses the future calendar at issue time. B and C use session metadata available at start and return kWh and minutes. Original training selects on June, whereas Phase 11B uses expanding chronological folds and Phase 11C refits matched controls and selected variants before July. Preprocessing and fitted target transforms learn only from eligible training rows. Outputs include the pipelines, schemas, metrics and predictions. The forecast provider loads A2/B/C and checks the versioned artifacts. [Original fitting](../src/ml_training.py) · [Chronological folds](../src/ml_experiments/temporal_validation.py) · [Refits](../src/ml_experiments/refit_training.py) · [Inference](../src/ml_experiments/forecast_provider.py)

## C. Residual uncertainty and forecast scenarios

![Different July populations support diagnostic coverage and operational stochastic scenario sampling.](diagrams/final-uncertainty.svg)

Inputs are versioned A2/B/C predictions, July outcome residuals and a public issue context. Sample analogue demand-day blocks and joint session errors, adjust the point estimates, scale pooled demand and convert it to whole arrivals. Add a rate cap and feasible deadline for each forecast request. The resulting equal-weight bank is fixed per search. The separate early/late July diagnostic exports coverage and interval width. The frozen rolling horizon is at most 120 minutes of arrivals and the observation window can extend through the deadlines. [Calibration](../src/ml_experiments/july_calibration.py) · [Residual pools](../src/uncertainty.py) · [Scenario generator](../src/forecast_scenarios.py)

## D. Genetic Algorithm optimisation

![DEAP evaluates, evolves and selects six-dimensional policies against a fixed bank of forecast scenarios.](diagrams/final-ga.svg)

Each search receives a detached observed snapshot, a fixed forecast bank and a seeded budget. Initialise, decode and evaluate candidate weights through isolated simulation copies. Tournament selection, arithmetic crossover, Gaussian mutation, bounded repair and elitism evolve the population. The best evaluated chromosome and its decoded first action go back to the controller. Fitness and evaluation counters are recorded for traceability. [Search](../src/genetic_algorithm.py) · [Rollout context](../src/rollout.py) · [Forecast objective](../src/fitness.py)

## E. Queue and power policies

![The two triplets score waiting and connected vehicles and return ordered admissions and capped charging power.](diagrams/final-policies.svg)

At a boundary, request times, rates, remaining kWh and free ports determine eligibility and feasible shares. The decoder normalises each three-gene group independently. It ranks waiting candidates and computes proportional power with capped redistribution. Existing occupancy is nonpreemptive. Outputs are ordered vehicle IDs and a power mapping for the admitted occupants. The conventional policies use the same simulator interface. [Decoder](../src/ga_policies.py) · [Base policy operations](../src/policies.py) · [Baseline combinations](../src/baselines.py)

## F. Station and rolling-horizon controller

![The realised engine resolves the boundary, reveals arrivals, chooses an action and repeats on the next observed state.](diagrams/final-rolling.svg)

1. The engine processes completions and departures at a boundary, then releases newly due requests into the queue.
2. The rolling queue callback sees a detached snapshot, tests competition and searches only if eligible waiters exceed available ports when at least one is free, or projected usable charging power exceeds the station cap. The power test includes existing occupants and the projected admissions when queue choice is unambiguous.
3. Contention uses the fixed forecast bank and the configured search budget. G0 and a closed future arrival window use an observed-only case. Below the gate, use FCFS and capped equal share.
4. The queue callback saves the first action. The engine assigns chosen vehicles to free ports. The power callback verifies the new occupants before returning the allocation. The engine validates kW, accrues delivered energy and advances one interval or closes the observation window.

The actual scheduler holds future actual requests. Only arrived requests are in the snapshot. The forecast bank contains plausible future requests and rolls forward only in copied states. [Simulator](../src/simulation.py) · [Controller](../src/rolling_controller.py) · [Forecast cache](../src/rolling_optimizer.py)

## G. Experiment execution and statistics

![Each suite fixes its design, shares requests across policies, audits completed runs and compares paired outcomes.](diagrams/final-evaluation.svg)

Inputs are frozen protocols, model fingerprints, station configuration and registered seeds. Each pair shares a request set and full observation window. The runners save audited, fingerprinted runs in separate archives. Paired seed differences and percentile bootstrap intervals are exported for the two final studies. The pilot remains descriptive. Runtime, workload and realised tail summaries are downstream outputs. [Original runner](../scripts/run_final_evaluation.py) · [Pilot](../scripts/run_ml_ga_pilot.py) · [Independent runner](../scripts/run_ml_ga_final_evaluation.py) · [Paired statistics](../src/statistical_analysis.py)

## H. Dashboard

![The six-page app branches into offline archive browsing, replay and explicit development demonstrations.](diagrams/final-dashboard.svg)

Streamlit uses the base archive and hosts overview, station, ML, GA, results and findings pages. Saved evidence is schema-checked and cached by file signatures. The evaluator selector changes which offline archive is displayed. The live provider selector changes the loaded forecast models only when a form is submitted. Archived replay uses Phase 9 traces. A station development run writes to an isolated directory, and quick forecasts and GA demonstrations stay in the dashboard session. Missing local assets produce restore messages. [App](../dashboard/app.py) · [Study loader](../dashboard/services/research.py) · [Model evidence](../dashboard/services/model_evidence.py) · [Live providers](../dashboard/services/demonstrations.py) · [Reproducibility manifest](reproducibility_manifest.md)
