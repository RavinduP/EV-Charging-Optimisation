# System architecture

The prototype decides which waiting EVs to admit and how to share power at one virtual public charging station. Historical charging sessions inform the forecasts and the synthetic demand generator. A rolling controller translates an observable station state into one interval of queue and power decisions.

## Holistic view

![Historical data feeds separate forecast and realised-demand paths. A rolling controller receives a current snapshot and a forecast bank, then returns only the next admission and power decision.](diagrams/final-system.svg)

[Editable final diagram](diagrams/final-system.mmd) · [Diagram index](diagrams/README.md) · [Earlier Phase 10C overview](diagrams/holistic_architecture.svg)

The **forecast path** begins with frozen predictions and July residuals. It generates plausible future requests from the issue time and public nominal demand. A candidate chromosome is tested on copies of the same observed station state. The cases in its bank are synthetic possibilities.

The **realised path** draws training-session pairs with a separate case seed. The term *realised* refers to the arrivals that occur in a simulated evaluation run. Every compared policy sees the same realised request set for a matched seed and demand level. The simulator holds the full schedule internally and makes a request visible only at its arrival boundary.

At each 15-minute boundary the simulator first processes completions and departures, then reveals arrivals due at that time. The queue callback receives the detached, pre-admission snapshot. The controller checks for competition and, if needed, searches using the fixed forecast bank. It records the chosen first-step admissions and power. The later power callback checks that the admitted vehicles occupy the expected ports before returning that allocation. The simulator validates the decisions, delivers energy and advances the clock. The resulting state informs the next boundary.

## Modular view

The final [module specifications](module_specifications.md) trace eight modules with separate diagrams. The earlier consolidated view below remains a reference for the original workflow.

![Eleven connected modules show inputs, operations and outputs from historical preprocessing, modelling and simulation through evaluation and the Streamlit demonstration.](diagrams/modular_architecture.svg)

[Editable Mermaid source](diagrams/modular_architecture.mmd) · [PNG export](diagrams/modular_architecture.png)

| Module | Implemented interface and responsibility |
| --- | --- |
| Preprocessing | [`src.preprocessing`](../src/preprocessing.py) parses and cleans sessions, selects the cohort, builds demand and session feature tables, and audits whether historical labels were observable by the partition cutoff. [`prepare_dataset.py`](../scripts/prepare_dataset.py) exports the derived tables. |
| Model fitting and inference | [`src.ml_data`](../src/ml_data.py) loads eligible chronological tasks. [`src.ml_training.select_model`](../src/ml_training.py) selects candidates on June and `evaluate_frozen` measures their frozen predictions. [`src.ml_prediction.load_model`](../src/ml_prediction.py) checks the fitted pipeline's feature schema. |
| Residual calibration | [`train_ml_models.py`](../scripts/train_ml_models.py) exports July signed errors and matched session residuals. [`src.uncertainty`](../src/uncertainty.py) supplies demand residual pools and paired energy–duration errors. |
| Forecast scenarios | [`ForecastGenerator.generate`](../src/forecast_scenarios.py) uses the clock and public demand to produce raw, statistical, calibrated or stochastic forecast cases. [`ForecastCache.get`](../src/rolling_optimizer.py) clips arrivals to the available day and reuses the immutable bank for matching issue context and mode. |
| Realised request generation | [`generate_informed_scenario`](../src/scenario_generator.py) samples the training-derived calibration rows and configured vehicle rates. [`shared_requests`](../src/final_evaluation.py) stores and verifies the request set and case digest before reuse by a different policy. |
| Event simulation | [`simulate` and `resume_simulation`](../src/simulation.py) use the same event engine. They return interval, allocation, event and vehicle records. Only the actual event scheduler holds the realised future schedule. |
| Rolling gate and direct policies | [`RollingController.queue` and `.power`](../src/rolling_controller.py) coordinate the two callbacks. [`src.baselines`](../src/baselines.py) registers six direct policies, which bypass GA search. |
| GA and scoring | [`optimise`](../src/genetic_algorithm.py) runs DEAP operators and records generation statistics. [`RolloutContext`](../src/rollout.py) places a copied station snapshot in each forecast case. [`evaluate_policies`](../src/fitness.py) computes the bank score. |
| Policy decoding | [`decode_policies`](../src/ga_policies.py) builds queue and power callbacks. [`first_interval_decisions`](../src/simulation.py) executes admission and validates the first allocation on a restored copy of the snapshot. |
| Final evaluation | [`Evaluation.run_case`](../src/final_evaluation.py) runs matched cases, validates each run and checkpoints it. [`src.metrics`](../src/metrics.py) calculates service measures and audits physics. [`src.statistical_analysis`](../src/statistical_analysis.py) summarises matched seed effects after inventory checks. |
| Dashboard | [`dashboard.app`](../dashboard/app.py) routes six pages and loads a registered archive. [`dashboard.services.station`](../dashboard/services/station.py) replays recorded data or runs a separate development case. [`dashboard.services.demonstrations`](../dashboard/services/demonstrations.py) invokes frozen forecasting and bounded GA demonstrations on request. |

## Information boundaries

| Consumer | Data it receives |
| --- | --- |
| Realised event scheduler | Complete immutable realised schedule and station limits |
| Conventional policy or rolling gate | Detached current snapshot, including only arrived requests and observable charging state |
| Forecast generator | Issue time, public nominal demand, station settings, frozen models and calibration pools |
| Candidate evaluator | Snapshot and fixed forecast cases. It can simulate the consequences of those cases in isolated copies. |
| Final evaluator | Completed realised traces, recorded settings and request hashes. These are used after a policy has made its decisions. |

The competition gate searches when eligible waiters compete for available ports or when usable grid-side power exceeds site capacity. Otherwise the rolling methods use first-come, first-served admissions and capped equal share. G0 searches with an observed-only case. Once the public arrival window has no future slots left, the forecast methods also use an observed-only case and still resolve existing deadlines.

The rolling provider selector binds the original, refitted or experimental A2/B/C predictions and their corresponding uncertainty pools. A1 is evaluated on observed-history forecasting and has no operational forecast-bank input. The realised request generator and simulator keep their original configuration for every provider. [Versioned provider](../src/ml_experiments/forecast_provider.py)

Forecast-bank fitness describes a search context. Evaluation uses the cost measured on the realised station traces. See the [final algorithm methodology](algorithm_methodology.md) and [experimental methodology](experimental_methodology.md).
