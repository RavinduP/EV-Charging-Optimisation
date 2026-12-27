# Machine Learning-Assisted Genetic Algorithm for Electric Vehicle Charging Station Queue and Power Allocation Optimisation Under Uncertainty

Undergraduate Computational Intelligence coursework for **CM4607**.

## Project overview

This completed research prototype decides which electric vehicles to admit from a queue and how much power to allocate to each connected vehicle. It evaluates whether forecasts and a genetic algorithm improve charging service under uncertain demand and limited capacity. The evidence comes from a historically informed synthetic station with eight charging points and a 50 kW supply.

## Install and explore

For the coursework demonstration, use the `EV_Charging_Optimisation_Software.zip` asset, once published, on the [GitHub Releases page](https://github.com/RavinduP/EV-Charging-Optimisation/releases). The custom asset includes the reviewed model binaries and saved evidence. The GitHub source download contains the tracked repository files. See [START_HERE.md](START_HERE.md) and the [submission user guide](docs/submission_user_guide.md).

Extract the software ZIP and run these commands from its project folder in Windows CMD. Setup uses CPython 3.12 x64 and a package index or compatible wheel cache. The verified interpreter is CPython 3.12.6.

```cmd
setup.bat
run_dashboard.bat
run_tests.bat
```

Open the local URL printed by Streamlit. The extracted ZIP supports browsing all three saved evaluation suites, station replay, historical model summaries, uncertainty summaries and the archived GA demonstration. New forecasts, live GA, new station runs and the row-level historical prediction charts require the authorised files specified in the guide and the ZIP manifest. A Git checkout needs the reviewed archive artifacts as well. Use the [workspace artifact map](docs/reproducibility_manifest.md) and the [clean-extraction verification](reports/clean_environment_verification.md) to choose the appropriate setup.

## Dataset

The local research input, `data/raw/ev_charging_transactions.csv`, matches the versioned South Korean `ChargingRecords.csv` by size and checksum. It contains 72,856 session records with 13 columns and no physical station identifier. The raw input stays outside Git and the software ZIP. [Versioned dataset metadata](https://api.figshare.com/v2/articles/22495141/versions/1)

The [dataset analysis](reports/dataset_analysis.md) documents the recorded session events, delivered energy, duration discrepancies and limitations for queue modelling. The raw CSV is kept read-only during development, with derived or synthetic data written separately.

## Simulation settings

| Setting | Starting value |
| --- | --- |
| Charging stations | 1 |
| Charging points | 8 |
| Total station power capacity | 50 kW |
| Maximum charging power per point | 11 kW, illustrative |
| Time between decisions | 15 minutes |
| Daily arrivals by scenario | Low 15, normal 25, high 40, stress 60 |
| Synthetic vehicle power limits | 3.7, 7 and 11 kW |
| Charging efficiency | 1.0 |
| Departure-window buffer | 30 minutes |
| Release points on completion | Yes |
| Scenario seed | 42 |

These are academic assumptions for the virtual station. Edit [config/station_config.json](config/station_config.json) to change them.

## System architecture

| Component | Role |
| --- | --- |
| Data analysis and preprocessing | Inspect the CSV, document record quality and create reproducible derived datasets for supported prediction tasks. |
| Machine learning | Forecast pooled recorded session starts and predict delivered energy and elapsed recorded duration using chronological evaluation. |
| Station simulator | Track waiting vehicles, charging point occupancy, energy delivered and departures as time advances. Apply the same constraints to every policy. |
| Baseline policies | Compare first-come, first-served, earliest-deadline and least-slack queueing with equal-share and deadline-aware power. |
| Scenario generation | Represent uncertainty in future arrivals and vehicle charging needs. Supply common test scenarios to competing policies. |
| Genetic Algorithm | Search jointly for queue priorities and power allocations. Evaluate candidate decisions in the simulator using the forecasts and information available at decision time. |
| Experiment analysis | Compare policies on matched scenarios using measures such as wait time, energy shortfall at departure and station power utilisation. Record settings and seeds and visualise observed results. |

The implementation uses Python, pandas, NumPy, scikit-learn, joblib and DEAP. Matplotlib and seaborn produce research figures. Streamlit and Plotly power the dashboard, and pytest runs the verification suite. The [system architecture](docs/system_architecture.md) shows how the independent actual-request generator keeps future realised arrivals hidden from the rolling controller.

## Project structure

| Folder | Purpose |
| --- | --- |
| `.venv/` | Existing local Python environment for project dependencies. |
| `data/` | Parent folder for project datasets. |
| `data/raw/` | Original input files, including the charging transactions CSV. Treat them as read-only. |
| `data/processed/` | Generated datasets created during preprocessing. |
| `src/` | Reusable Python code for the prototype. The empty `__init__.py` marks it as a package. |
| `scripts/` | Command-line entry points for repeatable project tasks. |
| `notebooks/` | Interactive dataset exploration and analysis. |
| `tests/` | Automated checks for project components as they are implemented. |
| `reports/` | Written coursework reports and summaries of findings. |
| `outputs/` | Parent folder for generated visualisations and experiment results. |
| `outputs/figures/` | Exported plots for analysis and reporting. |
| `outputs/results/` | Experiment metrics and machine-readable results. |
| `models/` | Generated Phase 5 pipelines and metadata for local inference. |
| `config/` | Settings files for future data, simulation and experiment runs. |
| `dashboard/` | Streamlit research pages, shared charts and a read-only archive loader. |

The `.gitkeep` files preserve folders that would otherwise have no tracked files in Git. The ignore rules keep raw and processed dataset files local.

## Install project dependencies on Windows

Run these commands in Command Prompt (CMD) to use the existing virtual environment.

```cmd
cd /d C:\EV_Charging_Optimisation
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

The requirements cover exploration, simulation, prediction and optimisation. Scikit-learn and joblib provide fitted models and persistence. DEAP provides the evolutionary search framework. The tests use Python’s `unittest`.

## Development phases

1. **Exploratory data analysis and feasibility.** Check the dataset source, schema, time coverage, data quality and available targets.
2. **Preprocessing and feature engineering.** Clean and flag session records, select the modeling cohort, and prepare chronological datasets and training-only calibration pairs.
3. **Simulation.** Implement and test discrete station operation, reference policies and synthetic scenarios.
4. **Baselines.** Compare conventional queueing and power allocation policies across matched scenarios.
5. **Prediction.** Build and test models for the supported targets using chronological evaluation and leakage checks.
6. **Uncertainty scenarios.** Generate reproducible demand scenarios and check that they represent the assumptions under study.
7. **Optimisation.** Evolve six continuous queue and power weights for one decision context using a fixed forecast bank.
8. **Rolling integration.** Combine frozen forecasts, the GA and the simulator. Evaluate matched realised development days and document the results.
9. **Final evaluation.** Assess the fixed methods on held-out simulation seeds 1000–1019.
10. **Research dashboard and architecture.** Phase 10A built the Streamlit foundation. Phase 10B added station replay, development simulation, forecasting and the quick GA demonstration. Phase 10C documented the architecture and verified the dashboard.
11. **Model improvement.** Phase 11A audited features, Phase 11B compared candidates on chronological folds, and Phase 11C refitted the selected models and matched controls.
12. **Versioned ML–GA evaluation.** Phase 12A recalibrated uncertainty, Phase 12B integrated the providers and ran the seed-42 pilot, and Phase 12C evaluated all seven policies on independent synthetic seeds.
13. **Final dashboard.** Phase 13A integrated the saved research evidence. Phase 13B checked the live and offline workflows, archive integrity and demonstration portability.
14. **Documentation and packaging.** Phase 14A records the implemented architecture, algorithms, evaluation protocol and Part A evidence. Phase 14B verified the software ZIP from a clean Windows extraction. [Packaging report](reports/submission_packaging_report.md)

## Final technical documentation

- [System architecture](docs/system_architecture.md) and [module specifications](docs/module_specifications.md)
- [Algorithm methodology](docs/algorithm_methodology.md) and [experimental methodology](docs/experimental_methodology.md)
- [Part A traceability](docs/coursework_requirements_traceability.md) and [diagram index](docs/diagrams/README.md)
- [Technical documentation verification report](reports/final_technical_documentation.md)

## Current status

The independent Phase 12C study completed 280 policy runs across 40 synthetic request sets. The preregistered stress-demand G5-E minus G5-R mean cost difference was −0.000205 with a 95% paired interval of [−0.008535, +0.008561]. The interval spans zero. Under stress, G5-E left less energy unmet than FCFS with capped equal share, while the P95 wait was longer. The two final evaluations recorded zero physical constraint violations. The results describe a synthetic station with fixed capacity and pooled historical charging proxies. [Independent evaluation](reports/improved_ml_ga_evaluation.md)

The final Phase 9 evaluation completed all 960 held-out runs across 20 seeds, four demand levels and 12 methods. Under stress, the proposed G5 method had slightly lower average composite cost than first-come, first-served with capped equal share. The primary paired interval included zero. G5 satisfied more customers and left less energy unmet, while its P95 wait was longer. See the [final evaluation report](reports/final_evaluation_report.md).

The Phase 8 controller reoptimises when vehicles compete for a charging point or station power. Its development evaluation is recorded separately. [Phase 8 integration evaluation](reports/integration_evaluation.md).

Earlier reports cover [single-boundary GA evaluation](reports/ga_evaluation.md), [uncertainty calibration](reports/uncertainty_evaluation.md), [frozen ML models](reports/ml_model_evaluation.md), [baseline evaluation](reports/baseline_evaluation.md), [simulation](reports/simulation_summary.md), [preprocessing](reports/preprocessing_summary.md) and [model feature definitions](reports/model_feature_definitions.json).

Reproduce the audit from the project root in Windows CMD.

```cmd
.venv\Scripts\python.exe scripts\analyze_dataset.py
```

## Reproduce Phase 2 preprocessing

From Windows CMD, run the pipeline and its `unittest` checks using the existing virtual environment.

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe scripts\prepare_dataset.py
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The pipeline reads `config/data_config.json`, uses the reusable functions in `src/preprocessing.py`, and writes these reproducible local outputs under `data/processed/`.

| File | Contents |
| --- | --- |
| `cleaned_sessions.csv` | Full deduplicated historical records with traceable source-row IDs and quality flags. |
| `demand_forecasting.csv` | Continuous 15-minute counts, lagged predictors, and a flag for sufficient history. |
| `energy_prediction.csv` | Prediction-time features and eligible delivered-energy labels. |
| `duration_prediction.csv` | Prediction-time features and eligible elapsed-duration labels. |
| `simulation_calibration_train.csv` | Paired observed energy and elapsed duration from eligible training sessions. |

The [quality summary](reports/data_quality_summary.csv) records exclusions and flag counts. Use the explicit input allowlists in the [feature definitions](reports/model_feature_definitions.json) when implementing training. Model A retains its initial 672 intervals to preserve the complete count series. Models requiring all forecast features should filter for `has_sufficient_history`.

## Run the Phase 3 station simulator

The simulator measures waiting, energy shortfall and resource use at a virtual EV station. At each grid boundary it processes completions and departures, adds arrivals, admits waiting vehicles, validates charging power and advances by one interval. FCFS breaks arrival-time ties by vehicle ID. Capped equal-share power redistributes unused allocations within the station, point, vehicle and remaining energy limits. Policy snapshots contain only arrived vehicles and detached state. Connections are non-preemptive.

| Module | Responsibility |
| --- | --- |
| `src/entities.py` | Validated station settings, immutable requests and mutable vehicle and point states. |
| `src/simulation.py` | Grid-based scheduling, policy snapshots, charging and event records. |
| `src/policies.py` | Queue and power policy interfaces and the conventional policies used in Phases 3 and 4. |
| `src/scenario_generator.py` | Handcrafted cases and paired samples from the Phase 2 training calibration file. |
| `src/metrics.py` | Per-vehicle outcomes, station metrics and checks on recorded constraints. |
| `src/simulation_reporting.py` | Scenario input CSV, results, logs and diagnostic figures. |
| `scripts/run_simulation.py` | Command-line execution of the configured scenarios. |

Run these commands from Windows CMD.

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m scripts.run_simulation --scenario demo
.venv\Scripts\python.exe -m scripts.run_simulation --scenario low --seed 42
.venv\Scripts\python.exe -m scripts.run_simulation --scenario normal --seed 42
.venv\Scripts\python.exe -m scripts.run_simulation --scenario high --seed 42
.venv\Scripts\python.exe -m scripts.run_simulation --scenario stress --seed 42
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

Outputs are under `outputs/results/simulation/` and `outputs/figures/simulation/`, organised by scenario and seed. Run the Phase 2 pipeline first if `data/processed/simulation_calibration_train.csv` is absent. For an informed run, the generator samples time, delivered energy and duration from the same training row. It floors the sampled clock time to the interval grid and uses delivered energy as a synthetic request. The deadline covers the greater of sampled duration and the minimum time at feasible solo power, plus the buffer and an upward rounding to the grid.

Waiting time runs from arrival to admission, or from arrival to the deadline for vehicles that leave the queue. The overall mean, satisfaction percentage and unmet energy include those vehicles. Point utilisation divides occupied point-intervals by all possible point-intervals. Mean power includes idle intervals. Informed scenarios include the full arrival day and a tail through the last generated deadline. The peak power is the highest interval allocation. See the [full metric definitions and results](reports/simulation_summary.md#metric-definitions).

Requests and deadlines are known on synthetic arrival, and the model uses fixed equipment limits, constant efficiency and grid-aligned events. Historical arrival queues, numeric rates, actual deadlines and physical site layouts remain unknown.

## Run the Phase 4 baseline experiments

`src/baselines.py` defines the six combinations and pairs each challenger with B1 on matching scenarios and seeds. `src/baseline_reporting.py` generates the comparison figures. The runner generates a single set of requests per scenario and seed from the training calibration file, then passes it to separate simulation states with the same settings and observation window.

| ID | Queue | Power |
| --- | --- | --- |
| B1_FCFS_EQUAL | First come, first served | Capped equal share |
| B2_EDF_EQUAL | Earliest deadline | Capped equal share |
| B3_LSTF_EQUAL | Least slack time | Capped equal share |
| B4_FCFS_DEADLINE | First come, first served | Deadline-aware |
| B5_EDF_DEADLINE | Earliest deadline | Deadline-aware |
| B6_LSTF_DEADLINE | Least slack time | Deadline-aware |

Run seed 42 first to check the saved Phase 3 results, then run the pilot with seeds 100–109. Seeds 1000–1019 are reserved for a later final evaluation.

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m scripts.run_baselines --scenarios low normal high stress --seed-start 42 --num-seeds 1
.venv\Scripts\python.exe -m scripts.run_baselines --scenarios low normal high stress --seed-start 100 --num-seeds 10
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

The runner writes request sets, run metrics, summary statistics and matched differences under `outputs/results/baselines/`. Figures are under `outputs/figures/baselines/`, with interval and vehicle detail retained for the fixed seed 42 stress case. The [baseline evaluation](reports/baseline_evaluation.md) documents the results and metric definitions.

## Run Phase 5 prediction models

Phase 5 reads the existing processed forecast, delivered-energy and elapsed-duration exports and checks their features against the [authoritative manifest](reports/model_feature_definitions.json). The forecasts predict pooled 15-minute counts of recorded starts. A1 uses prior observed counts plus calendar features, while A2 only uses calendar features. Models B and C use recorded-start calendar and known location, speed class and operator metadata to predict delivered kWh and elapsed session minutes.

From Windows CMD, install the requirements, run training and verify the tests.

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m scripts.train_ml_models --seed 42
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

The pipeline fits candidates through May 2022, selects them in June, freezes the selections and generates July calibration residuals. The final test covers August through 29 September. Session outcomes must be observable at the corresponding partition cutoff. Selection uses June RMSE for demand and June MAE for energy and duration. The [ML evaluation](reports/ml_model_evaluation.md) reports candidate comparisons, test metrics, fixed-window plots and July residuals.

Generated `.joblib` pipelines and metadata are in `models/`. Load a trusted local model with `load_model(Path("models"), name)` from `src.ml_prediction` using `demand_lag`, `demand_calendar`, `energy` or `duration`. The corresponding inference functions are `predict_demand_one_step`, `predict_demand_calendar`, `predict_delivered_energy` and `predict_elapsed_duration`. Results and calibration files go to `outputs/results/ml/`. Per-record final test predictions are in its `test_predictions/` subdirectory. Figures go to `outputs/figures/ml/`.

The historical cohort provides pooled recorded starts, delivered energy and logged session duration. Physical station arrival counts, customer-requested energy and departure deadlines require separate mappings for synthetic scenarios. Both demand forests trailed a weekday-slot mean on final RMSE, and the session regressors underestimated high-energy and long-duration sessions. Carry forward the statistical references and paired July residuals when developing and evaluating Phase 6 uncertainty scenarios.

## Run Phase 6 uncertainty forecasts

The forecast generator uses the frozen calendar-only A2 model, with no observed future counts. It scales pooled starts by nominal virtual daily arrivals divided by the complete training-period mean of pooled daily starts. It draws complete July demand-residual days to preserve clock-slot order. It jointly samples energy and elapsed-duration residuals by clock band, and converts the adjusted values into synthetic requests using station limits, efficiency and a departure buffer.

The [uncertainty config](config/uncertainty_config.json) fixes a 120-minute arrivals horizon, 15-minute intervals, 20 scenarios per stochastic bank and nominal 90% interval coverage. Other settings come from [station_config.json](config/station_config.json). The runnable demonstration uses morning and evening issue times with low, normal, high and stress levels. It writes results under `outputs/results/uncertainty/` and figures under `outputs/figures/uncertainty/`. The Phase 5 model and calibration artifacts should already be available locally.

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m scripts.generate_forecast_scenarios --seed 42
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

Use `load_forecast_generator(project_root, uncertainty_config, station_config)` from `src.forecast_scenarios` to build the forecasting interface. Its `generate` method takes the decision-boundary time and optional nominal daily arrivals, horizon, mode, scenario count and development seed. Each case exposes `requests` as immutable `VehicleRequest` objects and an `end_time` that preserves generated deadlines beyond the arrival window. Arrivals begin one interval after issue time. Existing station state and realised future requests stay with the simulator.

`RAW_POINT` uses frozen point forecasts. `CALIBRATED_POINT` uses expected floored values from July residuals. `UNCERTAINTY_AWARE` draws demand blocks and matched session errors. `STATISTICAL_REFERENCE_POINT` substitutes a training-only weekday-and-slot demand profile and uses raw B/C attributes. The [uncertainty report](reports/uncertainty_evaluation.md) compares the modes, summarises coverage on the held-out end of July and documents how to reuse the same forecast bank across candidate decisions later.

## Run the Phase 7 Genetic Algorithm demonstration

The GA evolves six real-valued policy weights. Three rank waiting vehicles and three allocate charging power. `src.ga_policies` decodes the weights. `src.rollout` holds a single forecast bank and resumes the existing simulator from the pre-admission snapshot. `src.fitness` combines mean and P95 waiting, unmet energy and unsatisfied requests with a worst-case tail term across scenarios. `src.genetic_algorithm` uses DEAP to run elitist evolution and compares it with random search at the same unique-evaluation budget. Change the search and objective in [ga_config.json](config/ga_config.json).

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m scripts.run_ga_demo --seed 42 --quick
.venv\Scripts\python.exe -m scripts.run_ga_demo --seed 42
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

The full run uses 24 individuals, 12 generations and 20 uncertainty scenarios. The quick run uses eight individuals, three generations and three scenarios, with separate `quick` subfolders. Set `--population-size`, `--generations`, `--scenario-count` or `--forecast-mode` for development runs. The three point modes use one scenario. Results and figures go to `outputs/results/ga/` and `outputs/figures/ga/`. The reported fitness describes the fixed forecast bank for one decision boundary. The [GA evaluation](reports/ga_evaluation.md) documents the fixture, costs and runtime.

## Reproduce Phase 8 rolling integration

Use the existing Phase 2 simulation calibration CSV, Phase 5 frozen model files and Phase 6 July calibration inputs. From the project root in Windows CMD, run the benchmark, smoke test, bounded pilot and automated tests in this order.

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m scripts.benchmark_rolling --seed 42
.venv\Scripts\python.exe -m scripts.run_integrated_simulation --seed 42 --scenarios low stress --quick
.venv\Scripts\python.exe -m scripts.run_integrated_simulation --seed 42 --scenarios low normal high stress
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

The profiles in [rolling_config.json](config/rolling_config.json) configure the quick, rolling and full search budgets. The default rolling profile uses eight individuals, three generations, two elites, tournament size three and ten stochastic scenarios. Use `--budget` to select a profile, `--population-size`, `--generations` and `--scenario-count` to override it, or `--methods B1 G0 G5` to select methods. The optional `--scenarios stress --quick --methods G5 R5` run includes a random-search controller matched to a shadow GA at each of its decision contexts. Seeds 1000–1019 are reserved for Phase 9 and rejected by the development tools.

The rolling pilot writes metrics, matched differences, requests, decision logs, search histories and stress traces to [integration results](outputs/results/integration/) and plots to [integration figures](outputs/figures/integration/). The prescribed smoke run writes to the `quick` subfolders. Custom runs receive separate folders derived from their options. See the [Phase 8 report](reports/integration_evaluation.md) for the method IDs, results and their interpretation.

## Reproduce Phase 9 final evaluation

The [frozen protocol](reports/final_evaluation_protocol.md) defines 960 primary runs. Every one of the 12 methods receives the same realised requests for each of the four demand levels and 20 held-out seeds. The primary comparison is the stress-day composite service cost of G5 versus B1. The final runner verifies the source and input hashes, and only this runner uses the reserved seeds 1000–1019.

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
.venv\Scripts\python.exe -m scripts.run_final_evaluation --preflight
.venv\Scripts\python.exe -m scripts.run_final_evaluation --resume
.venv\Scripts\python.exe -m scripts.run_final_evaluation --resume --random-comparator
.venv\Scripts\python.exe -m scripts.analyse_final_results
```

The runner is serial by default. Use `--workers 8` to run eight independent case workers, or `--batch 1` through `--batch 4` to run a frozen five-seed batch. A restart with `--resume` checks prior records before continuing. `--retry-failed` is available with `--resume` for an explicitly reviewed identical retry. The separate random-search comparator follows the primary experiment and reuses its stress requests. Analysis requires all 960 primary runs. The [progress manifest](outputs/results/final/progress_manifest.json) lists missing or failed work. See the [final tables and traces](outputs/results/final/) and the [PNG and SVG figures](outputs/figures/final/).

## Run the research dashboard

For a research checkout with the required saved artifacts restored, use the pinned setup and launcher from the project root in Windows CMD. Open the local URL printed in the terminal.

```cmd
setup.bat
run_dashboard.bat
```

**Research Overview** describes the dataset, virtual station and evaluated workload. **Experimental Results** lets you select the original Phase 9 study, the seed-42 Phase 12B pilot, or the independent Phase 12C study before filtering and downloading saved outcomes. The independent view shows the preregistered stress comparison, paired intervals and realised risk tails. **Research Findings** explains the observed trade-offs.

- **Charging Station Simulation** replays the archived stress case at seed 1000 for all twelve evaluated methods. Port cards follow recorded interval allocations. Queue membership comes from recorded arrival, connection and departure times. Active remaining energy covers connected and waiting vehicles at the selected boundary. The final vehicle table covers the entire run.
- **New Development Simulation** runs only when submitted. Choose a demand level, policy, development seed and search budget. G4 and G5 can use the original, refitted control or experimental forecast provider. The original provider is the default. CSV traces and a settings file are saved beneath `outputs/results/dashboard_development/simulation/`. Seeds 1000–1019 and 2000–2019 are reserved for evaluation.
- **Machine Learning** shows the original historical evaluations and figures, Phase 11B validation rankings, Phase 11C matched historical comparisons and Phase 12A uncertainty diagnostics. An explicit forecast action loads the selected frozen A2, energy and duration pipelines. The statistical mode substitutes weekday and time-slot counts for predicted arrivals. A1 requires recent observed arrivals and remains a historical diagnostic.
- **Genetic Algorithm** shows the archived Phase 7 full and quick comparisons. An explicit quick action runs the original DEAP search and matched random comparator on the Phase 7 fixture. The new comparison stays in the dashboard session. Fitness measures the forecast bank for that decision.

The dashboard reads the saved evidence directly. A research checkout needs the local Phase 9 archive, the Phase 11–12 results and the corresponding model artifacts. Restore session inputs only for the features that need them. [Dashboard integration guide](reports/final_dashboard_integration.md) · [Authorised restoration](docs/submission_user_guide.md#restore-authorised-inputs-locally)

Use `run_tests.bat` for the coursework ZIP test scope. For a research checkout with all authorised test inputs restored, run the full suite from Windows CMD.

~~~cmd
.venv\Scripts\python.exe -m pytest tests/test_dashboard.py tests/test_dashboard_interactive.py tests/test_dashboard_research.py -v
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe -m pip check
~~~

See the [final QA report](reports/final_dashboard_qa_report.md), [demonstration checklist](docs/demo_acceptance_checklist.md) and [reproducibility manifest](docs/reproducibility_manifest.md).

| Dashboard module | Purpose |
| --- | --- |
| `dashboard/app.py` | Sets up navigation, selects an installed version and caches the validated archive. |
| `dashboard/pages/` | Composes all six dashboard pages, including the interactive demonstrations. |
| `dashboard/components/` | Shares the Plotly charts, metric cards and demand controls across pages. |
| `dashboard/services/results.py` | Checks file schemas, matched run keys and archived confidence intervals before rendering. |
| `dashboard/services/research.py` | Validates and caches the Phase 12B and 12C study archives alongside the original archive. |
| `dashboard/services/model_evidence.py` | Reads Phase 11 model comparisons and Phase 12A calibration evidence. |
| `dashboard/services/station.py` | Reads and reconstructs saved station traces and exports isolated new development runs. |
| `dashboard/services/demonstrations.py` | Loads frozen model artifacts, generates scenarios and adapts the archived or newly calculated GA results. |
| `dashboard/assets/` | Holds presentation styles and the version registry. |

The [original dashboard registry](dashboard/assets/registry.json) supplies the archived station and Phase 9 results. The evaluation suite selector uses separate archives because the pilot and independent study have different seed populations and result schemas.

The forecast form and the rolling G4/G5 station simulation default to the original models and accept an explicit alternative provider with its matching calibration artifacts. The standalone quick GA demonstration uses the original provider.

```cmd
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```
