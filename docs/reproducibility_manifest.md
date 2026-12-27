# Dashboard demonstration reproducibility manifest

Start with the existing Git checkout and the Python environment documented in README.md. Install both requirements files. Keep the local copies of frozen artifacts at the paths below. Git status is from this checkout.

## Source code and environment

- Tracked source directories include `dashboard/`, `src/` and `config/`. Keep `scripts/run_ga_demo.py` for the quick demo fixture. The entry point is `dashboard/app.py`. The QA commands also need `tests/` and pytest.
- Tracked environment inputs are `requirements.txt`, `requirements-demo.txt` and `.streamlit/config.toml`. Recreate the virtual environment on the destination computer.
- The tables name generated results, model binaries and metadata, local derived datasets and calibration inputs where applicable. Groups are additive. Keep the startup inputs for every page. For a live forecast or G4/G5 demonstration, add the inputs for the provider actually selected.

## Offline dashboard startup

| Path | Git status |
| --- | --- |
| `.streamlit/config.toml` | Tracked |
| `config/data_config.json` | Tracked |
| `config/ga_config.json` | Tracked |
| `config/rolling_config.json` | Tracked |
| `config/station_config.json` | Tracked |
| `models/demand_calendar.joblib` | Ignored |
| `models/demand_calendar.json` | Tracked |
| `models/demand_lag.joblib` | Ignored |
| `models/demand_lag.json` | Tracked |
| `models/duration.joblib` | Ignored |
| `models/duration.json` | Tracked |
| `models/energy.joblib` | Ignored |
| `models/energy.json` | Tracked |
| `outputs/results/final/ablation_results.csv` | Tracked |
| `outputs/results/final/confidence_intervals.csv` | Tracked |
| `outputs/results/final/constraint_audit.csv` | Tracked |
| `outputs/results/final/experiment_metadata.json` | Ignored |
| `outputs/results/final/final_run_metrics.csv` | Tracked |
| `outputs/results/final/final_summary.csv` | Tracked |
| `outputs/results/final/paired_comparisons.csv` | Tracked |
| `outputs/results/final/runtime_analysis.csv` | Tracked |
| `outputs/results/ml/test_metrics.csv` | Tracked |
| `reports/data_quality_summary.csv` | Tracked |

## Original supplementary plots and random-search evidence

| Path | Git status |
| --- | --- |
| `outputs/figures/ml/01_demand_fixed_test_week.png` | Ignored |
| `outputs/figures/ml/02_demand_daily_test_totals.png` | Ignored |
| `outputs/figures/ml/04_energy_test_actual_predicted.png` | Ignored |
| `outputs/figures/ml/06_duration_test_actual_predicted.png` | Ignored |
| `outputs/results/final/random_comparator/paired_comparisons.csv` | Ignored |

## Saved station replay

| Path | Git status |
| --- | --- |
| `outputs/results/final/representative_allocations.csv` | Ignored |
| `outputs/results/final/representative_intervals.csv` | Ignored |
| `outputs/results/final/vehicle_outcomes.csv` | Ignored |

## Phase 11 model comparison

| Path | Git status |
| --- | --- |
| `models/experiments/demand_calendar.json` | Ignored |
| `models/experiments/demand_lag.json` | Ignored |
| `models/experiments/duration.json` | Ignored |
| `models/experiments/energy.json` | Ignored |
| `models/experiments/refitted_controls/demand_calendar.json` | Ignored |
| `models/experiments/refitted_controls/demand_lag.json` | Ignored |
| `models/experiments/refitted_controls/duration.json` | Ignored |
| `models/experiments/refitted_controls/energy.json` | Ignored |
| `outputs/results/ml_experiments/phase11b/model_rankings.csv` | Ignored |
| `outputs/results/ml_experiments/phase11b/validation_fold_metrics.csv` | Ignored |
| `outputs/results/ml_experiments/phase11c/forecast_horizon_metrics.csv` | Ignored |
| `outputs/results/ml_experiments/phase11c/historical_test_metrics.csv` | Ignored |
| `outputs/results/ml_experiments/phase11c/historical_test_predictions.csv.gz` | Ignored |
| `outputs/results/ml_experiments/phase11c/original_vs_experimental.csv` | Ignored |

## Phase 12A calibration view

| Path | Git status |
| --- | --- |
| `outputs/results/ml_experiments/phase12a/calibration_population_summary.csv` | Ignored |
| `outputs/results/ml_experiments/phase12a/forecast_scenario_metrics.csv` | Ignored |
| `outputs/results/ml_experiments/phase12a/july_interval_coverage.csv` | Ignored |
| `outputs/results/ml_experiments/phase12a/paired_residual_correlation.csv` | Ignored |
| `outputs/results/ml_experiments/phase12a/raw_vs_calibrated_bias.csv` | Ignored |

## Phase 12B pilot results

| Path | Git status |
| --- | --- |
| `outputs/results/ml_experiments/phase12b/constraint_audit.csv` | Ignored |
| `outputs/results/ml_experiments/phase12b/paired_policy_comparisons.csv` | Ignored |
| `outputs/results/ml_experiments/phase12b/pilot_run_metrics.csv` | Ignored |
| `outputs/results/ml_experiments/phase12b/pilot_summary.csv` | Ignored |
| `outputs/results/ml_experiments/phase12b/progress.json` | Ignored |
| `outputs/results/ml_experiments/phase12b/runtime_summary.csv` | Ignored |
| `outputs/results/ml_experiments/phase12b/scenario_fingerprints.csv` | Ignored |

## Phase 12C independent results

| Path | Git status |
| --- | --- |
| `outputs/results/ml_experiments/phase12c/confidence_intervals.csv` | Ignored |
| `outputs/results/ml_experiments/phase12c/constraint_audit.csv` | Ignored |
| `outputs/results/ml_experiments/phase12c/experiment_protocol.json` | Ignored |
| `outputs/results/ml_experiments/phase12c/final_run_metrics.csv` | Ignored |
| `outputs/results/ml_experiments/phase12c/final_summary.csv` | Ignored |
| `outputs/results/ml_experiments/phase12c/paired_comparisons.csv` | Ignored |
| `outputs/results/ml_experiments/phase12c/primary_comparison.json` | Ignored |
| `outputs/results/ml_experiments/phase12c/risk_tail_analysis.csv` | Ignored |
| `outputs/results/ml_experiments/phase12c/run_completeness.json` | Ignored |
| `outputs/results/ml_experiments/phase12c/runtime_analysis.csv` | Ignored |
| `outputs/results/ml_experiments/phase12c/scenario_fingerprints.csv` | Ignored |

## Original forecast and original rolling development

| Path | Git status |
| --- | --- |
| `config/uncertainty_config.json` | Tracked |
| `data/processed/cleaned_sessions.csv` | Ignored |
| `data/processed/demand_forecasting.csv` | Ignored |
| `data/processed/simulation_calibration_train.csv` | Ignored |
| `outputs/results/ml/calibration_demand_calendar.csv` | Ignored |
| `outputs/results/ml/calibration_demand_lag.csv` | Ignored |
| `outputs/results/ml/calibration_duration.csv` | Ignored |
| `outputs/results/ml/calibration_energy.csv` | Ignored |
| `outputs/results/ml/calibration_session_pairs.csv` | Ignored |

## Saved GA demonstration

| Path | Git status |
| --- | --- |
| `outputs/results/ga/best_chromosome.json` | Tracked |
| `outputs/results/ga/convergence_history.csv` | Tracked |
| `outputs/results/ga/experiment_metadata.json` | Ignored |
| `outputs/results/ga/first_step_decisions.csv` | Ignored |
| `outputs/results/ga/fitness_comparison.csv` | Tracked |
| `outputs/results/ga/quick/best_chromosome.json` | Ignored |
| `outputs/results/ga/quick/convergence_history.csv` | Ignored |
| `outputs/results/ga/quick/experiment_metadata.json` | Ignored |
| `outputs/results/ga/quick/first_step_decisions.csv` | Ignored |
| `outputs/results/ga/quick/fitness_comparison.csv` | Ignored |

## Additional inputs for the live quick GA

| Path | Git status |
| --- | --- |
| `config/ga_config.json` | Tracked |
| `outputs/results/ga/quick/experiment_metadata.json` | Ignored |

## Additional inputs for development station runs

| Path | Git status |
| --- | --- |
| `config/ga_config.json` | Tracked |
| `config/rolling_config.json` | Tracked |
| `data/processed/simulation_calibration_train.csv` | Ignored |

## Provider refitted_control

| Path | Git status |
| --- | --- |
| `config/station_config.json` | Tracked |
| `config/uncertainty_config.json` | Tracked |
| `data/processed/cleaned_sessions.csv` | Ignored |
| `data/processed/demand_forecasting.csv` | Ignored |
| `data/processed/simulation_calibration_train.csv` | Ignored |
| `models/demand_calendar.json` | Tracked |
| `models/experiments/refitted_controls/demand_calendar.joblib` | Ignored |
| `models/experiments/refitted_controls/demand_calendar.json` | Ignored |
| `models/experiments/refitted_controls/duration.joblib` | Ignored |
| `models/experiments/refitted_controls/duration.json` | Ignored |
| `models/experiments/refitted_controls/energy.joblib` | Ignored |
| `models/experiments/refitted_controls/energy.json` | Ignored |
| `models/experiments/selected_models.json` | Ignored |
| `models/experiments/uncertainty/refitted_control/calibration_demand_calendar.csv` | Ignored |
| `models/experiments/uncertainty/refitted_control/calibration_duration.csv` | Ignored |
| `models/experiments/uncertainty/refitted_control/calibration_energy.csv` | Ignored |
| `models/experiments/uncertainty/refitted_control/calibration_metadata.json` | Ignored |
| `models/experiments/uncertainty/refitted_control/calibration_session_pairs.csv` | Ignored |
| `models/experiments/uncertainty/version_registry.json` | Ignored |

## Provider experimental_ml

| Path | Git status |
| --- | --- |
| `config/station_config.json` | Tracked |
| `config/uncertainty_config.json` | Tracked |
| `data/processed/cleaned_sessions.csv` | Ignored |
| `data/processed/demand_forecasting.csv` | Ignored |
| `data/processed/simulation_calibration_train.csv` | Ignored |
| `models/demand_calendar.json` | Tracked |
| `models/experiments/demand_calendar.joblib` | Ignored |
| `models/experiments/demand_calendar.json` | Ignored |
| `models/experiments/duration.joblib` | Ignored |
| `models/experiments/duration.json` | Ignored |
| `models/experiments/energy.joblib` | Ignored |
| `models/experiments/energy.json` | Ignored |
| `models/experiments/selected_models.json` | Ignored |
| `models/experiments/uncertainty/experimental_ml/calibration_demand_calendar.csv` | Ignored |
| `models/experiments/uncertainty/experimental_ml/calibration_duration.csv` | Ignored |
| `models/experiments/uncertainty/experimental_ml/calibration_energy.csv` | Ignored |
| `models/experiments/uncertainty/experimental_ml/calibration_metadata.json` | Ignored |
| `models/experiments/uncertainty/experimental_ml/calibration_session_pairs.csv` | Ignored |
| `models/experiments/uncertainty/version_registry.json` | Ignored |

## Exclude from a demo copy

- The dashboard runs from derived evidence. The original raw CSV, historical experiment checkpoints, unrelated training exports, logs, cache directories, editor settings and prior `outputs/results/dashboard_development/` runs can stay on the research machine.
- The reproducibility audit records paths and Git status. It includes no dataset rows, raw identifiers or secrets. Restore ignored artifacts from the authorised research workspace.

