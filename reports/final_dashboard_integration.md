# Phase 13A · Dashboard integration

The existing six-page Streamlit dashboard now presents the original study, development pilot and independent experiment as separate archives. The original Phase 9 study remains the default results view. The original forecast provider remains the default for supported development runs.

## Page changes

| Page | Added evidence or controls |
| --- | --- |
| Research Overview | Station and forecast architecture, the three forecast versions, and saved Phase 12C run, scenario, policy, search, candidate, rollout and audit counts alongside the original Phase 9 overview. |
| Machine Learning | A1, A2, B and C comparisons, model configuration and cohort checks, historical error and residual displays, A2 lead errors, validation rankings and July calibration. The explicitly submitted forecast demonstration can use any of the three operational providers. |
| Experimental Results | Separate suite selection, demand and policy filters, run and summary downloads, seed comparisons and runtime and audit views. Phase 12C adds the frozen primary interval, per-seed effects and realised risk comparisons. |
| Charging Station Simulation | Original saved replay and development controls. G4 and G5 expose the model provider selector and show the provider used in the resulting run. |
| Genetic Algorithm | The original archived and live quick demonstrations, with a separate explanation of rolling G4 and G5 objectives and the physical checks applied to decisions. |
| Research Findings | The original analysis and the independent paired results, FCFS trade-offs, realised risk, compute cost and synthetic-study limitations. |

## Data source mapping

| Evidence | Source |
| --- | --- |
| Original comprehensive study | `outputs/results/final/` and the original dashboard registry. Existing Phase 5 model scores, figures, station traces and Phase 7 demonstrations remain available. |
| Phase 11B validation | `phase11b/model_rankings.csv` and `phase11b/validation_fold_metrics.csv` under `outputs/results/ml_experiments/`. |
| Phase 11C model evaluation | `historical_test_metrics.csv`, `historical_test_predictions.csv.gz`, `forecast_horizon_metrics.csv` and `original_vs_experimental.csv`. The deployment details and features come from original, selected and refitted model metadata. A matched comparison requires the same row signature, sample count, evaluation dates and units. |
| Phase 12A uncertainty evidence | `calibration_population_summary.csv`, `july_interval_coverage.csv`, `raw_vs_calibrated_bias.csv`, `paired_residual_correlation.csv` and `forecast_scenario_metrics.csv`. The pointwise and operational-horizon diagnostics have separate selections. |
| Phase 12B pilot | `pilot_run_metrics.csv`, `pilot_summary.csv`, `scenario_fingerprints.csv`, `paired_policy_comparisons.csv`, `runtime_summary.csv`, `constraint_audit.csv` and `progress.json`. Pilot energy fulfilment is calculated as 100 times one minus the saved unmet energy fraction. No interval is estimated from its single seed. |
| Phase 12C independent study | `final_run_metrics.csv`, `final_summary.csv`, `scenario_fingerprints.csv`, `primary_comparison.json`, `confidence_intervals.csv`, `paired_comparisons.csv`, `risk_tail_analysis.csv`, `runtime_analysis.csv`, `constraint_audit.csv`, `run_completeness.json` and the sealed protocol. |

The loaders check required files, typed fields and matched groups. Independent run fingerprints and windows must agree with the scenario archive, and the saved pairs must reconcile with the two run values. Changing a source file invalidates the corresponding dashboard cache. Each view reports missing evidence for the selected suite.

## Development provider handling

The original provider uses the existing Phase 5 and Phase 6 loader. Refitted and experimental providers use the Phase 12A version-aware loader and its saved model and residual fingerprints. The forecast cache receives the selected provider when the development controller is created. The policy still determines the G4 or G5 objective. The results-suite selector has no effect on the live provider. Baselines and the observed-only GA bypass forecast generation.

The forms execute on submit. Seed 42 is the default. Seeds 1000–1019 and 2000–2019 are reserved for research evaluation. Development traces and settings are saved in a new directory below `outputs/results/dashboard_development/simulation/`. Standalone forecast and quick GA demonstrations stay in the dashboard session.

## Research findings displayed

The independent archive contains 280 runs covering 40 matched request sets and seven policies. All audits passed. The stress G5-E versus G5-R primary comparison uses 20 seed pairs. The saved mean difference is −0.000205 and the 95% interval is [−0.008535, +0.008561]. The interval includes zero, so the dashboard labels the comparison inconclusive. The interpretation follows the interval bounds. The observed worst-decile analysis uses two runs per policy and demand level and is displayed separately from the forecast tail inside the GA.

The historical archive pools sessions from multiple locations. Energy and duration are historical proxies for synthetic requests and deadlines. The station, power limits and charging rules are fixed. The historical errors remain substantial, and the direction of the effects differs across tasks and operational outcomes. Secondary intervals are exploratory and use no multiplicity correction.

## Verification

- The dashboard suite passed **29 tests** in 19.59 seconds. The full suite passed **217 tests and 151 subtests** in 32.59 seconds, with zero failures and zero skips.
- All six routes rendered through the local Streamlit server. The evaluation suite selector exposed the original, pilot and independent archives and the independent primary comparison and downloads. An explicit experimental forecast produced the arrival, energy and duration charts. The live check caught a label collision between historical tasks and operational providers, which was corrected and covered by a regression test.
- Seed-42 high-demand development checks with G4 and the refitted provider and G5 and the experimental provider each performed eight searches and 123 forecast rollouts, with zero physical violations. The verification traces used temporary directories.
- Dependency check passed with the existing Python environment. The dependency files and Streamlit configuration are unchanged.
- The protected SHA-256 inventory includes the raw and derived research data, model files, scientific source and configuration, earlier reports, and saved research results and figures. Before and after inventories covered **3,629 files** and matched at `c4c622aaa51ae905a5466056284891758c250e64e745817e9d632128aaf51d37`. The Phase 9 protocol also verified against its existing seal.

## Changed files

- Updated `dashboard/pages/overview.py`, `experimental_results.py`, `machine_learning.py`, `simulation.py`, `genetic_algorithm.py` and `findings.py`.
- Extended `dashboard/components/charts.py` and added `dashboard/components/model_evidence.py` and `research_evidence.py`.
- Extended `dashboard/services/results.py`, `demonstrations.py` and `station.py`. Added `dashboard/services/research.py` and `model_evidence.py`.
- Added `tests/test_dashboard_research.py` and this report. Updated `README.md`.

## Launch and manual acceptance

~~~cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m streamlit run dashboard/app.py
.venv\Scripts\python.exe -W error -m unittest discover -s tests -p "test_dashboard*.py"
.venv\Scripts\python.exe -W error -m unittest discover -s tests
~~~

Open the URL printed by Streamlit. Use a second CMD window for tests while the server runs.

- [ ] On Research Overview, check the original study and independent study counts and the physical audit summary.
- [ ] On Experimental Results, switch across all three suites. Verify 960, 14 and 280 run populations. On the independent view, choose stress and G5-E/G5-R and inspect the primary interval crossing zero. Check the downloads against the active demand and policies.
- [ ] On Machine Learning, choose A1 through C and compare their training and historical windows. Inspect A2 lead-time errors, validation rankings and July diagnostic coverage. Submit one experimental forecast and check the provider label.
- [ ] On Charging Station Simulation, step through the Phase 9 replay. Choose a development G4 or G5 case, confirm the default provider and change it explicitly. Submit with seed 42 and confirm the provider and case settings in the replay and exported `run.json`.
- [ ] On Genetic Algorithm, open the saved quick results, review the G4/G5 objectives, and verify a new quick demonstration starts only when submitted.
- [ ] On Research Findings, confirm the original and independent evidence are identified separately, with the primary limitation and operational trade-offs visible.

The saved station replay still uses Phase 9’s exported interval and vehicle-level traces. The later studies are displayed as aggregate and run-level evidence. A checkout without local ignored evidence files shows the corresponding restore message.
