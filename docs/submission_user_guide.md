# Submission user guide

**Machine Learning-Assisted Genetic Algorithm for Electric Vehicle Charging Station Queue and Power Allocation Optimisation Under Uncertainty**

This CM4607 prototype studies charging priorities and power sharing under limited capacity and uncertain arrivals. It uses historical observations to inform an eight-port, 50 kW synthetic station with 15-minute decisions. It is intended for coursework and local research demonstrations.

## Install and launch

The tested environment is Windows 11 x64 with CPython 3.12.6 x64. The stack uses pandas 3.1.2, NumPy 2.5.5, Matplotlib 3.11.2, seaborn 0.13.2, scikit-learn 1.10.0, joblib 1.6.0, DEAP 1.4.4, Streamlit 1.69.0, Plotly 6.9.0 and pytest 9.2.0. The recorded original and Phase 11C model metadata specify scikit-learn 1.10.0 and joblib 1.6.0. Keep these versions when loading the frozen binaries. The submission requirements file pins the tested environment, including indirect dependencies. Setup needs access to a Python package index or a compatible wheel cache. The ZIP provides no Python installer or wheel collection.

Extract the ZIP and open Windows CMD. If necessary, change the example path to your extraction location. Paths with spaces work.

~~~cmd
cd /d "C:\Coursework Review\EV_Charging_Optimisation"
setup.bat
run_dashboard.bat
~~~

To perform setup and launch manually from that folder:

~~~cmd
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-submission.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1
~~~

If the Python launcher is unavailable, use `python -m venv .venv` after confirming that `python -VV` reports Python 3.12 and a 64-bit build. Open the local URL printed by Streamlit. If the port is in use, run `run_dashboard.bat --server.port 8502`. Press Ctrl+C in CMD to stop the server.

## Demonstration sequence

| Page | What to show |
| --- | --- |
| Research Overview | Station limits, the separation between forecast scenarios and hidden actual requests, and study counts. |
| Charging Station Simulation | Open the saved Phase 9 stress replay and step through adjacent intervals. Discuss occupied ports, queue length, allocated power and cumulative delivery. |
| Machine Learning | Show the original four models, then the three-version Historical comparison for any task and the late-July Uncertainty Calibration summaries. Archived figures and validation rankings are included. |
| Genetic Algorithm | Show the archived quick run, the six weights, convergence, tail cost and first-step actions. |
| Experimental Results | Browse the 960-run Phase 9 archive, 14-run development pilot and 280-run independent archive. Select stress for the 20-pair primary G5-E versus G5-R result. Its confidence interval crosses zero. |
| Research Findings | Discuss the separate original and independent findings, service trade-offs and limitations of the synthetic station. |

Archive views are ready immediately after setup. The historical prediction-row Diagnostics option, live forecasting, live quick GA and new development simulations require authorised restoration. Their startup controls remain visible and the dashboard reports missing input files. For a restored demo, use seed 42, a short forecast, the Quick GA budget and a low-demand conventional station run. Live computation can take several seconds or longer on slower machines. The archived views work independently of those runs. See the [demonstration checklist](demo_acceptance_checklist.md).

## Tests and integrity

Run `run_tests.bat` for the applicable archive tests. Its pytest invocation selects the supported scope without editing the original tests. To run the same command manually:

~~~cmd
.venv\Scripts\python.exe -m pytest -q tests -k "not ForecastAndGATest and not VersionedProviderTests and not test_raw_and_calibrated_points_run_with_the_saved_experimental_provider and not test_model_scores_align_with_historical_cohorts and not test_ml_diagnostics_and_calibration_render_without_live_inference and not test_explicit_forecast_uses_the_requested_operational_provider and not test_each_risk_policy_receives_the_selected_provider and not test_config_uses_frozen_rolling_budget_and_original_station"
~~~

After authorised restoration, use `.venv\Scripts\python.exe -m pytest -q tests`. The accompanying verification report lists the actual test outcomes. The JSON submission manifest lists every bundled file with its byte size and SHA-256, and records the hashes of the external files used for local restoration. It omits its own digest.

## Dataset and distribution

Keon Baek, Eunjung Lee and Jinho Kim, *A dataset for multi-faceted analysis of electric vehicle charging transactions*, Scientific Data 11, 262 (2024). The authors explicitly state that the versioned Figshare data is available under CC BY 4.0. The Figshare API for version 1 returns blank licence fields. This coursework filters the source cohort, aggregates arrivals, fits models, calculates residuals and simulates requests. Bundled figures, metrics and models are coursework-derived artifacts. The raw CSV and historical session-level linkage tables are excluded. Charger company in the model is a category. Simulation vehicle labels are generated locally. [Paper](https://doi.org/10.1038/s41597-024-02942-9) · [Dataset v1](https://doi.org/10.6084/m9.figshare.22495141.v1) · [Dataset metadata](https://api.figshare.com/v2/articles/22495141/versions/1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The package includes the original, refitted and experimental pipelines and metadata, pooled demand inputs, archived aggregate calibration diagnostics, matched evaluation evidence and original replay traces. Energy and duration are historical proxies. Observation-level cleaned data, training pairs, July session residuals and historical prediction rows stay in the authorised research workspace. Historical reproduction additionally uses the original data and archived intermediate features, checkpoints and run ledgers. The runners and frozen protocols are included for inspecting the methodology. Use the authorised workspace for historical reproduction. See the [workspace reproducibility manifest](reproducibility_manifest.md).

## Restore authorised inputs locally

Use a separate extraction. Obtain unmodified files from the project owner or authorised research workspace at the exact paths listed under `excluded_required` in `SUBMISSION_MANIFEST.json`. A conventional development simulation only needs `data/processed/simulation_calibration_train.csv`. The original forecast and quick GA also need `data/processed/cleaned_sessions.csv` and the three `outputs/results/ml/calibration_{energy,duration,session_pairs}.csv` files. For either alternative provider, also restore its three matching residual exports under `models/experiments/uncertainty/<provider>/`. The historical prediction chart needs `outputs/results/ml_experiments/phase11c/historical_test_predictions.csv.gz`. Preserve directory names and compare SHA-256 before copying. Never mix providers or regenerate missing evidence to fill a file slot.

From the fresh extraction root in PowerShell, this copies only manifest-listed derived inputs after checking all their hashes. Set the first path to a workspace you are authorised to read.

~~~powershell
$authorised = 'D:\Authorised Research Workspace'
$manifest = Get-Content -Raw SUBMISSION_MANIFEST.json | ConvertFrom-Json
$inputs = $manifest.excluded_required | Where-Object { $_.path -notlike 'data/raw/*' }
foreach ($item in $inputs) {
    $file = Join-Path $authorised $item.path
    if (!(Test-Path -LiteralPath $file -PathType Leaf) -or
        (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ine $item.sha256) {
        throw "Missing or mismatched authorised input: $($item.path)"
    }
    if (Test-Path -LiteralPath $item.path) { throw "Destination already exists: $($item.path)" }
}
foreach ($item in $inputs) {
    New-Item -ItemType Directory -Force -Path (Split-Path $item.path) | Out-Null
    Copy-Item -LiteralPath (Join-Path $authorised $item.path) -Destination $item.path
}
~~~

The authorised raw source is `ChargingRecords.csv` from the versioned DOI. For historical reproduction only, verify its 7,605,859-byte size, MD5 `09522f5d04d44a18548ac82c2b993663` and the SHA-256 in the manifest, then place it at `data/raw/ev_charging_transactions.csv`. Keep restored session-level files out of the distributable ZIP.

## Troubleshooting

- If setup fails while downloading, check package-index access and retry with the pinned versions. If setup finds the wrong interpreter, use a new extraction with Python 3.12 x64.
- For missing archive evidence, check that the full ZIP was extracted, then check paths and hashes against the manifest.
- For an unavailable live option, restore that option’s exact authorised inputs. The saved replay, research metrics and archived GA view are available for the presentation.
- Use the package source for local runs. The model binaries use joblib serialization and should only be loaded from this reviewed archive or a trusted project source.

