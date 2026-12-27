@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto setup_needed
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto setup_needed
".venv\Scripts\python.exe" -c "import deap, joblib, matplotlib, numpy, pandas, plotly, pytest, seaborn, sklearn, streamlit"
if errorlevel 1 goto setup_needed
rem The public ZIP omits session-level inputs. The guide documents the full restored command.
".venv\Scripts\python.exe" -m pytest -q tests -k "not ForecastAndGATest and not test_model_scores_align_with_historical_cohorts and not test_ml_diagnostics_and_calibration_render_without_live_inference and not VersionedProviderTests and not test_raw_and_calibrated_points_run_with_the_saved_experimental_provider and not test_explicit_forecast_uses_the_requested_operational_provider and not test_each_risk_policy_receives_the_selected_provider and not test_config_uses_frozen_rolling_budget_and_original_station"
set "TEST_EXIT=%ERRORLEVEL%"
popd
exit /b %TEST_EXIT%

:setup_needed
echo Run setup.bat to install the required dependencies before testing.
popd
exit /b 1


