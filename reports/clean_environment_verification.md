# Phase 14B clean-environment verification

The final ZIP was extracted into a fresh Windows temporary directory with spaces in its name. A newly created local virtual environment used Windows 11 x64 and CPython 3.12.6 x64. `setup.bat` ran from the parent directory, installed the pinned requirements and passed `pip check`. A second fresh environment was used to cross-check the authorised restoration. `PYTHONPATH` was cleared and the application resolved its root to the extraction. The workspace and extracted-copy tests used separate output directories.

## Test results

| Scope | Result |
| --- | --- |
| Original project, complete suite | 219 passed and 153 subtests passed in 40.11 s |
| Final ZIP, supported `run_tests.bat` command | 202 passed, 107 subtests passed, 2 existing skips and 15 deselected in 27.16 s |
| Final ZIP, unfiltered suite attempt | 203 passed, 111 subtests passed, 8 failures, 9 setup errors and 2 existing skips in 27.83 s |
| Separate clean extraction with authorised files restored | 219 passed and 153 subtests passed in 45.12 s |
| Dependency consistency | No broken requirements in the fresh environments |

The unfiltered failures and setup errors came from excluded historical inputs. The forecast and GA test class and the versioned-provider class need the cleaned audit, training calibration and matching session residuals for their shared setup. The historical comparison test and dashboard prediction diagnostic test also read the compressed row-level prediction export. The explicit forecast and provider wiring tests need the training and provider inputs. The two pilot tests verify the original protocol, which hashes the original derived inputs. The two existing skips require `data/processed/simulation_calibration_train.csv`, with the integration test additionally requiring bundled `outputs/results/baselines/seed42_run_metrics.csv` and `seed42_regression.csv`. The original tests and their assertions are included intact. The [user guide](../docs/submission_user_guide.md) and manifest give the exact restoration paths and hashes.

## Browser and interface checks

`run_dashboard.bat` ran from outside the extracted project folder and printed the bound local URL. Microsoft Edge 159.0.4402.78 rendered Research Overview, Charging Station Simulation, Machine Learning, Genetic Algorithm, Experimental Results and Research Findings at 1366 px. Overview and Results also rendered at 1024 px and 390 px. The checked views had no Streamlit exception element or page-level horizontal overflow.

Automated interface and archive checks loaded all three evaluation suites, confirmed the original replay advanced and returned to the same saved interval, rendered the historical aggregate comparison and all four uncertainty calibration charts, and checked the saved GA view. All 12 trusted pipelines loaded under scikit-learn 1.10.0 and joblib 1.6.0. The package reported the exact required input when the live forecast, quick GA and development simulation were requested without restoration. The matched historical row-level diagnostic requires its separate prediction export.

The evaluation evidence matched the frozen source hashes. The three archives contain 960, 14 and 280 run rows. All three constraint audits had zero recorded violations. The independent archive contains seven policies in 40 matched scenario groups. Recomputing the primary difference from the packaged run rows gave −0.0002045531 with 95% interval [−0.0085345663, +0.0085607503].

## Explicit actions after authorised restoration

The following actions used Streamlit AppTest in a separate extraction, with local hash-verified copies of the necessary inputs. Runtime values are observations from this machine. The default forecast demonstration uses the saved seed 42. The GA and development station forms explicitly used seed 42.

| Action | Observed result |
| --- | --- |
| Original uncertainty forecast | 20 scenarios and 298 synthetic requests, 0.795 s |
| Refitted-control uncertainty forecast | 20 scenarios and 259 synthetic requests, 0.726 s |
| Experimental uncertainty forecast | 20 scenarios and 256 synthetic requests, 0.790 s |
| Bounded quick DEAP run | Six genes, 22 unique evaluations and three forecast cases, 0.581 s |
| Low-demand conventional development simulation | B1 FCFS equal power, 15 arrivals, 273.11 kWh delivered and zero constraint violations, 0.133 s |

The development simulation wrote to its own new output directory. Stepping through that new replay left the output directory count unchanged. Archive interaction tests also check that ordinary widget changes do not launch compute. The restored extraction remains local and is outside the distributable file list. Default-package verification covers saved evidence and the availability messages for withheld inputs. Live demonstrations are verified only after restoration. Offline dependency installation and other operating systems were outside this verification.

[Packaging report and ZIP checksums](submission_packaging_report.md)
