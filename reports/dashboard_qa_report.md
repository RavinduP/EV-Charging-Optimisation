# Research dashboard quality assurance

The six-page dashboard is ready for a local coursework demonstration using the original Phase 9 archive. The complete automated suite passed, the two live simulation cases satisfied the physical constraints, and checks against the original files confirmed the displayed research metrics. Keep the results archive and the original model and calibration files in the local checkout.

## Inspection and dependencies

The review covered the dashboard entry point, six pages, shared charts, services, registry, theme, scientific configuration, existing tests, requirements and saved experimental outputs. The checkout was on branch `development` at `132b860`. The starting working tree already contained a change to `requirements-demo.txt` and untracked files `.streamlit/config.toml`, `tests/test_dashboard.py` and `tests/test_dashboard_interactive.py`. The Streamlit requirement and theme were kept as supplied. The existing dashboard tests gained regression cases.

The Windows virtual environment uses Python 3.12.6. `pip check` reported no broken requirements. Runtime checks exercised Streamlit 1.69.0, Plotly 6.9.0, pandas 3.1.2, NumPy 2.5.5, scikit-learn 1.10.0, DEAP 1.4.4 and joblib 1.6.0. SciPy 1.18.1 and PyArrow 26.0.1 were available for numerical and dashboard operations. Matplotlib 3.11.2 and Seaborn 0.13.2 are present for the scientific project. The verified dashboard uses the Streamlit 1.69 API, including its card and grid widgets. No installation or upgrade was needed.

## Page and functionality checks

| Page | Checked behaviour |
| --- | --- |
| Research Overview | Navigation registry, station settings, archive counts and all four demand filters. Mean cost points and confidence bounds follow the selected demand. |
| Charging Station Simulation | Representative replay selection, next and previous buttons, slider and final boundary. The station displays recorded ports, queue, power and energy. Explicit development runs exercised low-demand B1 and stress-demand G5 using seed 42 and the quick GA budget. Each successful submission wrote a distinct development directory. Stepping through the live result created no additional run. |
| Machine Learning | All four registered views, historical sample counts, MAE, RMSE, R², reference table and saved figures. Generated raw, calibrated, statistical and stochastic forecasts from the clock and public demand. Checked a cleared date, invalid timestamps, missing or incomplete features and insufficient or future A1 history. |
| Genetic Algorithm | Full and quick archive selection, initial and best chromosomes, convergence curves, comparison table and first-step power. The quick demonstration used the existing DEAP search and the matched random comparator. The reference seed reproduced the archived quick best genes and scores. |
| Experimental Results | Demand, method, metric, ablation-source and runtime-scale controls. An empty method selection shows guidance. Checked the outcomes, seed-level, paired effects and runtime/audit views. |
| Research Findings | Checked the primary comparison, historical forecast quality, stress ablations, runtime medians and the separate rolling random-search comparison. The primary confidence interval spans zero. |

## Errors found and corrections

| Finding | Correction or disposition |
| --- | --- |
| Submitting a cleared forecast date raised `TypeError`. | The ML page presents a date prompt before loading model inputs or running the forecast. |
| A replay could accept two simultaneous assignments of one vehicle, or silently omit allocations for unknown intervals and ports. | The replay adapter checks for consecutive intervals, validates allocation boundaries and port IDs, and rejects duplicate vehicle and port assignments. |
| A warmed forecast cache did not track the July CSVs, training data inputs or uncertainty configuration. The live ML path also loaded the historical-only A1 artifact. | The generator keys the cache on the scientific loader's input files and reports a missing input before reuse. Live forecasts load only the models the scientific generator uses. Unreadable pipeline serialization gets an error directing the user to the original artifacts. |
| The ML historical page silently omitted a missing evaluation figure. | It now names the missing figure and its directory while showing the saved scores. The R² card names the coefficient of determination. |
| Development seed controls did not explicitly require a value and converted the value before validation. | The seed fields require a value and use the existing seed validation. Blank, noninteger, negative and final-evaluation seeds are rejected by the relevant control or service. |
| Opening a subpage directly in Chrome logged two HTTP 404 responses for the page-relative Streamlit health and host-configuration endpoints. | Streamlit fell back to the root endpoints and all subpages rendered. Start at the root URL and use the dashboard sidebar during the demonstration. No dependency change was needed. |

The missing-file checks used temporary fixture paths. The original artifacts remained in place.

## Data verification

- **Archived station results.** Checked all eight displayed result metrics across 960 seed runs and 384 method-by-demand means. Independently recalculated mean values and bootstrap bounds from the seeds. Checked the 48 runtime groups, their log and linear charts, and the 960 recorded primary physical audits. Satisfaction is expressed in percent, paired differences in satisfaction in percentage points, waiting in minutes, unmet energy in kWh and runtime in seconds.
- **Matched comparisons.** Recomputed dashboard comparisons for the final paired results, ablations and separate random comparator from matched seed values using the recorded bootstrap setting. The stress G5 mean was **0.365431** and B1 was **0.370112**. The G5 minus B1 estimate was **−0.004681**, with a 95% interval of **[−0.012320, +0.003112]**. The study leaves the direction of the average effect uncertain.
- **Replay and live cases.** Checked all 1,800 saved intervals for the 12 replayable policies. Independently checked the two live runs for eight-port occupancy, 50 kW site power, 11 kW and per-vehicle limits, eligible times, nonnegative energy, energy totals and unique assignments. The baseline took **0.17 s** and the stress G5 case took **7.85 s**, including **621 forecast rollouts**, on the QA host. The runs reported zero violations. [B1 run metadata](../outputs/results/dashboard_development/simulation/d3c5a4efdd614af0823752c234f829f9/run.json) · [G5 run metadata](../outputs/results/dashboard_development/simulation/330fab61cd9a4ae090d412400255253f/run.json)
- **Historical ML.** Loaded all four original pipelines, checked the ordered feature schemas and recomputed historical MAE, RMSE and R² from the saved predictions for the displayed model and reference rows. A1 requires a contiguous sequence of observations ending before its target. The rolling forecast generator takes the issue time and nominal demand, then uses training data and frozen July calibration. It receives no future realised arrivals. Observed delivered energy and elapsed duration differ from simulated requested energy and deadline inputs.
- **Forecast demonstration.** At 6 January 2025 at 17:00 with stress demand, raw, calibrated and statistical modes returned 10.99, 15.78 and 8.84 expected arrivals over the horizon. They respectively yielded 11, 16 and 9 generated requests in one case. The uncertainty-aware forecast returned **14.82** expected arrivals and **298 synthetic requests across 20 cases**.
- **GA.** Recomputed archived forecast-bank fitness and tail cost from scenario costs using the saved objective settings. Verified the two stored chromosome plots, generation histories, runtime and first actions. The live seed-42 quick search evaluated **22** unique chromosomes and reported **0.562118** fitness and **0.761526** worst-tail cost, matching the quick archive at dashboard precision.

Detailed checks and examples are in [metric_verification.csv](../outputs/results/dashboard_qa/metric_verification.csv).

## Automated results and browser coverage

| Suite | Passed | Failed | Skipped | Elapsed |
| --- | ---: | ---: | ---: | ---: |
| Dashboard-specific tests | 17 | 0 | 0 | 14.037 s |
| Complete project suite | 140 | 0 | 0 | 18.136 s |

The dashboard tests are included in the full count. Streamlit issued its usual bare-mode ScriptRunContext warning from the test runner. The tests ran with Python warnings promoted to errors. A separate raw-pipeline probe for repeated malformed date strings also observed pandas' format-inference warning before the parse failure. The dashboard provides a date picker and handles a cleared date directly. [Test summary](../outputs/results/dashboard_qa/test_summary.csv)

Headless Chrome rendered all six pages at 1440 × 900 and 390 × 844. The check covered charts, tables, the saved ML image and displayed content, with no page-level horizontal overflow or app exceptions. A separate desktop session clicked through all sidebar pages, both replay step buttons and all four Results tabs with zero HTTP or JavaScript errors for in-app navigation. Narrow tables and the Results tab row can scroll inside their containers. The live Streamlit session exercised the remaining controls and expensive operations with explicit form submissions. Ordinary widget changes neither started new simulations nor re-executed the forecast and GA demonstrations.

## Remaining limits and manual demonstration checks

- Use the presentation computer and projector for a final visual pass on sidebar navigation, chart hover labels and table scrolling at the intended zoom. Physical touch devices, Safari, Firefox and screen-reader navigation were outside this check.
- Closing a test browser connection logged a Windows asyncio connection-reset and socket warning on the QA server. Completed page and form checks passed.
- Replay covers the representative stress day for seed 1000. The full Results page covers all four demand levels and 20 final seeds. Development actions are synchronous, and higher demand or the rolling budget can add latency.
- The interactive forecast and GA demonstrations use the original registered models and their July calibration. New model experiments need their own artifacts and validation.
- The local generated results and trained pipelines are ignored by Git. A fresh clone needs the study artifacts before it can render the original research pages. The two small QA CSVs can be staged explicitly if versioned QA evidence is needed.

## Launch and verify in Windows CMD

Install only if the environment needs the dependencies. Open the root URL printed by Streamlit. Run verification in a second CMD window.

~~~cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-demo.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m streamlit run dashboard/app.py
~~~

~~~cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -W error -m unittest discover -s tests -p "test_dashboard*.py" -v
.venv\Scripts\python.exe -W error -m unittest discover -s tests
~~~

## Research integrity

The read-only frozen-protocol verification passed. Before and after QA, **2,248 files** across the scientific source, raw and processed data, models, configuration, frozen ML and uncertainty results, Phase 7 search outputs and Phase 9 archive produced the same aggregate SHA-256 fingerprint. Each file contributed its relative path and SHA-256 digest. Transient locks and Python caches were excluded.

~~~text
d931e2ec61a534f40afdef432e25bbe492de0b2c1c6260cc43fe5165b116b0f4
~~~
