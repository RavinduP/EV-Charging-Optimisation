# Phase 11A · Machine learning audit and feature engineering

This phase audited the four original estimators, built chronological feature tables and ran low-cost demand references. The study uses the existing public slow-charging cohort. The four saved models were loaded for inference. All alternative estimator fits, parameter searches and integration experiments are deferred.

## Source, cohort and data quality

The [original dataset audit](dataset_analysis.md) identifies the file as the South Korean Figshare release with DOI 10.6084/m9.figshare.22495141.v1. The read-only CSV contains **72,856 rows and 13 fields**. Columns are UserID, ChargerID, ChargerCompany, Location, ChargerType, StartDay, StartTime, EndDay, EndTime, StartDatetime, EndDatetime, Duration, Demand. The configured venues are public area and public parking lot, charger class 0, pooled across recorded charger codes. Exact-copy removal dropped 13 copies overall and 3 from the cohort, leaving **9,891 cohort sessions**. Raw SHA-256 is `d541259bed55e2a9bc3413756954e7a059b50f9c9031f1dfc6ec87cbf3afd358`.

The raw audit found **0 blank cells**. The cohort had **0 invalid starts**, **0 invalid ends**, **0 invalid energy values** and **1 nonpositive timestamp-derived elapsed duration**. 689 recorded durations differed from the derived value by more than one minute. The redundant timestamp checks found 0 start and 0 end disagreements at minute precision among parseable pairs. Those fields remain audit-only. The cohort has 2 venues, 2 operator codes, 1 charger class and 215 charger codes. The feature tables omit account and charger codes. [Data quality](../outputs/results/ml_experiments/dataset_quality.csv)

Demand means recorded session starts in the pooled cohort, including constructed zero bins. It does not measure true vehicle arrivals or waiting times. B predicts historically delivered kWh. C predicts recorded end minus start in minutes, which can include inactive time and discrepancies. The data do not establish desired energy, intended deadlines, true site identity, queue state or site-wide capacity. Battery state, battery size, vehicle and driver attributes and traffic are absent. The simulator maps historical proxies to synthetic requests separately.

## Original model audit

| Task | Frozen choice | Train / June / test n | Train / June MAE | Train / June RMSE | Test MAE | Test RMSE | Test R² | Test bias | Test reference MAE / RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 · Lag demand | rf_deeper | 22,656 / 2,880 / 5,760 | 0.3501 / 0.3920 | 0.4919 / 0.5405 | 0.4084 | 0.6045 | 0.0620 | -0.1078 | 0.4111 / 0.6009 |
| A2 · Calendar demand | rf_shallow | 23,328 / 2,880 / 5,760 | 0.3621 / 0.3934 | 0.5059 / 0.5406 | 0.4067 | 0.6073 | 0.0534 | -0.1168 | 0.4108 / 0.6008 |
| B · Delivered energy | gb_absolute | 6,029 / 848 / 1,964 | 9.8602 / 9.4167 | 13.9420 / 13.0653 | 9.8310 | 13.6427 | 0.0649 | -1.6444 | 10.1723 / 14.3474 |
| C · Elapsed duration | gb_absolute | 6,029 / 848 / 1,964 | 92.2673 / 91.3233 | 129.6045 / 127.8835 | 104.4890 | 149.3389 | 0.0190 | -14.5799 | 105.6666 / 151.5338 |

Errors use recorded starts per 15 minutes for A1 and A2, kWh for B and minutes for C. Bias is predicted minus observed. Test references are the training weekday-slot mean for A1 and A2, and the training median for B and C. Test aggregates come from the original saved evaluation. Frozen inference on train and June reproduced the June metrics. June was the original selection window, so its errors are diagnostic. The fitted forests are A1 depth 12 with 100 trees and A2 depth 7 with 80 trees. B and C use absolute-loss boosting, depth 3 and 120 trees. Session models one-hot encode known location, charger class and operator. The full original input distributions, missing counts, metadata and selected predictions are traceable through the [audit tables](../outputs/results/ml_experiments/) and [original report](ml_model_evaluation.md).

- **A1.** Features include the known calendar, lags at 1, 4, 96 and 672 bins and past means over 4 and 96 bins. Its train-to-June gap provides some evidence of limited generalisation. The original weekday-slot reference achieved slightly lower historical test RMSE. Current lags reflect pooled behaviour and require immediate start visibility. Multi-step performance is outside the one-step evidence.
- **A2.** Calendar-only demand is genuinely forecastable ahead. The forest has no input that directly captures shifts in demand level or episodic load. June and historical test totals show underprediction. Extra cyclic terms may improve representation, while testing sparse interactions against simpler profiles is important.
- **B.** Delivered energy varies substantially within venue categories. The model improves historical MAE over the median, but the high-energy tail is underpredicted in June. Charger class is constant and charger operator and venue are imbalanced. Unobserved battery and vehicle state are plausible contributors.
- **C.** The elapsed-time model has the lowest historical R² and large tail errors on June data. Differences between reported and derived duration further limit interpretation, and the dataset has no intended departure feature. Elapsed time may reflect behaviour after charging. That mechanism is a hypothesis.

Demand errors increase from train to June, with a larger RMSE gap for A1. B and C have slightly lower June errors than training errors, so the aggregate gap offers little evidence of overfitting for either session model. All four underestimate high targets in June. This is consistent with regression toward typical values and may reflect limited features or insufficient flexibility. The cause remains uncertain because training and June differ in target composition and June was used for selection. Absolute-loss models estimate a central tendency suited to MAE, which can understate the upper tail of a skewed target.

## Development EDA

Feature decisions use observations from **2021-10-01 through June 2022**. Session distributions use valid paired targets with labels complete strictly before July. All-cohort quality counts are descriptive only.

| Resolution | Bins | Zero bins | Mean | SD | P95 | Max |
| --- | --- | --- | --- | --- | --- | --- |
| 15min | 26,208 | 77.89% | 0.263 | 0.539 | 1 | 5 |
| 30min | 13,104 | 62.22% | 0.526 | 0.796 | 2 | 6 |
| 1h | 6,552 | 42.64% | 1.051 | 1.211 | 3 | 8 |
| 1D | 273 | 0.00% | 25.227 | 5.862 | 35 | 43 |

Mean daily starts across development months ranged from **20.35–29.48**. Weekday and weekend daily means were **25.80** and **23.79**. The four highest-development hour means occurred at **18:00, 17:00, 19:00, 09:00**. Quarter-hour Pearson autocorrelations at lags 1, 96 and 672 were **0.095**, **0.090** and **0.110**. Descriptive variation by time and month motivates profile and drift checks. Sparse bins and the short calendar span limit inference about seasonality.

| Target | n | Mean | Median | SD | P05 | P95 | IQR flags | Skew |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| delivered_energy_kwh | 6,881 | 18.00 | 13.08 | 15.25 | 1.36 | 51.30 | 453 | 1.18 |
| elapsed_duration_minutes | 6,881 | 185.76 | 158.85 | 142.50 | 15.43 | 486.62 | 449 | 1.24 |

The IQR rule flags both low and high extremes for inspection. Valid eligible records were retained. Log1p skewness was **-0.53** for B and **-1.54** for C. The transformation reverses skew in both targets and increases its magnitude for duration. Compare it with raw and robust targets in original units before choosing a treatment. Pearson energy–duration correlation was **0.917**, and Spearman was **0.916** in 6,881 eligible development sessions. The [category breakdown](../outputs/results/ml_experiments/energy_duration_relationship.csv) includes groups with at least 20 rows and describes association. Actual energy and duration cannot be used to predict each other at recorded start.

## Residual evidence

Development residuals are observed minus predicted. The high thresholds come from the original training targets, using positive counts for demand. The following rows describe June. [Full residual groups](../outputs/results/ml_experiments/residual_analysis.csv) · [Extreme errors](../outputs/results/ml_experiments/extreme_residuals.csv)

| Task | Training high threshold | June tail n | Tail MAE | Tail bias | Tail signed residual P05 / median / P95 |
| --- | --- | --- | --- | --- | --- |
| A1 · Lag demand | 2.00 | 133 | 1.688 | -1.688 | 1.39 / 1.59 / 2.61 |
| A2 · Calendar demand | 2.00 | 133 | 1.702 | -1.702 | 1.42 / 1.62 / 2.57 |
| B · Delivered energy | 43.57 | 62 | 31.244 | -31.244 | 14.04 / 30.05 / 49.04 |
| C · Elapsed duration | 408.11 | 67 | 299.923 | -299.923 | 117.10 / 292.61 / 511.16 |

Both demand forests predict positive counts in many empty bins and understate active intervals. High-target residuals are the dominant direction of tail error for B and C under the development diagnostics. The August–September archive was already evaluated and inspected. Its results are descriptive context, and none of its residuals were used to design or select features.

## Proposed features and leakage controls

| Task | First comparison | Additional alternatives to test separately |
| --- | --- | --- |
| A1 | Original observed-history benchmark plus shifted sums over 30, 60 and 120 minutes | Shifted dispersion, zero share, recent trend and exponentially weighted counts. One step only. Daily and weekly lags are retained controls. A recursive design would feed its own predictions to later steps. |
| A2 | Original calendar plus fold-frozen weekday, slot and weekday-hour profiles | Coarse weekly interactions, cyclic encodings and 60-minute forecasts distributed into four 15-minute slots. No future observed counts are inputs. |
| B | Recorded-start clock, venue and operator plus past-only group energy statistics | Venue/time interaction, log1p or robust targets. Charger class and its time interaction add no independent signal in the current cohort. |
| C | Same arrival-time context plus past-only group duration statistics | Log1p or robust targets. A predicted-energy stack would require separate leakage-safe out-of-fold predictions in a later experiment. |

The experimental feature exports are a registry of candidate columns. Select feature blocks in the next phase. Avoid simultaneously adding equivalent clock and slot encodings or the category and its hand-coded indicators. Treat ISO week, month–hour and weekday-slot interactions as exploratory on this short, sparse history. Use fold-local categorical preprocessing and explicit missing values. Public holidays are excluded because a verified prediction-time input was not supplied.

Profiles for training use complete days strictly before the forecast issue date, including when the target crosses midnight. Validation profiles freeze at the fold origin. B and C training encodings use only eligible observations that finished strictly before each training row's start, with smaller groups backed off to the past global distribution. At validation, these summaries are frozen from training only. The group frequencies and support counts distinguish fallback from directly observed group estimates. At cold start zero-valued summary fields come with zero history support. The CSV schema exports timestamps and targets as separate roles outside the explicit predictor lists.

Identifiers, raw end fields, duration-agreement flags, actual energy/duration as cross-target inputs, current/future counts, all-data target summaries, unavailable vehicle variables and virtual station states are blocked. Session labels ending exactly at a training or validation cutoff are excluded. No fold reads an unfinished label. [Feature inventory](../outputs/results/ml_experiments/feature_inventory.csv) · [Leakage audit](../outputs/results/ml_experiments/feature_leakage_audit.csv) · [Feature blocks](../outputs/results/ml_experiments/feature_set_summary.csv)

## Validation and bounded Phase 11B plan

Original train starts 2021-10-01 and stops before 2022-06-01. Original June selection stops before 2022-07-01. July calibration stops before 2022-08-01. Historical test starts 2022-08-01 and excludes 2022-09-30; session follow-up is strictly before 2022-10-01. July remains reserved. August–September can later be reported as an exploratory historical comparison only after selection is frozen.

The expanding origins score March, April, May and June respectively. Train starts stay fixed. Training transforms and target-dependent summaries are fit separately per fold. A1 predicts the interval beginning at its issue time using completed bins. A2 uses disjoint 120-minute issue blocks and scores the +15 to +120 minute targets on the same 15-minute grid for every compared method. The partial edge blocks are excluded so no feature fit uses a count unavailable at the first issue. A2 scores daily totals only on date groups present for all 96 slots. Methods share feature-task populations within folds. There is no random split or resampling across temporal boundaries.

| Month | Task | Train rows | Validation rows | Late training labels | Late validation labels |
| --- | --- | --- | --- | --- | --- |
| 2022-03 | A1 · Lag demand | 13,824 | 2,976 | 0 | 0 |
| 2022-03 | A2 · Calendar demand | 14,488 | 2,968 | 0 | 0 |
| 2022-03 | B · Delivered energy | 3,621 | 769 | 6 | 4 |
| 2022-03 | C · Elapsed duration | 3,621 | 769 | 6 | 4 |
| 2022-04 | A1 · Lag demand | 16,800 | 2,880 | 0 | 0 |
| 2022-04 | A2 · Calendar demand | 17,464 | 2,872 | 0 | 0 |
| 2022-04 | B · Delivered energy | 4,396 | 776 | 4 | 5 |
| 2022-04 | C · Elapsed duration | 4,396 | 776 | 4 | 5 |
| 2022-05 | A1 · Lag demand | 19,680 | 2,976 | 0 | 0 |
| 2022-05 | A2 · Calendar demand | 20,344 | 2,968 | 0 | 0 |
| 2022-05 | B · Delivered energy | 5,176 | 848 | 5 | 4 |
| 2022-05 | C · Elapsed duration | 5,176 | 848 | 5 | 4 |
| 2022-06 | A1 · Lag demand | 22,656 | 2,880 | 0 | 0 |
| 2022-06 | A2 · Calendar demand | 23,320 | 2,872 | 0 | 0 |
| 2022-06 | B · Delivered energy | 6,029 | 848 | 4 | 5 |
| 2022-06 | C · Elapsed duration | 6,029 | 848 | 4 | 5 |

The following small reference checks use identical validation targets within each task. The hourly reference learns weekday/hour means and pooled training quarter-hour shares, then converts predictions back to 15-minute slots before scoring. These checks assess feasibility. They do not establish an improved trained model.

| Task | Sanity reference | Mean fold RMSE | Mean fold MAE | Mean fold daily MAE |
| --- | --- | --- | --- | --- |
| A1 · Lag demand | training_mean | 0.5538 | 0.4150 | 4.30 |
| A1 · Lag demand | weekday_slot_mean | 0.5378 | 0.3758 | 4.55 |
| A1 · Lag demand | previous_week_naive | 0.7323 | 0.3968 | 5.75 |
| A2 · Calendar demand | training_mean | 0.5543 | 0.4146 | 4.38 |
| A2 · Calendar demand | weekday_slot_mean | 0.5377 | 0.3754 | 4.60 |
| A2 · Calendar demand | hourly_weekday_hour_then_pooled_shares | 0.5313 | 0.3749 | 4.60 |

Primary selection uses mean fold **RMSE** for A1 and A2 and mean fold **MAE** for B and C. Use the other absolute-error metric as tie-breaker, then prefer the simpler predeclared configuration. Report R², signed bias, actual and predicted totals, daily and peak errors, and zero/nonzero demand separately. Report median absolute error and original-unit target-range errors for energy and duration. Fit training-only target range thresholds. MAPE is unsuitable as a primary count metric with frequent zeros. For later uncertainty comparisons, report empirical coverage, average interval width and calibration by horizon and supported group.

Start with statistical references, fold-refitted original controls, regularised Poisson or shallow Extra Trees for demand, and Extra Trees plus raw/robust/log targets for sessions. Add at most one external boosted-tree family only if the first stage justifies it. Candidate rows explain where CatBoost, XGBoost and LightGBM could help. Use seed 42, at most 12 configurations per task including up to 2 external configurations, 4 folds each, 192 total fit attempts, one worker per estimator and a 60-minute budget for comparison. Record failures and elapsed time. This scope fits the small session cohort and controls selection effort. Hold any final development refit and July calibration for later. [Candidate plan](../outputs/results/ml_experiments/candidate_model_plan.csv)

Inference diagnostics, feature tables and baseline summaries do not demonstrate better control outcomes. Any relationship between prediction quality and realised queue or power outcomes requires a separate matched integration experiment.

## Reproduction

Run from the project root with the existing Windows virtual environment and the original data and models on disk.

~~~cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -W error -m scripts.audit_ml_models
.venv\Scripts\python.exe -W error -m unittest discover -s tests -p "test_ml_experiment*.py" -v
.venv\Scripts\python.exe -W error -m unittest discover -s tests
~~~

Files are isolated under [results](../outputs/results/ml_experiments/), [PNG and SVG figures](../outputs/figures/ml_experiments/) and [compressed fold tables](../data/processed/ml_experiments/). No new estimator binary is required. The report and registry are derived outputs.
