# Phase 5 prediction model evaluation

Four point-prediction models were selected on June data and frozen before July calibration and the final August–September evaluation. The demand forests had the lowest June RMSE. On the final test period, the training-only weekday-and-slot means had lower RMSE than either forest. Delivered-energy and elapsed-duration boosting improved test MAE over their training medians, with substantial error on high-energy and long sessions.

## Tasks and data

| Task | Target | Inputs available at prediction time |
| --- | --- | --- |
| A1 historical lag | Pooled recorded session starts per 15-minute interval | Calendar, count lags of 1, 4, 96 and 672 intervals, and means over the past 4 and 96 intervals. Previous intervals must already be observed. |
| A2 calendar only | Pooled recorded session starts per 15-minute interval | Hour, minute, weekday, month, weekend and cyclical hour and weekday. Future timestamps are sufficient. |
| B delivered energy | Historically delivered kWh per session | Calendar at recorded start, `Location`, `ChargerType` and `ChargerCompany`, if known then. |
| C elapsed duration | Recorded end minus recorded start, in minutes | The same recorded-start calendar and known venue or charger metadata as B. |

The cohort pools public-area and public-parking-lot sessions for charger speed class 0. Session starts do not identify actual arrivals at a physical station. Delivered energy describes a recorded outcome. Elapsed duration describes the logged session window, with no independent confirmation of active charging, occupancy or a driver’s deadline. These definitions follow the [data audit](dataset_analysis.md) and [feature manifest](model_feature_definitions.json).

| Task | Train through 31 May | June selection | July calibration | Test, 1 Aug–29 Sep |
| --- | ---: | ---: | ---: | ---: |
| A1 | 22,656 | 2,880 | 2,976 | 5,760 |
| A2 | 23,328 | 2,880 | 2,976 | 5,760 |
| B | 6,029 | 848 | 989 | 1,964 |
| C | 6,029 | 848 | 989 | 1,964 |

The training window starts on 1 October 2021. The historical-lag task excluded the first 672 training intervals because one week of prior counts was unavailable. All June, July and test intervals had enough history. The pipeline rebuilt the lags with shifts and rebuilt the rolling means from the shifted count series, checking every stored value. A1 represents **rolling one-step-ahead** use with immediate visibility of logged starts. A forecast issued for many intervals without intermediate observations would require a different method. A2 can be issued for future timestamps without those observations.

For B and C, the pipeline joined the cleaned audit by `source_row_id`, checked the recorded start and target, and applied the session end as a proxy for when the outcome became observable. Five June starts had outcomes at or after 1 July and were excluded from June selection for both tasks. None of the 989 eligible July rows had an end at or after 1 August. Phase 2 had already removed July sessions crossing its August cutoff. The training label cutoff remained 1 June, and final test outcomes had to be observable before 1 October, allowing follow-up for late September starts. The Phase 5 filter removed no additional training, July or test sessions. Exclusions close to boundaries may underrepresent longer sessions. [Partition counts](../outputs/results/ml/partition_counts.csv), [Phase 2 preprocessing](preprocessing_summary.md).

## Candidate selection

The candidate set was predefined in [ml_config.json](../config/ml_config.json). The demand tasks compared two Random Forest settings and two histogram gradient boosting settings with Poisson loss against zero, training mean and training weekday-and-15-minute-slot mean. A1 additionally compared the count one week earlier. Unseen calendar combinations fall back to the task’s overall training mean. The session tasks compared two Random Forests and two gradient boosters with squared-error or absolute-error loss against the training median.

All learned candidates and reference statistics used only training rows. Session category encoders were fitted on training rows within each pipeline and ignore unknown categories at inference. The predictor allowlists exclude outcome fields, end timestamps, identifiers and duration-quality flags. June RMSE governed demand selection, and June MAE governed B and C selection. Ties use the other error metric, then absolute bias, then the simpler statistical reference if still tied. Fit and prediction runtimes are recorded in seconds. All models were fitted with seed 42 and frozen before the calibration and test evaluations. The calibration and test windows supplied no fitting rows or model-selection criteria.

| Task | Frozen June choice | June primary error | Best other learned candidate | Best reference on the same June metric |
| --- | --- | ---: | --- | --- |
| A1 | `rf_deeper` | RMSE 0.54050 | `rf_shallow` 0.54055, `poisson_medium` 0.54061 | Weekday-slot mean 0.54953 |
| A2 | `rf_shallow` | RMSE 0.54055 | `poisson_small` 0.54162 | Weekday-slot mean 0.54960 |
| B | `gb_absolute` | MAE 9.417 kWh | `rf_deeper` 10.166 kWh | Training median 10.677 kWh |
| C | `gb_absolute` | MAE 91.323 min | `rf_deeper` 95.742 min | Training median 100.032 min |

The forecast candidates were close on June RMSE, particularly for A1. The previous-week reference had A1 June RMSE of 0.764. Zero forecast June MAE was 0.296 on both demand tasks, alongside RMSE 0.640 and zero predicted starts. Its low MAE reflects the many intervals with no recorded starts. The saved models and the test comparison retain the choices made from the specified primary metric. All frozen choices in this run were learned models. [Full candidate comparison](../outputs/results/ml/model_comparison.csv).

## Final test evaluation

Bias is mean **predicted minus observed**. Demand answers are continuous expected starts per interval. Predictions are checked for finiteness and clipped at zero if necessary. Error units match the task, and R² is dimensionless. These values are from the fixed frozen models and the predefined references.

| Task | Frozen model | MAE | RMSE | Bias | R² | Main reference MAE / RMSE |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| A1 | Random Forest, 100 trees, depth 12 | 0.4084 | 0.6045 | −0.1078 | 0.0620 | Weekday-slot mean 0.4111 / 0.6009 |
| A2 | Random Forest, 80 trees, depth 7 | 0.4067 | 0.6073 | −0.1168 | 0.0534 | Weekday-slot mean 0.4108 / 0.6008 |
| B | Absolute-loss Gradient Boosting | 9.831 kWh | 13.643 kWh | −1.644 kWh | 0.0649 | Training median 10.172 / 14.347 kWh |
| C | Absolute-loss Gradient Boosting | 104.489 min | 149.339 min | −14.580 min | 0.0190 | Training median 105.667 / 151.534 min |

Observed test demand was **1,964 starts**. The A1 and A2 forests predicted totals of **1,343.34** and **1,291.35**. Their weekday-slot references predicted **1,498.65** and **1,491.22**, with slightly lower final RMSE. The A1 previous-week reference predicted **1,987** in total and had RMSE **0.812**, so its good aggregate count coexisted with large interval-level error. Zero had MAE **0.341** but predicted no activity and had RMSE **0.711**. The chronology also matters for volume. Observed mean starts per bin increased from about **0.296** in June to **0.334** in July and **0.341** on the test set.

| Selected-demand test subset | Rows | A1 MAE | A1 bias | A2 MAE | A2 bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero recorded starts | 4,200 | 0.206 | +0.206 | 0.199 | +0.199 |
| Positive recorded starts | 1,560 | 0.953 | −0.953 | 0.967 | −0.967 |
| At least 2 recorded starts | 342 | 1.849 | −1.849 | 1.864 | −1.864 |

High-target thresholds were calculated using training data only. The demand threshold is the 90th percentile of the positive training counts. B and C use the 90th percentile of all their training targets. On the 145 high-energy sessions at **43.57 kWh or more**, B had MAE **34.260 kWh** and mean bias **−34.260 kWh**. On the 180 sessions lasting at least **408.107 minutes**, C had MAE **355.321 minutes** and mean bias **−355.321 minutes**. The prediction models substantially understated these tails. On the **1,910** test sessions whose positive reported and timestamp-derived durations agreed within one minute, C had MAE **102.845 minutes**, RMSE **147.862 minutes** and R² **0.0149**. The agreement flag was used to define this evaluation slice only.

Selected model fit times were approximately 5.69 s for A1, 2.20 s for A2, 1.39 s for B and 1.36 s for C in this run. Each selected model predicted its full test batch in under 0.12 s. These times exclude preprocessing outside the fitted pipeline and output writing. [Complete test metrics](../outputs/results/ml/test_metrics.csv), [per-record test predictions](../outputs/results/ml/test_predictions/).

## July residual calibration

Residuals are **observed minus predicted**, the opposite sign of reported prediction bias. The files contain predictions from the frozen June choices, July observations, signed residuals and absolute errors. Session files retain source row IDs, start times and charger or venue metadata, with no user or charger identifiers. The two session datasets shared **989** eligible July rows. Pairing verified source row ID, timestamp and venue or charger metadata for each match.

| Task | July rows | MAE | Mean residual | Residual P5 / median / P95 |
| --- | ---: | ---: | ---: | --- |
| A1 | 2,976 | 0.417 | +0.053 | −0.491 / −0.109 / +1.434 starts |
| A2 | 2,976 | 0.416 | +0.061 | −0.450 / −0.110 / +1.461 starts |
| B | 989 | 9.836 kWh | +1.487 kWh | −15.855 / −1.449 / +30.738 kWh |
| C | 989 | 97.679 min | +8.864 min | −158.860 / −19.671 / +294.368 min |

The paired July energy and duration residuals had Pearson correlation **0.885**. This supports preserving pairs when studying uncertainty in Phase 6, while July alone cannot establish a stable dependence across times of year. The quantiles above describe observed residuals. Coverage and uncertainty intervals remain for later evaluation. [July metrics](../outputs/results/ml/calibration_metrics.csv), [paired July session residuals](../outputs/results/ml/calibration_session_pairs.csv).

## Reproduction and deployment interfaces

```cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m scripts.train_ml_models --seed 42
.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

Use `load_model(Path("models"), name)` from `src.ml_prediction` to load a trusted project-generated pipeline and its metadata. Names are `demand_lag`, `demand_calendar`, `energy` and `duration`. The wrappers are `predict_demand_one_step`, `predict_demand_calendar`, `predict_delivered_energy` and `predict_elapsed_duration`. A1 requires ordered interval counts ending immediately before the forecast. A2 builds the calendar from future timestamps. The session wrappers receive `session_start` and the three known charger or venue fields. The loaders and wrappers validate feature schemas and order. Joblib artifacts require the compatible software versions recorded in the JSON files.

**Verification.** All **63 automated tests** passed, including 12 new tests. The saved pipelines reproduced their exported test predictions upon reload. The four residual exports contain July rows only, and preprocessing and baseline artifacts were preserved.

### Result files

- [Candidate metrics](../outputs/results/ml/model_comparison.csv), [partition counts](../outputs/results/ml/partition_counts.csv), [test metrics](../outputs/results/ml/test_metrics.csv) and [calibration metrics](../outputs/results/ml/calibration_metrics.csv).
- July residuals for [historical-lag demand](../outputs/results/ml/calibration_demand_lag.csv), [calendar-only demand](../outputs/results/ml/calibration_demand_calendar.csv), [delivered energy](../outputs/results/ml/calibration_energy.csv), [elapsed duration](../outputs/results/ml/calibration_duration.csv) and [matched session pairs](../outputs/results/ml/calibration_session_pairs.csv).
- Final test predictions for [historical-lag demand](../outputs/results/ml/test_predictions/demand_lag.csv), [calendar-only demand](../outputs/results/ml/test_predictions/demand_calendar.csv), [delivered energy](../outputs/results/ml/test_predictions/energy.csv) and [elapsed duration](../outputs/results/ml/test_predictions/duration.csv).
- Saved pipelines and metadata under `models/` with matching `.joblib` and `.json` files for `demand_lag`, `demand_calendar`, `energy` and `duration`.

### Figures

- Demand test [8–14 August](../outputs/figures/ml/01_demand_fixed_test_week.png), [daily totals](../outputs/figures/ml/02_demand_daily_test_totals.png) and [June comparison](../outputs/figures/ml/03_demand_june_comparison.png).
- Energy [actual versus predicted](../outputs/figures/ml/04_energy_test_actual_predicted.png) and [test residuals](../outputs/figures/ml/05_energy_test_residuals.png).
- Duration [actual versus predicted](../outputs/figures/ml/06_duration_test_actual_predicted.png) and [test residuals](../outputs/figures/ml/07_duration_test_residuals.png).
- [Session model comparison](../outputs/figures/ml/08_session_june_comparison.png) and [July calibration residuals](../outputs/figures/ml/09_july_calibration_residuals.png).

## Limitations and Phase 6 recommendations

Carry the weekday-slot mean forward alongside the two frozen demand forecasts. The learned forecasts substantially underestimated test volume, while the session predictions explain little of the final test variation and underestimate the largest sessions. Use these as point-prediction references, together with the July residuals, when designing uncertainty scenarios. Keep B and C residual pairs together. For demand, assess whether calibration should condition on calendar periods or preserve dependence across nearby intervals, and account for the observed volume drift. Test any calibration choices without tuning against the final historical test outcomes or the reserved simulation seeds. Define and document how pooled expected starts, delivered energy and elapsed time relate to synthetic single-station arrivals, requested energy and departure windows before using these models in the simulator.
