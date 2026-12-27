# Phase 11C · Frozen experimental refits and historical evaluation

This phase refits the four configurations selected by the predeclared Phase 11B metrics and their matched original controls. It evaluates them on previously inspected historical observations. The evaluation is exploratory. Results describe prediction errors on the recorded charging cohort. The effect on queueing and power allocation remains unmeasured.

## Frozen choices and training populations

| Task | Frozen candidate | Matched control | Through-June rows per fit | Selection metric | Validation control | Validation candidate | Validation reduction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | A1-09 | A1-04 | 25,536 | RMSE | 0.5302 | 0.5290 | +0.223% |
| A2 | A2-11 | A2-03 | 26,200 | RMSE | 0.5300 | 0.5290 | +0.179% |
| B | B-07 | B-02 | 6,881 | MAE | 9.6131 | 9.5929 | +0.211% |
| C | C-07 | C-02 | 6,881 | MAE | 90.3558 | 90.3044 | +0.057% |

A1-09 uses 64 Extra Trees, depth 8 and minimum leaf size 15. It adds shifted recent count summaries and remains a one-step observed-history benchmark. A2-11 keeps the original 80-tree Random Forest, depth 7 and minimum leaf size 20, adding hour-by-weekend and cyclical month features. B-07 and C-07 use independent absolute-loss Gradient Boosting estimators with 120 trees, learning rate 0.04, depth 3 and minimum leaf size 12. Their saved estimators apply log1p in fitting and expm1 during prediction. C-07 is the predeclared validation MAE winner. Its development RMSE, bias magnitude and R² were worse than the matched control's. The improvements were marginal across the four validation months. [Frozen selection](../models/experiments/selected_models.json) · [Phase 11B evidence](ml_improvement_evaluation.md)

All eight model fits used rows from 2021-10-01 inclusive to 2022-07-01 exclusive. A1 drops the lag warm-up. A2 excludes partial issue blocks using the Phase 11A boundaries and scores leads of 15 through 120 minutes. Session rows come from the original public slow-charging cohort and require valid positive elapsed time, finite nonnegative energy and completion strictly before the cutoff. Session inputs contain only the recorded-start calendar and existing venue, charger class and operator. All transformations and category vocabularies were fitted using the relevant development rows. Missing session categories use the Phase 11A missing marker and the fitted encoder accepts unseen levels.

Archived models were fitted before June. Training each original configuration through June on the exact population of its experimental counterpart separates additional training data from configuration differences. The configuration comparison for A1 changes the estimator and features together. A2 isolates the extra calendar features and the two session comparisons isolate target scale. The seal was written before historical scoring, and predictions began after all eight saved binaries and their reload checks passed.

## Exploratory historical testing

Recorded targets start on 2022-08-01 and exclude 2022-09-30. Session labels must complete strictly before 2022-10-01. For A1, timestamps and counts leading up to each issue, including the preceding July history, serve only as completed lag context. A2 reconstructs every predictor from its future calendar targets. Its common test population excludes eight edge bins, so its archived comparator was scored again on the same smaller grid. The older published A2 score on 5,760 bins is historical context. A1 uses the training weekday-slot reference, A2 uses an hourly weekday-hour reference with training-quarter proportions, and the session targets use training medians.

| Task | Comparison | ID | Train n | Test n | MAE | RMSE | R² | Bias | Median abs. error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | Archived Phase 5 | rf_deeper | 22,656 | 5,760 | 0.4084 | 0.6045 | 0.0620 | -0.1078 | 0.2775 |
| A1 | Matched control | A1-04 | 25,536 | 5,760 | 0.4124 | 0.5959 | 0.0886 | -0.0785 | 0.3082 |
| A1 | Selected experiment | A1-09 | 25,536 | 5,760 | 0.4107 | 0.5993 | 0.0781 | -0.0941 | 0.3014 |
| A1 | Training reference | A1-02 | 25,536 | 5,760 | 0.4116 | 0.5982 | 0.0817 | -0.0767 | 0.3158 |
| A2 | Archived Phase 5 | rf_shallow | 23,328 | 5,752 | 0.4069 | 0.6076 | 0.0533 | -0.1171 | 0.2722 |
| A2 | Matched control | A2-03 | 26,200 | 5,752 | 0.4105 | 0.5972 | 0.0853 | -0.0859 | 0.3063 |
| A2 | Selected experiment | A2-11 | 26,200 | 5,752 | 0.4101 | 0.5996 | 0.0781 | -0.0946 | 0.2911 |
| A2 | Training reference | A2-09 | 6,552 | 5,752 | 0.4130 | 0.5972 | 0.0854 | -0.0782 | 0.3310 |
| B | Archived Phase 5 | gb_absolute | 6,029 | 1,964 | 9.8310 | 13.6427 | 0.0649 | -1.6444 | 7.1165 |
| B | Matched control | B-02 | 6,881 | 1,964 | 9.7788 | 13.6637 | 0.0620 | -1.8694 | 7.0806 |
| B | Selected experiment | B-07 | 6,881 | 1,964 | 9.7700 | 13.6570 | 0.0629 | -1.8886 | 7.0470 |
| B | Training reference | B-01 | 6,881 | 1,964 | 10.1151 | 14.4297 | -0.0461 | -3.0292 | 7.3400 |
| C | Archived Phase 5 | gb_absolute | 6,029 | 1,964 | 104.4890 | 149.3389 | 0.0190 | -14.5799 | 75.7669 |
| C | Matched control | C-02 | 6,881 | 1,964 | 104.1340 | 149.9639 | 0.0107 | -18.0663 | 74.4385 |
| C | Selected experiment | C-07 | 6,881 | 1,964 | 103.9833 | 150.0933 | 0.0090 | -19.3935 | 73.8481 |
| C | Training reference | C-01 | 6,881 | 1,964 | 105.4705 | 151.6928 | -0.0122 | -16.6588 | 78.2833 |

Demand errors are in starts per 15 minutes, energy errors in kWh and elapsed-duration errors in minutes. Bias is prediction minus observation. Train counts for the hourly reference are complete hourly bins. Daily demand errors include only complete 96-slot dates. [Historical metrics](../outputs/results/ml_experiments/phase11c/historical_test_metrics.csv)

## Matched differences and trade-offs

| Task | Main metric | Control | Experimental | Historical reduction | MAE reduction | RMSE reduction | R² change | Bias change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | RMSE | 0.5959 | 0.5993 | -0.576% | +0.411% | -0.576% | -0.0105 | -0.0156 |
| A2 | RMSE | 0.5972 | 0.5996 | -0.393% | +0.100% | -0.393% | -0.0072 | -0.0087 |
| B | MAE | 9.7788 | 9.7700 | +0.089% | +0.089% | +0.050% | +0.0009 | -0.0192 |
| C | MAE | 104.1340 | 103.9833 | +0.145% | +0.145% | -0.086% | -0.0017 | -1.3271 |

- **A1 A1-09.** Historical RMSE was higher relative to the matched control (-0.576% reduction).
- **A2 A2-11.** Historical RMSE was higher relative to the matched control (-0.393% reduction).
- **B B-07.** Historical MAE was lower relative to the matched control (+0.089% reduction).
- **C C-07.** Historical MAE was lower relative to the matched control (+0.145% reduction).

The two demand RMSE gains seen in Phase 11B reversed on historical testing even though their MAE fell. Both selected demand models underestimated volume more than their matched controls. B and C retained small MAE reductions. C also worsened on RMSE, signed bias magnitude, R² and upper-tail MAE. The sealed selection is retained.

| Task | Comparison | Observed starts | Expected starts | Relative bias | Complete-day MAE |
| --- | --- | --- | --- | --- | --- |
| A1 | Archived Phase 5 | 1964 | 1343.34 | -31.60% | 11.40 |
| A1 | Matched control | 1964 | 1511.96 | -23.02% | 8.68 |
| A1 | Selected experiment | 1964 | 1421.85 | -27.60% | 10.36 |
| A1 | Training reference | 1964 | 1522.16 | -22.50% | 9.22 |
| A2 | Archived Phase 5 | 1963 | 1289.47 | -34.31% | 12.10 |
| A2 | Matched control | 1963 | 1469.00 | -25.17% | 9.08 |
| A2 | Selected experiment | 1963 | 1418.81 | -27.72% | 9.91 |
| A2 | Training reference | 1963 | 1513.25 | -22.91% | 9.14 |


| Task | Upper-tail n | Control MAE | Selected MAE | Control bias | Selected bias |
| --- | --- | --- | --- | --- | --- |
| B | 152 | 34.075 | 34.064 | -34.075 | -34.064 |
| C | 181 | 358.246 | 359.698 | -358.246 | -359.698 |

Session ranges and upper tails use matched development terciles and the development 90th percentile. Demand diagnostics include zero and positive bins, training-defined high demand and peak hours, relative aggregate bias, daily MAE and all A2 lead times.

[Paired comparison](../outputs/results/ml_experiments/phase11c/original_vs_experimental.csv) · [Demand bias](../outputs/results/ml_experiments/phase11c/demand_bias_comparison.csv) · [Lead metrics](../outputs/results/ml_experiments/phase11c/forecast_horizon_metrics.csv) · [Target ranges](../outputs/results/ml_experiments/phase11c/target_range_errors.csv) · [Figures](../outputs/figures/ml_experiments/phase11c/)

## Deployment, integrity and next phase

The saved package is phase11c-v1. A2 generated eight future quarter-hour expectations over a midnight boundary in both roles. B and C accepted the original virtual station context of public area, charger class 0 and the training-derived operator. The adapter validates the model files, schemas and transformation ownership. The A1 adapter requires uninterrupted observed starts from the recorded history origin and is separate from the A2 future-forecast entry point.

July uncertainty calibration remains reserved for Phase 12A. Future July residuals should be rebuilt with these fitted pipelines, the recorded issue and lead for A2, and the same eligible source-row IDs for B and C. These IDs support alignment and are excluded from prediction inputs. New uncertainty and rolling-controller tests are required before replacing any production forecasts. The recorded dataset pools session starts and measures delivered energy and elapsed time, not requested energy, physical station arrivals or intended departure deadlines.

Eight measured fit times total 21.43 s. The run took 30.11 s through scoring, before figure and report export. The SHA-256 inventory matched across 2,775 protected original and earlier-phase files. Binary models and prediction datasets are ignored by Git. [Runtime](../outputs/results/ml_experiments/phase11c/runtime_summary.csv) · [Compatibility](../outputs/results/ml_experiments/phase11c/deployment_compatibility.csv) · [Integrity](../outputs/results/ml_experiments/phase11c/artifact_integrity.json)

## Reproduce in Windows CMD

~~~cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -W error -m scripts.refit_ml_experiments
.venv\Scripts\python.exe -W error -m unittest discover -s tests -p "test_ml_experiment*.py" -v
.venv\Scripts\python.exe -W error -m unittest discover -s tests
~~~
