# Phase 12A · Forecast uncertainty calibration across frozen model versions

Residuals depend on the fitted point predictions. Phase 12A recalibrates the two through-June model versions using their own errors, while the original Phase 9 provider continues to use the exact archived Phase 6 pools. The comparison holds the empirical method, station, scaling and seeds fixed. Historical calibration assesses pooled observations. Forecast banks and compatibility runs describe synthetic inputs.

## Versions and calibration population

| Version | Pooled demand | Delivered energy | Elapsed duration | Point fit cutoff |
| --- | --- | --- | --- | --- |
| Original Phase 9 | Archived calendar forest | Archived absolute-loss boosting | Archived absolute-loss boosting | 1 June 2022 |
| Refitted control | A2-03 | B-02 | C-02 | 1 July 2022 |
| Experimental ML | A2-11 | B-07 | C-07 | 1 July 2022 |

Each version has 2,976 July 15-minute bins, including zeros, and 989 eligible energy–duration pairs from the unchanged public slow-charging cohort. Pairs share the recorded start and source-row ID. The ID is alignment metadata. Point models were loaded for inference and the training-population cutoffs were verified. B-07 and C-07 return physical-unit predictions from their saved inverse transformers. A1 is outside the future forecast interface.

The complete day-block calibration grid has 2,976 targets and the separate operational export has 2,968 targets at leads +15 through +120 minutes. The first midnight target is a calendar-only calibration value. The through-June versions never issue a forecast before their training cutoff. Point forecasts agree on all shared targets and no demand bin is duplicated in a daily block. [Version registry](../models/experiments/uncertainty/version_registry.json)

The original reference had 6,034 starts across 243 days (24.8313 per day). The expanded point-model period had 6,887 across 273 days (25.2271 per day). All three providers scale from the original daily mean and retain the original weekday-slot statistical reference.

## Residuals and held-out July diagnostic

| Version | Target | Residual mean | SD | P05 | Median | P95 | Raw MAE | Raw RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original Phase 9 | Pooled starts | 0.061 | 0.584 | -0.450 | -0.110 | 1.461 | 0.416 | 0.587 |
| Original Phase 9 | Delivered energy | 1.487 | 13.687 | -15.855 | -1.449 | 30.738 | 9.836 | 13.761 |
| Original Phase 9 | Elapsed duration | 8.864 | 135.110 | -158.860 | -19.671 | 294.368 | 97.679 | 135.332 |
| Refitted control | Pooled starts | 0.047 | 0.583 | -0.465 | -0.111 | 1.358 | 0.418 | 0.584 |
| Refitted control | Delivered energy | 1.647 | 13.681 | -15.928 | -1.255 | 30.877 | 9.788 | 13.773 |
| Refitted control | Elapsed duration | 11.011 | 135.228 | -156.263 | -18.143 | 295.378 | 97.380 | 135.607 |
| Experimental ML | Pooled starts | 0.044 | 0.582 | -0.471 | -0.120 | 1.297 | 0.419 | 0.584 |
| Experimental ML | Delivered energy | 1.688 | 13.678 | -15.800 | -1.114 | 30.631 | 9.767 | 13.775 |
| Experimental ML | Elapsed duration | 12.255 | 135.026 | -154.499 | -18.065 | 299.872 | 96.897 | 135.513 |

Residuals are observed minus predicted. Positive mean residuals indicate average underprediction. The paired error dependence was retained in stochastic sampling.

| Version | Pairs | Pearson | Spearman |
| --- | --- | --- | --- |
| Original Phase 9 | 989 | 0.8850 | 0.9105 |
| Refitted control | 989 | 0.8873 | 0.9119 |
| Experimental ML | 989 | 0.8862 | 0.9104 |

The historical holdout pools used July 1–21, with 2,016 bins and 651 session pairs completed strictly before July 22. 4 early starts with later completions were excluded. The evaluation used 960 later bins and 334 later pairs completed before August 1. Coverage uses inclusive empirical inverse-CDF 5th and 95th quantiles of the adjusted, floored draws. Demand is evaluated on pooled historical counts. The original version reproduces Phase 6's archived coverage and interval widths.

| Version | Target | Covered / n | Coverage | Gap vs 90% | Mean width | Median width | Mean interval score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original Phase 9 | Pooled starts | 838/960 | 87.29% | -2.71 pp | 0.702 | 1.000 | 3.577 |
| Original Phase 9 | Delivered energy | 298/334 | 89.22% | -0.78 pp | 40.642 | 38.605 | 55.699 |
| Original Phase 9 | Elapsed duration | 303/334 | 90.72% | +0.72 pp | 392.903 | 359.512 | 594.487 |
| Refitted control | Pooled starts | 838/960 | 87.29% | -2.71 pp | 0.702 | 1.000 | 3.577 |
| Refitted control | Delivered energy | 302/334 | 90.42% | +0.42 pp | 40.768 | 39.200 | 55.689 |
| Refitted control | Elapsed duration | 302/334 | 90.42% | +0.42 pp | 397.507 | 351.612 | 588.259 |
| Experimental ML | Pooled starts | 838/960 | 87.29% | -2.71 pp | 0.702 | 1.000 | 3.577 |
| Experimental ML | Delivered energy | 300/334 | 89.82% | -0.18 pp | 40.225 | 38.744 | 55.529 |
| Experimental ML | Elapsed duration | 303/334 | 90.72% | +0.72 pp | 400.690 | 351.687 | 589.262 |

The interval score adds the width to a penalty of 2 divided by the nominal miss probability times the distance outside the bounds. Lower scores are preferable within a target. Interpret coverage with width and target units.

| Version | Operational late targets | Coverage | Mean width (starts) |
| --- | --- | --- | --- |
| Original Phase 9 | 952 | 87.18% | 0.701 |
| Refitted control | 952 | 87.18% | 0.701 |
| Experimental ML | 952 | 87.18% | 0.701 |

The operational diagnostic scores only complete A2 blocks issued on or after July 22. Lead-specific results are in the coverage table. The first and last partial blocks are absent from that comparison.

| Version | Target | Raw bias | Calibrated bias | Raw RMSE | Calibrated RMSE |
| --- | --- | --- | --- | --- | --- |
| Experimental ML | Delivered energy | -1.368 | +0.690 | 14.062 | 13.920 |
| Experimental ML | Elapsed duration | -10.794 | +3.813 | 139.924 | 138.655 |
| Experimental ML | Pooled starts | -0.065 | -0.029 | 0.598 | 0.647 |
| Original Phase 9 | Delivered energy | -1.117 | +0.719 | 14.052 | 13.931 |
| Original Phase 9 | Elapsed duration | -7.024 | +4.249 | 140.274 | 138.932 |
| Original Phase 9 | Pooled starts | -0.080 | -0.029 | 0.601 | 0.647 |
| Refitted control | Delivered energy | -1.332 | +0.681 | 14.067 | 13.932 |
| Refitted control | Elapsed duration | -9.755 | +3.674 | 139.890 | 138.616 |
| Refitted control | Pooled starts | -0.067 | -0.029 | 0.599 | 0.647 |

Bias is predicted minus observed. Calibrated points average floored draws from the early July pools only. The final forecast banks use all eligible July observations.

[Coverage](../outputs/results/ml_experiments/phase12a/july_interval_coverage.csv) · [Late point bias](../outputs/results/ml_experiments/phase12a/raw_vs_calibrated_bias.csv) · [Demand autocorrelation](../outputs/results/ml_experiments/phase12a/demand_residual_autocorrelation.csv)

## Bounded synthetic forecast demonstration

Each version generated 20 stochastic cases at 07:00 and 17:00 on 6 January 2025 for each of low, normal, high and stress demand, plus a stress case issued at 23:30 crossing midnight. The four existing forecast modes were exercised. Corresponding banks share forecast seeds, so day-block and count-rounding variates are matched where the execution paths permit. Different request totals can consume different numbers of vehicle draws. The independently seeded realised generator reproduced exactly the same requests before and after the demonstration.

| Version | Cases | Requests | Zero cases | Mean arrivals per case | Total requested kWh | Demand clips | Energy floors | Duration floors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original Phase 9 | 180 | 1144 | 11 | 6.36 | 21350.7 | 332 | 23 | 34 |
| Refitted control | 180 | 1053 | 9 | 5.85 | 19353.4 | 525 | 20 | 16 |
| Experimental ML | 180 | 1048 | 10 | 5.82 | 19276.1 | 579 | 21 | 15 |

Demand uses complete July day blocks with same-weekday preference, weekday/weekend fallback and a global fallback. A midnight crossing draws one block for each forecast date. The original zero clipping and stochastic or cumulative integer conversion are preserved. Session pairs use the original six-hour support rule, then the full paired pool. The minimums are 3 demand days and 30 session pairs. Energy and duration floors are 0.01 kWh and 1 minute.

The site has 8 ports, a 50 kW site limit, a 11 kW point limit and efficiency 1. Vehicle power options are 3.7, 7, 11 kW. The original deadline calculation uses feasible solo power, the predicted duration proxy and a 30-minute buffer. The existing virtual metadata is public area, charger class 0, operator 1.

The recorded audits cover 621 synthetic cases and 54 B1/B2 compatibility runs, with 0 violations. B1 and B2 consume the same first stochastic draw within each version and condition. These are implementation checks. The outcome differences do not rank realised policies.

| Version | Generation calls | Total generation time (s) | Median call (s) |
| --- | --- | --- | --- |
| Original Phase 9 | 36 | 2.3765 | 0.0427 |
| Refitted control | 36 | 2.1668 | 0.0422 |
| Experimental ML | 36 | 2.4688 | 0.0457 |

[Forecast banks](../outputs/results/ml_experiments/phase12a/forecast_bank_comparison.csv) · [Audit](../outputs/results/ml_experiments/phase12a/constraint_audit.csv) · [PNG and SVG figures](../outputs/figures/ml_experiments/phase12a/)

## Limits and controlled integration

The July diagnostic is an internal chronological check on a previously studied month. Shared day blocks, adjacent observations and repeated residual draws limit effective independent evidence. Wide session intervals can achieve high coverage with limited decision value. Delivered energy and elapsed duration are proxies for synthetic demand and deadlines. Pointwise historical coverage does not establish joint horizon coverage or an improvement in realised charging control.

For Phase 12B, freeze the provider versions, station settings, fitness and forecast seed protocol. Compare versions on identical realised demand cases and report realised policy metrics separately from interval diagnostics and scenario diversity. Keep the original Phase 9 provider as the default comparator.

The run took 25.01 s through figure export. SHA-256 fingerprints matched for 2,824 protected original and earlier-phase artifacts. [Integrity record](../outputs/results/ml_experiments/phase12a/artifact_integrity.json)

## Reproduce in Windows CMD

~~~cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -W error -m scripts.calibrate_ml_experiments
.venv\Scripts\python.exe -W error -m unittest discover -s tests -p "test_ml_experiment_uncertainty.py" -v
.venv\Scripts\python.exe -W error -m unittest discover -s tests
~~~
