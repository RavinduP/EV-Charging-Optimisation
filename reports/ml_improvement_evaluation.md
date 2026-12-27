# Phase 11B · Controlled model comparison

The comparison asks whether alternative algorithms, available temporal features and robust target treatments improve predictions on matched development rows. A1 uses observed history to predict one interval. A2 forecasts future counts from calendar and frozen profiles. B predicts delivered kWh and C predicts recorded elapsed session time in minutes. These recorded outcomes are proxies when mapped to synthetic requests.

## Phase 11A evidence and historical context

The original dataset has 72,856 records and the public slow-charging cohort has 9,891 sessions. Development bins with zero starts accounted for 77.89% at 15 minutes and 42.64% at one hour, with 25.23 daily starts on average. The energy–duration Pearson correlation was 0.917 in eligible development rows. A2's Phase 11A hourly and weekday-slot references achieved 0.5313 and 0.5377 RMSE. The original forests underestimated historical arrival totals, and the session models underestimated June upper tails. Log1p reversed both target skews and increased absolute duration skew. [Phase 11A audit](ml_feature_experiments.md)

These archived August–September scores describe the original historical evaluation. All improvements below use matched fold-refitted controls.

| Task | Historical MAE | Historical RMSE | Historical R² | Observed total | Predicted total |
| --- | --- | --- | --- | --- | --- |
| A1 | 0.4084 | 0.6045 | 0.0620 | 1964.00 | 1343.34 |
| A2 | 0.4067 | 0.6073 | 0.0534 | 1964.00 | 1291.35 |
| B | 9.8310 | 13.6427 | 0.0649 | 31638.39 | 28408.81 |
| C | 104.4890 | 149.3389 | 0.0190 | 344699.20 | 316064.29 |

## Fixed design and leakage controls

Training expands from 1 October 2021 to each March–June 2022 origin. The Phase 11A feature tables were reconstructed from development data and compared with the supplied fold exports. This verifies strict session label availability, fold-specific histories, and the existing A2 horizon edges. Candidate comparisons share ordered validation targets and a row fingerprint within each task and month. July remains reserved for later calibration. The August–September scores above come from the existing audit.

A1 uses only completed bins at issue time. A2 scores the same unrounded +15 to +120 minute targets for every candidate, using disjoint issue blocks. Hourly candidates fit complete pre-origin hours and use four training-only quarter-hour shares that sum to each hourly forecast. Validation hours never update those shares. Daily errors include only complete 96-slot dates. For A2, the statistical references use the complete earlier training grid, while the direct learned candidates use the common prepared training rows after horizon-edge exclusions.

The fixed manifest includes the frozen Random Forest and absolute-loss Gradient Boosting settings, Poisson regression for sparse counts, shallow Extra Trees, robust Huber variants and log1p treatment for session targets. A1 tests shifted summaries of completed bins. A2 tests additional clock features and historical weekday-hour and weekday-slot profiles. B and C test completed-session group mean, median, spread and support. All scaling and category encoding are fold-local. Session group features for training rows use completed earlier sessions, and inference uses fixed training summaries. The inverse transforms precede all original-unit scoring. [Manifest and hyperparameters](../outputs/results/ml_experiments/phase11b/candidate_manifest.csv)

The manifest included 41 configurations and 164 planned fold jobs. The smoke run completed 5 of 5 attempts. The full comparison completed 164 jobs in 184 attempts, with 20 unsuccessful attempts, 20 recovered attempts and 0 unattempted jobs. Active comparison time was 228.26 s including startup. All candidates used seed 42 and one estimator worker. The primary ranking uses mean fold RMSE for demand and MAE for sessions, then the secondary metric, declared simplicity and ID. Standard deviations use the four fold scores. Win counts are descriptive because the folds share parts of their training history.

## Matched validation results

The first full pass recorded an A2 setup failure where the full-grid history lacked calendar keys. Adding deterministic features from that history's timestamps recovered the affected folds. The manifest, eligibility rules and completed checkpoints stayed fixed. The first and recovered attempts are recorded in the [failure inventory](../outputs/results/ml_experiments/phase11b/candidate_failures.csv).

### A1 · One-step demand

| Rank | ID | Algorithm | Features / target | MAE | RMSE | R² | Bias | SD RMSE | Reduction vs control | Fold wins | Fit s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A1-09 | extra_trees | original + recent history / raw | 0.3794 | 0.5290 | 0.0857 | -0.0154 | 0.0181 | +0.22% | 3 | 2.086 |
| 2 | A1-08 | extra_trees | original / raw | 0.3784 | 0.5295 | 0.0840 | -0.0173 | 0.0178 | +0.13% | 3 | 1.740 |
| 3 | A1-05 | random_forest | original + recent history / raw | 0.3804 | 0.5298 | 0.0827 | -0.0095 | 0.0168 | +0.07% | 3 | 6.903 |
| 4 | A1-04 | random_forest | original / raw | 0.3798 | 0.5302 | 0.0814 | -0.0108 | 0.0165 | +0.00% | — | 4.264 |
| 5 | A1-06 | poisson | original / raw | 0.3942 | 0.5372 | 0.0573 | -0.0111 | 0.0192 | -1.32% | 0 | 0.030 |
| 6 | A1-02 | weekday_slot_mean | weekday-slot / raw | 0.3758 | 0.5378 | 0.0545 | -0.0229 | 0.0149 | -1.44% | 0 | 0.009 |
| 7 | A1-07 | poisson | original / raw | 0.3997 | 0.5381 | 0.0538 | -0.0136 | 0.0193 | -1.51% | 0 | 0.036 |
| 8 | A1-01 | training_mean | constant / raw | 0.4150 | 0.5538 | -0.0021 | -0.0231 | 0.0203 | -4.46% | 0 | 0.001 |
| 9 | A1-03 | previous_week | observed seasonal lag / raw | 0.3968 | 0.7323 | -0.7521 | -0.0005 | 0.0326 | -38.13% | 0 | 0.001 |

- **Best reference.** A1-02 at 0.5378 RMSE.
- **Best control.** A1-04 at 0.5302 RMSE.
- **Best alternative.** A1-09 at 0.5290 RMSE.
- **Best overall.** A1-09 at 0.5290 RMSE.
- **Best deployment compatible.** No eligible configuration.

Against the original control, the best alternative's primary error changed by -0.22% and it won 3 of the four matched folds on that metric.

| Fold | Configuration | Primary error | Bias | MAE | RMSE | R² |
| --- | --- | --- | --- | --- | --- | --- |
| 2022-03 | A1-04 | 0.5126 | +0.0180 | 0.3728 | 0.5126 | 0.0693 |
| 2022-04 | A1-04 | 0.5200 | -0.0157 | 0.3714 | 0.5200 | 0.0786 |
| 2022-05 | A1-04 | 0.5476 | -0.0255 | 0.3831 | 0.5476 | 0.0840 |
| 2022-06 | A1-04 | 0.5405 | -0.0200 | 0.3920 | 0.5405 | 0.0937 |
| 2022-03 | A1-09 | 0.5096 | +0.0081 | 0.3698 | 0.5096 | 0.0803 |
| 2022-04 | A1-09 | 0.5180 | -0.0122 | 0.3730 | 0.5180 | 0.0858 |
| 2022-05 | A1-09 | 0.5472 | -0.0271 | 0.3843 | 0.5472 | 0.0852 |
| 2022-06 | A1-09 | 0.5412 | -0.0305 | 0.3905 | 0.5412 | 0.0913 |

### A2 · Future demand

| Rank | ID | Algorithm | Features / target | MAE | RMSE | R² | Bias | SD RMSE | Reduction vs control | Fold wins | Fit s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A2-11 | random_forest | original + calendar / raw | 0.3813 | 0.5290 | 0.0869 | -0.0098 | 0.0169 | +0.18% | 4 | 3.071 |
| 2 | A2-08 | extra_trees | original + calendar + profiles / raw | 0.3799 | 0.5298 | 0.0841 | -0.0135 | 0.0171 | +0.03% | 2 | 3.911 |
| 3 | A2-04 | random_forest | original + calendar + profiles / raw | 0.3812 | 0.5298 | 0.0840 | -0.0117 | 0.0167 | +0.02% | 2 | 4.209 |
| 4 | A2-03 | random_forest | original / raw | 0.3820 | 0.5300 | 0.0835 | -0.0088 | 0.0162 | +0.00% | — | 1.791 |
| 5 | A2-07 | extra_trees | original / raw | 0.3784 | 0.5300 | 0.0835 | -0.0163 | 0.0165 | -0.01% | 2 | 0.982 |
| 6 | A2-12 | random_forest | original + profiles / raw | 0.3816 | 0.5303 | 0.0825 | -0.0106 | 0.0164 | -0.05% | 2 | 2.591 |
| 7 | A2-09 | weekday_hour_mean | hourly weekday-hour / raw | 0.3749 | 0.5313 | 0.0789 | -0.0246 | 0.0179 | -0.26% | 1 | 0.045 |
| 8 | A2-06 | poisson | original + profiles / raw | 0.3952 | 0.5356 | 0.0639 | -0.0054 | 0.0178 | -1.07% | 0 | 0.033 |
| 9 | A2-02 | weekday_slot_mean | weekday-slot / raw | 0.3754 | 0.5377 | 0.0564 | -0.0247 | 0.0151 | -1.46% | 0 | 0.006 |
| 10 | A2-10 | poisson | hourly calendar / raw | 0.3885 | 0.5386 | 0.0537 | -0.0247 | 0.0201 | -1.63% | 0 | 0.045 |
| 11 | A2-05 | poisson | original / raw | 0.3963 | 0.5394 | 0.0508 | -0.0132 | 0.0194 | -1.79% | 0 | 0.025 |
| 12 | A2-01 | training_mean | constant / raw | 0.4146 | 0.5543 | -0.0023 | -0.0249 | 0.0202 | -4.60% | 0 | 0.001 |

- **Best reference.** A2-09 at 0.5313 RMSE.
- **Best control.** A2-03 at 0.5300 RMSE.
- **Best alternative.** A2-11 at 0.5290 RMSE.
- **Best overall.** A2-11 at 0.5290 RMSE.
- **Best deployment compatible.** A2-11 at 0.5290 RMSE.

Against the original control, the best alternative's primary error changed by -0.18% and it won 4 of the four matched folds on that metric.

| Fold | Configuration | Primary error | Bias | MAE | RMSE | R² |
| --- | --- | --- | --- | --- | --- | --- |
| 2022-03 | A2-03 | 0.5136 | +0.0197 | 0.3744 | 0.5136 | 0.0676 |
| 2022-04 | A2-03 | 0.5188 | -0.0112 | 0.3741 | 0.5188 | 0.0842 |
| 2022-05 | A2-03 | 0.5464 | -0.0220 | 0.3854 | 0.5464 | 0.0885 |
| 2022-06 | A2-03 | 0.5411 | -0.0216 | 0.3939 | 0.5411 | 0.0936 |
| 2022-03 | A2-11 | 0.5113 | +0.0107 | 0.3714 | 0.5113 | 0.0759 |
| 2022-04 | A2-11 | 0.5181 | -0.0103 | 0.3739 | 0.5181 | 0.0867 |
| 2022-05 | A2-11 | 0.5460 | -0.0200 | 0.3859 | 0.5460 | 0.0899 |
| 2022-06 | A2-11 | 0.5407 | -0.0196 | 0.3940 | 0.5407 | 0.0950 |

### B · Delivered energy

| Rank | ID | Algorithm | Features / target | MAE | RMSE | R² | Bias | SD MAE | Reduction vs control | Fold wins | Fit s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | B-07 | gradient_boosting | original / log1p | 9.5929 | 13.3893 | 0.1960 | -2.1061 | 0.3462 | +0.21% | 3 | 1.171 |
| 2 | B-03 | gradient_boosting | original + completed group / raw | 9.6048 | 13.4763 | 0.1862 | -2.5315 | 0.3701 | +0.09% | 3 | 2.007 |
| 3 | B-10 | gradient_boosting | original + calendar / raw | 9.6103 | 13.4080 | 0.1937 | -2.1265 | 0.3921 | +0.03% | 2 | 1.789 |
| 4 | B-02 | gradient_boosting | original / raw | 9.6131 | 13.3981 | 0.1951 | -2.0739 | 0.3793 | +0.00% | — | 1.290 |
| 5 | B-08 | extra_trees | original / log1p | 9.6793 | 13.7739 | 0.1497 | -3.5563 | 0.4216 | -0.69% | 1 | 0.390 |
| 6 | B-06 | gradient_boosting | original / raw | 9.8622 | 13.1738 | 0.2212 | -0.2498 | 0.2996 | -2.59% | 0 | 1.290 |
| 7 | B-09 | huber_linear | original / raw | 9.9537 | 13.3564 | 0.1995 | -1.0786 | 0.2365 | -3.54% | 0 | 0.046 |
| 8 | B-05 | extra_trees | original + completed group / raw | 10.1138 | 13.2433 | 0.2127 | +0.8055 | 0.3114 | -5.21% | 0 | 0.520 |
| 9 | B-04 | extra_trees | original / raw | 10.1613 | 13.2558 | 0.2113 | +0.9861 | 0.2673 | -5.70% | 0 | 0.407 |
| 10 | B-01 | training_median | constant / raw | 11.0916 | 15.2431 | -0.0394 | -2.9673 | 0.7518 | -15.38% | 0 | 0.002 |

- **Best reference.** B-01 at 11.0916 MAE.
- **Best control.** B-02 at 9.6131 MAE.
- **Best alternative.** B-07 at 9.5929 MAE.
- **Best overall.** B-07 at 9.5929 MAE.
- **Best deployment compatible.** B-07 at 9.5929 MAE.

Against the original control, the best alternative's primary error changed by -0.21% and it won 3 of the four matched folds on that metric.

| Fold | Configuration | Primary error | Bias | MAE | RMSE | R² |
| --- | --- | --- | --- | --- | --- | --- |
| 2022-03 | B-02 | 10.0918 | -2.4957 | 10.0918 | 14.0804 | 0.2443 |
| 2022-04 | B-02 | 9.7210 | -1.8467 | 9.7210 | 13.5737 | 0.1531 |
| 2022-05 | B-02 | 9.2230 | -2.0094 | 9.2230 | 12.8730 | 0.2101 |
| 2022-06 | B-02 | 9.4167 | -1.9436 | 9.4167 | 13.0653 | 0.1728 |
| 2022-03 | B-07 | 10.0235 | -2.5145 | 10.0235 | 14.0231 | 0.2505 |
| 2022-04 | B-07 | 9.7073 | -1.8234 | 9.7073 | 13.5542 | 0.1556 |
| 2022-05 | B-07 | 9.2415 | -2.1100 | 9.2415 | 12.9347 | 0.2025 |
| 2022-06 | B-07 | 9.3993 | -1.9765 | 9.3993 | 13.0454 | 0.1754 |

### C · Elapsed session time

| Rank | ID | Algorithm | Features / target | MAE | RMSE | R² | Bias | SD MAE | Reduction vs control | Fold wins | Fit s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | C-07 | gradient_boosting | original / log1p | 90.3044 | 126.0443 | 0.1778 | -15.7915 | 3.7916 | +0.06% | 3 | 1.267 |
| 2 | C-02 | gradient_boosting | original / raw | 90.3558 | 125.8221 | 0.1808 | -15.0732 | 3.7595 | +0.00% | — | 1.133 |
| 3 | C-10 | gradient_boosting | original + calendar / raw | 90.5984 | 125.8102 | 0.1812 | -14.5375 | 4.0650 | -0.27% | 1 | 1.707 |
| 4 | C-03 | gradient_boosting | original + completed group / raw | 90.6963 | 126.9439 | 0.1664 | -17.8092 | 3.6518 | -0.38% | 1 | 2.008 |
| 5 | C-06 | gradient_boosting | original / raw | 92.2452 | 124.7017 | 0.1949 | -2.7185 | 3.6882 | -2.09% | 0 | 1.337 |
| 6 | C-08 | extra_trees | original / log1p | 93.2693 | 132.6478 | 0.0907 | -41.6380 | 4.8245 | -3.22% | 0 | 0.417 |
| 7 | C-09 | huber_linear | original / raw | 93.2933 | 125.8028 | 0.1811 | -10.1375 | 3.8681 | -3.25% | 0 | 0.055 |
| 8 | C-05 | extra_trees | original + completed group / raw | 93.9117 | 125.1122 | 0.1894 | +4.9450 | 3.3124 | -3.94% | 0 | 0.589 |
| 9 | C-04 | extra_trees | original / raw | 94.4606 | 125.1449 | 0.1892 | +7.2957 | 3.5588 | -4.54% | 0 | 0.461 |
| 10 | C-01 | training_median | constant / raw | 101.0697 | 140.2386 | -0.0149 | -16.8394 | 7.1388 | -11.86% | 0 | 0.002 |

- **Best reference.** C-01 at 101.0697 MAE.
- **Best control.** C-02 at 90.3558 MAE.
- **Best alternative.** C-07 at 90.3044 MAE.
- **Best overall.** C-07 at 90.3044 MAE.
- **Best deployment compatible.** C-07 at 90.3044 MAE.

Against the original control, the best alternative's primary error changed by -0.06% and it won 3 of the four matched folds on that metric.

| Fold | Configuration | Primary error | Bias | MAE | RMSE | R² |
| --- | --- | --- | --- | --- | --- | --- |
| 2022-03 | C-02 | 94.0812 | -19.4908 | 94.0812 | 131.8898 | 0.2393 |
| 2022-04 | C-02 | 90.8880 | -14.4708 | 90.8880 | 126.4407 | 0.1241 |
| 2022-05 | C-02 | 85.1305 | -13.4404 | 85.1305 | 117.0745 | 0.2178 |
| 2022-06 | C-02 | 91.3233 | -12.8908 | 91.3233 | 127.8835 | 0.1420 |
| 2022-03 | C-07 | 93.9829 | -20.2601 | 93.9829 | 131.9890 | 0.2381 |
| 2022-04 | C-07 | 90.9278 | -14.9036 | 90.9278 | 127.0224 | 0.1160 |
| 2022-05 | C-07 | 84.9947 | -13.6548 | 84.9947 | 117.0467 | 0.2182 |
| 2022-06 | C-07 | 91.3121 | -14.3475 | 91.3121 | 128.1191 | 0.1389 |

## Controlled feature and target ablations

| Change | Same-family pair | Folds | Reference | Candidate | Reduction |
| --- | --- | --- | --- | --- | --- |
| recent history | A1-04 → A1-05 | 4 | 0.5302 | 0.5298 | +0.07% |
| recent history | A1-08 → A1-09 | 4 | 0.5295 | 0.5290 | +0.09% |
| calendar and profiles | A2-03 → A2-04 | 4 | 0.5300 | 0.5298 | +0.02% |
| calendar | A2-03 → A2-11 | 4 | 0.5300 | 0.5290 | +0.18% |
| profiles | A2-03 → A2-12 | 4 | 0.5300 | 0.5303 | -0.05% |
| profiles on enhanced calendar | A2-11 → A2-04 | 4 | 0.5290 | 0.5298 | -0.16% |
| profiles | A2-05 → A2-06 | 4 | 0.5394 | 0.5356 | +0.70% |
| calendar and profiles | A2-07 → A2-08 | 4 | 0.5300 | 0.5298 | +0.03% |
| completed group | B-02 → B-03 | 4 | 9.6131 | 9.6048 | +0.09% |
| completed group | B-04 → B-05 | 4 | 10.1613 | 10.1138 | +0.47% |
| calendar | B-02 → B-10 | 4 | 9.6131 | 9.6103 | +0.03% |
| log1p target | B-02 → B-07 | 4 | 9.6131 | 9.5929 | +0.21% |
| log1p target | B-04 → B-08 | 4 | 10.1613 | 9.6793 | +4.74% |
| Huber loss | B-02 → B-06 | 4 | 9.6131 | 9.8622 | -2.59% |
| completed group | C-02 → C-03 | 4 | 90.3558 | 90.6963 | -0.38% |
| completed group | C-04 → C-05 | 4 | 94.4606 | 93.9117 | +0.58% |
| calendar | C-02 → C-10 | 4 | 90.3558 | 90.5984 | -0.27% |
| log1p target | C-02 → C-07 | 4 | 90.3558 | 90.3044 | +0.06% |
| log1p target | C-04 → C-08 | 4 | 94.4606 | 93.2693 | +1.26% |
| Huber loss | C-02 → C-06 | 4 | 90.3558 | 92.2452 | -2.09% |

Feature comparisons hold the estimator settings fixed. The log1p and Huber rows isolate target scale and loss. Algorithm rankings describe complete configurations.

## Bias, tails and computation

| Task | ID | Mean fold bias | Tail MAE | Tail bias | Daily MAE | Fit s | Prediction s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | A1-04 | -0.011 | 1.757 | -1.757 | 4.27 | 17.05 | 0.258 |
| A1 | A1-09 | -0.015 | 1.768 | -1.768 | 4.27 | 8.34 | 0.127 |
| A2 | A2-03 | -0.009 | 1.758 | -1.758 | 4.29 | 7.17 | 0.141 |
| A2 | A2-11 | -0.010 | 1.758 | -1.758 | 4.15 | 12.28 | 0.154 |
| B | B-02 | -2.074 | 31.249 | -31.249 | — | 5.16 | 0.046 |
| B | B-07 | -2.106 | 31.330 | -31.330 | — | 4.68 | 0.043 |
| C | C-02 | -15.073 | 277.897 | -277.897 | — | 4.53 | 0.044 |
| C | C-07 | -15.791 | 279.271 | -279.271 | — | 5.07 | 0.044 |

Bias is prediction minus observation. Residuals use observed minus predicted. Session target ranges use fold-training terciles and the 90th percentile for the upper tail. High demand uses the 90th percentile of positive training counts. The four busiest training hours define each peak subset. Forecast lead errors are reported separately for all eight A2 leads.

[Fold metrics](../outputs/results/ml_experiments/phase11b/validation_fold_metrics.csv) · [Matched differences](../outputs/results/ml_experiments/phase11b/paired_model_comparisons.csv) · [Lead metrics](../outputs/results/ml_experiments/phase11b/forecast_horizon_metrics.csv) · [Demand bias](../outputs/results/ml_experiments/phase11b/demand_bias_comparison.csv) · [Target ranges](../outputs/results/ml_experiments/phase11b/target_range_errors.csv) · [Runtime](../outputs/results/ml_experiments/phase11b/training_runtime_summary.csv)

## Interpretation

The reductions in the primary metric for the provisional winners ranged from 0.057% to 0.223% relative to their matched controls. Treat these as small development differences.

- **A1 A1-09.** Mean RMSE was 0.5290 against 0.5302 for the control. Mean bias was -0.0154 against -0.0108.
- **A2 A2-11.** Mean RMSE was 0.5290 against 0.5300 for the control. Mean bias was -0.0098 against -0.0088.
- **B B-07.** Mean RMSE was 13.3893 against 13.3981 for the control. Mean bias was -2.1061 against -2.0739.
- **C C-07.** Mean RMSE was 126.0443 against 125.8221 for the control. Mean bias was -15.7915 against -15.0732.

A2 mean fold RMSE by lead for the provisional winner was +15 min 0.5161, +30 min 0.4857, +45 min 0.4970, +60 min 0.5605, +75 min 0.5338, +90 min 0.5597, +105 min 0.5055, +120 min 0.5616.

## Deployment and next phase

A2 requires the issue clock and frozen training statistics. B/C features were reconstructed with the original virtual context (public area, charger class 0, operator code 1). Group features need the frozen lookup and fallback in a future adapter. A1 requires observed pooled history and is excluded from the operational GA forecast shortlist. A later phase can freeze a development choice, refit it, calibrate it on July, and report the previously inspected test months as an exploratory comparison. Prediction differences alone cannot establish a realised control benefit.

The small, pooled cohort and overlapping expanding windows limit generalisation. Sparse demand and underpredicted upper tails remain relevant even if average errors improve. The protected snapshot matched across 2,525 original and Phase 11A files. [Integrity check](../outputs/results/ml_experiments/phase11b/artifact_integrity.json) · [Rankings](../outputs/results/ml_experiments/phase11b/model_rankings.csv) · [Provisional configurations](../outputs/results/ml_experiments/phase11b/provisional_selected_models.json) · [Figures](../outputs/figures/ml_experiments/phase11b/)

[Failed and incomplete jobs](../outputs/results/ml_experiments/phase11b/candidate_failures.csv)

## Reproduce in Windows CMD

~~~cmd
cd /d C:\EV_Charging_Optimisation
.venv\Scripts\python.exe -W error -m scripts.train_ml_experiments --smoke
.venv\Scripts\python.exe -W error -m scripts.train_ml_experiments
.venv\Scripts\python.exe -W error -m unittest discover -s tests -p "test_ml_experiment*.py" -v
.venv\Scripts\python.exe -W error -m unittest discover -s tests
~~~
