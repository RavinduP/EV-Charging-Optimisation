# Phase 2 preprocessing summary

## Source and cleaning

The pipeline read `data/raw/ev_charging_transactions.csv` without changing it. SHA-256 before and after preprocessing matched.

| Check | SHA-256 |
| --- | --- |
| Before | `d541259bed55e2a9bc3413756954e7a059b50f9c9031f1dfc6ec87cbf3afd358` |
| After | `d541259bed55e2a9bc3413756954e7a059b50f9c9031f1dfc6ec87cbf3afd358` |

The source had **72,856 records**, 13 fields and **2,119 charger codes**, with 0 empty cells. The pipeline removed **13** exact copies and wrote **72,843 cleaned records**. All 13 CSV field values were compared before conversion. The first occurrence kept its one-based `source_row_id` from the data records after the header. Near-duplicates and flagged values remain in the cleaned file. The cleaned file is sorted by recorded start with source order preserved for ties. `UserID` was used during deduplication and omitted from every export. The cleaned audit file retains `ChargerID` for infrastructure and traceability checks.

The split date and time columns produce seconds-resolution wall-clock timestamps. No timezone conversion is applied. The elapsed duration is `(session_end − session_start)` in minutes, including across midnight. The cleaned dataset retains both reported and derived durations. Invalid endpoints and nonpositive intervals are flagged. The agreement flag requires both durations to be positive and within 1 minute. Diagnostic flags can overlap and do not automatically exclude a record.

| Flag | Cleaned full data | Selected cohort |
| --- | --- | --- |
| `invalid_start_timestamp` | 0 | 0 |
| `invalid_end_timestamp` | 0 | 0 |
| `negative_elapsed_duration` | 17 | 0 |
| `zero_elapsed_duration` | 30 | 1 |
| `nonpositive_elapsed_duration` | 47 | 1 |
| `invalid_reported_duration` | 0 | 0 |
| `nonpositive_reported_duration` | 735 | 39 |
| `duration_disagreement` | 4,263 | 689 |
| `duration_agrees_within_tolerance` | 68,012 | 9,165 |
| `long_elapsed_session` | 4,201 | 713 |
| `elapsed_over_24h` | 21 | 0 |
| `invalid_delivered_energy` | 0 | 0 |
| `low_delivered_energy` | 1,089 | 113 |
| `high_delivered_energy` | 3,441 | 684 |

## Public slow-charging cohort

The configured locations are public area, public parking lot, with speed class 0. There are 9,894 raw matches and **9,891 deduplicated records** from **215 charger codes**. Recorded starts range from **2021-09-30 20:48:46** through **2022-09-30 22:31:03**, across **366 dates**. The split counts below support using this cohort for an initial pooled forecasting and regression study. The remaining 62,952 cleaned records stay in the full audit file. Speed class 0 supplies no numeric charging rate and the location field is a venue category.

### Full cleaned counts by venue and speed class

| Venue category | Class 0 | Class 1 |
| --- | --- | --- |
| accommodation | 187 | 0 |
| apartment | 13,477 | 559 |
| bus garage | 0 | 29 |
| camping | 1,621 | 9 |
| company | 7,005 | 552 |
| golf | 1,003 | 26 |
| hotel | 8,287 | 311 |
| market | 1,594 | 1,411 |
| public area | 9,534 | 4,542 |
| public institution | 3,908 | 3,115 |
| public parking lot | 357 | 3,037 |
| resort | 8,709 | 145 |
| restaurant | 1,767 | 455 |
| sightseeing | 447 | 756 |

### Cohort distributions and flagged tails

| Measure | Count | Min | Q1 | Median | Mean | Q3 | SD | Max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Delivered energy (kWh) | 9,891 | 0.01 | 6.66 | 12.50 | 17.51 | 22.87 | 15.01 | 76.33 |
| Positive elapsed duration (min) | 9,890 | 0.02 | 78.07 | 153.03 | 182.72 | 225.74 | 144.43 | 1,207.03 |

The review flags use elapsed time above 449.09 minutes, energy at or below 0.1 kWh, and energy above 46.705 kWh. The long-duration and high-energy thresholds come from the Phase 1 exploratory IQR fences. They are used only for diagnostics. The low-energy threshold is a review choice. The full data also has 21 sessions longer than 24 hours, of which 0 are in the cohort. The paired diagnostics show what else was recorded in each cohort tail.

| Tail check | Nonmissing | Min | Median | Max |
| --- | --- | --- | --- | --- |
| Energy among long sessions (kWh) | 713 | 0.04 | 53.93 | 76.33 |
| Elapsed time among low-energy sessions (min) | 113 | 0.02 | 0.70 | 544.75 |
| Elapsed time among high-energy sessions (min) | 684 | 47.38 | 489.84 | 1,127.33 |

Long elapsed intervals can include idle time or reflect timestamp issues. Near-zero energy can occur in sessions with little recorded delivery. High delivered energy can reflect a long session or comparatively high charging power. Individual causes cannot be confirmed from session totals. These flags do not filter the modeling rows by themselves. The proposed 11 kW simulation rating plays no role in checking historical records.

## Forecast and session datasets

**Model A** uses consecutive 15-minute bins throughout the interior window. It includes 9,844 recorded starts, including 1 with an invalid or nonpositive interval. Of the other selected records, 0 lack valid starts and 47 have starts outside the target window. The target is the pooled count of recorded starts in each bin. A zero means the cohort has no logged starts in that period. Facility operation and physical demand remain unknown.

The timestamp is metadata. Predictors are hour, minute, weekday, month, weekend, cyclical hour and weekday, count lags [1, 4, 96, 672], and rolling means over the previous [4, 96] bins. Monday is weekday 0. Hour cycles use the fractional hour. The previous-bin count is lag 1. Both rolling means are based on the count series shifted one bin. Cold-start lags remain blank and `has_sufficient_history` records which rows have all predictors. The first 672 rows are retained for the complete target series and are unavailable to models requiring all lag features. History starts at the interior window and may extend from an earlier split into a later split. This assumes starts are available as logged, since the source has no event-ingestion times. For validation or test, this supports rolling one-interval forecasts with newly observed history. A fixed-origin multi-step forecast would need to generate future lag values or omit them.

**Models B and C** use session-start calendar features and `Location`, `ChargerType` and `ChargerCompany` when known at the time of prediction. `session_start` is metadata. B targets `delivered_energy_kwh`, and C targets `elapsed_duration_minutes` for a positive, valid interval. Both require an observable end to establish label availability. B also requires finite nonnegative energy. Model C includes the agreement flag as audit metadata only. Each export contains its own target and a specified predictor allowlist. Charger and user IDs, session-end fields, reported duration, the other model’s outcome, outcome-derived quality flags and observed power are excluded from predictors. Category encoding and scaling are deferred to a future pipeline fitted on training rows.

| Split | From | Until (exclusive) | Zero-start bins | A bins | A history ready | B energy rows | C duration rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2021-10-01 | 2022-06-01 | 18,238 | 23,328 | 22,656 | 6,029 | 6,029 |
| validation | 2022-06-01 | 2022-08-01 | 4,350 | 5,856 | 5,856 | 1,842 | 1,842 |
| test | 2022-08-01 | 2022-09-30 | 4,200 | 5,760 | 5,760 | 1,964 | 1,964 |

Selection uses the bin timestamp for A and the recorded session start for B and C. Equal prediction timestamps belong to the same split. Training and validation endings must be strictly before 2022-06-01 and 2022-08-01, respectively. Final test starts remain before 2022-09-30, with an outcome observation cutoff of **2022-10-01 00:00 exclusive**. This includes the final recorded calendar day for follow-up of interior test starts. The cutoffs use session end as the label availability proxy and assume no additional reporting delay. Sessions ending at or after their cutoff are excluded. Because long sessions are more likely to cross a cutoff, the labeled partitions can underrepresent long sessions near their end dates.

| Split | Starts | Invalid end | Nonpositive elapsed | End at or after cutoff | Invalid energy only | C agreeing subset |
| --- | --- | --- | --- | --- | --- | --- |
| train | 6,034 | 0 | 1 | 4 | 0 | 5,531 |
| validation | 1,846 | 0 | 0 | 4 | 0 | 1,670 |
| test | 1,964 | 0 | 0 | 0 | 0 | 1,910 |

## Historical calibration

`simulation_calibration_train.csv` contains **6,029** eligible training records. It pairs delivered energy and elapsed duration on the same source row and retains start timing and venue/charger categories. Delivered kWh represents recorded delivery. Elapsed session time represents the logged interval. The file is suitable for calibrating scenario distributions with documented assumptions. The recorded data contains no station arrivals, requests, queue waits, deadlines, actual connector occupancy measurements or hardware power limits.

Reproduce these outputs with `.venv\Scripts\python.exe scripts\prepare_dataset.py` from the project root. The machine-readable [quality summary](data_quality_summary.csv) contains the stage, scope, metric and count for every check. The [feature definitions](model_feature_definitions.json) identify the input, target and metadata columns for later training.
