# Phase 1 dataset analysis and feasibility

**Recommendation.** Proceed with this file for session-level forecasting and as a source of input distributions for an academic simulation. It supports predicting recorded session starts, delivered energy and elapsed session duration. An additional dataset is needed to validate real waiting times, queue decisions or charging power at a physical station.

## Source and observation type

The local file `data/raw/ev_charging_transactions.csv` matches the published `ChargingRecords.csv` in Figshare release `10.6084/m9.figshare.22495141.v1`. Its **7,605,859-byte** size and MD5, `09522f5d04d44a18548ac82c2b993663`, match the repository metadata. The accompanying paper describes de-identified records from commercial charging operations in South Korea. Each row describes one recorded session with a charger code, timestamps and session energy. Exact duplicate rows mean some sessions may be represented twice. The file has 13 columns. The paper lists 16, including three fields absent here (`ChargingsessionID`, `ChargerCapacity`, `ChargerACDC`). The local file matches the published release even though the paper describes a wider schema. [Figshare release metadata](https://api.figshare.com/v2/articles/22495141/versions/1), [Scientific Data paper and Table 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC10907370/#Tab7).

The paper states that the dataset was released under CC BY 4.0. The Figshare API returns null licence fields for this release, so the licence comes from the paper’s statement. Cite the authors and the versioned dataset DOI when using the data, and confirm the repository terms before redistributing the raw file. [Scientific Data paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10907370/), [Figshare release metadata](https://api.figshare.com/v2/articles/22495141/versions/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## A. What the file contains

The CSV contains **72,856 data rows and 13 columns**. A strict CSV reader checked every record against the header width and found no malformed rows. No column contains null values, and no text cell contains only whitespace. **Thirteen exact duplicate copies** beyond the first occurrence account for **26 rows across 13 groups**. The audit and figures retain all rows. The file lacks a session key that could confirm which duplicates represent repeat logging.

| Exact column | CSV dtype inferred by pandas | Missing | Distinct values | Meaning |
| --- | --- | ---: | ---: | --- |
| `UserID` | `int64` | 0 (0.00%) | 2,337 | De-identified account code. Zero is shared by users without a subscription to the collecting operator. |
| `ChargerID` | `int64` | 0 (0.00%) | 2,119 | De-identified charger code. Connector-level layout is unknown. |
| `ChargerCompany` | `int64` | 0 (0.00%) | 2 | Operator category. `0` is another operator and `1` is the collecting operator. |
| `Location` | `str` | 0 (0.00%) | 14 | Type of venue where the charger is installed. |
| `ChargerType` | `int64` | 0 (0.00%) | 2 | Speed class. `0` is slow and `1` is fast. |
| `StartDay` | `str` | 0 (0.00%) | 366 | Date component of the recorded session start. |
| `StartTime` | `str` | 0 (0.00%) | 43,245 | Clock time of the recorded start, with seconds. |
| `EndDay` | `str` | 0 (0.00%) | 365 | Date component of the recorded session end. |
| `EndTime` | `str` | 0 (0.00%) | 46,710 | Clock time of the recorded end, with seconds. |
| `StartDatetime` | `str` | 0 (0.00%) | 65,628 | Combined start timestamp, stored to the minute. |
| `EndDatetime` | `str` | 0 (0.00%) | 66,745 | Combined end timestamp, stored to the minute. |
| `Duration` | `int64` | 0 (0.00%) | 979 | Reported connection duration in minutes. Its agreement with elapsed timestamps is assessed below. |
| `Demand` | `float64` | 0 (0.00%) | 6,046 | Total energy delivered during the session, in kWh. |

The output [data dictionary](data_dictionary.csv) includes the observed dtype, units, missingness and proposed use for every field. The paper is the basis for the meanings and units, while the counts, storage types and precision above were measured in the local file. [Scientific Data paper, Table 7](https://pmc.ncbi.nlm.nih.gov/articles/PMC10907370/#Tab7).

### Location and identifier coverage

| `Location` | Session records | `Location` | Session records |
| --- | ---: | --- | ---: |
| accommodation | 187 | market | 3,005 |
| apartment | 14,038 | public area | 14,082 |
| bus garage | 29 | public institution | 7,023 |
| camping | 1,630 | public parking lot | 3,396 |
| company | 7,558 | resort | 8,854 |
| golf | 1,029 | restaurant | 2,222 |
| hotel | 8,600 | sightseeing | 1,203 |

- **Operator category.** Other operators (`0`) have 27,143 records from 1,830 charger codes. The collecting operator (`1`) has 45,713 records from 289 charger codes.
- **Speed class.** Slow (`0`) has 57,903 records and fast (`1`) has 14,953. The class supplies no numeric rating.
- **Charger IDs.** Each of the 2,119 codes maps to one operator category, location category and speed class in this file. There are 1 to 674 records per code, with a median of 9. There is no physical station ID, site-to-charger mapping or per-connector ID, so the number or configuration of stations cannot be recovered. Individual codes are omitted from this report.
- **Account IDs.** The file has 2,336 distinct nonzero codes and 31,553 rows with the shared zero code. The paper’s stated user count of 2,337 matches the count of distinct codes including zero, while the Figshare description gives 2,238 users. The paper’s nominal nonzero ID range also differs from the CSV, where 447 rows have a code above 2,337. The number of distinct people or vehicles is therefore unknown. [Scientific Data paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10907370/), [Figshare metadata](https://api.figshare.com/v2/articles/22495141).

### Time coverage and granularity

| Recorded event | Earliest | Latest | Distinct days |
| --- | --- | --- | ---: |
| Session start | 2021-09-30 17:14:26 | 2022-09-30 23:11:59 | 366 |
| Session end | 2021-10-01 00:07:54 | 2022-09-30 23:52:59 | 365 |

Combining each day with its clock time preserves seconds. Flooring those timestamps to the minute agrees with the corresponding combined field on every row. All timestamp fields parsed successfully. The timestamps carry no UTC offset. The audit uses the wall-clock values as recorded and makes no timezone conversion. The input rows are out of chronological order. The CSV is an event log, so quarter-hour counts are derived by placing starts in 15-minute bins. Across the observed start range there are 35,065 bins, 10,151 with zero recorded starts. The busiest bin contains 14 starts across the observed charging network.

### Distributions and data-quality flags

`Elapsed session duration` is derived as the end timestamp minus the start timestamp. The table describes all 72,856 rows, including unusual values and duplicate copies. Identifier and code columns are categorical, so counts of distinct codes and class frequencies are more informative than numerical means for them.

| Measure | Minimum | Q1 | Median | Mean | Q3 | Std. dev. | 99th pct. | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reported `Duration` (min) | −29.00 | 40.00 | 112.00 | 151.19 | 202.00 | 146.43 | 634.00 | 1,573.00 |
| Timestamp elapsed duration (min) | −29.30 | 40.55 | 114.02 | 155.50 | 203.97 | 159.17 | 655.68 | 4,717.03 |
| Delivered `Demand` (kWh) | 0.01 | 7.53 | 14.10 | 17.44 | 23.20 | 13.49 | 58.91 | 97.00 |

- **Negative and zero durations.** Seventeen end timestamps precede their start timestamps, and 30 timestamp pairs have equal endpoints. The reported duration has 17 negative and 718 zero values. Every row has positive energy, so zero elapsed time with energy and time running backwards deserve review before either field is used as a label.
- **Duration disagreements.** Reported and timestamp-derived durations differ by more than one minute in 4,263 rows (5.85%) and by more than two minutes in 2,813 rows. The largest absolute gap is 4,320.03 minutes. There are 72,809 positive timestamp durations. On 68,025 rows, both duration measures are positive and agree within one minute. These figures describe diagnostic subsets. They do not establish a cleaning rule or prove which duration is correct.
- **Overlapping intervals.** On 101 positive-duration rows, a session starts before an earlier interval on the same charger code ends. This count includes duplicate copies. The CSV cannot resolve whether other overlaps reflect logging issues, semantics of the endpoints or chargers with multiple connectors.
- **Potential outliers.** An upper fence of Q3 plus 1.5 times the interquartile range flags 3,924 reported durations above 445 minutes, 4,203 elapsed durations above 449.09 minutes and 3,444 energy values above 46.705 kWh. No values fall below the corresponding lower statistical fences. Long sessions or high energy can be legitimate. There are also 1,089 sessions at or below 0.1 kWh, with no zero or negative energy values. The 11 kW proposed simulator limit is not a rule for validating these historical records.

## B. What the data can measure

The [feature feasibility matrix](feature_feasibility.csv) maps every requested EV variable to CSV columns and records whether it is **A** directly available, **B** derivable, **C** missing and potentially synthetic, or **D** ambiguous.

- **Recorded events versus arrival.** `StartDay` and `StartTime` identify the recorded session start. The paper’s table calls it a connection start, and the methods say the authors estimated vehicle–charger coupling from charging start and end events. No separate vehicle arrival, queue entry, plug-in or energisation timestamp establishes the delay between those events. Arrival counts and customer waiting time cannot be reconstructed.
- **Recorded end versus departure.** The source labels the end as connection end. It is a usable recorded endpoint for calculating elapsed session time. Independent physical unplugging, leaving the site, stopping current flow and a driver’s requested deadline cannot be distinguished from this file. The elapsed interval is useful as a proxy if the coursework needs an occupancy-inspired duration distribution and states that assumption.
- **Energy and limits.** `Demand` is recorded delivered kWh. Requested kWh, battery state of charge, vehicle acceptance limits, measured interval power and numeric charger ratings are unavailable. Dividing delivered energy by elapsed hours gives an interval average, which cannot establish a charger rating, vehicle limit or maximum draw.
- **Identity and billing.** Account and charger codes are available. Vehicle IDs, physical station IDs and billed costs are missing. A tariff could support a synthetic costing scenario with explicit pricing and delivery assumptions, but cannot recover the charged amount for each session.

[Scientific Data paper, methods and field definitions](https://pmc.ncbi.nlm.nih.gov/articles/PMC10907370/).

## C. Exploratory figures

The energy summaries group each session’s full delivered kWh by the day or venue of its start. They describe logged sessions, not the energy drawn from the grid at each timestamp. Figures retain the source rows, with the positive-duration filter stated in the duration and relationship plots. The location-category figure replaces a physical-station comparison because the CSV has no station key.

| Figure | What it shows |
| --- | --- |
| [01 Sessions by hour](../outputs/figures/eda/01_sessions_by_hour.png) | Starts are highest at 18:00 (6,512) and 17:00 (6,357) in the recorded wall-clock hours. |
| [02 Daily sessions](../outputs/figures/eda/02_daily_sessions.png) | Across the 366 observed dates the mean is 199.06 sessions per day, with a maximum of 310. The first date begins at 17:14. |
| [03 Energy by start weekday](../outputs/figures/eda/03_energy_by_weekday.png) | Thursday has the highest summed energy (194,956.92 kWh) and Sunday the lowest (160,094.57 kWh). These are totals across the full observation window. |
| [04 Monthly sessions](../outputs/figures/eda/04_monthly_sessions.png) | August 2022 has the most recorded starts (8,083). The first month covers only part of one day and has 19 starts. Changes may reflect the population of observed users or chargers as well as seasonal behaviour. |
| [05 Delivered energy](../outputs/figures/eda/05_delivered_energy.png) | The distribution has a long right tail and a median of 14.10 kWh. |
| [06 Session duration](../outputs/figures/eda/06_session_duration.png) | Positive reported and derived durations are shown separately on a log scale. Negative or zero values remain documented in the audit. |
| [07 Energy by location category](../outputs/figures/eda/07_energy_by_location_category.png) | Apartments have the highest recorded total (263,163.46 kWh), followed by public areas (252,161.91 kWh). Totals are not normalised by charger count or operating time. |
| [08 Duration versus energy](../outputs/figures/eda/08_duration_vs_delivered_energy.png) | For 72,809 positive elapsed intervals, the Pearson correlation with delivered energy is 0.604. The chart shows variability inside the relationship. |
| [09 Missing values](../outputs/figures/eda/09_missing_values.png) | Nulls are 0% in every raw column. This does not imply that all rows are valid or that the CSV covers every arrival. |

## D. Machine learning feasibility

### Model A. Forecast recorded session-start counts

**Feasible for the observed network or a carefully selected category.** Predict the number of recorded session starts in the next 15-minute interval from `StartDay` + `StartTime`. The audit found 72,856 starts across 35,065 bins over the observed range. The interior-date example below has 34,944 bins, of which 10,115 have no recorded starts. Zero starts can be assigned to a bin in this logged series, but the CSV has no independent coverage signal for a charger being offline or absent. Individual charger histories are often sparse, and the CSV does not support forecasting a physical site’s arrival queue.

**Available at forecast issue time.** Use the issue time, target interval’s hour and weekday, and lagged counts of starts whose events have been received. Rolling aggregates must use only completed intervals and an observation lag consistent with the event feed. Static `ChargerType`, `ChargerCompany` or `Location` can define a preselected group if that group is known beforehand. The export lacks event-ingestion timestamps. A backtest assuming starts are visible immediately should say so. If the live feed delivers only completed sessions, recent start counts that include still-open sessions would be unavailable.

**Evaluation.** Use a chronological split or expanding-window validation with a previous-week same-interval baseline. Report MAE in starts per interval and RMSE to expose missed peaks. Zero-count bins make percentage errors such as MAPE unsuitable. Future starts, centred rolling windows and target-period aggregates would leak information.

### Model B. Predict energy delivered at recorded session start

**Feasible for delivered energy.** Use `Demand` in kWh as the target. All 72,856 rows have a positive value, including exact duplicate copies. The file lacks requested energy, battery state, vehicle capacity and metering within the session. Aggregate target means or simple per-venue medians fitted on training data would make interpretable baselines.

**Available at recorded start.** Use calendar features from `StartDay` and `StartTime`, plus `ChargerCompany`, `ChargerType` and `Location` if known through charger metadata. `ChargerID` is available when a specific charger is selected or known, which is generally after queue prioritisation. An account code is optional only if captured at check-in. The initial feature set should omit `UserID` because zero is shared and an account does not identify a vehicle. Historic labels are usable only after those sessions close and if they would have been available by the current prediction time.

**Evaluation.** Split by recorded start and report MAE and RMSE in kWh. Exclude the current session’s `Duration`, `EndDay`, `EndTime`, `EndDatetime`, `Demand` and any features calculated from those outcomes. They are observed after the prediction is made. Treat `StartDatetime` as a redundant minute-precision representation of the same event. A model applied in an unassigned queue could use the current clock and static site context, but would need validation with inputs observable at actual queue entry.

### Model C. Predict elapsed recorded session duration

**Feasible with label checks.** Use the seconds-resolution difference between recorded end and start as the candidate target in minutes. There are 72,809 positive candidate labels. The tighter audit subset has 68,025 rows where `Duration` and timestamp elapsed duration are both positive and agree to within a minute. Compare performance and coverage on explicitly documented label definitions in later work. The data cannot establish independently measured plug-in-to-unplug duration or the time actively delivering power.

**Available at recorded start.** Use the same start calendar variables and known charger metadata as Model B. Actual energy delivered, `Duration`, the end timestamps and any interval feature that depends on them are future outcomes. Historical duration statistics are usable only as of the date when the relevant sessions had ended and their labels were available. Predicted durations are estimates, not driver commitments or known deadlines.

**Evaluation.** Split chronologically by recorded start, use a training median as a baseline and report MAE and RMSE in minutes. Inspect long-session errors separately because long sessions may have disproportionate impact on connector occupancy. Prefer sensitivity analysis over treating high values as automatic errors.

### Chronological evaluation example

The periods below exclude both edge dates for this example. Counts include exact duplicates and are **before** data cleaning, any embargo for label availability, or feature construction. This illustrates the volume for each target. It does not partition or rewrite the dataset.

| Period | Date range, inclusive | 15-min bins | Starts with delivered-energy labels | Positive elapsed labels | Positive durations agreeing within 1 min |
| --- | --- | ---: | ---: | ---: | ---: |
| Training | 2021-10-01 to 2022-05-31 | 23,328 | 43,874 | 43,831 | 40,345 |
| Validation | 2022-06-01 to 2022-07-31 | 5,856 | 14,617 | 14,614 | 13,710 |
| Final test | 2022-08-01 to 2022-09-29 | 5,760 | 14,124 | 14,123 | 13,738 |

Fit preprocessing and encoders only on training data, select settings on validation data and retain the final period for testing. Keep sessions with equal prediction timestamps in the same partition. For Models B and C, a session starting before a split boundary but ending afterwards cannot supply a training label at that boundary. Apply the same rule when constructing historical features. With about one year of data, the test covers a later period but cannot establish performance in the same season in another year. Generalisation to unseen physical stations also remains unmeasurable without site IDs.

## E. Simulation and optimisation feasibility

| Input or assumption | How the prototype can use it |
| --- | --- |
| Observed session start patterns | Use the hourly and weekday profiles to shape scenario inputs. Apply an explicit demand scale for one virtual station and vary it across stress scenarios. Network-wide starts alone cannot set a plausible local arrival rate. |
| Observed delivered energy and derived duration | Use jointly observed pairs and their variation to inform candidate scenario distributions once label issues are understood. Treat future requested energy and departure behaviour as assumptions with sensitivity ranges. |
| Charger speed and venue categories | Use for historical stratification if helpful. They supply no site layout, vehicle capabilities or numeric capacity. |
| One station, eight points, 50 kW supply, 11 kW illustrative point limit, 15-minute decisions | Configure these values for the virtual station. They are project assumptions. |
| Arrivals, queue and deadlines | Generate true arrival events, vehicle IDs, requested kWh, vehicle power limits, and departure deadlines. If needed, simulate idle occupancy, early departures or vehicles that leave the queue. Simulated admissions give waiting times. |
| Time-varying charging power | Calculate it from the simulated allocation. Enforce station, point, vehicle and remaining-energy limits each interval. Historical session totals cannot recover an intra-session power trace. |
| Future uncertainty | Generate multiple reproducible demand realisations. Compare policies on matched scenarios, with no access to realised future events before they become observable. |

This supports a **data-informed simulation study** of queue and power policies. It cannot replay a measured real queue or validate improvement at a particular historical station. A second dataset is optional for the prototype with synthetic constraints. For real-station validation, seek site and connector mappings, actual arrivals and queue joins, plug-in and departure events, requested kWh or a comparable request, equipment and vehicle limits, and metered interval power. Different fields are required depending on which claims the coursework intends to validate.

## Reproducing the audit

From the project root in Windows CMD, run `.venv\Scripts\python.exe scripts\analyze_dataset.py` using the existing exploration dependencies. The script prints aggregate quality checks and statistics, regenerates the [data dictionary](data_dictionary.csv) and writes the nine figures. The feasibility matrix and this report contain the interpretation of those outputs and the source documentation. All checks use the raw file in read-only mode. This phase ended with the exploratory outputs.
