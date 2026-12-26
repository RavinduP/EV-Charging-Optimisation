"""Run Phase 2 preprocessing and write the dataset and audit deliverables."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from src import preprocessing as prep


PROCESSED = Path("data/processed")
REPORTS = Path("reports")


def quality_summary(raw, cleaned, cohort, labels, datasets, calibration, cohort_settings):
    """Count overlapping diagnostic flags and distinct exclusion reasons."""
    raw_categories = raw.assign(ChargerType=pd.to_numeric(raw["ChargerType"], errors="coerce"))
    raw_cohort_count = len(prep.select_cohort(raw_categories, cohort_settings))
    rows = [
        ("cleaning", "full", "original_records", len(raw)),
        ("cleaning", "full", "original_blank_cells", int(raw.eq("").sum().sum())),
        ("cleaning", "full", "original_charger_ids", raw["ChargerID"].nunique()),
        ("cleaning", "full", "exact_duplicate_copies_removed", len(raw) - len(cleaned)),
        ("cleaning", "full", "cleaned_records", len(cleaned)),
        ("cohort", "full", "outside_configured_cohort", len(cleaned) - len(cohort)),
        ("cohort", "selected", "matching_raw_records", raw_cohort_count),
        ("cohort", "selected", "exact_duplicate_copies_removed", raw_cohort_count - len(cohort)),
        ("cohort", "selected", "cleaned_records", len(cohort)),
        ("cohort", "selected", "charger_ids", cohort["ChargerID"].nunique()),
        ("cohort", "selected", "observed_start_dates", cohort["session_start"].dt.normalize().nunique()),
        ("forecast", "selected", "excluded_invalid_start", int(cohort["invalid_start_timestamp"].sum())),
        ("forecast", "selected", "excluded_start_outside_window", int((
            labels["split"].isna() & ~cohort["invalid_start_timestamp"]
        ).sum())),
        ("forecast", "selected", "included_starts", int(labels["split"].notna().sum())),
        ("forecast", "selected", "included_starts_with_invalid_or_nonpositive_interval", int((
            labels["split"].notna() & ~labels["positive_interval"]
        ).sum())),
    ]
    for scope, frame in (("full", cleaned), ("selected", cohort)):
        rows.extend(("flag", scope, flag, int(frame[flag].sum())) for flag in prep.QUALITY_FLAGS)
        group_counts = frame.groupby(["Location", "ChargerType"], dropna=False).size()
        rows.extend(("venue_speed", scope, f"{location} | {speed}", int(count))
                    for (location, speed), count in group_counts.items())

    demand, energy, duration = (datasets[model] for model in ("model_a", "model_b", "model_c"))
    for split in prep.SPLITS:
        time_rows = demand.loc[demand["split"].eq(split)]
        in_partition = labels["split"].eq(split)
        valid_interval = in_partition & labels["positive_interval"]
        rows.extend([
            ("forecast", split, "interval_rows", len(time_rows)),
            ("forecast", split, "no_recorded_starts", int(time_rows[prep.COUNT_TARGET].eq(0).sum())),
            ("forecast", split, "complete_history", int(time_rows["has_sufficient_history"].sum())),
            ("forecast", split, "insufficient_history", int((~time_rows["has_sufficient_history"]).sum())),
            ("sessions", split, "starts_in_partition", int(in_partition.sum())),
            ("sessions", split, "excluded_invalid_end_timestamp", int((in_partition & cohort["invalid_end_timestamp"]).sum())),
            ("sessions", split, "excluded_nonpositive_elapsed", int((in_partition & cohort["nonpositive_elapsed_duration"]).sum())),
            ("sessions", split, "excluded_end_at_or_after_cutoff", int((valid_interval & ~labels["ends_before_cutoff"]).sum())),
            ("sessions", split, "excluded_invalid_energy_only", int((
                in_partition & labels["duration_eligible"] & ~labels["energy_eligible"]
            ).sum())),
            ("sessions", split, "energy_rows", int(energy["split"].eq(split).sum())),
            ("sessions", split, "duration_rows", int(duration["split"].eq(split).sum())),
            ("sessions", split, "duration_rows_agreeing_with_reported", int(duration.loc[
                duration["split"].eq(split), prep.AGREEMENT_FLAG
            ].sum())),
        ])
    rows.append(("calibration", "train", "paired_records", len(calibration)))
    return pd.DataFrame(rows, columns=["stage", "scope", "metric", "count"])


def markdown_table(headers, rows):
    header = "| " + " | ".join(headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    return "\n".join([header, separator] + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def write_summary(path, config, raw_path, hashes, cohort, quality):
    """Render the report from this run rather than copying observed counts by hand."""
    counts = quality.set_index(["stage", "scope", "metric"])["count"]

    def count(stage, scope, metric):
        return f"{counts.loc[(stage, scope, metric)]:,}"

    boundaries = config["split_boundaries"]
    edge_strings = [str(edge.date()) for edge in prep.split_timestamps(boundaries)]
    split_rows = []
    for index, split in enumerate(prep.SPLITS):
        split_rows.append((split, edge_strings[index], edge_strings[index + 1],
                           count("forecast", split, "no_recorded_starts"), count("forecast", split, "interval_rows"),
                           count("forecast", split, "complete_history"), count("sessions", split, "energy_rows"),
                           count("sessions", split, "duration_rows")))
    split_table = markdown_table(["Split", "From", "Until (exclusive)", "Zero-start bins", "A bins", "A history ready",
                                  "B energy rows", "C duration rows"], split_rows)

    venue_counts = quality.loc[quality["stage"].eq("venue_speed") & quality["scope"].eq("full"), ["metric", "count"]]
    venues = venue_counts["metric"].str.rsplit(" | ", n=1, expand=True)
    venue_counts = venue_counts.assign(location=venues[0], speed=venues[1]).pivot(
        index="location", columns="speed", values="count"
    ).fillna(0).astype(int)
    venue_table = markdown_table(["Venue category"] + [f"Class {speed}" for speed in venue_counts.columns],
                                 [(name, *(f"{value:,}" for value in row)) for name, row in venue_counts.iterrows()])

    measures = {
        "Delivered energy (kWh)": cohort[prep.ENERGY_TARGET].loc[~cohort["invalid_delivered_energy"]],
        "Positive elapsed duration (min)": cohort[prep.DURATION_TARGET].loc[cohort[prep.DURATION_TARGET].gt(0)],
    }
    measure_rows = []
    for name, values in measures.items():
        summary = values.describe()
        measure_rows.append((name, f"{len(values):,}", *(f"{summary[key]:,.2f}" for key in (
            "min", "25%", "50%", "mean", "75%", "std", "max"
        ))))
    distribution_table = markdown_table(["Measure", "Count", "Min", "Q1", "Median", "Mean", "Q3", "SD", "Max"], measure_rows)
    flag_table = markdown_table(["Flag", "Cleaned full data", "Selected cohort"], [
        (f"`{flag}`", count("flag", "full", flag), count("flag", "selected", flag)) for flag in prep.QUALITY_FLAGS
    ])
    reason_table = markdown_table(["Split", "Starts", "Invalid end", "Nonpositive elapsed", "End at or after cutoff",
                                   "Invalid energy only", "C agreeing subset"], [
        (split, *(count("sessions", split, metric) for metric in (
            "starts_in_partition", "excluded_invalid_end_timestamp", "excluded_nonpositive_elapsed",
            "excluded_end_at_or_after_cutoff", "excluded_invalid_energy_only", "duration_rows_agreeing_with_reported"
        ))) for split in prep.SPLITS
    ])
    threshold = config["quality_thresholds"]
    start = cohort["session_start"]
    long_demand = cohort.loc[cohort["long_elapsed_session"], prep.ENERGY_TARGET]
    low_duration = cohort.loc[cohort["low_delivered_energy"], prep.DURATION_TARGET]
    high_duration = cohort.loc[cohort["high_delivered_energy"], prep.DURATION_TARGET]
    tail_rows = [(label, f"{values.count():,}", f"{values.min():,.2f}", f"{values.median():,.2f}", f"{values.max():,.2f}")
                 for label, values in (("Energy among long sessions (kWh)", long_demand),
                                       ("Elapsed time among low-energy sessions (min)", low_duration),
                                       ("Elapsed time among high-energy sessions (min)", high_duration))]
    tail_table = markdown_table(["Tail check", "Nonmissing", "Min", "Median", "Max"], tail_rows)

    path.write_text(f"""# Phase 2 preprocessing summary

## Source and cleaning

The pipeline read `{raw_path.as_posix()}` without changing it. SHA-256 before and after preprocessing matched.

| Check | SHA-256 |
| --- | --- |
| Before | `{hashes[0]}` |
| After | `{hashes[1]}` |

The source had **{count('cleaning', 'full', 'original_records')} records**, 13 fields and **{count('cleaning', 'full', 'original_charger_ids')} charger codes**, with {count('cleaning', 'full', 'original_blank_cells')} empty cells. The pipeline removed **{count('cleaning', 'full', 'exact_duplicate_copies_removed')}** exact copies and wrote **{count('cleaning', 'full', 'cleaned_records')} cleaned records**. All 13 CSV field values were compared before conversion. The first occurrence kept its one-based `source_row_id` from the data records after the header. Near-duplicates and flagged values remain in the cleaned file. The cleaned file is sorted by recorded start with source order preserved for ties. `UserID` was used during deduplication and omitted from every export. The cleaned audit file retains `ChargerID` for infrastructure and traceability checks.

The split date and time columns produce seconds-resolution wall-clock timestamps. No timezone conversion is applied. The elapsed duration is `(session_end − session_start)` in minutes, including across midnight. The cleaned dataset retains both reported and derived durations. Invalid endpoints and nonpositive intervals are flagged. The agreement flag requires both durations to be positive and within {threshold['duration_agreement_minutes']} minute. Diagnostic flags can overlap and do not automatically exclude a record.

{flag_table}

## Public slow-charging cohort

The configured locations are {', '.join(config['cohort']['locations'])}, with speed class {config['cohort']['charger_type']}. There are {count('cohort', 'selected', 'matching_raw_records')} raw matches and **{count('cohort', 'selected', 'cleaned_records')} deduplicated records** from **{count('cohort', 'selected', 'charger_ids')} charger codes**. Recorded starts range from **{start.min()}** through **{start.max()}**, across **{count('cohort', 'selected', 'observed_start_dates')} dates**. The split counts below support using this cohort for an initial pooled forecasting and regression study. The remaining {count('cohort', 'full', 'outside_configured_cohort')} cleaned records stay in the full audit file. Speed class 0 supplies no numeric charging rate and the location field is a venue category.

### Full cleaned counts by venue and speed class

{venue_table}

### Cohort distributions and flagged tails

{distribution_table}

The review flags use elapsed time above {threshold['long_session_minutes']:.2f} minutes, energy at or below {threshold['low_energy_kwh']:g} kWh, and energy above {threshold['high_energy_kwh']:g} kWh. The long-duration and high-energy thresholds come from the Phase 1 exploratory IQR fences. They are used only for diagnostics. The low-energy threshold is a review choice. The full data also has {count('flag', 'full', 'elapsed_over_24h')} sessions longer than 24 hours, of which {count('flag', 'selected', 'elapsed_over_24h')} are in the cohort. The paired diagnostics show what else was recorded in each cohort tail.

{tail_table}

Long elapsed intervals can include idle time or reflect timestamp issues. Near-zero energy can occur in sessions with little recorded delivery. High delivered energy can reflect a long session or comparatively high charging power. Individual causes cannot be confirmed from session totals. These flags do not filter the modeling rows by themselves. The proposed 11 kW simulation rating plays no role in checking historical records.

## Forecast and session datasets

**Model A** uses consecutive {config['forecast']['interval_minutes']}-minute bins throughout the interior window. It includes {count('forecast', 'selected', 'included_starts')} recorded starts, including {count('forecast', 'selected', 'included_starts_with_invalid_or_nonpositive_interval')} with an invalid or nonpositive interval. Of the other selected records, {count('forecast', 'selected', 'excluded_invalid_start')} lack valid starts and {count('forecast', 'selected', 'excluded_start_outside_window')} have starts outside the target window. The target is the pooled count of recorded starts in each bin. A zero means the cohort has no logged starts in that period. Facility operation and physical demand remain unknown.

The timestamp is metadata. Predictors are hour, minute, weekday, month, weekend, cyclical hour and weekday, count lags {config['forecast']['lags']}, and rolling means over the previous {config['forecast']['rolling_windows']} bins. Monday is weekday 0. Hour cycles use the fractional hour. The previous-bin count is lag 1. Both rolling means are based on the count series shifted one bin. Cold-start lags remain blank and `has_sufficient_history` records which rows have all predictors. The first {max(config['forecast']['lags'] + config['forecast']['rolling_windows'])} rows are retained for the complete target series and are unavailable to models requiring all lag features. History starts at the interior window and may extend from an earlier split into a later split. This assumes starts are available as logged, since the source has no event-ingestion times. For validation or test, this supports rolling one-interval forecasts with newly observed history. A fixed-origin multi-step forecast would need to generate future lag values or omit them.

**Models B and C** use session-start calendar features and `Location`, `ChargerType` and `ChargerCompany` when known at the time of prediction. `session_start` is metadata. B targets `delivered_energy_kwh`, and C targets `elapsed_duration_minutes` for a positive, valid interval. Both require an observable end to establish label availability. B also requires finite nonnegative energy. Model C includes the agreement flag as audit metadata only. Each export contains its own target and a specified predictor allowlist. Charger and user IDs, session-end fields, reported duration, the other model’s outcome, outcome-derived quality flags and observed power are excluded from predictors. Category encoding and scaling are deferred to a future pipeline fitted on training rows.

{split_table}

Selection uses the bin timestamp for A and the recorded session start for B and C. Equal prediction timestamps belong to the same split. Training and validation endings must be strictly before {boundaries['validation_start']} and {boundaries['test_start']}, respectively. Final test starts remain before {boundaries['test_stop']}, with an outcome observation cutoff of **{config['test_label_cutoff_exclusive']} 00:00 exclusive**. This includes the final recorded calendar day for follow-up of interior test starts. The cutoffs use session end as the label availability proxy and assume no additional reporting delay. Sessions ending at or after their cutoff are excluded. Because long sessions are more likely to cross a cutoff, the labeled partitions can underrepresent long sessions near their end dates.

{reason_table}

## Historical calibration

`simulation_calibration_train.csv` contains **{count('calibration', 'train', 'paired_records')}** eligible training records. It pairs delivered energy and elapsed duration on the same source row and retains start timing and venue/charger categories. Delivered kWh represents recorded delivery. Elapsed session time represents the logged interval. The file is suitable for calibrating scenario distributions with documented assumptions. The recorded data contains no station arrivals, requests, queue waits, deadlines, actual connector occupancy measurements or hardware power limits.

Reproduce these outputs with `.venv\\Scripts\\python.exe scripts\\prepare_dataset.py` from the project root. The machine-readable [quality summary](data_quality_summary.csv) contains the stage, scope, metric and count for every check. The [feature definitions](model_feature_definitions.json) identify the input, target and metadata columns for later training.
""", encoding="utf-8")


def run_preprocessing(root: Path) -> dict:
    """Build and verify all outputs before publishing the derived files."""
    root = root.resolve()
    config = json.loads((root / "config/data_config.json").read_text(encoding="utf-8"))
    raw_relative = Path(config["raw_dataset"])
    raw_path = (root / raw_relative).resolve()
    before = prep.sha256_file(raw_path)
    raw = prep.read_raw_sessions(raw_path)
    cleaned = prep.clean_sessions(raw, config["quality_thresholds"])
    cohort = prep.select_cohort(cleaned, config["cohort"])
    if cohort.empty:
        raise ValueError("The configured cohort has no records. Review its location and speed filters.")

    boundaries = config["split_boundaries"]
    labels = prep.assess_session_labels(cohort, boundaries, config["test_label_cutoff_exclusive"])
    demand = prep.build_demand_dataset(cohort, boundaries, config["forecast"])
    session_features = prep.build_session_features(cohort, labels)
    definitions = prep.model_feature_definitions(config["forecast"])
    modeling_tables = {
        "model_a": demand,
        "model_b": session_features.loc[labels["energy_eligible"]],
        "model_c": session_features.loc[labels["duration_eligible"]],
    }
    datasets = {model: prep.project_model_columns(table, definitions[model]) for model, table in modeling_tables.items()}

    calibration_rows = labels["split"].eq("train") & labels["energy_eligible"]
    calibration_columns = ["source_row_id", "session_start", "split", *prep.CALENDAR_FEATURES,
                           *prep.SESSION_CATEGORIES, prep.ENERGY_TARGET, prep.DURATION_TARGET]
    calibration = session_features.loc[calibration_rows, calibration_columns]
    quality = quality_summary(raw, cleaned, cohort, labels, datasets, calibration, config["cohort"])
    csv_outputs = {
        PROCESSED / "cleaned_sessions.csv": cleaned,
        PROCESSED / "simulation_calibration_train.csv": calibration,
        REPORTS / "data_quality_summary.csv": quality,
    }
    csv_outputs.update({PROCESSED / definitions[model]["dataset"]: table for model, table in datasets.items()})
    summary_path = REPORTS / "preprocessing_summary.md"
    definitions_path = REPORTS / "model_feature_definitions.json"
    output_paths = [*csv_outputs, summary_path, definitions_path]
    if any((root / path).resolve() == raw_path for path in output_paths):
        raise ValueError("An output path resolves to the raw dataset.")

    with TemporaryDirectory(dir=root, prefix=".preprocessing-") as stage:
        stage = Path(stage).resolve()
        for relative_path in output_paths:
            (stage / relative_path).parent.mkdir(parents=True, exist_ok=True)
        for relative_path, table in csv_outputs.items():
            table.to_csv(stage / relative_path, index=False, date_format=prep.TIMESTAMP_FORMAT)
        (stage / definitions_path).write_text(json.dumps(definitions, indent=2) + "\n", encoding="utf-8")
        after = prep.sha256_file(raw_path)
        if after != before:
            raise RuntimeError("The raw dataset changed during preprocessing. Outputs were not published.")
        write_summary(stage / summary_path, config, raw_relative, (before, after), cohort, quality)
        for relative_path in output_paths:
            (root / relative_path).parent.mkdir(parents=True, exist_ok=True)
            (stage / relative_path).replace(root / relative_path)

    print(f"Raw SHA-256 unchanged: {before}")
    print(f"Original: {len(raw):,}; cleaned: {len(cleaned):,}; selected cohort: {len(cohort):,}")
    for model, table in datasets.items():
        print(f"{model}: {table['split'].value_counts(sort=False).to_dict()} ({len(table):,} rows)")
    print(f"Training calibration: {len(calibration):,} paired rows")
    return {"before": before, "after": after}


if __name__ == "__main__":
    run_preprocessing(ROOT)
