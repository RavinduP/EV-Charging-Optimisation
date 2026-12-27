"""Prepare auditable session data and prediction-time features for CM4607."""

import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


RAW_COLUMNS = (
    "UserID", "ChargerID", "ChargerCompany", "Location", "ChargerType",
    "StartDay", "StartTime", "EndDay", "EndTime", "StartDatetime", "EndDatetime",
    "Duration", "Demand",
)
CALENDAR_FEATURES = (
    "hour", "minute", "day_of_week", "month", "is_weekend",
    "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
)
SESSION_CATEGORIES = ("Location", "ChargerType", "ChargerCompany")
COUNT_TARGET = "session_start_count"
ENERGY_TARGET = "delivered_energy_kwh"
DURATION_TARGET = "elapsed_duration_minutes"
AGREEMENT_FLAG = "duration_agrees_within_tolerance"
SPLITS = ("train", "validation", "test")
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
QUALITY_FLAGS = (
    "invalid_start_timestamp", "invalid_end_timestamp", "negative_elapsed_duration",
    "zero_elapsed_duration", "nonpositive_elapsed_duration", "invalid_reported_duration",
    "nonpositive_reported_duration", "duration_disagreement", AGREEMENT_FLAG,
    "long_elapsed_session", "elapsed_over_24h", "invalid_delivered_energy", "low_delivered_energy",
    "high_delivered_energy",
)


def sha256_file(path: Path) -> str:
    """Hash the original bytes using a read-only file handle."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_raw_sessions(path: Path) -> pd.DataFrame:
    """Validate the CSV layout and retain field text for exact comparisons."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != list(RAW_COLUMNS):
            raise ValueError("The CSV header does not match the expected 13 columns.")
        rows = []
        for row in reader:
            if len(row) != len(RAW_COLUMNS):
                raise ValueError(f"Unexpected field count at CSV line {reader.line_num}.")
            rows.append(row)
    if not rows:
        raise ValueError("The raw CSV contains no session records.")
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def clean_sessions(raw: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """Remove exact copies, derive interval outcomes and flag suspect records."""
    # The ID is the one-based data-record position before any sorting or filtering.
    sessions = raw.assign(source_row_id=np.arange(1, len(raw) + 1))
    sessions = sessions.drop_duplicates(subset=list(RAW_COLUMNS), keep="first").drop(columns="UserID").copy()
    for event in ("Start", "End"):
        text = sessions[f"{event}Day"] + " " + sessions[f"{event}Time"]
        sessions[f"session_{event.lower()}"] = pd.to_datetime(text, format=TIMESTAMP_FORMAT, errors="coerce")
    sessions["invalid_start_timestamp"] = sessions["session_start"].isna()
    sessions["invalid_end_timestamp"] = sessions["session_end"].isna()
    elapsed = (sessions["session_end"] - sessions["session_start"]).dt.total_seconds() / 60
    sessions[DURATION_TARGET] = elapsed
    sessions["negative_elapsed_duration"] = elapsed.lt(0)
    sessions["zero_elapsed_duration"] = elapsed.eq(0)
    sessions["nonpositive_elapsed_duration"] = elapsed.le(0)

    reported = pd.to_numeric(sessions.pop("Duration"), errors="coerce")
    energy = pd.to_numeric(sessions.pop("Demand"), errors="coerce")
    sessions["invalid_reported_duration"] = ~np.isfinite(reported)
    sessions["nonpositive_reported_duration"] = np.isfinite(reported) & reported.le(0)
    sessions["reported_duration_minutes"] = reported.where(np.isfinite(reported))
    difference = sessions["reported_duration_minutes"].sub(elapsed).abs()
    sessions["duration_difference_minutes"] = difference
    tolerance = thresholds["duration_agreement_minutes"]
    sessions["duration_disagreement"] = difference.gt(tolerance)
    sessions[AGREEMENT_FLAG] = elapsed.gt(0) & reported.gt(0) & difference.le(tolerance)
    sessions["long_elapsed_session"] = elapsed.gt(thresholds["long_session_minutes"])
    sessions["elapsed_over_24h"] = elapsed.gt(24 * 60)

    sessions[ENERGY_TARGET] = energy.where(np.isfinite(energy))
    sessions["invalid_delivered_energy"] = ~np.isfinite(energy) | energy.lt(0)
    sessions["low_delivered_energy"] = energy.between(0, thresholds["low_energy_kwh"])
    sessions["high_delivered_energy"] = np.isfinite(energy) & energy.gt(thresholds["high_energy_kwh"])
    for column in ("ChargerType", "ChargerCompany"):
        sessions[column] = pd.to_numeric(sessions[column], errors="coerce").astype("Int64")
    return sessions.sort_values("session_start", kind="stable", ignore_index=True)


def select_cohort(sessions: pd.DataFrame, cohort: dict) -> pd.DataFrame:
    """Select the configured venues and speed class without changing the scope."""
    eligible = sessions["Location"].isin(cohort["locations"]) & sessions["ChargerType"].eq(cohort["charger_type"])
    return sessions.loc[eligible].copy()


def add_calendar_features(timestamps: pd.Series) -> pd.DataFrame:
    """Describe recorded wall-clock timing without fitting any transformations."""
    features = pd.DataFrame(index=timestamps.index)
    features["hour"] = timestamps.dt.hour
    features["minute"] = timestamps.dt.minute
    features["day_of_week"] = timestamps.dt.day_of_week
    features["month"] = timestamps.dt.month
    features["is_weekend"] = features["day_of_week"].ge(5).astype(int)
    hour_angle = 2 * np.pi * (features["hour"] + features["minute"] / 60) / 24
    weekday_angle = 2 * np.pi * features["day_of_week"] / 7
    features["hour_sin"] = np.sin(hour_angle)
    features["hour_cos"] = np.cos(hour_angle)
    features["day_of_week_sin"] = np.sin(weekday_angle)
    features["day_of_week_cos"] = np.cos(weekday_angle)
    return features


def split_timestamps(boundaries: dict) -> list:
    """Return the ordered edges shared by both chronological splits."""
    edges = [pd.Timestamp(boundaries[key]) for key in ("train_start", "validation_start", "test_start", "test_stop")]
    if any(edge.tz is not None for edge in edges) or any(left >= right for left, right in zip(edges, edges[1:])):
        raise ValueError("Split boundaries must be ascending wall-clock timestamps.")
    return edges


def assign_splits(timestamps: pd.Series, boundaries: dict) -> pd.Series:
    """Assign a partition by prediction time, with inclusive starts and exclusive ends."""
    return pd.cut(timestamps, bins=split_timestamps(boundaries), labels=SPLITS, right=False)


def assess_session_labels(cohort: pd.DataFrame, boundaries: dict, test_cutoff: str) -> pd.DataFrame:
    """Check endpoint validity and whether the outcome was observable by each cutoff."""
    _, validation_start, test_start, test_stop = split_timestamps(boundaries)
    test_end = pd.Timestamp(test_cutoff)
    if test_end.tz is not None or test_end < test_stop:
        raise ValueError("The test label cutoff must be at or after the test start-window stop.")
    audit = pd.DataFrame(index=cohort.index)
    audit["split"] = assign_splits(cohort["session_start"], boundaries)
    cutoff = audit["split"].map(dict(zip(SPLITS, (validation_start, test_start, test_end))))
    cutoff = pd.to_datetime(cutoff.astype("object"))
    audit["positive_interval"] = cohort[DURATION_TARGET].gt(0)
    audit["ends_before_cutoff"] = cohort["session_end"].lt(cutoff)
    audit["duration_eligible"] = audit["split"].notna() & audit["positive_interval"] & audit["ends_before_cutoff"]
    audit["energy_eligible"] = audit["duration_eligible"] & ~cohort["invalid_delivered_energy"]
    return audit


def forecast_feature_names(settings: dict) -> list[str]:
    return [f"count_lag_{lag}" for lag in settings["lags"]] + [
        f"count_rolling_mean_{window}" for window in settings["rolling_windows"]
    ]


def build_demand_dataset(cohort: pd.DataFrame, boundaries: dict, settings: dict) -> pd.DataFrame:
    """Build complete target bins and derive features from earlier bins only."""
    edges = split_timestamps(boundaries)
    start, stop = edges[0], edges[-1]
    interval = f"{settings['interval_minutes']}min"
    if settings["interval_minutes"] <= 0 or any(value <= 0 for value in settings["lags"] + settings["rolling_windows"]):
        raise ValueError("Forecast intervals, lags and rolling windows must be positive.")
    if any(edge.floor(interval) != edge for edge in edges):
        raise ValueError("All split boundaries must align with forecast intervals.")
    timestamps = pd.date_range(start, stop, freq=interval, inclusive="left")
    observed_bins = cohort["session_start"].dt.floor(interval).value_counts()
    demand = pd.DataFrame({"timestamp": timestamps, COUNT_TARGET: observed_bins.reindex(timestamps, fill_value=0).to_numpy()})
    demand = pd.concat([demand, add_calendar_features(demand["timestamp"])], axis=1)
    for lag in settings["lags"]:
        demand[f"count_lag_{lag}"] = demand[COUNT_TARGET].shift(lag).astype("Int64")
    completed_counts = demand[COUNT_TARGET].shift(1)
    for window in settings["rolling_windows"]:
        demand[f"count_rolling_mean_{window}"] = completed_counts.rolling(window).mean()
    demand["has_sufficient_history"] = demand[forecast_feature_names(settings)].notna().all(axis=1)
    demand["split"] = assign_splits(demand["timestamp"], boundaries)
    return demand


def model_feature_definitions(settings: dict) -> dict:
    """Declare explicit column allowlists for use by later training code."""
    session_features = list(CALENDAR_FEATURES + SESSION_CATEGORIES)
    session_metadata = ["source_row_id", "session_start", "split"]
    return {
        "model_a": {
            "dataset": "demand_forecasting.csv",
            "input_features": list(CALENDAR_FEATURES) + forecast_feature_names(settings),
            "categorical_features": [],
            "target": COUNT_TARGET,
            "target_unit": "recorded session starts per interval",
            "metadata_columns": ["timestamp", "split", "has_sufficient_history"],
            "prediction_time": "At the beginning of the target interval, assuming starts are observable immediately.",
        },
        "model_b": {
            "dataset": "energy_prediction.csv",
            "input_features": session_features.copy(),
            "categorical_features": list(SESSION_CATEGORIES),
            "target": ENERGY_TARGET,
            "target_unit": "kWh",
            "metadata_columns": session_metadata.copy(),
            "prediction_time": "At recorded session start, when the selected charger metadata is already known.",
        },
        "model_c": {
            "dataset": "duration_prediction.csv",
            "input_features": session_features.copy(),
            "categorical_features": list(SESSION_CATEGORIES),
            "target": DURATION_TARGET,
            "target_unit": "minutes",
            "metadata_columns": session_metadata + [AGREEMENT_FLAG],
            "prediction_time": "At recorded session start, when the selected charger metadata is already known.",
        },
    }


def project_model_columns(table: pd.DataFrame, definition: dict) -> pd.DataFrame:
    """Expose only documented metadata, predictors and the model's own target."""
    columns = definition["metadata_columns"] + definition["input_features"] + [definition["target"]]
    if len(columns) != len(set(columns)):
        raise ValueError("Metadata, predictors and target must be disjoint.")
    return table.loc[:, columns].copy()


def build_session_features(cohort: pd.DataFrame, label_audit: pd.DataFrame) -> pd.DataFrame:
    """Add prediction-time calendar features and the chronological split label."""
    features = add_calendar_features(cohort["session_start"])
    return pd.concat([cohort, features, label_audit[["split"]]], axis=1)
