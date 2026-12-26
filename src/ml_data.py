"""Validate the existing feature exports and prepare chronological evaluation rows."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import CALENDAR_FEATURES, SESSION_CATEGORIES, add_calendar_features, forecast_feature_names


PARTITIONS = ("train", "selection", "calibration", "test")
ORIGINAL_PARTITIONS = {"train": "train", "selection": "validation", "calibration": "validation", "test": "test"}
TASKS = {
    "demand_lag": ("model_a", "session_start_count", "timestamp"),
    "demand_calendar": ("model_a", "session_start_count", "timestamp"),
    "energy": ("model_b", "delivered_energy_kwh", "session_start"),
    "duration": ("model_c", "elapsed_duration_minutes", "session_start"),
}


@dataclass(frozen=True)
class TaskData:
    task: str
    dataset: str
    target: str
    unit: str
    timestamp: str
    features: tuple[str, ...]
    categories: tuple[str, ...]
    partitions: dict[str, pd.DataFrame]
    counts: list[dict]


def timestamps(values, label: str) -> pd.Series:
    """Read wall-clock timestamps without converting their recorded time zone."""
    series = pd.to_datetime(pd.Series(values), errors="raise")
    if series.isna().any() or series.dt.tz is not None:
        raise ValueError(f"{label} must have valid timezone-naive timestamps.")
    return series


def validate_feature_manifest(definition: dict, model_key: str, forecast: dict) -> None:
    """Check the manifest against the prediction-time fields audited in Phase 2."""
    features = definition["input_features"]
    categories = definition["categorical_features"]
    target = definition["target"]
    metadata = definition["metadata_columns"]
    extra = forecast_feature_names(forecast) if model_key == "model_a" else list(SESSION_CATEGORIES)
    expected_categories = set() if model_key == "model_a" else set(SESSION_CATEGORIES)
    if (set(features) != set(CALENDAR_FEATURES).union(extra) or len(set(features)) != len(features)
            or set(categories) != expected_categories or len(set(categories)) != len(categories)
            or len(set([*features, target, *metadata])) != len(features) + len(metadata) + 1):
        raise ValueError(f"{model_key} contains unexpected, overlapping or repeated feature, target or metadata fields.")


def historical_count_features(history: pd.Series, forecast: dict) -> pd.DataFrame:
    """Build lag and rolling columns from observations strictly before each row."""
    earlier = history.shift(1)
    columns = {f"count_lag_{lag}": history.shift(lag) for lag in forecast["lags"]}
    columns.update({f"count_rolling_mean_{window}": earlier.rolling(window).mean()
                    for window in forecast["rolling_windows"]})
    return pd.DataFrame(columns, index=history.index)


def validate_demand_history(frame: pd.DataFrame, target: str, forecast: dict) -> None:
    """Audit every stored lag and warm-up flag against the original series."""
    gap = pd.Timedelta(minutes=forecast["interval_minutes"])
    stamp = frame["timestamp"]
    values = frame[target].to_numpy(dtype=float)
    if not stamp.diff().iloc[1:].eq(gap).all() or not stamp.eq(stamp.dt.floor(gap)).all():
        raise ValueError("Demand timestamps must form a unique continuous interval grid.")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Observed demand counts must be integers.")
    expected = historical_count_features(frame[target], forecast)
    actual = frame[expected.columns].to_numpy(dtype=float)
    if not np.allclose(actual, expected.to_numpy(), rtol=1e-12, atol=1e-12, equal_nan=True):
        raise ValueError("Stored lag or rolling values disagree with strictly prior observed counts.")
    if not frame["has_sufficient_history"].eq(expected.notna().all(axis=1)).all():
        raise ValueError("Stored demand history flags disagree with the available lags.")


def partition_rows(frame, timestamp, boundaries, *, require_history=False, label_end=None):
    """Check original split labels and drop rows whose labels arrive after a cutoff."""
    windows = [pd.Timestamp(boundaries[key]) for key in (
        "train_start", "selection_start", "calibration_start", "test_start", "test_stop",
    )]
    test_cutoff = pd.Timestamp(boundaries["test_label_cutoff"])
    if not all(left < right for left, right in zip(windows, windows[1:])) or test_cutoff < windows[-1]:
        raise ValueError("ML boundaries must be ordered and test follow-up must cover the test window.")
    time = frame[timestamp]
    in_scope = time.ge(windows[0]) & time.lt(windows[-1])
    if not in_scope.all() or not time.is_monotonic_increasing:
        raise ValueError("Prediction timestamps must be chronological and inside the configured date range.")
    if label_end is not None and (not label_end.index.equals(frame.index) or
                                  label_end.isna().any() or not label_end.gt(time).all()):
        raise ValueError("Session outcomes must match valid ends after their recorded starts.")
    result, counts = {}, []
    for partition, left, right in zip(PARTITIONS, windows[:-1], windows[1:], strict=True):
        original = frame.loc[time.ge(left) & time.lt(right)]
        if not original["split"].eq(ORIGINAL_PARTITIONS[partition]).all():
            raise ValueError(f"Original split labels disagree with the {partition} time range.")
        cutoff = test_cutoff if partition == "test" else right
        available = original if label_end is None else original.loc[label_end.loc[original.index].lt(cutoff)]
        eligible = available.loc[available["has_sufficient_history"]] if require_history else available
        result[partition] = eligible.copy()
        counts.append({"partition": partition, "start_inclusive": left, "stop_exclusive": right,
                       "label_cutoff_exclusive": cutoff if label_end is not None else None,
                       "input_rows": len(original), "late_label_excluded": len(original) - len(available),
                       "history_excluded": len(available) - len(eligible), "eligible_rows": len(eligible)})
    return result, counts


def _verified_session_ends(frame, target, audit):
    if frame["source_row_id"].isna().any() or not frame["source_row_id"].is_unique:
        raise ValueError("Session model source_row_id must be unique and nonmissing.")
    joined = audit.reindex(frame["source_row_id"])
    joined.index = frame.index
    if (not joined["session_start"].eq(frame["session_start"]).all() or
            not np.allclose(joined[target], frame[target], rtol=1e-12, atol=1e-12)):
        raise ValueError(f"The session audit does not match source rows for {target}.")
    agreement = "duration_agrees_within_tolerance"
    if agreement in frame and not joined[agreement].eq(frame[agreement]).all():
        raise ValueError("The duration agreement flags differ from the session audit.")
    return joined["session_end"]


def load_task_data(root: Path, config: dict, forecast: dict) -> dict[str, TaskData]:
    manifest = json.loads((root / "reports/model_feature_definitions.json").read_text(encoding="utf-8"))
    source = root / "data/processed"
    audit = pd.read_csv(source / "cleaned_sessions.csv", usecols=["source_row_id", "session_start", "session_end",
                        "delivered_energy_kwh", "elapsed_duration_minutes", "duration_agrees_within_tolerance"])
    audit["session_start"] = pd.to_datetime(audit["session_start"], errors="raise")
    audit["session_end"] = pd.to_datetime(audit["session_end"], errors="raise")
    audit = audit.set_index("source_row_id")
    if not audit.index.is_unique or audit.index.hasnans:
        raise ValueError("The session audit must have unique and nonmissing source row IDs.")
    frames, tasks = {}, {}
    for task, (model_key, target, time_column) in TASKS.items():
        definition = manifest[model_key]
        validate_feature_manifest(definition, model_key, forecast)
        if definition["target"] != target:
            raise ValueError(f"{model_key} has the wrong prediction target.")
        dataset = definition["dataset"]
        if model_key not in frames:
            frame = pd.read_csv(source / dataset, low_memory=False)
            required = {*definition["input_features"], *definition["metadata_columns"], target}
            if set(frame.columns) != required:
                raise ValueError(f"The schema of {dataset} differs from the manifest.")
            frame[time_column] = timestamps(frame[time_column], time_column)
            if not np.isfinite(frame[target].to_numpy(dtype=float)).all() or frame[target].lt(0).any():
                raise ValueError(f"{target} must be finite and nonnegative.")
            check_calendar = add_calendar_features(frame[time_column])
            if not np.allclose(frame[list(CALENDAR_FEATURES)], check_calendar[list(CALENDAR_FEATURES)], rtol=1e-12, atol=1e-12):
                raise ValueError(f"Calendar features do not match the timestamps in {dataset}.")
            if model_key == "model_a":
                validate_demand_history(frame, target, forecast)
                edges = config["boundaries"]
                if (frame[time_column].iloc[0] != pd.Timestamp(edges["train_start"]) or frame[time_column].iloc[-1]
                        != pd.Timestamp(edges["test_stop"]) - pd.Timedelta(minutes=forecast["interval_minutes"])):
                    raise ValueError("The demand export does not span the complete training and evaluation window.")
                label_end = None
            else:
                label_end = _verified_session_ends(frame, target, audit)
            frames[model_key] = frame, label_end
        frame, label_end = frames[model_key]
        features = tuple(column for column in definition["input_features"]
                         if task != "demand_calendar" or column in CALENDAR_FEATURES)
        partitions, counts = partition_rows(frame, time_column, config["boundaries"],
                                            require_history=task == "demand_lag", label_end=label_end)
        if any(rows.empty for rows in partitions.values()):
            raise ValueError(f"{task} has an empty eligible partition.")
        tasks[task] = TaskData(task, dataset, target, definition["target_unit"], time_column, features,
                               tuple(definition["categorical_features"]), partitions, counts)
    return tasks
