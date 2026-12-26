"""Measure point predictions and prepare July calibration residuals."""

import numpy as np
import pandas as pd


def regression_metrics(actual, predicted) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if (actual.shape != predicted.shape or actual.ndim != 1 or not np.isfinite(actual).all()
            or not np.isfinite(predicted).all()):
        raise ValueError("Evaluation requires aligned, finite one-dimensional actuals and predictions.")
    if not len(actual):
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "bias": np.nan, "r2": np.nan,
                "actual_total": 0.0, "predicted_total": 0.0}
    error = predicted - actual
    squared_error = np.sum(error ** 2)
    total_squares = np.sum((actual - actual.mean()) ** 2)
    return {"n": len(actual), "mae": np.abs(error).mean(), "rmse": np.sqrt(squared_error / len(actual)),
            "bias": error.mean(), "r2": 1 - squared_error / total_squares if total_squares > 0 else np.nan,
            "actual_total": actual.sum(), "predicted_total": predicted.sum()}


def subset_metrics(frame: pd.DataFrame, target: str, predicted, threshold: float) -> list[dict]:
    actual = frame[target].to_numpy()
    subsets = {"all": np.ones(len(actual), dtype=bool), "high_target": actual >= threshold}
    if target == "session_start_count":
        subsets.update({"zero_count": actual == 0, "positive_count": actual > 0})
    agreement = "duration_agrees_within_tolerance"
    if agreement in frame:
        subsets["duration_agreement"] = frame[agreement].to_numpy(dtype=bool)
    return [{"subset": name, **regression_metrics(actual[mask], np.asarray(predicted)[mask])}
            for name, mask in subsets.items()]


def prediction_records(data, frame, predicted, model_id, partition, *, selected, reference):
    metadata = [data.timestamp, "hour", "day_of_week"]
    if data.categories:
        metadata.extend(["source_row_id", *data.categories])
    agreement = "duration_agrees_within_tolerance"
    if agreement in frame:
        metadata.append(agreement)
    actual = frame[data.target].to_numpy()
    residual = actual - predicted
    return frame[metadata].assign(task=data.task, model_id=model_id, selected=selected, is_reference=reference,
                                  evaluation_split=partition, actual=actual, predicted=predicted,
                                  residual=residual, absolute_error=np.abs(residual))


def pair_session_residuals(energy: pd.DataFrame, duration: pd.DataFrame, boundaries: dict) -> pd.DataFrame:
    """Join July outcomes by source row and verify timestamps and venue metadata."""
    start, stop = map(pd.Timestamp, (boundaries["calibration_start"], boundaries["test_start"]))
    metadata = ["session_start", "Location", "ChargerType", "ChargerCompany", "hour", "day_of_week"]
    outcomes = ["model_id", "actual", "predicted", "residual", "absolute_error"]
    key = "source_row_id"
    for name, frame in (("energy", energy), ("duration", duration)):
        stamp = pd.to_datetime(frame["session_start"])
        if (not frame["task"].eq(name).all() or not frame["evaluation_split"].eq("calibration").all()
                or not stamp.ge(start).all() or not stamp.lt(stop).all() or frame[key].isna().any()
                or not frame[key].is_unique):
            raise ValueError(f"{name} residuals must be unique session records from the July calibration window.")
    right_metadata = [f"{name}_duration" for name in metadata]
    paired = energy[[key, *metadata, *outcomes]].merge(
        duration[[key, *metadata, *outcomes, "duration_agrees_within_tolerance"]].rename(
            columns={name: f"{name}_duration" for name in metadata}
        ), on=key, validate="one_to_one", suffixes=("_energy", "_duration"),
    )
    for left, right in zip(metadata, right_metadata, strict=True):
        if not paired[left].eq(paired[right]).all():
            raise ValueError(f"Paired energy and duration rows disagree on {left} for the same source_row_id.")
    return paired.drop(columns=right_metadata).assign(evaluation_split="calibration")
