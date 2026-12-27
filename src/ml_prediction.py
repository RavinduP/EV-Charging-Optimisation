"""Load local fitted pipelines and predict from information available at issue time."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.ml_data import timestamps
from src.ml_models import nonnegative_predict, validated_features
from src.preprocessing import add_calendar_features


@dataclass(frozen=True)
class SavedModel:
    pipeline: Pipeline
    metadata: dict

    def predict_features(self, frame: pd.DataFrame) -> np.ndarray:
        features = validated_features(frame, self.metadata["input_features"], self.metadata["categorical_features"])
        return nonnegative_predict(self.pipeline, features)


def load_model(directory: Path, name: str) -> SavedModel:
    """Load a project-generated joblib pipeline, using files from a trusted directory."""
    metadata = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    pipeline = joblib.load(directory / f"{name}.joblib")
    if tuple(pipeline.feature_names_in_) != tuple(metadata["input_features"]):
        raise ValueError("Saved feature metadata disagrees with the fitted pipeline.")
    return SavedModel(pipeline, metadata)


def _guard_task(model: SavedModel, expected: str) -> None:
    if model.metadata["task"] != expected:
        raise ValueError(f"This interface requires the {expected} model.")


def _demand_timestamps(model: SavedModel, values) -> pd.Series:
    stamp = timestamps(values, "Forecast timestamps")
    window = pd.Timedelta(minutes=model.metadata["forecast_settings"]["interval_minutes"])
    if stamp.empty or not stamp.eq(stamp.dt.floor(window)).all():
        raise ValueError("Forecast timestamps must fall on the recorded demand interval grid.")
    return stamp


def predict_demand_calendar(model: SavedModel, future_timestamps) -> np.ndarray:
    """Predict pooled expected counts from future calendar timestamps alone."""
    _guard_task(model, "demand_calendar")
    frame = add_calendar_features(_demand_timestamps(model, future_timestamps))
    return model.predict_features(frame)


def predict_demand_one_step(model: SavedModel, target_timestamp, observed_counts: pd.Series) -> float:
    """Predict one interval from contiguous actual counts ending immediately before it."""
    _guard_task(model, "demand_lag")
    target = _demand_timestamps(model, [target_timestamp]).iloc[0]
    settings = model.metadata["forecast_settings"]
    window = pd.Timedelta(minutes=settings["interval_minutes"])
    required = max(*settings["lags"], *settings["rolling_windows"])
    if not isinstance(observed_counts.index, pd.DatetimeIndex) or len(observed_counts) < required:
        raise ValueError(f"Supply at least {required} observed intervals with a DatetimeIndex.")
    expected = pd.date_range(end=target - window, periods=required, freq=window)
    tail = observed_counts.iloc[-required:]
    if not (tail.index == expected).all() or not observed_counts.index.is_monotonic_increasing or not observed_counts.index.is_unique:
        raise ValueError("Observed counts must be ordered and end one interval before the target, with no gap in required history.")
    counts = tail.to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("Observed counts must be finite nonnegative integers.")
    frame = add_calendar_features(pd.Series([target]))
    for lag in settings["lags"]:
        frame[f"count_lag_{lag}"] = counts[-lag]
    for width in settings["rolling_windows"]:
        frame[f"count_rolling_mean_{width}"] = counts[-width:].mean()
    return float(model.predict_features(frame)[0])


def _predict_session(model: SavedModel, sessions: pd.DataFrame, task: str) -> np.ndarray:
    _guard_task(model, task)
    categories = model.metadata["categorical_features"]
    if not sessions.columns.is_unique or set(sessions.columns) != {"session_start", *categories}:
        raise ValueError("Session inputs require only session_start and the saved venue and charger metadata.")
    calendar = add_calendar_features(timestamps(sessions["session_start"], "Session starts"))
    return model.predict_features(pd.concat([calendar, sessions[categories]], axis=1))


def predict_delivered_energy(model: SavedModel, sessions: pd.DataFrame) -> np.ndarray:
    """Predict historically delivered kWh from recorded-start context."""
    return _predict_session(model, sessions, "energy")


def predict_elapsed_duration(model: SavedModel, sessions: pd.DataFrame) -> np.ndarray:
    """Predict elapsed recorded session minutes from recorded-start context."""
    return _predict_session(model, sessions, "duration")
