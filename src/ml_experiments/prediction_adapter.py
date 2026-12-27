"""Versioned, isolated inference with the original physical prediction units."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from src.ml_data import TASKS, timestamps
from src.ml_prediction import SavedModel
from src.preprocessing import SESSION_CATEGORIES
from src.ml_experiments.experiment_integrity import hash_file
from src.ml_experiments.feature_engineering import calendar_features, observed_history, session_context
from src.ml_experiments.feature_registry import CATEGORIES
from src.ml_experiments.refit_selection import MODEL_VERSION, read_json, verify_selection


UNITS = {"demand_lag": "starts / 15 min", "demand_calendar": "starts / 15 min", "energy": "kWh", "duration": "min"}


def model_directory(directory, role):
    if role == "selected":
        return directory
    if role == "refitted_control":
        return directory / "refitted_controls"
    raise ValueError("Choose the selected experimental or matched control pipeline.")


def load_experimental_model(directory: Path, task, *, role="selected"):
    """Load a trusted project-generated pipeline and check its sealed schema."""
    if task not in TASKS:
        raise ValueError("Unsupported experimental prediction task.")
    folder = model_directory(directory, role)
    metadata = read_json(folder / f"{task}.json")
    manifest_path = directory / "selected_models.json"
    manifest = verify_selection(manifest_path, metadata["selection_file_sha256"])
    candidate = manifest["tasks"][task][role]
    settings = metadata["forecast_settings"]
    _, target, _ = TASKS[task]
    if (metadata["model_version"] != MODEL_VERSION or metadata["role"] != role or metadata["task"] != task
            or metadata["candidate_id"] != candidate["candidate_id"] or metadata["input_features"] != candidate["features"]
            or metadata["target"] != target or metadata["target_unit"] != UNITS[task]
            or metadata["target_treatment"] != candidate["target_treatment"]
            or metadata["dataset_fingerprint"] != manifest["dataset_fingerprint"]
            or metadata["config_fingerprint"] != manifest["config_fingerprint"]
            or metadata["selection_fingerprint"] != manifest["selection_fingerprint"]
            or metadata["hyperparameters"] != candidate["parameters"]
            or metadata["training_fingerprint"] != manifest["population_fingerprints"][task]
            or metadata["training_population"] != manifest["training_populations"][task]
            or metadata["station_context"] != manifest["station_context"]
            or settings["interval_minutes"] != 15 or settings["horizon_minutes"] != 120
            or settings["history_start"] != manifest["bounds"]["train_start"]
            or metadata["categorical_features"] != [field for field in candidate["features"] if field in CATEGORIES]):
        raise ValueError("Experimental model metadata disagrees with its sealed contract.")
    binary = folder / f"{task}.joblib"
    if hash_file(binary) != metadata["pipeline_sha256"]:
        raise ValueError("Experimental pipeline differs from its saved metadata.")
    pipeline = joblib.load(binary)
    transformed = isinstance(pipeline, TransformedTargetRegressor)
    if (tuple(pipeline.feature_names_in_) != tuple(metadata["input_features"])
            or transformed != (metadata["target_treatment"] == "log1p")
            or (transformed and (pipeline.func is not np.log1p or pipeline.inverse_func is not np.expm1))):
        raise ValueError("Unexpected fitted schema or target transformation.")
    return SavedModel(pipeline, metadata)


def _require_task(model, task):
    if model.metadata["task"] != task or model.metadata["model_version"] != MODEL_VERSION:
        raise ValueError(f"This prediction interface requires the {task} {MODEL_VERSION} model.")


def _grid_clock(values, minutes):
    clock = timestamps(values, "Experimental forecast timestamps")
    if clock.empty or not clock.eq(clock.dt.floor(pd.Timedelta(minutes=minutes))).all():
        raise ValueError("Demand prediction timestamps must align to the interval grid.")
    return clock


def predict_calendar_demand(model, future_timestamps):
    """Predict expected pooled starts from A2 calendar information alone."""
    _require_task(model, "demand_calendar")
    step = model.metadata["forecast_settings"]["interval_minutes"]
    clock = _grid_clock(future_timestamps, step)
    return model.predict_features(calendar_features(clock).loc[:, model.metadata["input_features"]])


def forecast_calendar_demand(model, issue_time):
    """Return the eight strictly future targets, preserving their issue and lead."""
    _require_task(model, "demand_calendar")
    step = model.metadata["forecast_settings"]["interval_minutes"]
    horizon = model.metadata["forecast_settings"]["horizon_minutes"]
    issue = _grid_clock([issue_time], step).iloc[0]
    leads = np.arange(step, horizon + step, step)
    targets = issue + pd.to_timedelta(leads, unit="min")
    return pd.DataFrame({"issue_time": issue, "target_time": targets, "lead_minutes": leads,
                         "expected_starts": predict_calendar_demand(model, targets)})


def predict_observed_demand(model, issue_time, observed_counts):
    """Score A1 at one issue using contiguous pooled observations from its EWM origin."""
    _require_task(model, "demand_lag")
    settings = model.metadata["forecast_settings"]
    step = settings["interval_minutes"]
    issue = _grid_clock([issue_time], step).iloc[0]
    expected = pd.date_range(settings["history_start"], issue, freq=f"{step}min", inclusive="left")
    required = max(*settings["lags"], *settings["rolling_windows"], *settings["history_windows"], settings["ewm_span"])
    if not observed_counts.index.equals(expected) or len(expected) < required:
        raise ValueError("A1 needs uninterrupted observations from its EWM origin through the last completed bin.")
    clock = pd.Series(expected.append(pd.DatetimeIndex([issue])))
    values = pd.Series(np.r_[observed_counts.to_numpy(dtype=float), 0])
    history = observed_history(clock, values, settings, settings["history_windows"], settings["ewm_span"])
    features = calendar_features(clock.iloc[-1:]).join(history.iloc[-1:])
    return float(model.predict_features(features.loc[:, model.metadata["input_features"]])[0])


def _predict_session(model, input_rows, task):
    _require_task(model, task)
    if not input_rows.columns.is_unique or set(input_rows) != {"session_start", *SESSION_CATEGORIES} or input_rows.empty:
        raise ValueError("Supply recorded-start timestamps and the known venue, charger class and operator fields.")
    rows = input_rows.copy()
    rows["session_start"] = timestamps(rows["session_start"], "Session starts")
    features = session_context(rows).loc[:, model.metadata["input_features"]]
    return model.predict_features(features)


def predict_delivered_energy(model, input_rows):
    """Return delivered energy in kWh. The persisted estimator owns inverse transformation."""
    return _predict_session(model, input_rows, "energy")


def predict_elapsed_duration(model, input_rows):
    """Return recorded elapsed time in minutes using the persisted inverse transformation."""
    return _predict_session(model, input_rows, "duration")
