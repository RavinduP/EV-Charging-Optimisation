"""Fit one bounded candidate and checkpoint development-fold predictions."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.final_evaluation import write_json
from src.ml_data import TASKS
from src.ml_models import ReferenceRegressor, validated_features
from src.preprocessing import COUNT_TARGET
from src.ml_experiments.candidate_models import build_estimator
from src.ml_experiments.experiment_data import row_signature, verify_inference
from src.ml_experiments.feature_engineering import calendar_features, transform_target


def prediction_values(values, *, target_treatment):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError("Predictions must be a finite one-dimensional vector.")
    if target_treatment == "log1p":
        return transform_target(array, inverse=True)
    return np.maximum(array, 0)


def hourly_training(history):
    """Fit four conservative intrahour weights from complete pre-origin intervals."""
    stamp = history["timestamp"]
    if (history.empty or len(history) % 4 or stamp.iloc[0].minute != 0 or stamp.iloc[-1].minute != 45
            or not stamp.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all()):
        raise ValueError("Hourly training requires complete chronological quarter-hour data.")
    counts = history.set_index("timestamp")[COUNT_TARGET]
    hourly = counts.resample("1h").sum().rename(COUNT_TARGET).reset_index()
    quarters = pd.DataFrame({"hour": stamp.dt.hour, "quarter": stamp.dt.minute // 15, COUNT_TARGET: history[COUNT_TARGET]})
    totals = quarters.pivot_table(index="hour", columns="quarter", values=COUNT_TARGET, aggfunc="sum", fill_value=0)
    shares = totals.div(totals.sum(axis=1).replace(0, np.nan), axis=0).fillna(.25)
    return hourly, shares


def to_quarters(timestamps, indexed_expected_hours, shares):
    """Use whole-hour forecasts and fixed weights even for partial held-out hours."""
    minutes = timestamps.dt.minute
    if not minutes.mod(15).eq(0).all() or not np.allclose(shares.sum(axis=1), 1):
        raise ValueError("Disaggregation requires aligned timestamps and mass-conserving shares.")
    weights = shares.stack().reindex(pd.MultiIndex.from_arrays([timestamps.dt.hour, minutes // 15])).fillna(.25)
    return indexed_expected_hours.reindex(timestamps.dt.floor("h")).to_numpy() * weights.to_numpy()


def _fit_hourly(candidate, history):
    hourly, shares = hourly_training(history)
    X = calendar_features(hourly.timestamp).loc[:, list(candidate.features)]
    y = hourly[COUNT_TARGET]
    if candidate.role == "reference":
        fitted = X.assign(count=y).groupby(["day_of_week", "hour"])["count"].mean()

        def estimate(features):
            key = pd.MultiIndex.from_frame(features[["day_of_week", "hour"]])
            return fitted.reindex(key).fillna(y.mean()).to_numpy()
    else:
        model = build_estimator(candidate).fit(X, y)
        estimate = model.predict
    return estimate, shares, len(hourly)


def _predict_hourly(candidate, timestamps, estimate, shares):
    hours = pd.Series(timestamps.dt.floor("h").unique()).sort_values()
    features = calendar_features(hours).loc[:, list(candidate.features)]
    expected = pd.Series(prediction_values(estimate(features), target_treatment="raw"), index=hours)
    return to_quarters(timestamps, expected, shares)


def compare_fold(candidate, train, validation, full_history, station, minimum_group_rows):
    """Fit a pipeline or statistical reference, then predict the same validation rows."""
    _, target, _ = TASKS[candidate.task]
    verify_inference(candidate, validation, train, full_history, station, minimum_group_rows)
    with threadpool_limits(limits=candidate.workers):
        before = perf_counter()
        hourly = candidate.fit_scale == "hourly"
        train_count = len(train)
        if hourly:
            fitted, shares, train_count = _fit_hourly(candidate, full_history)
        elif candidate.role == "reference":
            source = full_history if candidate.task == "demand_calendar" else train
            train_count = len(source)
            fitted = ReferenceRegressor(candidate.algorithm).fit(source.loc[:, list(candidate.features)], source[target])
        else:
            fields = list(candidate.features)
            observed = train[target]
            response = transform_target(observed) if candidate.target_treatment == "log1p" else observed
            X = validated_features(train[fields], fields, candidate.categorical)
            fitted = build_estimator(candidate).fit(X, response)
        fit_seconds = perf_counter() - before
        before = perf_counter()
        if hourly:
            predicted = _predict_hourly(candidate, validation.timestamp, fitted, shares)
        else:
            predicted = fitted.predict(validation.loc[:, list(candidate.features)])
        predicted = prediction_values(predicted, target_treatment=candidate.target_treatment)
        prediction_seconds = perf_counter() - before
    if len(predicted) != len(validation):
        raise ValueError("Predictions must align with the validation fold inventory.")
    return dict(predictions=predicted.tolist(), fit_seconds=fit_seconds, prediction_seconds=prediction_seconds,
                fit_rows=train_count, source_training_slots=len(full_history) if hourly else None)


def study_jobs(candidates, folds, *, smoke):
    """Smoke mode uses a fixed set of learned, reference and inverse-transform paths."""
    smoke_ids = {"A1-04", "A2-09", "A2-10", "B-03", "C-07"}
    active = [entry for entry in candidates if not smoke or entry.candidate_id in smoke_ids]
    return [(entry, fold) for entry in active for fold in list(folds)[:(1 if smoke else entry.fold_budget)]]


def checkpoint_path(directory, candidate, fold):
    return directory / "checkpoints" / f"{candidate.candidate_id}_{fold}.json"


def read_checkpoint(path, fingerprint, candidate, fold):
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record["fingerprint"] != fingerprint or record["candidate_id"] != candidate.candidate_id
            or record["fold"] != fold or record["task"] != candidate.task
            or record["status"] not in ("running", "success", "failed", "timed_out", "interrupted")):
        raise ValueError(f"Checkpoint does not belong to this comparison: {path.name}")
    return record


def recover_checkpoints(directory, jobs, fingerprint, *, timed_out=False):
    """Count interrupted fits once and preserve their failure disposition on resume."""
    for entry, fold in jobs:
        path = checkpoint_path(directory, entry, fold)
        record = read_checkpoint(path, fingerprint, entry, fold)
        if record is not None and record["status"] == "running":
            status = "timed_out" if timed_out else "interrupted"
            message = "The comparison reached its wall-time budget." if timed_out else "Execution stopped before the fit produced a checkpoint."
            write_json(path, dict(record, status=status, error=message))


def run_worker(directory: Path, jobs, study, config, fingerprint):
    """Use a single process so the parent can enforce the actual wall deadline."""
    started = perf_counter()
    for index, (entry, fold) in enumerate(jobs, start=1):
        path = checkpoint_path(directory, entry, fold)
        if read_checkpoint(path, fingerprint, entry, fold) is not None:
            continue
        parts = study.tables[fold, entry.task]
        train, validation = parts["train"], parts["validation"]
        full_history = study.demand.loc[study.demand.timestamp.lt(study.folds[fold].origin)]
        record = dict(fingerprint=fingerprint, candidate_id=entry.candidate_id, task=entry.task, fold=fold,
                      row_signature=row_signature(entry.task, validation), training_rows=len(train),
                      validation_rows=len(validation), status="running", error="")
        write_json(path, record)
        print(f"[{index:03}/{len(jobs):03}] {entry.candidate_id} · {entry.algorithm} · {fold} · {perf_counter()-started:.1f}s",
              flush=True)
        before = perf_counter()
        try:
            result = compare_fold(entry, train, validation, full_history, study.station_context,
                                  config["minimum_group_rows"])
            record.update(result, status="success")
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            print(f"  {record['error']}", flush=True)
        record["attempt_seconds"] = perf_counter() - before
        write_json(path, record)
