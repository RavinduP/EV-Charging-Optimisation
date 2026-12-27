"""Evaluate the frozen package on matched, previously inspected historical rows."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd

from src.ml_data import TASKS
from src.ml_prediction import load_model
from src.preprocessing import SESSION_CATEGORIES
from src.ml_experiments.experiment_data import row_signature
from src.ml_experiments.experiment_evaluation import fold_diagnostics, improvement
from src.ml_experiments.prediction_adapter import (
    UNITS, predict_calendar_demand, predict_delivered_energy, predict_elapsed_duration,
)
from src.ml_experiments.refit_data import prepare_historical
from src.ml_experiments.refit_training import verified_bundle


def _experimental_predictions(task, model, rows):
    if task == "demand_calendar":
        return predict_calendar_demand(model, rows.timestamp)
    if task in ("energy", "duration"):
        predict = predict_delivered_energy if task == "energy" else predict_elapsed_duration
        return predict(model, rows.loc[:, ["session_start", *SESSION_CATEGORIES]])
    # Equivalent to requesting one-step predictions at every issue after updating with
    # observed past starts. The batched history builder shifts before any aggregate.
    return model.predict_features(rows.loc[:, model.metadata["input_features"]])


def _compare(metrics, ranges, candidates):
    rows = []
    for task in TASKS:
        part = metrics.loc[metrics.task.eq(task)].set_index("role")
        comparator, candidate = (part.loc[role] for role in ("refitted_control", "selected"))
        metric = candidates[task]["selected"].primary_metric
        if comparator.row_signature != candidate.row_signature or comparator.n != candidate.n:
            raise ValueError("A historical comparison attempted to score different test rows.")
        row = dict(task=task, unit=UNITS[task], n=candidate.n, row_signature=candidate.row_signature,
                   control_id=comparator.candidate_id, candidate_id=candidate.candidate_id, primary_metric=metric,
                   primary_error_reduction_pct=improvement(comparator[metric], candidate[metric]))
        for key in ("mae", "rmse", "r2", "bias", "median_absolute_error"):
            row.update({f"control_{key}": comparator[key], f"candidate_{key}": candidate[key],
                        f"candidate_minus_control_{key}": candidate[key] - comparator[key]})
        for key in ("mae", "rmse"):
            row[f"{key}_reduction_pct"] = improvement(comparator[key], candidate[key])
        if task in ("energy", "duration"):
            tails = ranges.loc[ranges.task.eq(task) & ranges.subset.eq("upper_tail")].set_index("role")
            row["upper_tail_n"] = tails.loc["selected", "n"]
            for role in ("selected", "refitted_control"):
                row[f"{role}_upper_tail_mae"] = tails.loc[role, "mae"]
                row[f"{role}_upper_tail_bias"] = tails.loc[role, "bias"]
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_historical(root, model_path, selection_hash, receipt, candidates, development, original, data, config, references):
    """Verify the complete frozen bundle, then open exploratory historical outcomes."""
    models = verified_bundle(model_path, selection_hash, receipt)
    historical = prepare_historical(root, original, data, config)
    archive_counts = pd.read_csv(root / "outputs/results/ml/partition_counts.csv")
    archived_metrics = pd.read_csv(root / "outputs/results/ml/test_metrics.csv")
    archive_n = archive_counts.loc[archive_counts.partition.eq("test")].set_index("task")["eligible_rows"]
    for task, expected in archive_n.items():
        excluded = historical.counts[task]["excluded_from_valid_window"] if task == "demand_calendar" else 0
        if len(historical.rows[task]) + excluded != expected:
            raise ValueError(f"Common test rows for {task} differ from original eligibility and forecast edges.")
    metrics, predictions, demand, ranges, horizons = [], [], [], [], []
    for task in TASKS:
        print(f"Scoring {task} on {len(historical.rows[task]):,} common historical rows", flush=True)
        training, actual = development.rows[task], historical.rows[task]
        signature = row_signature(task, actual)
        archived = load_model(root / "models", task)
        archived_id = archived.metadata["model_id"]
        source = archived_metrics.loc[archived_metrics.task.eq(task) & archived_metrics.model_id.eq(archived_id)
                                      & archived_metrics.subset.eq("all") & archived_metrics.partition.eq("test")]
        if len(source) != 1:
            raise ValueError(f"Expected one saved Phase 5 overall score for {task}.")
        archive_fit = source.fit_seconds.iloc[0]
        archive_train = next(row["eligible_rows"] for row in archived.metadata["partition_counts"] if row["partition"] == "train")
        archive_scope = "15-minute bins" if task.startswith("demand_") else "sessions"
        original_control = candidates[task]["refitted_control"]
        archived_design = replace(original_control, candidate_id=archived_id)
        reference, reference_predict, ref_n, ref_seconds = references[task]
        definitions = [
            ("archived_phase5", archived_design, archive_train, archive_scope, archive_fit,
             lambda: archived.predict_features(actual.loc[:, archived.metadata["input_features"]])),
        ]
        for role in ("refitted_control", "selected"):
            model = models[task, role]
            definitions.append((role, candidates[task][role], model.metadata["training_rows"], archive_scope,
                                model.metadata["fit_seconds"], lambda model=model: _experimental_predictions(task, model, actual)))
        definitions.append(("statistical_reference", reference, ref_n,
                            "hours" if reference.fit_scale == "hourly" else archive_scope, ref_seconds,
                            lambda: reference_predict(actual)))
        for role, design, train_n, train_unit, fit_seconds, predict in definitions:
            started = perf_counter()
            values = np.asarray(predict(), dtype=float)
            predicted_seconds = perf_counter() - started
            if values.shape != (len(actual),) or (values < 0).any() or not np.isfinite(values).all():
                raise ValueError(f"Invalid historical predictions for {task} {role}.")
            frame, scores, groups, leads = fold_diagnostics(design, "historical_test", training, actual, values,
                                                            config["high_target_quantile"])
            if task in ("energy", "duration"):
                frame["session_record_id"] = actual["source_row_id"].to_numpy()
            model_version = ("phase5-original" if role == "archived_phase5" else
                             "phase11c-training-reference" if role == "statistical_reference" else model_path.name)
            if role in ("selected", "refitted_control"):
                model_version = models[task, role].metadata["model_version"]
            frame["role"] = role
            frame["model_version"] = model_version
            predictions.append(frame)
            common = dict(role=role, unit=UNITS[task], model_version=model_version)
            (demand if task.startswith("demand_") else ranges).extend(dict(row, **common) for row in groups)
            horizons.extend(dict(row, **common) for row in leads)
            metrics.append(dict(task=task, candidate_id=design.candidate_id, **common, train_n=train_n,
                                training_unit=train_unit, fit_seconds=fit_seconds, prediction_seconds=predicted_seconds,
                                train_start=original["boundaries"]["train_start"],
                                train_stop=original["boundaries"]["selection_start" if role == "archived_phase5" else "calibration_start"],
                                historical_start=original["boundaries"]["test_start"],
                                historical_stop=original["boundaries"]["test_stop"],
                                fit_time_source="archived Phase 5 timing" if role == "archived_phase5" else "Phase 11C measured",
                                row_signature=signature, **scores))
    scores = pd.DataFrame(metrics)
    if not scores.groupby("task").row_signature.nunique().eq(1).all():
        raise ValueError("Historical score populations must match within each task.")
    predictions = pd.concat(predictions, ignore_index=True)
    predictions["session_record_id"] = predictions["session_record_id"].astype("Int64")
    ranges = pd.DataFrame(ranges)
    return {
        "historical_test_metrics": scores,
        "original_vs_experimental": _compare(scores, ranges, candidates),
        "target_range_errors": ranges,
        "demand_bias_comparison": pd.DataFrame(demand),
        "forecast_horizon_metrics": pd.DataFrame(horizons),
        "runtime_summary": scores[["task", "role", "candidate_id", "fit_seconds", "fit_time_source", "prediction_seconds",
                                   "train_n", "training_unit", "n"]],
        "historical_test_predictions": predictions,
    }
