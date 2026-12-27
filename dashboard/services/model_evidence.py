"""Load the saved development, matched historical and calibration evidence."""

import numpy as np
import streamlit as st

from dashboard.services.research import ARCHIVES, MODEL_LABELS, file_signature
from dashboard.services.results import ROOT, DataError, Schema, _index, _json, read_table


ROLES = {"archived_phase5": MODEL_LABELS["original_phase9"], "refitted_control": MODEL_LABELS["refitted_control"],
         "selected": MODEL_LABELS["experimental_ml"]}
TASKS = {"demand_lag": "A1 · Demand with observed history", "demand_calendar": "A2 · Future calendar demand",
         "energy": "B · Delivered energy", "duration": "C · Elapsed session duration"}
TARGETS = {"pooled_session_count": "Pooled session starts", "delivered_energy_kwh": "Delivered energy",
           "elapsed_duration_minutes": "Elapsed session duration"}
SCORES = ("mae", "rmse", "r2", "bias")


def metrics(root=ROOT):
    path = root / ARCHIVES / "phase11c/historical_test_metrics.csv"
    return _table(path, file_signature([path]), Schema(
        ("task", "role", "candidate_id", "unit", "train_start", "train_stop",
         "historical_start", "historical_stop", "row_signature"), SCORES, ("n", "train_n")))


@st.cache_data(max_entries=32, show_spinner=False)
def _table(path, signature, schema):
    return read_table(path, schema)


@st.cache_data(max_entries=16, show_spinner=False)
def _metadata(path, signature):
    return _json(path)


def historical_task(task, root=ROOT):
    if task not in TASKS:
        raise DataError("Choose a registered historical prediction task.")
    table = metrics(root)
    rows = table.loc[table.task.eq(task) & table.role.isin(ROLES)].copy()
    if _index(rows, ["role"], "Historical model scores") != {(role,) for role in ROLES}:
        raise DataError(f"The historical archive is missing a model version for {TASKS[task]}.")
    rows = rows.set_index("role").loc[list(ROLES)].reset_index()
    paths = (root / "models", root / "models/experiments/refitted_controls", root / "models/experiments")
    metadata = {}
    for role, path in zip(ROLES, paths, strict=True):
        path = path / f"{task}.json"
        value = _metadata(path, file_signature([path]))
        needed = {"task", "target", "target_unit", "input_features", "hyperparameters"}
        fields = {"model_family", "model_id", "prediction_assumption"} if role == "archived_phase5" else {
            "algorithm", "candidate_id", "compatibility", "deployment_compatible"}
        if (not (needed | fields) <= value.keys() or value["task"] != task
                or not isinstance(value["input_features"], list) or not isinstance(value["hyperparameters"], dict)):
            raise DataError(f"Invalid model metadata for {TASKS[task]} · {ROLES[role]}.")
        row = rows.loc[rows.role.eq(role)].iloc[0]
        unit = value["target_unit"]
        if unit == "recorded session starts per interval":
            interval = value.get("forecast_settings", {}).get("interval_minutes")
            unit = f"starts / {interval} min"
        if unit == "minutes":
            unit = "min"
        if value.get("candidate_id", value.get("model_id")) != row.candidate_id or unit != row.unit:
            raise DataError(f"The saved historical scores and model metadata disagree for {ROLES[role]}.")
        metadata[role] = value
    dimensions = ["n", "historical_start", "historical_stop", "row_signature", "unit"]
    comparable = len(rows[dimensions].drop_duplicates()) == 1
    return rows, metadata, comparable


def historical_predictions(task, root=ROOT):
    path = root / ARCHIVES / "phase11c/historical_test_predictions.csv.gz"
    return _predictions(path, file_signature([path]), task)


@st.cache_data(max_entries=4, show_spinner=False)
def _predictions(path, signature, task):
    source = read_table(path, Schema(("task", "role", "candidate_id", "target_time"),
                                    ("actual", "predicted", "residual"), ("row_in_fold",)))
    rows = source.loc[source.task.eq(task) & source.role.isin(ROLES)].copy()
    _index(rows, ["role", "row_in_fold"], "Saved historical predictions")
    if rows.empty or set(rows.role) != set(ROLES) or not np.allclose(rows.actual - rows.predicted, rows.residual):
        raise DataError("The saved prediction rows or signed residuals are inconsistent.")
    return rows


def _artifact(root, phase, filename, schema):
    path = root / ARCHIVES / phase / filename
    return _table(path, file_signature([path]), schema)


def model_development(task, root=ROOT):
    ranks = _artifact(root, "phase11b", "model_rankings.csv", Schema(
        ("task", "candidate_id", "algorithm", "primary_metric", "role"),
        counts=("completed_folds", "planned_folds"), flags=("deployment_compatible",)))
    folds = _artifact(root, "phase11b", "validation_fold_metrics.csv", Schema(
        ("task", "candidate_id", "fold", "status"), counts=("training_rows", "validation_rows")))
    matches = _artifact(root, "phase11c", "original_vs_experimental.csv", Schema(
        ("task", "unit", "control_id", "candidate_id", "primary_metric"),
        ("primary_error_reduction_pct", "mae_reduction_pct", "rmse_reduction_pct"), ("n",)))
    return ranks[ranks.task.eq(task)], folds[folds.task.eq(task)], matches[matches.task.eq(task)]


def horizon_errors(root=ROOT):
    return _artifact(root, "phase11c", "forecast_horizon_metrics.csv",
                     Schema(("task", "role", "unit"), SCORES, ("lead_minutes", "n")))


def calibration(root=ROOT):
    files = {
        "population": ("calibration_population_summary.csv", Schema(("version",), counts=(
            "early_demand_rows", "late_demand_rows", "early_completed_pairs", "late_completed_pairs",
            "early_crossing_pairs", "paired_july_sessions", "late_operational_demand_rows"))),
        "coverage": ("july_interval_coverage.csv", Schema(("version", "scope", "target", "unit", "lead_minutes"),
                                                        ("coverage", "nominal_coverage", "mean_width"), ("observations", "covered"))),
        "bias": ("raw_vs_calibrated_bias.csv", Schema(("version", "scope", "target", "unit", "mode", "lead_minutes"),
                                                    ("bias", "mae", "rmse"), ("n",))),
        "correlations": ("paired_residual_correlation.csv", Schema(("version",), ("pearson", "spearman"), ("paired_sessions",))),
        "scenarios": ("forecast_scenario_metrics.csv", Schema(("version", "issue_time", "demand_level", "mode", "scenario_id"),
                                                             ("requested_energy_total_kwh",), ("generated_arrivals",))),
    }
    saved = {name: _artifact(root, "phase12a", filename, schema) for name, (filename, schema) in files.items()}
    if any(set(table.version) != set(MODEL_LABELS) for table in saved.values()):
        raise DataError("Phase 12A evidence must contain all three registered model versions.")
    return saved
