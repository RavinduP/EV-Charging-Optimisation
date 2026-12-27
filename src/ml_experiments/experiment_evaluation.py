"""Score matched development predictions and rank complete four-fold candidates."""

import numpy as np
import pandas as pd

from src.ml_data import TASKS
from src.ml_evaluation import regression_metrics
from src.ml_experiments.candidate_models import CONTROLS
from src.ml_experiments.experiment_training import checkpoint_path, read_checkpoint
from src.ml_experiments.experiment_data import row_signature


POINT_FIELDS = ("n", "mae", "rmse", "r2", "bias", "median_absolute_error", "actual_total", "predicted_total",
                "residual_p05", "residual_median", "residual_p95")
GROUP_FIELDS = ("task", "candidate_id", "fold")
SUMMARY_METRICS = ("mae", "rmse", "r2", "bias", "median_absolute_error", "daily_mae", "aggregate_relative_bias_pct",
                   "fit_seconds", "prediction_seconds")


def measures(actual, predicted):
    scores = regression_metrics(actual, predicted)
    residual = np.asarray(actual) - np.asarray(predicted)
    interval = np.quantile(residual, [.05, .5, .95]).tolist() if len(residual) else [np.nan] * 3
    return dict(**scores, median_absolute_error=np.median(np.abs(residual)) if len(residual) else np.nan,
        **dict(zip(("residual_p05", "residual_median", "residual_p95"), interval, strict=True)))


def improvement(reference, alternative):
    """Positive percentage means lower error on exactly the same rows."""
    return (reference - alternative) / reference * 100 if reference > 0 else np.nan


def fold_diagnostics(candidate, fold, train, validation, predicted, high_quantile):
    _, target, time = TASKS[candidate.task]
    actual = validation[target]
    key = dict(task=candidate.task, candidate_id=candidate.candidate_id, fold=fold)
    metadata = [time, "issue_time", "lead_minutes"] if candidate.task.startswith("demand_") else [time]
    rows = validation[metadata].rename(columns={time: "target_time"}).assign(
        row_in_fold=np.arange(len(validation)), actual=actual, predicted=predicted, **key,
    )
    rows["residual"] = rows["actual"] - rows["predicted"]
    scores = measures(actual, predicted)
    groups, horizons = [], []
    if candidate.task.startswith("demand_"):
        observed = train.loc[train[target].gt(0), target]
        high = (observed if len(observed) else train[target]).quantile(high_quantile)
        peak_hours = train.groupby("hour")[target].mean().nlargest(4).index
        complete = rows.groupby(rows.target_time.dt.normalize())
        days = complete[["actual", "predicted"]].sum().loc[complete.size().eq(96)]
        actual_total = scores["actual_total"]
        extra = dict(daily_mae=(days.predicted - days.actual).abs().mean(), complete_days=len(days),
                     aggregate_relative_bias_pct=(scores["predicted_total"] - actual_total) * 100 / actual_total
                     if actual_total else np.nan, high_threshold=high)
        for subset, mask in (("all", np.ones(len(actual), dtype=bool)), ("zero", actual.eq(0)),
                             ("positive", actual.gt(0)), ("high", actual.ge(high)),
                             ("peak", validation.hour.isin(peak_hours))):
            subtotal = measures(actual[mask], predicted[mask])
            observed_total = subtotal["actual_total"]
            relative = 100 * (subtotal["predicted_total"] - observed_total) / observed_total if observed_total else np.nan
            groups.append(dict(**key, subset=subset, **subtotal, aggregate_relative_bias_pct=relative,
                               daily_mae=extra["daily_mae"] if subset == "all" else np.nan,
                               complete_days=extra["complete_days"] if subset == "all" else 0, high_threshold=high))
        if candidate.task == "demand_calendar":
            for lead, group in rows.groupby("lead_minutes"):
                horizons.append(dict(**key, lead_minutes=lead, **measures(group.actual, group.predicted)))
        scores.update(extra)
    else:
        low, medium, high = train[target].quantile([1 / 3, 2 / 3, high_quantile]).tolist()
        scores.update(high_threshold=high)
        for subset, mask in (("low", actual.lt(low)), ("middle", actual.ge(low) & actual.lt(medium)),
                             ("high", actual.ge(medium)), ("upper_tail", actual.ge(high))):
            groups.append(dict(**key, subset=subset, low_cut=low, high_cut=medium, upper_tail_cut=high,
                               **measures(actual[mask], predicted[mask])))
    return rows, scores, groups, horizons


def _summary(metrics, candidates, planned_folds):
    rows = []
    for candidate in candidates:
        subset = metrics.loc[metrics.candidate_id.eq(candidate.candidate_id)]
        completed = subset.loc[subset.status.eq("success")]
        result = dict(task=candidate.task, candidate_id=candidate.candidate_id, algorithm=candidate.algorithm,
                      role=candidate.role, feature_block=candidate.feature_block, target_treatment=candidate.target_treatment,
                      completed_folds=len(completed), planned_folds=planned_folds, primary_metric=candidate.primary_metric,
                      secondary_metric=candidate.secondary_metric, simplicity=candidate.simplicity,
                      deployment_compatible=candidate.deployment_compatible, compatibility=candidate.compatibility,
                      attempts=int(subset.status.ne("not_run").sum()), failed_folds=int(subset.status.isin(
                          ["failed", "timed_out", "interrupted"]).sum()))
        for metric in SUMMARY_METRICS:
            values = completed[metric] if metric in completed else pd.Series(dtype=float)
            result[f"mean_{metric}"], result[f"sd_{metric}"] = values.mean(), values.std()
        rows.append(result)
    return pd.DataFrame(rows)


def paired_comparisons(metrics, candidates):
    rows = []
    for candidate in candidates:
        if candidate.role == "control":
            continue
        metric = candidate.primary_metric
        success = metrics.loc[metrics.status.eq("success")]
        other = success.loc[success.candidate_id.eq(candidate.candidate_id)]
        control_id = CONTROLS[candidate.task]
        control = success.loc[success.candidate_id.eq(control_id)]
        pair = other.merge(control, on="fold", suffixes=("_candidate", "_control"))
        for row in pair.to_dict("records"):
            if row["row_signature_candidate"] != row["row_signature_control"]:
                raise ValueError("A paired comparison has different validation targets.")
            current, original = row[f"{metric}_candidate"], row[f"{metric}_control"]
            change = original - current
            rows.append(dict(task=candidate.task, candidate_id=candidate.candidate_id, fold=row["fold"],
                             control_id=control_id, metric=metric, candidate_error=current, control_error=original,
                             error_reduction=change, improvement_pct=improvement(original, current),
                             comparison="win" if change > 1e-12 else "loss" if change < -1e-12 else "tie"))
    columns = [*GROUP_FIELDS, "control_id", "metric", "candidate_error", "control_error",
               "error_reduction", "improvement_pct", "comparison"]
    return pd.DataFrame(rows, columns=columns)


def rank_models(summary, paired):
    """Rank complete candidates using mean primary, secondary and simplicity."""
    results = []
    for task, group in summary.groupby("task", sort=False):
        group = group.copy()
        primary, secondary = group.iloc[0][["primary_metric", "secondary_metric"]]
        choices = group[group.completed_folds.eq(group.planned_folds) & group[f"mean_{primary}"].notna()].copy()
        choices["_primary"] = choices[f"mean_{primary}"].round(12)
        choices["_secondary"] = choices[f"mean_{secondary}"].round(12)
        sorted_ids = choices.sort_values(["_primary", "_secondary", "simplicity", "candidate_id"]).candidate_id.tolist()
        group["rank"] = group.candidate_id.map({name: rank for rank, name in enumerate(sorted_ids, start=1)}).astype("Int64")
        control = group.loc[group.candidate_id.eq(CONTROLS[task])]
        control_complete = len(control) and control.completed_folds.iloc[0] == control.planned_folds.iloc[0]
        value = control[f"mean_{primary}"].iloc[0] if control_complete else np.nan
        group["control_mean_primary"] = value
        group["improvement_vs_control_pct"] = [improvement(value, score) if pd.notna(rank) else np.nan
                                               for score, rank in zip(group[f"mean_{primary}"], group["rank"])]
        groups = paired.loc[paired.task.eq(task)].groupby("candidate_id")
        for name in ("win", "tie", "loss"):
            count = groups["comparison"].apply(lambda values: values.eq(name).sum())
            group[f"folds_{name}"] = group.candidate_id.map(count).fillna(0).astype(int)
        for column, allowed in (("best_reference", group.role.eq("reference")),
                                ("best_control", group.role.eq("control")),
                                ("best_alternative", group.role.eq("alternative")),
                                ("best_overall", pd.Series(True, index=group.index)),
                                ("best_deployment_compatible", group.deployment_compatible)):
            eligible = group.loc[allowed, "rank"]
            group[column] = group["rank"].eq(eligible.min()).fillna(False)
        results.append(group.sort_values(["rank", "candidate_id"], na_position="last"))
    return pd.concat(results, ignore_index=True)


ABLATIONS = (
    ("A1-04", "A1-05", "recent history"), ("A1-08", "A1-09", "recent history"),
    ("A2-03", "A2-04", "calendar and profiles"), ("A2-03", "A2-11", "calendar"), ("A2-03", "A2-12", "profiles"),
    ("A2-11", "A2-04", "profiles on enhanced calendar"), ("A2-05", "A2-06", "profiles"),
    ("A2-07", "A2-08", "calendar and profiles"),
    *((f"{task}-{left:02}", f"{task}-{right:02}", name)
      for task in ("B", "C") for left, right, name in ((2, 3, "completed group"), (4, 5, "completed group"),
          (2, 10, "calendar"), (2, 7, "log1p target"), (4, 8, "log1p target"), (2, 6, "Huber loss"))),
)


def feature_ablations(metrics, candidates):
    by_id = {entry.candidate_id: entry for entry in candidates}
    successful = metrics.loc[metrics.status.eq("success")]
    rows = []
    for left, right, feature in ABLATIONS:
        if left not in by_id or right not in by_id:
            continue
        candidate, reference = by_id[right], by_id[left]
        if candidate.algorithm != reference.algorithm or (candidate.parameters != reference.parameters and feature != "Huber loss"):
            raise ValueError(f"Uncontrolled ablation {left} versus {right}.")
        metric = candidate.primary_metric
        a, b = (successful.loc[successful.candidate_id.eq(name)] for name in (left, right))
        matched = a.merge(b, on=["task", "fold", "row_signature"], suffixes=("_reference", "_candidate"))
        overlaps = len(set(a.fold) & set(b.fold))
        if len(matched) != overlaps:
            raise ValueError(f"Unmatched fold rows for {left} versus {right}.")
        if matched.empty:
            continue
        comparisons = [(row["fold"], row[f"{metric}_reference"], row[f"{metric}_candidate"], 1)
                       for row in matched.to_dict("records")]
        comparisons.append(("mean", matched[f"{metric}_reference"].mean(), matched[f"{metric}_candidate"].mean(), len(matched)))
        for fold, original, new, n in comparisons:
            rows.append(dict(task=candidate.task, candidate_id=right, fold=fold, reference_id=left, change=feature,
                             metric=metric, matched_folds=n, reference_error=original, candidate_error=new,
                             error_reduction=original - new, improvement_pct=improvement(original, new)))
    return pd.DataFrame(rows, columns=[*GROUP_FIELDS, "reference_id", "change", "metric", "matched_folds",
                                       "reference_error", "candidate_error", "error_reduction", "improvement_pct"])


def evaluate(directory, jobs, study, config, fingerprint):
    metrics, predictions, demand, sessions, horizons = [], [], [], [], []
    candidates = list({entry.candidate_id: entry for entry, _ in jobs}.values())
    for entry, fold in jobs:
        train, validation = (study.tables[fold, entry.task][role] for role in ("train", "validation"))
        record = read_checkpoint(checkpoint_path(directory, entry, fold), fingerprint, entry, fold)
        signature = row_signature(entry.task, validation)
        base = dict(task=entry.task, candidate_id=entry.candidate_id, fold=fold, primary_metric=entry.primary_metric,
                    status=record["status"] if record else "not_run", error=record["error"] if record else "",
                    training_rows=len(train), validation_rows=len(validation), row_signature=signature)
        if record and record["row_signature"] != signature:
            raise ValueError(f"Validation population changed for {entry.candidate_id}, {fold}.")
        if record and record["status"] == "success":
            points = np.asarray(record["predictions"], dtype=float)
            if points.shape != (len(validation),) or not np.isfinite(points).all() or (points < 0).any():
                raise ValueError("A checkpoint contains invalid predictions.")
            rows, scores, groups, leads = fold_diagnostics(entry, fold, train, validation, points, config["high_target_quantile"])
            base.update(scores, **{field: record[field] for field in (
                "fit_seconds", "prediction_seconds", "attempt_seconds", "fit_rows", "source_training_slots")})
            predictions.append(rows)
            (demand if entry.task.startswith("demand_") else sessions).extend(groups)
            horizons.extend(leads)
        elif record:
            base["attempt_seconds"] = record.get("attempt_seconds")
        metrics.append(base)
    folds = pd.DataFrame(metrics).reindex(columns=[*GROUP_FIELDS, "primary_metric", "status", "error",
        "training_rows", "validation_rows", "row_signature", *POINT_FIELDS, "daily_mae", "complete_days",
        "aggregate_relative_bias_pct", "high_threshold", "fit_seconds", "prediction_seconds", "attempt_seconds",
        "fit_rows", "source_training_slots"])
    summary = _summary(folds, candidates, len(study.folds))
    pairs = paired_comparisons(folds, candidates)
    rankings = rank_models(summary, pairs)
    prediction_columns = [*GROUP_FIELDS, "row_in_fold", "target_time", "issue_time", "lead_minutes", "actual", "predicted", "residual"]
    return {
        "validation_fold_metrics": folds,
        "validation_model_comparison": summary,
        "model_rankings": rankings,
        "paired_model_comparisons": pairs,
        "feature_ablation_results": feature_ablations(folds, candidates),
        "demand_bias_comparison": pd.DataFrame(demand, columns=[*GROUP_FIELDS, "subset", *POINT_FIELDS, "daily_mae",
            "complete_days", "aggregate_relative_bias_pct", "high_threshold"]),
        "target_range_errors": pd.DataFrame(sessions, columns=[*GROUP_FIELDS, "subset", *POINT_FIELDS,
            "low_cut", "high_cut", "upper_tail_cut"]),
        "forecast_horizon_metrics": pd.DataFrame(horizons, columns=[*GROUP_FIELDS, "lead_minutes", *POINT_FIELDS]),
        "training_runtime_summary": summary[["task", "candidate_id", "attempts", "completed_folds", "failed_folds",
                                             "mean_fit_seconds", "sd_fit_seconds", "mean_prediction_seconds", "sd_prediction_seconds"]],
        "candidate_failures": folds.loc[folds.status.ne("success"), [*GROUP_FIELDS, "status", "error", "attempt_seconds"]],
        "validation_predictions": (pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()).reindex(columns=prediction_columns),
    }
