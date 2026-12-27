"""Audit the original cohort and frozen pipelines without fitting estimators."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml_data import load_task_data
from src.ml_evaluation import regression_metrics
from src.ml_prediction import load_model
from src.preprocessing import (
    DURATION_TARGET, ENERGY_TARGET, QUALITY_FLAGS, SESSION_CATEGORIES,
    clean_sessions, read_raw_sessions, select_cohort, sha256_file,
)


def inspect_cohort(root, data_config, boundaries):
    """Return the unchanged cohort and aggregate checks, without exporting IDs."""
    raw_path = root / data_config["raw_dataset"]
    raw = read_raw_sessions(raw_path)
    processed = clean_sessions(raw, data_config["quality_thresholds"])
    cohort = select_cohort(processed, data_config["cohort"])
    archived = pd.read_csv(root / "data/processed/cleaned_sessions.csv", low_memory=False)
    archived_cohort = select_cohort(archived, data_config["cohort"])
    if (not archived_cohort["source_row_id"].equals(cohort["source_row_id"])
            or not np.allclose(cohort[[ENERGY_TARGET, DURATION_TARGET]],
                               archived_cohort[[ENERGY_TARGET, DURATION_TARGET]], equal_nan=True)):
        raise ValueError("The original cleaned cohort disagrees with the raw-data audit.")
    quality = []

    def add(scope, check, count, field=""):
        quality.append(dict(scope=scope, check=check, field=field, count=int(count)))

    add("raw", "records", len(raw))
    add("raw", "columns", len(raw.columns))
    for field in raw:
        add("raw", "blank_values", raw[field].str.strip().eq("").sum(), field)
    add("raw", "exact_duplicate_copies", len(raw) - len(processed))
    category = raw["ChargerType"].eq(str(data_config["cohort"]["charger_type"]))
    venue = raw["Location"].isin(data_config["cohort"]["locations"])
    add("cohort", "exact_duplicate_copies", (category & venue).sum() - len(cohort))
    add("cohort", "records", len(cohort))
    start, stop = (pd.Timestamp(boundaries[key]) for key in ("train_start", "calibration_start"))
    development = cohort[cohort.session_start.ge(start) & cohort.session_start.lt(stop)].copy()
    add("development_cohort", "labels_ending_at_or_after_calibration", development.session_end.ge(stop).sum())
    for label, data in (("cleaned_all", processed), ("cohort", cohort), ("development_cohort", development)):
        for flag in QUALITY_FLAGS:
            add(label, flag, data[flag].sum())
        for field in (*SESSION_CATEGORIES, "ChargerID"):
            add(label, "distinct_nonmissing", data[field].replace("", pd.NA).nunique(), field)
            add(label, "missing_values", data[field].replace("", pd.NA).isna().sum(), field)
        for event in ("Start", "End"):
            combined = pd.to_datetime(data[f"{event}Datetime"], format="%Y-%m-%d %H:%M", errors="coerce")
            minute = data[f"session_{event.lower()}"].dt.floor("min")
            add(label, "invalid_redundant_timestamp", combined.isna().sum(), event)
            add(label, "redundant_timestamp_disagreement_at_minute",
                (combined.notna() & minute.notna() & combined.ne(minute)).sum(), event)
    return development, pd.DataFrame(quality), {"raw_fields": list(raw), "raw_sha256": sha256_file(raw_path),
                                               "raw_rows": len(raw), "cohort_rows": len(cohort)}


def _prediction_check(saved, task, partition, model_id):
    rows = saved.loc[saved.task.eq(task) & saved.partition.eq(partition)
                     & saved.model_id.eq(model_id) & saved.subset.eq("all")]
    if len(rows) != 1:
        raise ValueError(f"Expected one archived {task} {partition} row for {model_id}.")
    return rows.iloc[0]


def audit_models(root: Path, original, forecast):
    """Re-score the original fitted models on train and June. Read test summaries only."""
    tasks = load_task_data(root, original, forecast)
    directory = root / "outputs/results/ml"
    june_scores = pd.read_csv(directory / "model_comparison.csv")
    test_scores = pd.read_csv(directory / "test_metrics.csv")
    partition_counts = pd.read_csv(directory / "partition_counts.csv")
    metrics, records, distributions = [], {}, []
    for task, data in tasks.items():
        model = load_model(root / "models", task)
        info = model.metadata
        if info["dataset_sha256"] != sha256_file(root / info["dataset"]) or tuple(info["input_features"]) != data.features:
            raise ValueError(f"Frozen {task} metadata disagrees with the original dataset or feature schema.")
        counts = {row["partition"]: row["eligible_rows"] for row in data.counts}
        if (info["windows"] != original["boundaries"]
                or counts != {row["partition"]: row["eligible_rows"] for row in info["partition_counts"]}
                or counts != partition_counts.loc[partition_counts.task.eq(task)].set_index("partition")["eligible_rows"].to_dict()):
            raise ValueError(f"Frozen {task} partition records disagree.")
        model_id = info["model_id"]
        reference = "weekday_slot_mean" if task.startswith("demand_") else "training_median"
        records[task] = {}
        for partition in ("train", "selection"):
            frame = data.partitions[partition]
            features = frame.loc[:, data.features]
            predicted = model.predict_features(features)
            actual = frame[data.target]
            scores = regression_metrics(actual, predicted)
            if partition == "selection":
                expected = _prediction_check(june_scores, task, partition, model_id)
                if not np.allclose([scores[key] for key in ("mae", "rmse", "r2", "bias")],
                                   [expected[key] for key in ("mae", "rmse", "r2", "bias")], rtol=1e-10, atol=1e-10):
                    raise ValueError(f"Reloaded frozen {task} does not reproduce the saved June metrics.")
            fields = [data.timestamp, "hour", "day_of_week", *data.categories]
            records[task][partition] = frame.loc[:, fields].rename(columns={data.timestamp: "time"}).assign(
                actual=actual, predicted=predicted, residual=actual - predicted,
            )
            for column, values in features.assign(actual=actual, predicted=predicted).items():
                totals = dict(task=task, partition=partition, field=column, n=len(values),
                              missing=int(values.isna().sum()), distinct=values.nunique())
                if column in data.categories:
                    for level, count in values.value_counts(dropna=False).items():
                        distributions.append(dict(**totals, category_level=level, category_count=count))
                else:
                    quantiles = values.quantile([0, .05, .25, .5, .75, .95, 1]).tolist()
                    stats = dict(zip(("minimum", "p05", "p25", "median", "p75", "p95", "maximum"), quantiles, strict=True))
                    distributions.append(dict(**totals, mean=values.mean(), sd=values.std(), **stats))
            metrics.append(dict(task=task, model_id=model_id, family=info["model_family"],
                                partition=partition, source="reloaded original pipeline", unit=data.unit,
                                evaluation_role="in-sample" if partition == "train" else "original selection, already inspected",
                                input_features="; ".join(data.features),
                                hyperparameters=json.dumps(info["hyperparameters"], sort_keys=True),
                                train_n=counts["train"], selection_n=counts["selection"], test_n=counts["test"], **scores))
        for partition, label, file in (("selection", reference, june_scores), ("test", model_id, test_scores),
                                       ("test", reference, test_scores)):
            saved = _prediction_check(file, task, partition, label)
            values = {field: saved[field] for field in ("n", "mae", "rmse", "bias", "r2", "actual_total", "predicted_total")}
            metrics.append(dict(task=task, model_id=label, family=saved.family, partition=partition,
                                source="saved Phase 5 metrics", unit=data.unit, train_n=counts["train"],
                                selection_n=counts["selection"], test_n=counts["test"],
                                evaluation_role="historical context only" if partition == "test" else "original selection reference",
                                **values))
    return tasks, pd.DataFrame(metrics), records, pd.DataFrame(distributions), partition_counts
