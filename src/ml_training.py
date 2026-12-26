"""Fit candidates on the training window and freeze choices using June only."""

from dataclasses import dataclass
from time import perf_counter

import pandas as pd
from sklearn.pipeline import Pipeline

from src.ml_data import TaskData
from src.ml_evaluation import prediction_records, subset_metrics
from src.ml_models import make_pipeline, nonnegative_predict, reference_names, validated_features


@dataclass(frozen=True)
class Candidate:
    model_id: str
    family: str
    hyperparameters: dict
    pipeline: Pipeline
    fit_seconds: float

    @property
    def reference(self) -> bool:
        return self.family == "reference"


@dataclass(frozen=True)
class Selection:
    selected: Candidate
    best_learned: Candidate
    references: tuple[Candidate, ...]
    threshold: float
    primary_metric: str
    metrics: list[dict]


def _inputs(data: TaskData, frame: pd.DataFrame) -> pd.DataFrame:
    return validated_features(frame.loc[:, list(data.features)], data.features, data.categories)


def _evaluate(data, candidate, frame, inputs, partition, threshold):
    before = perf_counter()
    prediction = nonnegative_predict(candidate.pipeline, inputs)
    elapsed = perf_counter() - before
    rows = [{"task": data.task, "partition": partition, "model_id": candidate.model_id,
             "family": candidate.family, "is_reference": candidate.reference, "fit_seconds": candidate.fit_seconds,
             "predict_seconds": elapsed, "high_target_threshold": threshold, **metrics}
            for metrics in subset_metrics(frame, data.target, prediction, threshold)]
    return prediction, rows


def select_model(data: TaskData, config: dict, seed: int) -> Selection:
    """Fit all candidates on original train rows and rank against June only."""
    train, june = (data.partitions[key] for key in ("train", "selection"))
    X_train, X_june = _inputs(data, train), _inputs(data, june)
    training_target = train[data.target]
    demand = data.task.startswith("demand_")
    threshold_rows = training_target[training_target.gt(0)] if demand and training_target.gt(0).any() else training_target
    threshold = float(threshold_rows.quantile(config["high_target_quantile"]))
    primary, secondary = ("rmse", "mae") if demand else ("mae", "rmse")
    definitions = {method: {"family": "reference", "method": method} for method in reference_names(data.task)}
    definitions.update(config["demand_candidates" if demand else "session_candidates"])
    candidates, result, ranking = {}, [], {}
    for model_id, definition in definitions.items():
        family = definition["family"]
        parameters = {key: value for key, value in definition.items() if key != "family"}
        pipeline = make_pipeline(family, parameters, data.categories, seed)
        before = perf_counter()
        pipeline.fit(X_train, training_target)
        candidate = Candidate(model_id, family, parameters, pipeline, perf_counter() - before)
        candidates[model_id] = candidate
        _, rows = _evaluate(data, candidate, june, X_june, "selection", threshold)
        result.extend(rows)
        overall = next(row for row in rows if row["subset"] == "all")
        ranking[model_id] = (round(overall[primary], 12), round(overall[secondary], 12),
                             round(abs(overall["bias"]), 12), not candidate.reference, model_id)

    ordered = sorted(candidates.values(), key=lambda candidate: ranking[candidate.model_id])
    selected = ordered[0]
    best_learned = next(candidate for candidate in ordered if not candidate.reference)
    for row in result:
        row["selected"] = row["model_id"] == selected.model_id
        row["best_learned"] = row["model_id"] == best_learned.model_id
    return Selection(selected, best_learned, tuple(candidate for candidate in candidates.values() if candidate.reference),
                     threshold, primary, result)


def evaluate_frozen(data: TaskData, selection: Selection) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Evaluate July residuals and a single final test pass without fitting models."""
    july = data.partitions["calibration"]
    winner = selection.selected
    predictions, metrics = _evaluate(data, winner, july, _inputs(data, july), "calibration", selection.threshold)
    calibration = prediction_records(data, july, predictions, winner.model_id, "calibration",
                                     selected=True, reference=winner.reference)
    test = data.partitions["test"]
    X_test = _inputs(data, test)
    test_metrics, test_records = [], []
    for candidate in {model.model_id: model for model in (winner, *selection.references)}.values():
        selected = candidate.model_id == winner.model_id
        prediction, rows = _evaluate(data, candidate, test, X_test, "test", selection.threshold)
        test_metrics.extend({**row, "selected": selected} for row in rows)
        test_records.append(prediction_records(data, test, prediction, candidate.model_id, "test",
                                               selected=selected, reference=candidate.reference))
    return calibration, pd.concat(test_records, ignore_index=True), test_metrics + [
        {**row, "selected": True} for row in metrics
    ]
