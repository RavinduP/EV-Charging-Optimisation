"""Refit fixed configurations and verify the saved matched model bundle."""

import io
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
import sklearn
from threadpoolctl import threadpool_limits

from src.final_evaluation import atomic_write, write_json
from src.ml_data import TASKS
from src.ml_models import ReferenceRegressor, validated_features
from src.preprocessing import COUNT_TARGET
from src.ml_experiments.candidate_models import build_estimator
from src.ml_experiments.experiment_integrity import hash_file
from src.ml_experiments.experiment_training import _fit_hourly, _predict_hourly, prediction_values
from src.ml_experiments.prediction_adapter import (
    UNITS, forecast_calendar_demand, load_experimental_model, model_directory, predict_delivered_energy,
    predict_elapsed_duration, predict_observed_demand,
)
from src.ml_experiments.refit_data import rows_fingerprint
from src.ml_experiments.refit_selection import MODEL_VERSION, verify_selection


FITTED_ROLES = ("selected", "refitted_control")
PROBE_ISSUE = pd.Timestamp("2025-01-06 23:00")


def fit_estimator(candidate, training):
    """Use the Phase 11B estimator with a serialised one-time log1p inverse."""
    fields = list(candidate.features)
    X = validated_features(training[fields], fields, candidate.categorical)
    y = training[TASKS[candidate.task][1]]
    estimator = build_estimator(candidate)
    if candidate.target_treatment == "log1p":
        estimator = TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)
    elif candidate.target_treatment != "raw":
        raise ValueError("Unrecognised frozen target treatment.")
    with threadpool_limits(limits=candidate.workers):
        return estimator.fit(X, y)


def _fit_reference(candidate, development):
    started = perf_counter()
    if candidate.fit_scale == "hourly":
        estimate, shares, training_n = _fit_hourly(candidate, development.grid)

        def predict(frame):
            return prediction_values(_predict_hourly(candidate, frame.timestamp, estimate, shares), target_treatment="raw")
    else:
        training = development.rows[candidate.task]
        target = TASKS[candidate.task][1]
        training_n = len(training)
        settings = list(candidate.features)
        fitted = ReferenceRegressor(candidate.algorithm).fit(training[settings], training[target])

        def predict(frame):
            return prediction_values(fitted.predict(frame[settings]), target_treatment="raw")
    return predict, training_n, perf_counter() - started


def fit_models(directory, selection, candidates, development, model_settings, selection_hash):
    """Fit both variants on identical rows and reload every estimator before evaluation."""
    receipt = {"selection_file_sha256": selection_hash, "models": []}
    references, probes, summary = {}, [], []
    for task, definitions in candidates.items():
        training = development.rows[task]
        _, target, _ = TASKS[task]
        phases = development.counts[task]
        signature = rows_fingerprint(training)
        if signature != selection["population_fingerprints"][task] or not len(training):
            raise ValueError(f"Refit rows differ from the frozen development population for {task}.")
        for role in FITTED_ROLES:
            candidate = definitions[role]
            started = perf_counter()
            estimator = fit_estimator(candidate, training)
            fit_seconds = perf_counter() - started
            folder = model_directory(directory, role)
            binary, info = (folder / f"{task}.{suffix}" for suffix in ("joblib", "json"))
            buffer = io.BytesIO()
            joblib.dump(estimator, buffer, compress=3)
            atomic_write(binary, buffer.getvalue())
            metadata = dict(model_version=MODEL_VERSION, task=task, role=role, candidate_id=candidate.candidate_id,
                            algorithm=candidate.algorithm, hyperparameters=candidate.parameters,
                            input_features=list(candidate.features), categorical_features=list(candidate.categorical),
                            target_treatment=candidate.target_treatment, inverse_in_estimator=candidate.target_treatment == "log1p",
                            target=target, target_unit=UNITS[task], fit_seconds=fit_seconds,
                            seed=candidate.seed, estimator_workers=candidate.workers, training_rows=len(training),
                            training_population=phases, training_fingerprint=signature,
                            dataset_fingerprint=selection["dataset_fingerprint"], config_fingerprint=selection["config_fingerprint"],
                            selection_fingerprint=selection["selection_fingerprint"], selection_file_sha256=selection_hash,
                            pipeline_sha256=hash_file(binary), forecast_settings=model_settings,
                            categories_policy="Explicit missing marker from Phase 11A and fold-fitted unknown-category handling.",
                            deployment_compatible=candidate.deployment_compatible, compatibility=candidate.compatibility,
                            station_context=selection["station_context"],
                            software=dict(scikit_learn=sklearn.__version__, pandas=pd.__version__,
                                          numpy=np.__version__, joblib=joblib.__version__))
            write_json(info, metadata)
            restored = load_experimental_model(directory, task, role=role)
            sample = training.loc[:, list(candidate.features)].tail(16)
            direct = np.maximum(estimator.predict(sample), 0)
            np.testing.assert_allclose(restored.predict_features(sample), direct, rtol=1e-12, atol=1e-12)
            probes.append(_probe(restored, development, model_settings))
            receipt["models"].append(dict(task=task, role=role, pipeline_sha256=hash_file(binary),
                                          metadata_sha256=hash_file(info)))
            summary.append(dict(task=task, role=role, candidate_id=candidate.candidate_id, algorithm=candidate.algorithm,
                                target_treatment=candidate.target_treatment, feature_count=len(candidate.features),
                                **phases, training_unit="15-minute bins" if task.startswith("demand_") else "sessions",
                                fit_seconds=fit_seconds, pipeline=str(binary.relative_to(directory)),
                                population_fingerprint=signature))
            print(f"Refitted {candidate.candidate_id} on {len(training):,} rows in {fit_seconds:.2f} s", flush=True)
        reference = definitions["statistical_reference"]
        predict, n, duration = _fit_reference(reference, development)
        references[task] = (reference, predict, n, duration)
    return receipt, references, pd.DataFrame(summary), pd.DataFrame(probes)


def _probe(model, development, settings):
    task = model.metadata["task"]
    station = model.metadata["station_context"]
    if task == "demand_calendar":
        forecast = forecast_calendar_demand(model, PROBE_ISSUE)
        values = forecast.expected_starts
        if forecast.lead_minutes.tolist() != list(range(15, settings["horizon_minutes"] + 1, 15)):
            raise ValueError("A2 inference did not produce all eight future leads.")
        context = "Clock-only future forecast crossing midnight"
    elif task == "demand_lag":
        grid = development.grid
        target = grid.timestamp.iloc[-1]
        history = grid.set_index("timestamp")[COUNT_TARGET].iloc[:-1]
        prediction = predict_observed_demand(model, target, history)
        frame = development.rows[task].iloc[[-1]].loc[:, model.metadata["input_features"]]
        np.testing.assert_allclose([prediction], model.predict_features(frame), rtol=1e-12, atol=1e-12)
        values = [prediction]
        context = "One-step benchmark using contiguous observed pooled starts"
    else:
        input_rows = pd.DataFrame({"session_start": [PROBE_ISSUE], **station})
        prediction = predict_delivered_energy if task == "energy" else predict_elapsed_duration
        values = prediction(model, input_rows)
        context = "Original virtual station venue, charger class and operator"
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Invalid physical predictions from {task} compatibility probe.")
    return dict(task=task, candidate_id=model.metadata["candidate_id"], role=model.metadata["role"],
                model_version=MODEL_VERSION, deployment_compatible=model.metadata["deployment_compatible"],
                reason=model.metadata["compatibility"], probe=context, predictions_verified=len(values),
                unit=UNITS[task], min_prediction=float(values.min()), max_prediction=float(values.max()),
                station_venue=station["Location"], charger_type=station["ChargerType"], operator=station["ChargerCompany"])


def verified_bundle(directory, selection_hash, receipt):
    """Reject incomplete, replaced or unsealed binaries before test outcomes can be read."""
    selection = verify_selection(directory / "selected_models.json", selection_hash)
    required = {(task, role) for task in TASKS for role in FITTED_ROLES}
    actual = {(row["task"], row["role"]) for row in receipt["models"]}
    if (receipt["selection_file_sha256"] != selection_hash or required != actual
            or len(receipt["models"]) != len(required)):
        raise ValueError("Historical evaluation requires all eight refitted pipelines.")
    models = {}
    for record in receipt["models"]:
        task, role = record["task"], record["role"]
        folder = model_directory(directory, role)
        if (hash_file(folder / f"{task}.joblib") != record["pipeline_sha256"]
                or hash_file(folder / f"{task}.json") != record["metadata_sha256"]):
            raise ValueError("A refitted pipeline or its metadata changed after verification.")
        model = load_experimental_model(directory, task, role=role)
        if model.metadata["training_fingerprint"] != selection["population_fingerprints"][task]:
            raise ValueError("A refit came from a different training population.")
        models[task, role] = model
    return models
