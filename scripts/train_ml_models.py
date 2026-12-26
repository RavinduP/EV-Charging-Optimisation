"""Train, freeze and evaluate the Phase 5 forecasting and regression models."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.ml_data import load_task_data
from src.ml_evaluation import pair_session_residuals
from src.ml_reporting import write_figures
from src.ml_training import evaluate_frozen, select_model


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _save_candidate(directory, name, data, candidate, selection, config, forecast, root, seed, *, selected):
    assumptions = {
        "demand_lag": "One-step pooled recorded starts with observed preceding intervals and immediate event visibility.",
        "demand_calendar": "Expected pooled recorded starts from the calendar without recent observations.",
        "energy": "Delivered energy conditional on recorded-start calendar and known charger or venue metadata.",
        "duration": "Elapsed recorded session duration conditional on recorded-start calendar and known charger or venue metadata.",
    }
    metadata = {
        "task": data.task, "model_id": candidate.model_id, "model_family": candidate.family,
        "selected": selected, "is_statistical_reference": candidate.reference,
        "target": data.target, "target_unit": data.unit, "input_features": list(data.features),
        "categorical_features": list(data.categories),
        "hyperparameters": candidate.pipeline.named_steps["regressor"].get_params(deep=False),
        "random_seed": seed, "selection_metric": selection.primary_metric,
        "high_target_threshold": selection.threshold, "windows": config["boundaries"],
        "partition_counts": [{"partition": row["partition"], "eligible_rows": row["eligible_rows"]} for row in data.counts],
        "dataset": f"data/processed/{data.dataset}", "dataset_sha256": _sha256(root / "data/processed" / data.dataset),
        "dataset_scope": "Pooled South Korean public area and public parking lot cohort, charger speed class 0.",
        "prediction_assumption": assumptions[data.task],
        "limitations": "Venue and charger metadata must be known at issue time for session models. "
                       "The original file does not identify physical sites, actual vehicle arrivals, requests or deadlines.",
        "software_versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                              "scikit_learn": sklearn.__version__, "joblib": joblib.__version__},
    }
    if data.task.startswith("demand_"):
        metadata["forecast_settings"] = forecast
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate.pipeline, directory / f"{name}.joblib", compress=3)
    (directory / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def run_training(root: Path, seed: int) -> None:
    if seed < 0 or seed in range(1000, 1020):
        raise ValueError("Use a nonnegative development seed outside the reserved 1000–1019 range.")
    config = json.loads((root / "config/ml_config.json").read_text(encoding="utf-8"))
    forecast = json.loads((root / "config/data_config.json").read_text(encoding="utf-8"))["forecast"]
    tasks = load_task_data(root, config, forecast)
    results = root / "outputs/results/ml"
    models = root / "models"
    test_directory = results / "test_predictions"
    test_directory.mkdir(parents=True, exist_ok=True)
    counts = pd.DataFrame([{"task": task, **row} for task, data in tasks.items() for row in data.counts])
    counts.to_csv(results / "partition_counts.csv", index=False)

    selections = {}
    for task, data in tasks.items():
        selection = select_model(data, config, seed)
        selections[task] = selection
        print(f"{task}: June selected {selection.selected.model_id}; best learned {selection.best_learned.model_id}.", flush=True)
    comparison = pd.DataFrame([row for entry in selections.values() for row in entry.metrics])
    comparison.to_csv(results / "model_comparison.csv", index=False)

    # Persist every June decision before evaluating any July or final test outcomes.
    for task, selection in selections.items():
        _save_candidate(models, task, tasks[task], selection.selected, selection, config, forecast, root, seed, selected=True)
        if selection.selected.reference:
            _save_candidate(models, f"{task}_best_learned", tasks[task], selection.best_learned,
                            selection, config, forecast, root, seed, selected=False)

    calibration, test, metrics = {}, {}, []
    for task, selection in selections.items():
        calibration[task], test[task], task_metrics = evaluate_frozen(tasks[task], selection)
        metrics.extend(task_metrics)
        calibration[task].to_csv(results / f"calibration_{task}.csv", index=False)
        test[task].to_csv(test_directory / f"{task}.csv", index=False)
    pairs = pair_session_residuals(calibration["energy"], calibration["duration"], config["boundaries"])
    pairs.to_csv(results / "calibration_session_pairs.csv", index=False)
    scores = pd.DataFrame(metrics)
    scores.loc[scores["partition"].eq("test")].to_csv(results / "test_metrics.csv", index=False)
    scores.loc[scores["partition"].eq("calibration")].to_csv(results / "calibration_metrics.csv", index=False)
    write_figures(test, calibration, comparison, config, root / "outputs/figures/ml")
    print(f"Saved four frozen models, July residuals with {len(pairs):,} paired sessions, and final test evaluations.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        run_training(ROOT, args.seed)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"ML training failed: {error}\n")


if __name__ == "__main__":
    main()
