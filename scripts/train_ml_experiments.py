"""Run a fixed, resumable Phase 11B model comparison on development folds."""

import argparse
from importlib.metadata import version
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pandas as pd

from src.final_evaluation import digest, exclusive_lock, write_json
from src.ml_experiments.candidate_models import ALIASES, build_manifest, manifest_records
from src.ml_experiments.experiment_data import PHASE_A, load_study
from src.ml_experiments.experiment_evaluation import evaluate
from src.ml_experiments.experiment_integrity import hash_file, protected_snapshot, verify_snapshot
from src.ml_experiments.feature_engineering import calendar_features
from src.ml_experiments.experiment_training import (
    checkpoint_path, read_checkpoint, recover_checkpoints, run_worker, study_jobs,
)


ROOT = Path(__file__).resolve().parents[1]


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _timed_comparison(directory, jobs, study, experiment, identity):
    timing = directory / "execution.json"
    elapsed = _json(timing).get("elapsed_seconds", 0.0) if timing.is_file() else 0.0
    existing = sum(checkpoint_path(directory, entry, fold).is_file() for entry, fold in jobs)
    remaining = experiment["future_training_budget"]["max_wall_minutes"] * 60 - elapsed
    recover_checkpoints(directory, jobs, identity)
    if existing == len(jobs) or remaining <= 0:
        return elapsed
    print(f"Resuming from {existing} checkpointed attempts out of {len(jobs)} planned.", flush=True)
    process = get_context("spawn").Process(target=run_worker, args=(directory, jobs, study, experiment, identity))
    before = perf_counter()
    process.start()
    timed_out = False
    try:
        process.join(max(0, remaining - (perf_counter() - before)))
        timed_out = process.is_alive()
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        elapsed += perf_counter() - before
        write_json(timing, {"elapsed_seconds": elapsed, "timed_out": timed_out})
        recover_checkpoints(directory, jobs, identity, timed_out=timed_out)
    return elapsed


def prepare_comparison_inputs(root, original, data, experiment, uncertainty):
    study = load_study(root, original, data, experiment, uncertainty)
    # Some A2 references and serving profiles use the full observed prefix,
    # whose calendar features are deterministic even on the unscored edge slots.
    study.demand = study.demand.join(calendar_features(study.demand["timestamp"]))
    return study


def retry_paths(directory, jobs, identity):
    paths = []
    for entry, fold in jobs:
        path = checkpoint_path(directory, entry, fold)
        record = read_checkpoint(path, identity, entry, fold)
        if record and record["status"] in ("failed", "timed_out", "interrupted"):
            paths.append(path)
    return paths


def preserve_failed_attempts(directory, paths):
    for path in paths:
        destination = directory / "failed_attempts" / f"{path.stem}_{uuid4().hex}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.rename(destination)


def include_attempt_history(directory, outputs):
    """Retain every earlier failed attempt and distinguish it from final fold status."""
    folds = outputs["validation_fold_metrics"]
    folds["prior_failed_attempts"] = 0
    archives = directory / "failed_attempts"
    details = []
    for path in sorted(archives.glob("*.json")):
        record = _json(path)
        key = {field: record[field] for field in ("task", "candidate_id", "fold")}
        matching = folds.task.eq(key["task"]) & folds.candidate_id.eq(key["candidate_id"]) & folds.fold.eq(key["fold"])
        if matching.sum() != 1:
            raise ValueError("The archived failed attempt does not correspond to exactly one fold.")
        folds.loc[matching, "prior_failed_attempts"] += 1
        final = folds.loc[matching, "status"].iloc[0]
        details.append(dict(**key, status=record["status"], error=record["error"],
                            attempt_seconds=record.get("attempt_seconds"),
                            disposition="recovered" if final == "success" else "retry incomplete"))
    for name in ("validation_model_comparison", "model_rankings", "training_runtime_summary"):
        table = outputs[name]
        earlier = folds.groupby("candidate_id")["prior_failed_attempts"].sum()
        table["prior_failed_attempts"] = table.candidate_id.map(earlier).fillna(0).astype(int)
        table["attempts"] += table["prior_failed_attempts"]
    folds["attempts"] = folds.status.ne("not_run").astype(int) + folds["prior_failed_attempts"]
    current = outputs["candidate_failures"].assign(disposition="final incomplete")
    if details:
        current = pd.concat([current, pd.DataFrame(details)], ignore_index=True)
    outputs["candidate_failures"] = current


def run(root, smoke, *, retry_failed=False):
    config_dir = root / "config"
    experiment, original, data, uncertainty = (
        _json(config_dir / f"{name}.json")
        for name in ("ml_experiment_config", "ml_config", "data_config", "uncertainty_config")
    )
    frozen = {task: _json(root / "models" / f"{task}.json") for task in ALIASES}
    before = protected_snapshot(root)
    candidates = build_manifest(original, frozen, data["forecast"], experiment)
    implementation = ("candidate_models.py", "experiment_data.py", "experiment_training.py")
    plan = dict(config=experiment, candidates=manifest_records(candidates), inputs=before,
                software={package: version(package) for package in ("numpy", "pandas", "scikit-learn", "threadpoolctl")},
                implementation={name: hash_file(root / "src/ml_experiments" / name) for name in implementation})
    identity = digest(plan)
    output = root / PHASE_A
    stage = output / ("phase11b_smoke" if smoke else "phase11b")
    directory = stage / identity[:12] if smoke else stage
    from src.ml_experiments.experiment_reporting import write_outputs

    with exclusive_lock(output / "phase11b-comparison.lock"):
        study = prepare_comparison_inputs(root, original, data, experiment, uncertainty)
        jobs = study_jobs(candidates, study.folds, smoke=smoke)
        if any(len(study.folds) > candidate.fold_budget for candidate in candidates):
            raise ValueError("Configured folds exceed the predeclared candidate budget.")
        plan_path = directory / "run_plan.json"
        if plan_path.is_file() and _json(plan_path)["fingerprint"] != identity:
            raise ValueError("The checkpoint configuration or protected inputs differ from the frozen plan.")
        retries = retry_paths(directory, jobs, identity) if retry_failed else []
        attempts = [path for parent in (output / "phase11b_smoke", output / "phase11b")
                    for path in parent.rglob("*.json") if path.parent.name in ("checkpoints", "failed_attempts")]
        pending = sum(not checkpoint_path(directory, entry, fold).exists() for entry, fold in jobs)
        if len(attempts) + pending + len(retries) > experiment["future_training_budget"]["max_candidate_fit_attempts"]:
            raise ValueError("Smoke, comparison and requested retries would exceed the total fit-attempt budget.")
        if retries:
            preserve_failed_attempts(directory, retries)
            print(f"Retrying {len(retries)} failed folds. Previous attempts were archived.", flush=True)
        write_json(plan_path, dict(plan, fingerprint=identity, active_jobs=[[entry.candidate_id, fold] for entry, fold in jobs]))
        write_outputs(directory, candidates, config=experiment)
        try:
            elapsed = _timed_comparison(directory, jobs, study, experiment, identity)
        finally:
            after = protected_snapshot(root)
            write_json(directory / "artifact_integrity.json", {"before": before, "after": after, "matched": before == after})
            verify_snapshot(before, after)
        outputs = evaluate(directory, jobs, study, experiment, identity)
        include_attempt_history(directory, outputs)
        write_outputs(directory, candidates, config=experiment, outputs=outputs, root=root, smoke=smoke,
                      elapsed=elapsed, station=study.station_context, integrity=before)
        metrics = outputs["validation_fold_metrics"]
        attempted, completed = metrics.attempts.sum(), metrics.status.eq("success").sum()
        print(f"{attempted} attempts, {completed}/{len(jobs)} completed, {elapsed:.2f} s active comparison. {directory}", flush=True)
        if completed != len(jobs):
            raise RuntimeError("The comparison contains incomplete or failed folds. See the preserved checkpoints and export.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use the predeclared five-path, one-fold smoke run.")
    parser.add_argument("--retry-failed", action="store_true", help="Archive failed attempts and rerun only those folds.")
    args = parser.parse_args()
    try:
        run(ROOT, args.smoke, retry_failed=args.retry_failed)
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"Phase 11B: {error}\n")


if __name__ == "__main__":
    main()
