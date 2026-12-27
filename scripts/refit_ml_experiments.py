"""Freeze Phase 11B choices, refit matched models and score exploratory historical data."""

import argparse
from pathlib import Path
from time import perf_counter

from src.final_evaluation import exclusive_lock, write_json
from src.ml_experiments.experiment_data import PHASE_A, development_station_context
from src.ml_experiments.experiment_integrity import protected_snapshot, verify_snapshot
from src.ml_experiments.historical_evaluation import evaluate_historical
from src.ml_experiments.refit_data import prepare_development
from src.ml_experiments.refit_reporting import write_figures, write_report
from src.ml_experiments.refit_selection import freeze_selection, make_selection, read_json, require_protocol, verify_selection
from src.ml_experiments.refit_training import fit_models


ROOT = Path(__file__).resolve().parents[1]


def run(root):
    started = perf_counter()
    experiment, original, data, uncertainty = (
        read_json(root / "config" / f"{name}.json")
        for name in ("ml_experiment_config", "ml_config", "data_config", "uncertainty_config")
    )
    require_protocol(original, data, experiment)
    model_path = root / "models/experiments"
    destination = root / PHASE_A / "phase11c"
    with exclusive_lock(destination / "phase11c.lock"):
        before = protected_snapshot(root, include_phase11b=True)
        expected = read_json(root / PHASE_A / "phase11b/run_plan.json")["inputs"]
        verify_snapshot(expected, protected_snapshot(root))
        development = prepare_development(root, original, data, experiment)
        station = development_station_context(root, uncertainty)
        manifest, candidates = make_selection(root, development, original, data, experiment, station)
        seal_path = model_path / "selected_models.json"
        selection_hash = freeze_selection(seal_path, manifest)
        print("Phase 11B selections are sealed. Starting development refits.", flush=True)
        settings = dict(data["forecast"], history_start=original["boundaries"]["train_start"],
                        history_windows=experiment["historical_windows_intervals"], ewm_span=experiment["ewm_span_intervals"],
                        horizon_minutes=experiment["future_horizon_minutes"])
        try:
            receipt, references, summary, probes = fit_models(
                model_path, manifest, candidates, development, settings, selection_hash,
            )
            write_json(destination / "refit_receipt.json", receipt)
            print("All eight refits reloaded and passed inference checks. Opening historical evaluation.", flush=True)
            outputs = evaluate_historical(root, model_path, selection_hash, receipt, candidates, development,
                                          original, data, experiment, references)
            verify_selection(seal_path, selection_hash)
        finally:
            after = protected_snapshot(root, include_phase11b=True)
            write_json(destination / "artifact_integrity.json",
                       {"before": before, "after": after, "matched": before == after,
                        "selection_file_sha256": selection_hash})
            verify_snapshot(before, after)
        outputs.update(refit_summary=summary, deployment_compatibility=probes)
        scored_elapsed = perf_counter() - started
        for name, table in outputs.items():
            if name == "historical_test_predictions":
                table.to_csv(destination / f"{name}.csv.gz", index=False,
                             compression={"method": "gzip", "compresslevel": 5, "mtime": 0})
            else:
                table.to_csv(destination / f"{name}.csv", index=False)
        write_figures(outputs, root / "outputs/figures/ml_experiments/phase11c")
        write_report(root / "reports/ml_final_model_evaluation.md", outputs, manifest, before, scored_elapsed)
        print(f"Phase 11C completed in {perf_counter() - started:.2f} s. "
              f"{len(outputs['historical_test_predictions']):,} scored predictions. {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        run(ROOT)
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"Phase 11C: {error}\n")


if __name__ == "__main__":
    main()
