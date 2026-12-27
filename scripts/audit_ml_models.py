"""Run Phase 11A inference, development diagnostics and feature preparation."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.ml_experiments.audit import audit_models, inspect_cohort
from src.ml_experiments.diagnostics import demand_diagnostics, residual_diagnostics, session_diagnostics
from src.ml_experiments.feature_registry import feature_blocks, inventory, leakage_audit
from src.ml_experiments.plan import candidate_plan
from src.ml_experiments.preparation import demand_grid, eligible_sessions, prepare_tables, summarize_blocks
from src.ml_experiments.reporting import write_figures, write_report


ROOT = Path(__file__).resolve().parents[1]


def _config(root, name):
    return json.loads((root / "config" / f"{name}.json").read_text(encoding="utf-8"))


def run(root):
    experiment = _config(root, "ml_experiment_config")
    original = _config(root, "ml_config")
    settings = _config(root, "data_config")
    forecast = settings["forecast"]
    if (experiment["interval_minutes"] != forecast["interval_minutes"] or experiment["interval_minutes"] != 15
            or experiment["future_horizon_minutes"] != _config(root, "rolling_config")["forecast_horizon_minutes"]
            or experiment["future_horizon_minutes"] != 120):
        raise ValueError("Phase 11A requires the existing quarter-hour grid and two-hour forecast horizon.")

    cohort, quality, raw = inspect_cohort(root, settings, original["boundaries"])
    tasks, audit, predictions, feature_distribution, original_counts = audit_models(root, original, forecast)
    demand = demand_grid(tasks["demand_calendar"], cohort, original["boundaries"], forecast)
    sessions = eligible_sessions(cohort)
    stop = pd.Timestamp(original["boundaries"]["calibration_start"])
    labelled = sessions.loc[sessions.session_end.lt(stop)]
    june = pd.Timestamp(original["boundaries"]["selection_start"])
    phase_five_rows = labelled.loc[labelled.session_start.ge(june) | labelled.session_end.lt(june)]
    for task in ("energy", "duration"):
        data = tasks[task]
        expected = pd.concat([data.partitions[key] for key in ("train", "selection")])
        if set(expected["source_row_id"]) != set(phase_five_rows["source_row_id"]):
            raise ValueError(f"Development session population differs from original {task} eligibility.")

    demand_stats, profile, series = demand_diagnostics(demand)
    session_stats, relationship = session_diagnostics(labelled, experiment["minimum_group_rows"])
    target_stats = pd.concat([demand_stats, session_stats], ignore_index=True)
    residuals, extreme = residual_diagnostics(predictions, experiment["high_target_quantile"])
    tables, counts, baseline = prepare_tables(demand, sessions, forecast, original, experiment)
    registry = inventory(forecast, experiment)
    blocks = feature_blocks(forecast, experiment)
    results = root / "outputs/results/ml_experiments"
    figures = root / "outputs/figures/ml_experiments"
    prepared = root / "data/processed/ml_experiments"
    for path in (results, figures, prepared, root / "models/experiments"):
        path.mkdir(parents=True, exist_ok=True)
    exports = {
        "original_model_audit": audit,
        "feature_inventory": registry,
        "feature_leakage_audit": leakage_audit(registry),
        "target_statistics": target_stats,
        "demand_profile": profile,
        "residual_analysis": residuals,
        "data_split_summary": pd.concat([original_counts.assign(fold="phase_5"), counts], ignore_index=True),
        "candidate_model_plan": candidate_plan(experiment),
        "feature_set_summary": summarize_blocks(blocks),
        "dataset_quality": quality,
        "original_feature_distributions": feature_distribution,
        "energy_duration_relationship": relationship,
        "extreme_residuals": extreme,
        "baseline_sanity": baseline,
    }
    for name, table in exports.items():
        table.to_csv(results / f"{name}.csv", index=False)
    for (fold, task), parts in tables.items():
        directory = prepared / fold / task
        directory.mkdir(parents=True, exist_ok=True)
        for role, frame in parts.items():
            frame.to_csv(directory / f"{role}.csv.gz", index=False,
                         compression={"method": "gzip", "compresslevel": 5, "mtime": 0})
    write_figures(figures, series, profile, labelled, predictions)
    write_report(root / "reports/ml_feature_experiments.md", experiment, original["boundaries"], raw, quality, audit,
                 target_stats, profile, relationship, residuals, counts, baseline)
    print(f"Phase 11A audited {len(tasks)} frozen models and prepared {len(tables)} task-fold combinations.")
    print(f"Exported {len(exports)} tables, {sum(map(len, tables.values()))} feature files and 9 figures in PNG and SVG.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        run(ROOT)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Phase 11A audit failed: {error}\n")


if __name__ == "__main__":
    main()
