"""Validate the completed Phase 9 inventory and publish statistics, figures and report."""

import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.final_evaluation import (
    atomic_write, exclusive_lock, expected_keys, export_completed, freeze_protocol, read_json, read_protocol,
    record_progress, write_json,
)
from src.final_reporting import export_figures, render_report
from src.statistical_analysis import Bootstrap, algorithm_rankings, compare_runs, describe_runs, require_matched, runtime_analysis


ROOT = Path(__file__).resolve().parents[1]


def _export_frame(folder, name, frame):
    atomic_write(folder / f"{name}.csv", frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def _wall_span(folder):
    starts, ends = [], []
    for path in (folder / "attempts").glob("*/*/*/*.json"):
        attempt = read_json(path)
        starts.append(datetime.fromisoformat(attempt["started_utc"]))
        if attempt["status"] == "completed":
            ends.append(datetime.fromisoformat(attempt["ended_utc"]))
    return (max(ends) - min(starts)).total_seconds() if starts and ends else None


def _verified_runs(folder, primary, keys, fingerprint, progress):
    if progress["missing_runs"]:
        raise ValueError(f"Incomplete experiment: {progress['completed_runs']}/{len(keys)} completed. "
                         f"Missing keys are listed in {folder / 'progress_manifest.json'}.")
    export_completed(folder, primary, keys, fingerprint)
    runs = pd.read_csv(folder / "final_run_metrics.csv")
    require_matched(runs, keys)
    audit = pd.read_csv(folder / "constraint_audit.csv")
    if len(audit) != len(keys) or not audit["passed"].all() or runs["constraint_violations"].ne(0).any():
        raise ValueError("The final constraint audit did not pass. See constraint_audit.csv.")
    return runs


def _random_comparison(destination, protocol, fingerprint, runs, bootstrap):
    folder = destination / "random_comparator"
    keys = expected_keys(protocol, random=True)
    progress = record_progress(folder, keys, fingerprint, export=True) if folder.exists() else {"missing_runs": keys}
    if progress["missing_runs"]:
        remaining = len(progress["missing_runs"])
        return {"completed": len(keys) - remaining, "expected": len(keys)}
    random_runs = _verified_runs(folder, destination, keys, fingerprint, progress)
    reference = protocol["random_comparator"]["reference"]
    matched = pd.concat([runs[runs["scenario"].eq("stress") & runs["method"].eq(reference)], random_runs])
    all_keys = keys + [(level, seed, reference) for level, seed, _ in keys]
    require_matched(matched, all_keys)
    comparisons = compare_runs(matched, protocol, bootstrap, random=True)
    comparisons["absolute_improvement"] = comparisons["signed_improvement"]
    _export_frame(folder, "paired_comparisons", comparisons)
    _export_frame(folder, "runtime_analysis", runtime_analysis(matched))
    contexts = pd.read_csv(folder / "matched_random_contexts.csv")
    if not (contexts["unique_evaluations"].eq(contexts["shadow_evaluations"]).all()
            and contexts["scenario_rollouts"].eq(contexts["shadow_rollouts"]).all()):
        raise ValueError("R5 and its shadow GA have unmatched budgets.")
    delta = contexts["forecast_fitness"] - contexts["shadow_fitness"]
    return {"completed": len(keys), "expected": len(keys), "comparisons": comparisons,
            "contexts": len(contexts), "wins": int(delta.lt(-bootstrap.tie_tolerance).sum()),
            "ties": int(delta.abs().le(bootstrap.tie_tolerance).sum()), "losses": int(delta.gt(bootstrap.tie_tolerance).sum()),
            "evaluations": int(contexts["unique_evaluations"].sum()), "rollouts": int(contexts["scenario_rollouts"].sum()),
            "shadow_seconds": float(random_runs["shadow_seconds"].sum()),
            "optimizer_seconds": float(random_runs["optimizer_seconds"].sum()), "wall_span": _wall_span(folder)}


def analyse(root):
    begin = perf_counter()
    destination = root / "outputs/results/final"
    protocol = read_protocol(root)
    with exclusive_lock(destination / "evaluation.lock"):
        metadata = freeze_protocol(root, destination, protocol, allow_create=False)
        fingerprint = metadata["protocol_sha256"]
        keys = expected_keys(protocol)
        progress = record_progress(destination, keys, fingerprint, export=True)
        runs = _verified_runs(destination, destination, keys, fingerprint, progress)
        bootstrap = Bootstrap(**protocol["bootstrap"])
        summary = describe_runs(runs, bootstrap)
        comparisons = compare_runs(runs, protocol, bootstrap)
        comparisons["absolute_improvement"] = comparisons["signed_improvement"]
        ablations = comparisons[comparisons["question"].isin(["RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6"])]
        rankings = algorithm_rankings(summary, bootstrap.tie_tolerance)
        runtime = runtime_analysis(runs)
        mean_ci = summary[["scenario", "method", "metric", "n_runs", "mean", "ci_low", "ci_high"]].rename(
            columns={"n_runs": "n_seeds", "mean": "estimate"}).assign(interval_type="mean")
        paired_ci = comparisons[["scenario", "method", "reference", "metric", "n_pairs", "mean_difference",
                                 "ci_low", "ci_high", "is_primary"]].rename(columns={"n_pairs": "n_seeds",
                                 "mean_difference": "estimate"}).assign(interval_type="paired_mean_difference")
        ci = pd.concat([mean_ci, paired_ci], ignore_index=True)
        for name, frame in (("final_summary", summary), ("paired_comparisons", comparisons),
                            ("ablation_results", ablations), ("confidence_intervals", ci),
                            ("algorithm_rankings", rankings), ("runtime_analysis", runtime)):
            _export_frame(destination, name, frame)
        stochastic = pd.read_csv(destination / "stochastic_bank_ids.csv")
        paired_banks = stochastic.pivot(index=["scenario", "seed", "issue_time"], columns="method", values="bank_id").dropna()
        if paired_banks.nunique(axis=1).ne(1).any():
            raise ValueError("The stochastic methods have unmatched banks at the same issue time.")
        random = _random_comparison(destination, protocol, fingerprint, runs, bootstrap)
        trace = pd.read_csv(destination / "representative_intervals.csv")
        station = read_json(root / protocol["station_config"])
        export_figures(runs, summary, comparisons, trace, station["station_power_capacity_kw"], root / "outputs/figures/final")
        wall = _wall_span(destination)
        report = render_report(runs, summary, comparisons, rankings, runtime, random, len(paired_banks), wall, progress)
        atomic_write(root / "reports/final_evaluation_report.md", report.encode("utf-8"))
        preflight = read_json(destination / "preflight_verification.json")
        write_json(destination / "experiment_metadata.json", {**metadata, "primary_completed_runs": len(runs),
                   "primary_wall_span_seconds": wall, "primary_failed_attempts": len(progress["failed_attempts"]),
                   "preflight": preflight, "matched_stochastic_issue_banks": len(paired_banks),
                   "analysis_seconds": perf_counter() - begin, "random_completed_runs": random["completed"]})
    print(f"Published Phase 9 analysis for {len(runs)} complete runs and {len(comparisons)} paired estimates.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        analyse(ROOT)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Analysis stopped: {error}\n")


if __name__ == "__main__":
    main()
