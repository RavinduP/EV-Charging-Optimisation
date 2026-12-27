"""Recalibrate the three frozen forecast versions and run bounded demonstrations."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.entities import StationConfig
from src.final_evaluation import exclusive_lock, write_json
from src.forecast_scenarios import UncertaintyConfig
from src.ml_experiments.experiment_data import PHASE_A, development_station_context
from src.ml_experiments.experiment_integrity import protected_snapshot, verify_snapshot
from src.ml_experiments.forecast_comparison import compare_banks
from src.ml_experiments.forecast_provider import (
    DEFAULT, FIXED_CONFIG, FIXED_STATION, REGISTRY_FILE, UNCERTAINTY_DIR, VERSIONS, describe_models,
    load_point_models, registry_entry, shared_fingerprints,
)
from src.ml_experiments.july_calibration import (
    TARGET, calibrate_points, describe_residuals, july_diagnostics, read_july_population,
)
from src.ml_experiments.refit_selection import read_json
from src.ml_experiments.uncertainty_reporting import write_figures, write_report


ROOT = Path(__file__).resolve().parents[1]


def validate_protocol(root, experiment, uncertainty, station):
    old_horizon = read_json(root / "config/rolling_config.json")["forecast_horizon_minutes"]
    if (tuple(experiment["model_versions"]) != VERSIONS or experiment["default_version"] != DEFAULT
            or experiment["uncertainty_config"] != FIXED_CONFIG.as_posix()
            or experiment["station_config"] != FIXED_STATION.as_posix()
            or experiment["forecast_seed"] != uncertainty.random_seed or experiment["forecast_seed"] != 42
            or experiment["horizon_minutes"] != uncertainty.forecast_horizon_minutes
            or old_horizon != uncertainty.forecast_horizon_minutes
            or uncertainty.interval_minutes != station.interval_minutes
            or experiment["stochastic_scenarios"] != uncertainty.scenario_count):
        raise ValueError("Phase 12A must use the original station, uncertainty method and demonstration budgets.")
    midnight = pd.Timestamp(f"{experiment['forecast_issue_date']} {experiment['midnight_issue_time']}")
    if (midnight + pd.Timedelta(minutes=uncertainty.forecast_horizon_minutes)).date() == midnight.date():
        raise ValueError("The additional issue must cross midnight.")


def _phase6_coverage_parity(root, intervals):
    archived = pd.read_csv(root / "outputs/results/uncertainty/heldout_july_coverage.csv").set_index("target").sort_index()
    actual = intervals.loc[intervals.version.eq(DEFAULT) & intervals.scope.eq("phase6_pointwise")].set_index("target").sort_index()
    fields = ["observations", "coverage", "mean_width", "median_width", "mean_pool_clip_share", "nominal_coverage"]
    pd.testing.assert_frame_equal(actual[fields], archived[fields], check_dtype=False, rtol=1e-12, atol=1e-10)


def _calibration_metadata(root, calibration, descriptors, population, config):
    version = calibration.version
    directory = root / UNCERTAINTY_DIR / version
    directory.mkdir(parents=True, exist_ok=True)
    cutoff = pd.Timestamp(config.diagnostic_cutoff)
    pairs = calibration.pairs
    early = pairs.session_start.lt(cutoff)
    completed = pairs.session_end.lt(cutoff)
    counts = dict(calendar_only_demand_rows=len(calibration.demand), operational_demand_rows=len(calibration.operational),
                  paired_july_sessions=len(pairs), early_demand_rows=int(calibration.demand.timestamp.lt(cutoff).sum()),
                  late_demand_rows=int(calibration.demand.timestamp.ge(cutoff).sum()),
                  late_operational_demand_rows=int(calibration.operational.issue_time.ge(cutoff).sum()),
                  early_completed_pairs=int((early & completed).sum()), early_crossing_pairs=int((early & ~completed).sum()),
                  late_completed_pairs=int((~early).sum()), july_stop_crossing_sessions_excluded=population.late_july_labels_excluded)
    if version != DEFAULT:
        for name, frame in calibration.residual_files.items():
            frame.to_csv(directory / name, index=False)
    calibration.operational.to_csv(directory / "operational_july_demand.csv", index=False)
    write_json(directory / "calibration_metadata.json",
               dict(version=version, model_fingerprints={task: row["binary_sha256"] for task, row in descriptors.items()},
                    population=counts, population_fingerprint=population.fingerprint, diagnostic_cutoff=config.diagnostic_cutoff,
                    first_day_semantics="Complete calendar-only point evaluations; no operational issues before training cutoff.",
                    operational_protocol=f"+{config.interval_minutes} through +{config.forecast_horizon_minutes} minutes from disjoint issues",
                    early_session_eligibility="Recorded end strictly before diagnostic cutoff",
                    full_session_eligibility="Recorded end strictly before 2022-08-01",
                    residual_sign="observed minus predicted"))
    original_cutoff = pd.Timestamp(descriptors["demand_calendar"]["training_cutoff_exclusive"])
    train = population.history.loc[population.history.timestamp.lt(original_cutoff)]
    total = int(train.session_start_count.sum())
    days = train.timestamp.dt.normalize().nunique()
    return dict(version=version, **counts, point_training_cutoff=original_cutoff.date().isoformat(),
                pooled_training_days=days, pooled_training_starts=total, pooled_training_daily_mean=total / days)


def run(root):
    started = perf_counter()
    experiment = read_json(root / "config/ml_uncertainty_experiment_config.json")
    uncertainty = UncertaintyConfig.from_json(root / FIXED_CONFIG)
    station = StationConfig.from_json(root / FIXED_STATION)
    boundaries = read_json(root / "config/ml_config.json")["boundaries"]
    cohort = read_json(root / "config/data_config.json")["cohort"]
    validate_protocol(root, experiment, uncertainty, station)
    output = root / PHASE_A / "phase12a"
    with exclusive_lock(output / "phase12a.lock"):
        before = protected_snapshot(root, include_phase11c=True)
        verify_snapshot(read_json(root / PHASE_A / "phase11b/run_plan.json")["inputs"], protected_snapshot(root))
        try:
            population = read_july_population(root, boundaries, cohort, uncertainty)
            summaries, correlations, acf, intervals, biases, intervals_detail, entries = [], [], [], [], [], [], {}
            residuals, paired = [], {}
            for version in VERSIONS:
                print(f"Auditing July populations and predictions for {version}.", flush=True)
                models, descriptors = load_point_models(root, version), describe_models(root, version)
                calibration = calibrate_points(root, version, models, descriptors, population, uncertainty)
                diagnostics, scores, bias = july_diagnostics(calibration, uncertainty)
                intervals.extend(scores)
                intervals_detail.append(diagnostics)
                biases.extend(bias)
                residuals.extend(describe_residuals(calibration))
                values = calibration.pairs[["residual_energy", "residual_duration"]]
                correlations.append(dict(version=version, paired_sessions=len(values), pearson=values.corr().iloc[0, 1],
                                         spearman=values.rank().corr().iloc[0, 1]))
                paired[version] = calibration
                for lag in range(1, 1440 // uncertainty.interval_minutes + 1):
                    acf.append(dict(version=version, lag_intervals=lag, lag_minutes=lag * uncertainty.interval_minutes,
                                    paired_bins=len(calibration.demand) - lag, autocorrelation=calibration.demand.residual.autocorr(lag)))
                summaries.append(_calibration_metadata(root, calibration, descriptors, population, uncertainty))
                entries[version] = registry_entry(root, version, uncertainty)
            intervals = pd.DataFrame(intervals)
            _phase6_coverage_parity(root, intervals)
            station_features = development_station_context(root, asdict(uncertainty))
            write_json(root / REGISTRY_FILE, dict(schema_version=1, default_version=DEFAULT, versions=entries,
                       shared_sha256=shared_fingerprints(root), station=asdict(station), station_model_context=station_features,
                       scaling_source_training_cutoff=boundaries["selection_start"], phase6_parity_verified=True))
            outputs = compare_banks(root, experiment, station)
            outputs.update(calibration_population_summary=pd.DataFrame(summaries), residual_summary=pd.DataFrame(residuals),
                           paired_residual_correlation=pd.DataFrame(correlations), demand_residual_autocorrelation=pd.DataFrame(acf),
                           july_interval_coverage=intervals, july_interval_width=intervals.drop(columns=["coverage", "coverage_gap", "covered"]),
                           raw_vs_calibrated_bias=pd.DataFrame(biases), july_interval_observations=pd.concat(intervals_detail, ignore_index=True))
        finally:
            after = protected_snapshot(root, include_phase11c=True)
            write_json(output / "artifact_integrity.json", dict(before=before, after=after, matched=before == after))
            verify_snapshot(before, after)
        for name, table in outputs.items():
            table.to_csv(output / f"{name}.csv", index=False)
        write_figures(root / "outputs/figures/ml_experiments/phase12a", outputs, paired)
        write_report(root / "reports/ml_uncertainty_comparison.md", outputs, station, uncertainty,
                     station_features, before, perf_counter() - started)
        if not outputs["constraint_audit"].violations.eq(0).all():
            raise RuntimeError("Review the recorded physical constraint violations before using these forecasts.")
        print(f"Phase 12A completed in {perf_counter()-started:.2f} s. "
              f"{len(population.demand):,} pooled demand bins and {len(population.sessions):,} paired sessions per version.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        run(ROOT)
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"Phase 12A: {error}\n")


if __name__ == "__main__":
    main()
