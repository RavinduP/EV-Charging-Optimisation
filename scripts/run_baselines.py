"""Run conventional baselines against shared requests and observation windows."""

import argparse
import hashlib
import json
import platform
from dataclasses import asdict, fields
from pathlib import Path

import pandas as pd

from src.baseline_reporting import write_pilot_figures, write_stress_trajectory
from src.baselines import (
    B1, BASELINES, REGRESSION_SEED, RESERVED_FINAL_SEEDS, compare_phase3_metrics,
    paired_comparisons, run_baseline_suite, summarize_runs,
)
from src.entities import StationConfig, VehicleRequest
from src.metrics import vehicle_results
from src.scenario_generator import DEMAND_LEVELS, generate_informed_scenario, load_training_calibration


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = Path("data/processed/simulation_calibration_train.csv")
RESULTS = Path("outputs/results/baselines")
FIGURES = Path("outputs/figures/baselines")


def validate_experiment(scenarios: list[str], seeds: range) -> None:
    if not scenarios or len(set(scenarios)) != len(scenarios) or not set(scenarios).issubset(DEMAND_LEVELS):
        raise ValueError("Choose distinct scenarios from low, normal, high and stress.")
    if not seeds or seeds.start < 0:
        raise ValueError("The seed start must be nonnegative and the number of seeds positive.")
    if any(seed in seeds for seed in RESERVED_FINAL_SEEDS):
        raise ValueError("Seeds 1000–1019 are reserved for final evaluation after Phase 4.")
    if REGRESSION_SEED in seeds and len(seeds) != 1:
        raise ValueError("Run seed 42 separately as a Phase 3 regression check.")


def _check_regression(root: Path, row: dict, config: StationConfig) -> list[dict]:
    reference_path = root / "outputs/results/simulation" / row["scenario"] / "seed_42/summary_metrics.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if (reference["config"] != json.loads(json.dumps(asdict(config)))
            or row["start_time"].isoformat(sep=" ") != reference["start_time_inclusive"]
            or row["end_time"].isoformat(sep=" ") != reference["end_time_exclusive_for_charging"]):
        raise ValueError(f"The {row['scenario']} seed 42 station settings or window differ from Phase 3.")
    return compare_phase3_metrics(row, reference["metrics"])


def run_experiments(root: Path, scenarios: list[str], seeds: range) -> pd.DataFrame:
    """Generate each case once, run all six policies, and persist compact results."""
    validate_experiment(scenarios, seeds)
    config = StationConfig.from_json(root / "config/station_config.json")
    calibration = load_training_calibration(root / CALIBRATION)
    regression = list(seeds) == [REGRESSION_SEED]
    prefix = "seed42" if regression else "pilot"
    rows, inputs, checks, stress_intervals, stress_vehicles = [], [], [], [], []
    for seed in seeds:
        for name in scenarios:
            scenario = generate_informed_scenario(name, config, calibration, seed=seed)
            identifiers = {"scenario": name, "seed": seed}
            inputs.extend({**identifiers, "input_type": scenario.input_type, "calibration_source_row_id": source_id,
                           **asdict(request)} for request, source_id in zip(
                               scenario.requests, scenario.calibration_source_rows, strict=True,
            ))
            for row, result in run_baseline_suite(scenario, config):
                rows.append(row)
                if regression and row["baseline_id"] == B1:
                    checks.extend(_check_regression(root, row, config))
                if regression and name == "stress":
                    run_id = {**identifiers, "baseline_id": row["baseline_id"]}
                    stress_intervals.extend({**run_id, **asdict(interval)} for interval in result.intervals)
                    stress_vehicles.extend({**run_id, **asdict(vehicle)} for vehicle in vehicle_results(result))

    destination, figures = root / RESULTS, root / FIGURES
    destination.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    input_columns = ["scenario", "seed", "input_type", "calibration_source_row_id", *[item.name for item in fields(VehicleRequest)]]
    pd.DataFrame(inputs, columns=input_columns).to_csv(destination / f"{prefix}_scenario_requests.csv", index=False)
    settings = {
        "experiment": prefix, "scenarios": scenarios, "seeds": list(seeds),
        "reserved_final_seeds": list(RESERVED_FINAL_SEEDS), "station_config": asdict(config),
        "calibration_file": CALIBRATION.as_posix(), "calibration_rows": len(calibration),
        "calibration_sha256": hashlib.sha256((root / CALIBRATION).read_bytes()).hexdigest(),
        "scenario_generator": "generate_informed_scenario with paired training rows sampled with replacement",
        "observation_window": "Full synthetic arrival day through latest deadline, shared within each scenario and seed",
        "runtime_scope": "Wall-clock time for simulate, including event recording and excluding metrics and I/O",
        "python_version": platform.python_version(),
        "baselines": {baseline.baseline_id: {"queue": baseline.queue_policy.__name__, "power": baseline.power_policy.__name__}
                      for baseline in BASELINES},
    }
    (destination / f"{prefix}_settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    if regression:
        runs.to_csv(destination / "seed42_run_metrics.csv", index=False)
        regression_results = pd.DataFrame(checks)
        regression_results.to_csv(destination / "seed42_regression.csv", index=False)
        passed = int(regression_results["passed"].sum())
        print(f"Seed 42 Phase 3 checks: {passed}/{len(checks)} passed.")
        if passed != len(checks):
            raise ValueError("Seed 42 regression differs from Phase 3. See seed42_regression.csv.")
        if stress_intervals:
            interval_table = pd.DataFrame(stress_intervals)
            interval_table.to_csv(destination / "stress_seed42_intervals.csv", index=False)
            pd.DataFrame(stress_vehicles).to_csv(destination / "stress_seed42_vehicles.csv", index=False)
            write_stress_trajectory(interval_table, config.station_power_capacity_kw, figures)
    else:
        summary = summarize_runs(runs)
        runs.to_csv(destination / "baseline_run_metrics.csv", index=False)
        summary.to_csv(destination / "baseline_summary.csv", index=False)
        paired_comparisons(runs).to_csv(destination / "paired_comparisons.csv", index=False)
        write_pilot_figures(runs, summary, figures)

    print(f"Completed {len(runs)} {prefix} runs on {len(scenarios) * len(seeds)} shared request sets. "
          f"Constraint violations: {int(runs['constraint_violations'].sum())}.")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+", choices=DEMAND_LEVELS, required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--num-seeds", type=int, required=True)
    args = parser.parse_args()
    try:
        run_experiments(ROOT, args.scenarios, range(args.seed_start, args.seed_start + args.num_seeds))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Baseline experiment failed: {error}\n")


if __name__ == "__main__":
    main()
