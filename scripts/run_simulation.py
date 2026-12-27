"""Run a reference station scenario from the project root."""

import argparse
from pathlib import Path

from src.entities import StationConfig
from src.scenario_generator import DEMAND_LEVELS, generate_informed_scenario, load_training_calibration, make_demo
from src.simulation import simulate
from src.simulation_reporting import write_simulation_outputs


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "data/processed/simulation_calibration_train.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("demo", *DEMAND_LEVELS), required=True)
    parser.add_argument("--seed", type=int, help="Random seed for a data-informed scenario.")
    parser.add_argument("--config", type=Path, default=ROOT / "config/station_config.json", help="Station settings JSON.")
    args = parser.parse_args()
    if args.scenario == "demo" and args.seed is not None:
        parser.error("The handcrafted demo does not use a seed.")

    try:
        config = StationConfig.from_json(args.config)
        if args.scenario == "demo":
            scenario = make_demo(config)
        else:
            seed = config.random_seed if args.seed is None else args.seed
            if 1000 <= seed <= 1019:
                raise ValueError("Seeds 1000–1019 are reserved for the dedicated Phase 9 runner.")
            scenario = generate_informed_scenario(args.scenario, config, load_training_calibration(CALIBRATION), seed=seed)
        result = simulate(scenario.requests, config, start_time=scenario.start_time, end_time=scenario.end_time)
        run_dir = Path(scenario.name)
        if scenario.seed is not None:
            run_dir /= f"seed_{scenario.seed}"
        results_dir = ROOT / "outputs/results/simulation" / run_dir
        figure_dir = ROOT / "outputs/figures/simulation" / run_dir
        metrics = write_simulation_outputs(scenario, result, results_dir, figure_dir)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Simulation failed: {error}\n")

    print(f"{scenario.name}: {metrics['fully_satisfied_vehicles']}/{metrics['arrivals']} satisfied, "
          f"{metrics['left_without_admission']} left the queue, {metrics['total_unmet_energy_kwh']:.2f} kWh unmet, "
          f"{metrics['constraint_violations']} constraint violations.")
    print(f"Results: {results_dir.relative_to(ROOT)}")
    print(f"Figures: {figure_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
