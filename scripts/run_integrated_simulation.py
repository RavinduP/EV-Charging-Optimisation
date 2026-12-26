"""Run matched full-day development comparisons from the project root."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from src.forecast_scenarios import validate_forecast_seed
from src.integration_experiments import BASELINE_BY_ID, DEFAULT_METHODS, ROLLING_BY_ID, run_experiments
from src.integration_reporting import export_figures
from src.rolling_optimizer import RollingConfig

LEVELS = ("low", "normal", "high", "stress")
METHOD_IDS = {name.split("_", 1)[0]: name for name in (*BASELINE_BY_ID, *ROLLING_BY_ID)}


def _method_id(value):
    name = METHOD_IDS.get(value.upper(), value.upper())
    if name not in METHOD_IDS.values():
        raise argparse.ArgumentTypeError(f"Choose a method from {', '.join(METHOD_IDS)}.")
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenarios", choices=LEVELS, nargs="+", default=LEVELS)
    parser.add_argument("--methods", type=_method_id, nargs="+", default=DEFAULT_METHODS)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--quick", action="store_const", const="quick", dest="budget")
    profiles.add_argument("--budget", choices=("quick", "rolling", "full"), dest="budget")
    parser.set_defaults(budget="rolling")
    parser.add_argument("--population-size", type=int)
    parser.add_argument("--generations", type=int)
    parser.add_argument("--scenario-count", type=int)
    args = parser.parse_args()
    levels = tuple(dict.fromkeys(args.scenarios))
    methods = tuple(dict.fromkeys(args.methods))
    root = Path(__file__).resolve().parents[1]
    rolling = RollingConfig.from_json(root / "config/rolling_config.json")
    budget = rolling.budgets[args.budget]
    overrides = {name: getattr(args, name) for name in ("population_size", "generations", "scenario_count")
                 if getattr(args, name) is not None}
    if args.population_size is not None:
        overrides.update(elite_count=min(budget.elite_count, args.population_size - 1),
                         tournament_size=min(budget.tournament_size, args.population_size))
    try:
        validate_forecast_seed(args.seed)
        budget = replace(budget, **overrides)
    except ValueError as error:
        parser.error(str(error))
    output = Path("integration")
    reference_run = args.seed == 42 and methods == DEFAULT_METHODS and not overrides
    pilot = reference_run and levels == LEVELS and args.budget == "rolling"
    if reference_run and levels == ("low", "stress") and args.budget == "quick":
        output /= "quick"
    elif not pilot:
        settings = (levels, methods, args.budget, asdict(budget))
        token = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
        output /= f"{args.budget}_{args.seed}_{token}"
    print(f"Development seed {args.seed}, {args.budget} budget: {asdict(budget)}", flush=True)
    tables, destination = run_experiments(root, levels, methods, args.seed, rolling, budget, output)
    starting = perf_counter()
    metadata_path = destination / "experiment_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    figure_dir = root / "outputs/figures" / output
    export_figures(tables, figure_dir, root / "outputs/results/integration/budget_benchmark.csv",
                   metadata["station"]["station_power_capacity_kw"])
    metadata.update(budget_profile=args.budget, command_options=vars(args), figure_export_seconds=perf_counter() - starting)
    metadata["experiment_wall_seconds"] = metadata["wall_before_figures_seconds"] + metadata["figure_export_seconds"]
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {destination}\nFigures: {figure_dir}", flush=True)


if __name__ == "__main__":
    main()
