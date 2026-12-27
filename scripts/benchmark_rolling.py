"""Measure quick, rolling and full search on two predetermined decision contexts."""

import argparse
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pandas as pd

from scripts.run_ga_demo import demo_snapshot
from src.entities import StationConfig
from src.fitness import aggregate_costs, evaluate_policies
from src.forecast_scenarios import ForecastMode, UncertaintyConfig, load_forecast_generator, validate_forecast_seed
from src.ga_policies import decode_policies
from src.genetic_algorithm import GAConfig, optimise
from src.rolling_optimizer import ForecastCache, RollingConfig, stream_seed
from src.rollout import RolloutContext


ROOT = Path(__file__).resolve().parents[1]


def _shift_snapshot(snapshot, offset):
    def vehicle(state):
        request = replace(state.request, arrival_time=state.request.arrival_time + offset,
                          departure_deadline=state.request.departure_deadline + offset)
        return replace(state, request=request, connection_time=None if state.connection_time is None else state.connection_time + offset)

    return replace(snapshot, current_time=snapshot.current_time + offset,
                   waiting_vehicles=tuple(map(vehicle, snapshot.waiting_vehicles)),
                   connected_vehicles=tuple(map(vehicle, snapshot.connected_vehicles)))


def benchmark(root: Path, seed: int):
    validate_forecast_seed(seed)
    station = StationConfig.from_json(root / "config/station_config.json")
    rolling = RollingConfig.from_json(root / "config/rolling_config.json")
    base = GAConfig.from_json(root / "config/ga_config.json")
    forecast_setup = UncertaintyConfig.from_json(root / "config/uncertainty_config.json")
    generator = load_forecast_generator(root, forecast_setup, station)
    evening = demo_snapshot(station)
    stop = evening.current_time.replace(hour=0) + timedelta(days=1)
    cache = ForecastCache(generator, station, seed, station.stress_daily_arrivals, stop, rolling.forecast_horizon_minutes)
    reference_size = max(item.scenario_count for item in rolling.budgets.values())
    if reference_size < 2:
        raise ValueError("The benchmark requires at least two cases to compare tail estimates.")
    rows = []
    for label, snapshot in (("morning", _shift_snapshot(evening, -timedelta(hours=9))), ("evening", evening)):
        bank, seconds, _ = cache.get(snapshot.current_time, ForecastMode.UNCERTAINTY_AWARE, reference_size)
        reference = RolloutContext(snapshot, station, bank.cases)
        evolution_seed = stream_seed("evolution", seed, snapshot.current_time, cache.nominal)
        for name, budget in rolling.budgets.items():
            print(f"Benchmark {label} {name}: {budget.population_size} individuals, {budget.generations} generations, "
                  f"{budget.scenario_count} forecast cases.", flush=True)
            context = RolloutContext(snapshot, station, bank.cases[:budget.scenario_count])
            cfg = budget.apply(base, seed=evolution_seed, risk=rolling.risk_weight)
            result = optimise(context, cfg)
            common = (result.score if len(context.cases) == reference_size else
                      evaluate_policies(reference, *decode_policies(result.chromosome), cfg.objective))
            half = reference_size // 2
            first = aggregate_costs([case.cost for case in common.scenarios[:half]], cfg.objective)[2]
            second = aggregate_costs([case.cost for case in common.scenarios[half:]], cfg.objective)[2]
            rows.append({"context": label, "issue_time": snapshot.current_time, "budget": name, "seed": seed,
                         "forecast_seed": bank.seed, "evolution_seed": evolution_seed, "bank_id": bank.bank_id,
                         "shared_forecast_seconds": seconds, "population_size": budget.population_size,
                         "generations": budget.generations, "search_scenarios": budget.scenario_count,
                         "search_fitness": result.score.fitness, "search_tail": result.score.tail_cost,
                         "reference_fitness": common.fitness, "reference_mean": common.mean_cost,
                         "reference_tail": common.tail_cost, "first_half_tail": first, "second_half_tail": second,
                         "scenarios_in_reference": reference_size,
                         "tail_half_absolute_difference": abs(first - second), "runtime_seconds": result.runtime_seconds,
                         "cpu_seconds": result.cpu_seconds, "unique_evaluations": result.unique_evaluations,
                         "rollouts": result.scenario_rollouts, "genes": result.chromosome})
            print(f"  {result.runtime_seconds:.2f}s, {result.scenario_rollouts} rollouts, common-bank fitness {common.fitness:.6f}", flush=True)
    table = pd.DataFrame(rows)
    full = table.loc[table["budget"].eq("full")].set_index("context")["reference_fitness"]
    table["fitness_difference_from_full"] = table["reference_fitness"] - table["context"].map(full)
    folder = root / "outputs/results/integration"
    if seed != 42:
        folder /= f"benchmark_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "budget_benchmark.csv", index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        benchmark(ROOT, args.seed)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Rolling benchmark failed: {error}\n")


if __name__ == "__main__":
    main()
