"""Run the Phase 7 standalone comparison on a predetermined congested snapshot."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, process_time

import pandas as pd

from src.baselines import BASELINES
from src.entities import ChargingPoint, StationConfig, VehicleRequest, VehicleState, VehicleStatus
from src.fitness import evaluate_policies
from src.forecast_scenarios import ForecastMode, UncertaintyConfig, load_forecast_generator
from src.ga_policies import INITIAL_CHROMOSOME, decode_policies
from src.ga_reporting import write_figures
from src.genetic_algorithm import GAConfig, optimise, random_search
from src.rollout import RolloutContext
from src.simulation import StationSnapshot, first_interval_decisions


ROOT = Path(__file__).resolve().parents[1]
ISSUE = datetime(2025, 1, 6, 17)


def demo_snapshot(station: StationConfig) -> StationSnapshot:
    """An explicit observable fixture with one free point and varied waiting requests."""
    if station.charging_points < 2 or station.interval_minutes != 15:
        raise ValueError("The Phase 7 demonstration fixture needs at least two points and a 15-minute station grid.")
    point_templates = ((18, 5, 90, 11), (11, 4, 60, 7), (6, 1.85, 45, 3.7), (20, 4.5, 135, 11),
                       (12, 2.5, 90, 7), (15, 1, 180, 11), (8, 2.7, 75, 7))
    waiting_templates = ((90, 13, 90, 11), (45, 4.5, 30, 11), (30, 2, 75, 7), (15, 8, 75, 3.7))
    points, connected, waiting = [], [], []
    for index in range(station.charging_points):
        point = ChargingPoint(f"CP-{index+1:02}", station.max_charging_point_power_kw)
        points.append(point)
        if index == station.charging_points - 1:
            break
        energy, delivered, deadline, power = point_templates[index % len(point_templates)]
        admitted = ISSUE - timedelta(hours=1)
        request = VehicleRequest(f"connected-{index+1:02}", admitted - timedelta(minutes=15), energy,
                                 ISSUE + timedelta(minutes=deadline), power)
        point.connected_vehicle_id = request.vehicle_id
        connected.append(VehicleState(request, delivered, admitted, point.charger_id, current_status=VehicleStatus.CHARGING))
    for index, (wait, energy, deadline, power) in enumerate(waiting_templates, start=1):
        request = VehicleRequest(f"waiting-{index:02}", ISSUE - timedelta(minutes=wait), energy,
                                 ISSUE + timedelta(minutes=deadline), power)
        waiting.append(VehicleState(request, current_status=VehicleStatus.WAITING))
    return StationSnapshot(ISSUE, station.station_power_capacity_kw, station.interval_minutes, station.charging_efficiency,
                           tuple(points), tuple(waiting), tuple(connected), 0.0)


def _json(data) -> str:
    return json.dumps(data, indent=2, default=str) + "\n"


def run_demo(root: Path, config: GAConfig, forecast_mode: ForecastMode, scenario_count: int, *, quick: bool):
    station = StationConfig.from_json(root / "config/station_config.json")
    uncertainty = UncertaintyConfig.from_json(root / "config/uncertainty_config.json")
    snapshot = demo_snapshot(station)
    started, forecast_cpu_start = perf_counter(), process_time()
    generator = load_forecast_generator(root, uncertainty, station)
    forecasts = generator.generate(snapshot.current_time, station.stress_daily_arrivals, seed=config.random_seed,
                                   scenario_count=scenario_count, mode=forecast_mode)
    context = RolloutContext.from_forecasts(snapshot, station, forecasts)
    forecast_runtime = perf_counter() - started
    forecast_cpu = process_time() - forecast_cpu_start
    results, costs, first, runtimes = [], [], [], []

    def record(name, score, admissions, allocation, runtime, cpu, evaluations, rollouts, cache_hits=0):
        results.append({"method": name, "fitness": score.fitness, "mean_cost": score.mean_cost, "tail_cost": score.tail_cost})
        costs.extend({"method": name, **asdict(row)} for row in score.scenarios)
        first.extend({"method": name, "decision": "admit", "vehicle_id": vehicle, "queue_rank": index, "power_kw": None}
                     for index, vehicle in enumerate(admissions, start=1))
        first.extend({"method": name, "decision": "power", "vehicle_id": vehicle, "queue_rank": None, "power_kw": power}
                     for vehicle, power in allocation.items())
        runtimes.append({"method": name, "runtime_seconds": runtime, "cpu_seconds": cpu,
                         "unique_chromosome_evaluations": evaluations,
                         "scenario_rollouts": rollouts, "fitness_cache_hits": cache_hits})

    def fixed(name, policies):
        tick, cpu_start = perf_counter(), process_time()
        score = evaluate_policies(context, *policies, config.objective)
        decision = first_interval_decisions(snapshot, station, *policies)
        record(name, score, *decision, perf_counter() - tick, process_time() - cpu_start,
               int(name == "Initial weights"), len(context.cases))

    for index in (0, 1, 4):
        baseline = BASELINES[index]
        fixed(baseline.baseline_id.split("_", 1)[0], (baseline.queue_policy, baseline.power_policy))
    fixed("Initial weights", decode_policies(INITIAL_CHROMOSOME))
    ga = optimise(context, config)
    random = random_search(context, config, ga.unique_evaluations)
    for name, result in (("GA", ga), ("Random search", random)):
        record(name, result.score, result.first_admissions, result.first_power_kw, result.runtime_seconds, result.cpu_seconds,
               result.unique_evaluations, result.scenario_rollouts, result.cache_hits)
    runtimes.append({"method": "Forecast setup", "runtime_seconds": forecast_runtime, "cpu_seconds": forecast_cpu,
                     "unique_chromosome_evaluations": 0, "scenario_rollouts": 0, "fitness_cache_hits": 0})

    relative = Path("ga/quick") if quick else Path("ga")
    destination = root / "outputs/results" / relative
    figures = root / "outputs/figures" / relative
    destination.mkdir(parents=True, exist_ok=True)
    comparison, scenario_costs, decisions = pd.DataFrame(results), pd.DataFrame(costs), pd.DataFrame(first)
    convergence = pd.DataFrame([{"method": "GA", **asdict(row)} for row in ga.history])
    progress = pd.DataFrame([{"method": name, **asdict(row)} for name, result in (("GA", ga), ("Random search", random))
                             for row in result.evaluations])
    for name, frame in (("fitness_comparison", comparison), ("scenario_costs", scenario_costs),
                        ("first_step_decisions", decisions), ("runtime_summary", pd.DataFrame(runtimes)),
                        ("convergence_history", convergence), ("evaluation_progress", progress)):
        frame.to_csv(destination / f"{name}.csv", index=False)

    forecast_rows = [{"scenario_id": case.scenario_id, **asdict(request)} for case in context.cases for request in case.requests]
    pd.DataFrame(forecast_rows, columns=["scenario_id", "vehicle_id", "arrival_time", "requested_energy_kwh",
                                       "departure_deadline", "max_charging_power_kw"]).to_csv(destination / "forecast_requests.csv", index=False)
    windows = [{"scenario_id": case.scenario_id, "weight": 1 / len(context.cases), "arrivals": len(case.requests),
                "rollout_end": case.end_time} for case in context.cases]
    metadata = {"snapshot": asdict(snapshot), "station": asdict(station), "ga_config": asdict(config),
                "forecast_config": asdict(uncertainty), "forecast_mode": str(forecast_mode), "forecast_seed": config.random_seed,
                "nominal_daily_arrivals": station.stress_daily_arrivals, "forecast_cases": windows,
                "forecast_bank_sha256": hashlib.sha256(_json([windows, forecast_rows]).encode()).hexdigest(),
                "deap_version": version("deap"), "quick": quick}
    (destination / "experiment_metadata.json").write_text(_json(metadata), encoding="utf-8")
    (destination / "best_chromosome.json").write_text(_json({
        "initial": INITIAL_CHROMOSOME, "ga": ga.chromosome, "random_search": random.chromosome,
        "fitness": ga.score.fitness, "mean_scenario_cost": ga.score.mean_cost, "tail_scenario_cost": ga.score.tail_cost,
        "first_admissions": ga.first_admissions, "first_power_kw": ga.first_power_kw,
        "unique_evaluations": ga.unique_evaluations, "scenario_rollouts": ga.scenario_rollouts,
        "runtime_seconds": ga.runtime_seconds, "cpu_seconds": ga.cpu_seconds,
    }), encoding="utf-8")
    write_figures(figures, ga, random, comparison, decisions, scenario_costs, station.station_power_capacity_kw)
    print(comparison.to_string(index=False))
    print(f"Matched {ga.unique_evaluations} unique evaluations per search, {ga.scenario_rollouts} rollouts each. "
          f"GA {ga.runtime_seconds:.3f}s wall / {ga.cpu_seconds:.3f}s CPU, "
          f"random search {random.runtime_seconds:.3f}s wall / {random.cpu_seconds:.3f}s CPU. DEAP {version('deap')}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--population-size", type=int)
    parser.add_argument("--generations", type=int)
    parser.add_argument("--scenario-count", type=int)
    parser.add_argument("--forecast-mode", type=ForecastMode, choices=list(ForecastMode), default=ForecastMode.UNCERTAINTY_AWARE)
    args = parser.parse_args()
    try:
        config = GAConfig.from_json(ROOT / "config/ga_config.json")
        population = args.population_size if args.population_size is not None else (8 if args.quick else config.population_size)
        config = replace(config, population_size=population,
                         generations=args.generations if args.generations is not None else (3 if args.quick else config.generations),
                         elite_count=min(config.elite_count, population - 1), tournament_size=min(config.tournament_size, population),
                         random_seed=args.seed if args.seed is not None else config.random_seed)
        forecast_config = UncertaintyConfig.from_json(ROOT / "config/uncertainty_config.json")
        scenarios = args.scenario_count if args.scenario_count is not None else (3 if args.quick else forecast_config.scenario_count)
        run_demo(ROOT, config, args.forecast_mode, scenarios, quick=args.quick)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"GA demonstration failed: {error}\n")


if __name__ == "__main__":
    main()
