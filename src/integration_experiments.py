"""Compare rolling policies and conventional baselines on matched realised days."""

import json
from dataclasses import asdict, fields
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.baselines import BASELINES, baseline_metrics
from src.entities import StationConfig, VehicleRequest
from src.fitness import ObjectiveConfig
from src.forecast_scenarios import UncertaintyConfig, load_forecast_generator, validate_forecast_seed
from src.genetic_algorithm import GAConfig
from src.metrics import vehicle_results
from src.rolling_controller import RollingController
from src.rolling_optimizer import GA_METHODS, RANDOM_METHOD, ForecastCache, RollingConfig, SearchBudget
from src.scenario_generator import Scenario, generate_informed_scenario, load_training_calibration
from src.simulation import SimulationResult, simulate


BASELINE_BY_ID = {baseline.baseline_id: baseline for baseline in BASELINES}
ROLLING_BY_ID = {method.name: method for method in (*GA_METHODS, RANDOM_METHOD)}
DEFAULT_METHODS = (*BASELINE_BY_ID, *(method.name for method in GA_METHODS))
OUTCOMES = ("arrivals", "admitted_vehicles", "left_without_admission", "fully_satisfied_vehicles", "unsatisfied_vehicles",
            "incomplete_charging_departures", "fully_satisfied_percentage", "average_wait_all_minutes",
            "median_wait_all_minutes", "p95_wait_all_minutes", "maximum_wait_minutes", "total_requested_energy_kwh",
            "total_delivered_energy_kwh", "total_unmet_energy_kwh", "unmet_energy_proportion",
            "charging_point_utilization_percentage", "peak_charging_power_kw", "average_charging_power_kw",
            "peak_waiting_queue_length", "constraint_violations", "realized_service_cost")
RUNTIME_COLS = ("decision_boundaries", "optimizations_triggered", "optimizations_skipped", "queue_triggers", "power_triggers",
                "forecast_cache_hits", "forecast_seconds", "optimizer_seconds", "mean_optimizer_seconds",
                "max_optimizer_seconds", "shadow_seconds", "optimizer_callback_seconds", "simulator_seconds",
                "metric_seconds", "total_wall_seconds", "unique_evaluations", "scenario_rollouts", "fitness_cache_hits",
                "shadow_evaluations", "shadow_rollouts")


def realised_metrics(result: SimulationResult, objective: ObjectiveConfig) -> dict:
    values = baseline_metrics(result)
    waits = [vehicle.waiting_time_minutes for vehicle in vehicle_results(result)]
    arrivals = values["arrivals"]
    unsatisfied = arrivals - values["fully_satisfied_vehicles"]
    values.update(median_wait_all_minutes=float(np.median(waits)) if waits else 0.0, unsatisfied_vehicles=unsatisfied,
                  realized_service_cost=objective.cost(values["average_wait_all_minutes"], values["p95_wait_all_minutes"],
                                                       values["unmet_energy_proportion"], unsatisfied / arrivals if arrivals else 0.0))
    return {name: values[name] for name in OUTCOMES}


def run_realised_day(scenario: Scenario, station: StationConfig, queue_policy, power_policy) -> SimulationResult:
    """Keep the immutable realised request set at the existing simulator entry point."""
    return simulate(scenario.requests, station, start_time=scenario.start_time, end_time=scenario.end_time,
                    queue_policy=queue_policy, power_policy=power_policy)


def _runtime(result, decisions, simulation_seconds, metric_seconds):
    triggered = [row for row in decisions if row["triggered"]]
    optimizer = [row["optimizer_seconds"] for row in triggered]
    forecast = sum(row["forecast_seconds"] for row in triggered)
    callbacks = sum(row["optimization_callback_seconds"] for row in triggered)
    return {"decision_boundaries": len(result.intervals), "optimizations_triggered": len(triggered),
            "optimizations_skipped": len(decisions) - len(triggered),
            "queue_triggers": sum(row["reason"] == "queue_competition" for row in triggered),
            "power_triggers": sum(row["reason"] == "power_competition" for row in triggered),
            "forecast_cache_hits": sum(row["forecast_cache_hit"] for row in triggered), "forecast_seconds": forecast,
            "optimizer_seconds": sum(optimizer), "mean_optimizer_seconds": sum(optimizer) / len(optimizer) if optimizer else 0.0,
            "max_optimizer_seconds": max(optimizer, default=0.0), "shadow_seconds": sum(row["shadow_seconds"] for row in triggered),
            "optimizer_callback_seconds": callbacks, "simulator_seconds": max(0.0, simulation_seconds - forecast - callbacks),
            "metric_seconds": metric_seconds, "total_wall_seconds": simulation_seconds + metric_seconds,
            **{key: sum(row[key] for row in triggered) for key in (
                "unique_evaluations", "scenario_rollouts", "fitness_cache_hits", "shadow_evaluations", "shadow_rollouts",
            )}}


def paired_outcomes(runs: pd.DataFrame) -> pd.DataFrame:
    """Report matched method-minus-reference differences in the original units."""
    keys = ["scenario", "seed"]
    outcomes = ["realized_service_cost", "fully_satisfied_percentage", "average_wait_all_minutes",
                "p95_wait_all_minutes", "total_unmet_energy_kwh", "left_without_admission"]
    result = []
    ids = runs["method"].unique()
    references = ("B1_", "B2_", "G0_", "G2_", "G3_", "G4_")
    if RANDOM_METHOD.name in ids:
        references += ("G5_",)
    for start in references:
        reference = next((name for name in ids if name.startswith(start)), None)
        if reference is None:
            continue
        rhs = runs.loc[runs["method"].eq(reference), keys + outcomes]
        lhs = runs.loc[~runs["method"].eq(reference), keys + ["method", *outcomes]]
        matched = lhs.merge(rhs, on=keys, validate="many_to_one", suffixes=("", "_reference"))
        result.append(matched[keys + ["method"]].assign(reference=reference, **{
            f"delta_{metric}": matched[metric] - matched[f"{metric}_reference"] for metric in outcomes
        }))
    columns = keys + ["method", "reference", *(f"delta_{metric}" for metric in outcomes)]
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame(columns=columns)


def _json(data):
    return json.dumps(data, indent=2, default=str) + "\n"


def run_experiments(root: Path, levels: tuple[str, ...], methods: tuple[str, ...], seed: int,
                    rolling: RollingConfig, budget: SearchBudget, relative: Path):
    """Generate one realised day per level, then run every selected policy on it."""
    validate_forecast_seed(seed)
    started = perf_counter()
    station = StationConfig.from_json(root / "config/station_config.json")
    base = GAConfig.from_json(root / "config/ga_config.json")
    uncertainty = UncertaintyConfig.from_json(root / "config/uncertainty_config.json")
    calibration = load_training_calibration(root / "data/processed/simulation_calibration_train.csv")
    needs_forecaster = any(name in ROLLING_BY_ID and ROLLING_BY_ID[name].forecast_mode is not None for name in methods)
    generator = load_forecast_generator(root, uncertainty, station) if needs_forecaster else None
    setup_seconds = perf_counter() - started
    rows, timings, logs, histories, actual_rows, trace, outcomes, bank_rows, forecast_rows = ([] for _ in range(9))
    total_runs = len(levels) * len(methods)
    completed, elapsed = 0, 0.0
    for level in levels:
        # The controller gets the nominal counts and public window. Only simulate sees these requests.
        scenario = generate_informed_scenario(level, station, calibration, seed=seed)
        arrival_stop = scenario.start_time + timedelta(days=1)
        nominal = getattr(station, f"{level}_daily_arrivals")
        cache = ForecastCache(generator, station, seed, nominal, arrival_stop, rolling.forecast_horizon_minutes)
        case_key = {"scenario": level, "seed": seed}
        actual_rows.extend({**case_key, "calibration_source_row_id": source_id, **asdict(request)}
                           for request, source_id in zip(scenario.requests, scenario.calibration_source_rows, strict=True))
        for method in methods:
            print(f"[{completed + 1}/{total_runs}] {level} {method}", flush=True)
            controller = None
            if method in BASELINE_BY_ID:
                policy = BASELINE_BY_ID[method]
                queue, power = policy.queue_policy, policy.power_policy
            else:
                spec = ROLLING_BY_ID[method]
                config = budget.apply(base, risk=rolling.risk_weight if spec.risk_aware else 0.0)
                controller = RollingController(spec, config, budget.scenario_count, cache)
                queue, power = controller.queue, controller.power
            tick = perf_counter()
            result = run_realised_day(scenario, station, queue, power)
            simulated = perf_counter() - tick
            tick = perf_counter()
            metrics = realised_metrics(result, base.objective)
            measured = perf_counter() - tick
            if metrics["constraint_violations"] or metrics["arrivals"] != len(scenario.requests):
                raise RuntimeError(f"Constraint or request-count check failed for {level} {method}.")
            run_key = {**case_key, "method": method}
            decision_rows = controller.decisions if controller else []
            if controller and len(decision_rows) != len(result.intervals):
                raise RuntimeError("The controller did not issue one decision per charging interval.")
            log_fields = ("waiting_before", "connected_before", "admissions", "power_kw")
            logs.extend({**run_key, **row, **{name: json.dumps(row[name]) for name in log_fields}} for row in decision_rows)
            if controller:
                histories.extend({**run_key, **row} for row in controller.history)
            runtime = _runtime(result, decision_rows, simulated, measured)
            rows.append({**run_key, "arrival_window_stop_exclusive": arrival_stop, "simulation_start": scenario.start_time,
                         "simulation_end": scenario.end_time, "nominal_daily_arrivals": nominal, **metrics, **runtime})
            timings.append({**run_key, **runtime})
            if level == "stress":
                trace.extend({**run_key, **asdict(row)} for row in result.intervals)
                outcomes.extend({**run_key, **asdict(row)} for row in vehicle_results(result))
            completed += 1
            elapsed += simulated + measured
            remaining = elapsed / completed * (total_runs - completed)
            print(f"  {simulated + measured:.2f}s, {runtime['optimizations_triggered']} searches, "
                  f"cost {metrics['realized_service_cost']:.6f}, estimated {remaining:.0f}s remaining (observed run average)", flush=True)
        for bank in cache.banks:
            for case in bank.cases:
                entry = {**case_key, "bank_id": bank.bank_id, "forecast_seed": bank.seed, "horizon_minutes": bank.horizon_minutes,
                         "forecast_case_id": case.scenario_id, "forecast_end": case.end_time, "forecast_arrivals": len(case.requests)}
                bank_rows.append(entry)
                forecast_rows.extend({**entry, **asdict(request)} for request in case.requests)

    exporting = perf_counter()
    destination = root / "outputs/results" / relative
    destination.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    summary = (runs.groupby(["scenario", "method"], sort=False)[list(OUTCOMES + RUNTIME_COLS)]
               .agg(["mean", "std"]))
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_runs"] = runs.groupby(["scenario", "method"], sort=False).size()
    summary = summary.reset_index()
    bank_columns = ["scenario", "seed", "bank_id", "forecast_seed", "horizon_minutes", "forecast_case_id",
                    "forecast_end", "forecast_arrivals"]
    tables = {"integrated_run_metrics": runs, "integrated_summary": summary, "paired_comparisons": paired_outcomes(runs),
              "decision_log": pd.DataFrame(logs) if logs else pd.DataFrame(columns=["scenario", "seed", "method", "issue_time"]),
              "optimisation_history": pd.DataFrame(histories) if histories else pd.DataFrame(columns=["scenario", "seed", "method", "issue_time"]),
              "runtime_summary": pd.DataFrame(timings), "actual_requests": pd.DataFrame(actual_rows),
              "forecast_bank_cases": pd.DataFrame(bank_rows, columns=bank_columns),
              "forecast_bank_requests": pd.DataFrame(forecast_rows, columns=[*bank_columns, *(field.name for field in fields(VehicleRequest))])}
    if trace:
        tables.update(stress_intervals=pd.DataFrame(trace), stress_vehicle_outcomes=pd.DataFrame(outcomes))
    for name, frame in tables.items():
        frame.to_csv(destination / f"{name}.csv", index=False)
    metadata = {"seed": seed, "scenarios": levels, "methods": methods, "budget": asdict(budget),
                "station": asdict(station), "phase7_config": asdict(base), "uncertainty_config": asdict(uncertainty),
                "forecast_horizon_minutes": rolling.forecast_horizon_minutes, "risk_weight": rolling.risk_weight,
                "actual_generator_seed": seed, "forecast_seed_rule": "SHA-256 of namespace, case seed, issue time and nominal demand",
                "forecast_setup_and_input_seconds": setup_seconds, "csv_export_seconds": perf_counter() - exporting,
                "runs": total_runs, "wall_before_figures_seconds": perf_counter() - started}
    (destination / "experiment_metadata.json").write_text(_json(metadata), encoding="utf-8")
    return tables, destination
