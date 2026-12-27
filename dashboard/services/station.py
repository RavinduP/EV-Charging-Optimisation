"""Adapt archived traces and explicit development runs to one replay interface."""

from dataclasses import asdict, dataclass
from datetime import timedelta
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from dashboard.services.results import ROOT, DataError
from src.entities import StationConfig, TOLERANCE
from src.forecast_scenarios import validate_forecast_seed
from src.genetic_algorithm import GAConfig
from src.integration_experiments import BASELINE_BY_ID, DEFAULT_METHODS, ROLLING_BY_ID, realised_metrics, run_realised_day
from src.metrics import vehicle_results
from src.ml_experiments.forecast_provider import DEFAULT as ORIGINAL_PROVIDER, VERSIONS
from src.rolling_controller import RollingController
from src.rolling_optimizer import ForecastCache, RollingConfig
from src.scenario_generator import DEMAND_LEVELS, generate_informed_scenario, load_training_calibration


INTERVAL_COLUMNS = ("interval_start", "interval_end", "allocated_power_kw", "connected_vehicle_count",
                    "waiting_vehicle_count", "delivered_energy_kwh")
ALLOCATION_COLUMNS = ("interval_start", "charger_id", "vehicle_id", "allocated_power_kw",
                      "remaining_before_kwh", "delivered_energy_kwh")
TRACE_NAMES = ("representative_intervals.csv", "representative_allocations.csv", "vehicle_outcomes.csv")
VERSIONED_METHODS = tuple(method for method in ROLLING_BY_ID if method.startswith(("G4_", "G5_")))


def validate_development_seed(seed):
    validate_forecast_seed(seed)
    if 2000 <= seed <= 2019:
        raise ValueError("Choose a development seed outside 2000–2019. These seeds are reserved for Phase 12C.")


@dataclass
class StationRun:
    scenario: str
    seed: int
    method: str
    station: StationConfig
    intervals: pd.DataFrame
    allocations: pd.DataFrame
    vehicles: pd.DataFrame
    elapsed_seconds: float | None = None
    metrics: dict | None = None
    output_path: Path | None = None
    model_version: str | None = None

    @property
    def boundaries(self):
        return (*self.intervals["interval_start"], self.intervals["interval_end"].iloc[-1])


def archive_keys(intervals):
    return list(intervals[["scenario", "seed", "method"]].drop_duplicates().itertuples(index=False, name=None))


def _prepare(run):
    for field, columns in (
        ("intervals", ("interval_start", "interval_end")),
        ("allocations", ("interval_start",)),
        ("vehicles", ("arrival_time", "connection_time", "departure_time", "departure_deadline", "completion_time")),
    ):
        frame = getattr(run, field)
        for column in columns:
            frame[column] = pd.to_datetime(frame[column])
    intervals = run.intervals.sort_values("interval_start").reset_index(drop=True)
    starts, ends = intervals["interval_start"], intervals["interval_end"]
    if (intervals.empty or not (ends - starts).eq(run.station.interval).all()
            or not starts.iloc[1:].reset_index(drop=True).equals(ends.iloc[:-1].reset_index(drop=True))):
        raise DataError("The interval trace must contain consecutive station intervals.")
    allocations = run.allocations
    if (allocations.duplicated(["interval_start", "charger_id"]).any()
            or allocations.duplicated(["interval_start", "vehicle_id"]).any()
            or run.vehicles["vehicle_id"].duplicated().any()):
        raise DataError("The station trace contains duplicate ports or vehicle assignments.")
    ports = {f"CP-{index:02}" for index in range(1, run.station.charging_points + 1)}
    if not allocations["interval_start"].isin(starts).all() or not allocations["charger_id"].isin(ports).all():
        raise DataError("A charger allocation refers to an unknown port or interval.")
    if not run.allocations["vehicle_id"].isin(run.vehicles["vehicle_id"]).all():
        raise DataError("A charger allocation refers to a vehicle absent from the trace.")
    vehicle_caps = pd.to_numeric(
        allocations["vehicle_id"].map(run.vehicles.set_index("vehicle_id")["max_charging_power_kw"]), errors="coerce")
    power = pd.to_numeric(allocations["allocated_power_kw"], errors="coerce")
    energy = pd.to_numeric(allocations["delivered_energy_kwh"], errors="coerce")
    if (not np.isfinite(power).all() or not np.isfinite(energy).all() or not np.isfinite(vehicle_caps).all()
            or power.lt(0).any() or energy.lt(0).any()
            or power.gt(np.minimum(vehicle_caps, run.station.max_charging_point_power_kw) + TOLERANCE).any()
            or pd.to_numeric(intervals["allocated_power_kw"], errors="coerce").gt(
                run.station.station_power_capacity_kw + TOLERANCE).any()):
        raise DataError("The station trace contains invalid power or energy or exceeds a charging limit.")
    groups = run.allocations.groupby("interval_start").agg(
        occupied=("vehicle_id", "size"), power=("allocated_power_kw", "sum"), energy=("delivered_energy_kwh", "sum"))
    indexed = intervals.set_index("interval_start")
    groups = groups.reindex(indexed.index, fill_value=0)
    if (not np.array_equal(groups["occupied"], indexed["connected_vehicle_count"])
            or not np.allclose(groups["power"], indexed["allocated_power_kw"], atol=TOLERANCE)
            or not np.allclose(groups["energy"], indexed["delivered_energy_kwh"], atol=TOLERANCE)):
        raise DataError("Per-port allocations and station interval totals disagree.")
    intervals["cumulative_energy_kwh"] = intervals["delivered_energy_kwh"].cumsum()
    run.intervals = intervals
    return run


def read_archive(results_dir):
    """Read the original trace shapes once with preserved scientific annotations."""
    try:
        tables = tuple(pd.read_csv(results_dir / name) for name in TRACE_NAMES)
    except (OSError, ValueError) as error:
        raise DataError(f"Cannot read saved station traces: {error}") from error
    identity = ("scenario", "seed", "method", "request_sha256")
    columns = (INTERVAL_COLUMNS, ALLOCATION_COLUMNS, (
        "vehicle_id", "charger_id", "arrival_time", "connection_time", "departure_time", "departure_deadline",
        "completion_time", "requested_energy_kwh", "delivered_energy_kwh", "unmet_energy_kwh",
        "waiting_time_minutes", "final_status", "max_charging_power_kw"))
    numeric = (INTERVAL_COLUMNS[2:], ALLOCATION_COLUMNS[3:],
               ("requested_energy_kwh", "delivered_energy_kwh", "unmet_energy_kwh",
                "waiting_time_minutes", "max_charging_power_kw"))
    for filename, frame, required, measures in zip(TRACE_NAMES, tables, columns, numeric, strict=True):
        missing = set((*identity, *required)) - set(frame)
        if missing:
            raise DataError(f"{filename} is missing columns: {', '.join(sorted(missing))}.")
        for name in ("seed", *measures):
            values = pd.to_numeric(frame[name], errors="coerce")
            if not np.isfinite(values).all():
                raise DataError(f"{filename} has invalid numbers in {name}.")
            frame[name] = values
    return tables


def saved_run(tables, station, key):
    scenario, seed, method = key
    selections = [
        table[table["scenario"].eq(scenario) & table["seed"].eq(seed) & table["method"].eq(method)].copy()
        for table in tables
    ]
    request_ids = set(selections[0]["request_sha256"])
    if len(request_ids) != 1 or selections[2].empty or any(
        not set(frame["request_sha256"]).issubset(request_ids) for frame in selections
    ):
        raise DataError("Saved intervals, allocations and vehicle outcomes do not match the selected request set.")
    return _prepare(StationRun(scenario, int(seed), method, station, *selections))


def frame_at(run, step):
    """Read the state after boundary admissions, before charging in that interval."""
    timestamp = run.boundaries[step]
    final = step == len(run.intervals)
    occupied = run.allocations[run.allocations["interval_start"].eq(timestamp)].set_index("charger_id")
    vehicles = run.vehicles
    waiting = vehicles[
        vehicles["arrival_time"].le(timestamp) & vehicles["departure_time"].gt(timestamp)
        & (vehicles["connection_time"].isna() | vehicles["connection_time"].gt(timestamp))
    ]
    if not final and len(waiting) != run.intervals["waiting_vehicle_count"].iloc[step]:
        raise DataError("Saved timestamps cannot substantiate the recorded queue at this boundary.")
    ports = []
    for index in range(1, run.station.charging_points + 1):
        port = f"CP-{index:02}"
        if port not in occupied.index:
            ports.append((port, "Available", None, None, None))
        else:
            row = occupied.loc[port]
            power = float(row["allocated_power_kw"])
            ports.append((port, "Charging" if power > TOLERANCE else "Occupied · no power",
                          row["vehicle_id"], power, float(row["remaining_before_kwh"])))
    return {
        "timestamp": timestamp, "ports": ports, "waiting": waiting,
        "connected": len(occupied), "completed": int(vehicles["completion_time"].le(timestamp).sum()),
        "power": 0.0 if final else float(run.intervals["allocated_power_kw"].iloc[step]),
        "remaining": float(occupied["remaining_before_kwh"].sum() + waiting["requested_energy_kwh"].sum()),
        "delivered": float(run.intervals["cumulative_energy_kwh"].iloc[step - 1]) if step else 0.0,
    }


def run_development(scenario, method, seed, profile, station, get_forecaster, *,
                    model_version=ORIGINAL_PROVIDER, output_dir=ROOT / "outputs/results/dashboard_development/simulation",
                    progress=None):
    """Run a development case using the selected saved forecast provider and rolling policy."""
    validate_development_seed(seed)
    if scenario not in DEMAND_LEVELS or method not in DEFAULT_METHODS or profile not in ("quick", "rolling"):
        raise ValueError("Select a supported scenario, policy and development budget.")
    if model_version not in VERSIONS or (model_version != ORIGINAL_PROVIDER and method not in VERSIONED_METHODS):
        raise ValueError("Refitted and experimental forecast providers are available for G4 and G5.")
    start = perf_counter()
    if progress:
        progress(0.02, "Loading training calibration")
    case = generate_informed_scenario(scenario, station,
                                     load_training_calibration(ROOT / "data/processed/simulation_calibration_train.csv"),
                                     seed=seed)
    base = GAConfig.from_json(ROOT / "config/ga_config.json")
    controller = None
    budget_details = None
    active_model = None
    if method in BASELINE_BY_ID:
        policy = BASELINE_BY_ID[method]
        queue, power = policy.queue_policy, policy.power_policy
    else:
        rolling = RollingConfig.from_json(ROOT / "config/rolling_config.json")
        budget = rolling.budgets[profile]
        budget_details = asdict(budget)
        spec = ROLLING_BY_ID[method]
        if progress and spec.forecast_mode is not None:
            progress(0.06, "Loading frozen forecasts")
        forecaster = None
        if spec.forecast_mode is not None:
            active_model = model_version
            if model_version == ORIGINAL_PROVIDER:
                forecaster = get_forecaster()
            else:
                from dashboard.services.demonstrations import versioned_forecaster

                forecaster = versioned_forecaster(station, model_version)
        forecasts = ForecastCache(forecaster, station, seed, getattr(station, f"{scenario}_daily_arrivals"),
                                  case.start_time + timedelta(days=1), rolling.forecast_horizon_minutes)
        config = budget.apply(base, risk=rolling.risk_weight if spec.risk_aware else 0.0)
        controller = RollingController(spec, config, budget.scenario_count, forecasts)
        queue, power = controller.queue, controller.power

    interval_count = (case.end_time - case.start_time) // station.interval
    if progress:
        progress(0.1, f"Simulating {interval_count} intervals")

    def reported_power(snapshot):
        allocation = power(snapshot)
        number = (snapshot.current_time - case.start_time) // station.interval + 1
        if progress and (number % 4 == 0 or number == interval_count):
            progress(0.1 + 0.85 * number / interval_count, f"Interval {number} of {interval_count}")
        return allocation

    result = run_realised_day(case, station, queue, reported_power)
    metrics = realised_metrics(result, base.objective)
    if metrics["constraint_violations"]:
        raise RuntimeError("The new run failed the simulator's constraint audit.")
    if controller is not None:
        metrics["optimizations_triggered"] = sum(row["triggered"] for row in controller.decisions)
        metrics["scenario_rollouts"] = sum(row["scenario_rollouts"] for row in controller.decisions)
    run = _prepare(StationRun(
        scenario, seed, method, station, pd.DataFrame([asdict(row) for row in result.intervals], columns=INTERVAL_COLUMNS),
        pd.DataFrame([asdict(row) for row in result.allocations], columns=ALLOCATION_COLUMNS),
        pd.DataFrame([asdict(row) for row in vehicle_results(result)]), perf_counter() - start, metrics,
        model_version=active_model,
    ))
    run.output_path = output_dir / uuid4().hex
    run.output_path.mkdir(parents=True)
    for name in ("intervals", "allocations", "vehicles"):
        getattr(run, name).to_csv(run.output_path / f"{name}.csv", index=False)
    (run.output_path / "run.json").write_text(json.dumps({
        "scenario": scenario, "seed": seed, "algorithm": method, "model_version": active_model,
        "budget": profile if controller is not None else None, "budget_settings": budget_details,
        "station": asdict(station), "wall_seconds": run.elapsed_seconds, "metrics": metrics,
    }, indent=2) + "\n", encoding="utf-8")
    if progress:
        progress(1.0, "Development result saved")
    return run
