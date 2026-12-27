"""Run existing rolling policies with explicitly selected Phase 12A forecasts."""

from collections import defaultdict
from dataclasses import asdict
from datetime import timedelta
from math import fsum, isclose
from time import perf_counter

from src.entities import StationConfig, TOLERANCE, VehicleStatus
from src.final_evaluation import digest, freeze_protocol, read_json, read_protocol, validate_run
from src.forecast_scenarios import UncertaintyConfig, load_forecast_generator
from src.ga_policies import validate_chromosome
from src.genetic_algorithm import GAConfig
from src.integration_experiments import BASELINE_BY_ID, _runtime, realised_metrics, run_realised_day
from src.metrics import vehicle_results
from src.rolling_controller import RollingController
from src.rolling_optimizer import GA_METHODS, ForecastCache, RollingConfig, stream_seed
from src.ml_experiments.forecast_provider import DEFAULT, VERSIONS, load_forecast_provider


POLICIES = {"B1": (next(iter(BASELINE_BY_ID)), None)}
for version, suffix in zip(VERSIONS, ("O", "R", "E"), strict=True):
    POLICIES.update({f"G{index}-{suffix}": (GA_METHODS[index].name, version) for index in (4, 5)})

LEGACY = {method.name: method for method in GA_METHODS}
ARCHIVE = "outputs/results/integration"
CONFIG = "config/ml_ga_experiment_config.json"
DESTINATION = "outputs/results/ml_experiments/phase12b"
FIGURES = "outputs/figures/ml_experiments/phase12b"
REPORT = "reports/ml_ga_integration_report.md"
GA_FIELDS = tuple(f"gene_{number}" for number in range(1, 7))


class Pilot:
    """Load settings and provide a case-scoped cache for each model version."""

    def __init__(self, root):
        self.root = root
        self.protocol = read_json(root / CONFIG)
        final = read_protocol(root)
        freeze_protocol(root, root / "outputs/results/final", final, allow_create=False)
        self.station = StationConfig.from_json(root / final["station_config"])
        self.base = GAConfig.from_json(root / final["ga_config"])
        rolling = RollingConfig.from_json(root / final["rolling_config"])
        self.uncertainty = UncertaintyConfig.from_json(root / final["uncertainty_config"])
        self.budget = rolling.budgets[self.protocol["budget"]]
        self.horizon = rolling.forecast_horizon_minutes
        self.risk = rolling.risk_weight
        frozen_station = (self.station.charging_points, self.station.station_power_capacity_kw,
                          self.station.max_charging_point_power_kw, self.station.interval_minutes,
                          self.station.vehicle_power_options_kw)
        if (self.protocol["development_seed"] != 42 or tuple(self.protocol["policies"]) != tuple(POLICIES)
                or self.protocol["demand_levels"] != {"high": 40, "stress": 60}
                or any(getattr(self.station, f"{level}_daily_arrivals") != nominal
                       for level, nominal in self.protocol["demand_levels"].items())
                or frozen_station != (8, 50, 11, 15, (3.7, 7, 11))
                or asdict(self.budget) != final["search_budget"]
                or self.horizon != self.uncertainty.forecast_horizon_minutes
                or self.horizon != final["forecast_horizon_minutes"]
                or self.risk != final["risk_weight"] or self.risk != self.base.objective.risk_weight):
            raise ValueError("The pilot requires the original station, rolling budget and objective.")
        self._providers = {}

    def cache(self, level, admission_stop, *, model_version=None):
        """Use the production loader by default and require an explicit experimental version."""
        if model_version not in (None, *VERSIONS):
            raise ValueError(f"Unknown forecast version {model_version!r}.")
        if model_version not in self._providers:
            if model_version is None:
                provider = load_forecast_generator(self.root, self.uncertainty, self.station)
            else:
                provider = load_forecast_provider(self.root, version=model_version, station=self.station)
            self._providers[model_version] = provider
        return ForecastCache(self._providers[model_version], self.station, self.protocol["development_seed"],
                             self.protocol["demand_levels"][level], admission_stop, self.horizon)

    def simulate(self, case, label, cache, request_sha, protocol_sha, *, legacy_method=None):
        original_id, version = POLICIES[label]
        controller = None
        fingerprints = {}
        if version is None:
            baseline = BASELINE_BY_ID[original_id]
            queue, power = baseline.queue_policy, baseline.power_policy
        else:
            spec = LEGACY[original_id if legacy_method is None else legacy_method]
            config = self.budget.apply(self.base, risk=self.risk if spec.risk_aware else 0.0)
            controller = RollingController(spec, config, self.budget.scenario_count, cache)

            def queue(snapshot):
                # Only detached, already visible state is captured here.
                fingerprints[snapshot.current_time] = digest(asdict(snapshot))
                return controller.queue(snapshot)

            power = controller.power
        started = perf_counter()
        result = run_realised_day(case, self.station, queue, power)
        simulated = perf_counter() - started
        started = perf_counter()
        metrics = realised_metrics(result, self.base.objective)
        audit = audit_run(case, result, metrics)
        decisions = controller.decisions if controller else []
        banks = []
        if controller:
            banks = check_decisions(case, result, decisions, fingerprints, cache, config)
        runtime = _runtime(result, decisions, simulated, perf_counter() - started)
        identity = dict(scenario=case.name, seed=case.seed, method=label, scenario_id=f"{case.name}-{case.seed}",
                        controller_method=original_id if legacy_method is None else legacy_method,
                        model_version=version or "", request_sha256=request_sha)
        return {
            "protocol_sha256": protocol_sha,
            "metrics": {**identity, **metrics, **runtime, "simulation_start": case.start_time,
                        "arrival_window_stop_exclusive": case.start_time + timedelta(days=1),
                        "simulation_end": case.end_time, "nominal_daily_arrivals": len(case.requests),
                        "total_simulation_seconds": simulated},
            "audit": {**identity, **audit},
            "decisions": [{**identity, **row} for row in decisions],
            "banks": [{**identity, **row} for row in banks],
        }


def audit_run(case, result, metrics):
    """Reuse the final evaluation audit and verify completion counts and queue accounting."""
    vehicles = vehicle_results(result)
    audit = validate_run(case, result, metrics, vehicles)
    queue_delta = defaultdict(int)
    for event in result.events:
        if event.event == "arrived":
            queue_delta[event.timestamp] += 1
        if event.event in {"admitted", "left_queue"}:
            queue_delta[event.timestamp] -= 1
    queued = 0
    queue_ok = True
    for interval in result.intervals:
        queued += queue_delta[interval.interval_start]
        queue_ok &= queued == interval.waiting_vehicle_count and queued >= 0
    complete = sum(row.final_status == VehicleStatus.COMPLETED for row in vehicles)
    accounts = (metrics["fully_satisfied_vehicles"] == complete
                and complete + metrics["incomplete_charging_departures"] + metrics["left_without_admission"] == len(vehicles)
                and metrics["admitted_vehicles"] == complete + metrics["incomplete_charging_departures"]
                and metrics["arrivals"] == len(vehicles))
    audit.update(queue_accounting_ok=queue_ok, completion_accounting_ok=accounts)
    if not queue_ok:
        audit["details"].append("Queue length disagrees with observed arrivals, admissions and departures.")
    if not accounts:
        audit["details"].append("Final outcomes do not account for all requests.")
    audit.update(passed=audit["passed"] and queue_ok and accounts, constraint_violations=len(audit["details"]))
    return audit


def check_decisions(case, result, decisions, fingerprints, cache, config):
    """Match the controller's trace to what the simulator applied at each boundary."""
    applied, admissions = defaultdict(dict), defaultdict(list)
    for allocation in result.allocations:
        applied[allocation.interval_start][allocation.vehicle_id] = allocation.allocated_power_kw
    for event in result.events:
        if event.event == "admitted":
            admissions[event.timestamp].append(event.vehicle_id)
    known = {request.vehicle_id: request for request in case.requests}
    banks = {bank.bank_id: bank for bank in cache.banks}
    used = []
    for interval, row in zip(result.intervals, decisions, strict=True):
        time = interval.interval_start
        power = applied[time]
        visible = (*row["waiting_before"], *row["connected_before"])
        if (time != row["issue_time"] or tuple(admissions[time]) != row["admissions"]
                or set(power) != {*row["connected_before"], *row["admissions"]}
                or any(known[vehicle].arrival_time > time or known[vehicle].departure_deadline <= time
                       for vehicle in visible)
                or len(row["waiting_before"]) != interval.waiting_vehicle_count + len(row["admissions"])
                or len(power) != interval.connected_vehicle_count
                or not set(row["power_kw"]).issubset(power)
                or any(not isclose(kw, row["power_kw"].get(vehicle, 0.0), rel_tol=0, abs_tol=TOLERANCE)
                       for vehicle, kw in power.items())):
            raise RuntimeError(f"Decision trace disagrees with the realised simulator at {time}.")
        row.update(queue_length=len(row["waiting_before"]), connected_vehicle_count=len(row["connected_before"]),
                   observed_state_sha256=fingerprints[time], applied_power_kw=power,
                   applied_total_power_kw=fsum(power.values()))
        if not row["triggered"]:
            if row["bank_id"] is not None or row["unique_evaluations"] or row["scenario_rollouts"]:
                raise RuntimeError(f"Search work was recorded at a skipped boundary ({time}).")
            continue
        bank = banks[row["bank_id"]]
        count = len(bank.cases)
        expected_seed = stream_seed("forecast", cache.case_seed, time, cache.nominal) if bank.horizon_minutes else None
        expected_evolution = stream_seed("evolution", cache.case_seed, time, cache.nominal)
        limit = config.population_size + config.generations * (config.population_size - config.elite_count)
        objective = (1 - config.objective.risk_weight) * row["forecast_mean_cost"] + config.objective.risk_weight * row["forecast_tail_cost"]
        forecast_requests = [request for situation in bank.cases for request in situation.requests]
        if (count != row["forecast_scenarios"] or row["scenario_rollouts"] != count * row["unique_evaluations"]
                or not 1 <= row["unique_evaluations"] <= limit or expected_seed != row["forecast_seed"]
                or expected_evolution != row["evolution_seed"] or expected_evolution in (expected_seed, case.seed)
                or expected_seed == case.seed
                or not isclose(objective, row["forecast_fitness"], abs_tol=1e-12)
                or any(not time < request.arrival_time < cache.admission_stop or request.vehicle_id in known
                       for request in forecast_requests)):
            raise RuntimeError(f"Forecast or search audit failed at {time}.")
        validate_chromosome(row[name] for name in GA_FIELDS)
        used.append(dict(issue_time=time, bank_id=bank.bank_id, forecast_seed=bank.seed, horizon_minutes=bank.horizon_minutes,
                         forecast_scenarios=count, forecast_requests=len(forecast_requests), cache_hit=row["forecast_cache_hit"],
                         evolution_seed=expected_evolution, passed=True))
    return used
