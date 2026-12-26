"""Coordinate one rolling decision across the simulator's two policy callbacks."""

from dataclasses import asdict, dataclass, replace
from math import fsum
from time import perf_counter

from src.entities import TOLERANCE, VehicleStatus
from src.genetic_algorithm import GAConfig
from src.policies import allowable_power_kw, capped_equal_share, first_come_first_served
from src.rolling_optimizer import ForecastCache, RollingMethod, search, stream_seed
from src.rollout import RolloutContext
from src.simulation import StationSnapshot


def competition(snapshot: StationSnapshot) -> tuple[str, float | None]:
    """Projected capped power includes all admissions when queue choice is unambiguous."""
    free = [point for point in snapshot.charging_points if point.available]
    waiting = [vehicle for vehicle in snapshot.waiting_vehicles
               if vehicle.request.arrival_time <= snapshot.current_time < vehicle.request.departure_deadline]
    if free and len(waiting) > len(free):
        return "queue_competition", None
    points = {point.connected_vehicle_id: point for point in snapshot.charging_points if not point.available}
    caps = [allowable_power_kw(vehicle, points[vehicle.vehicle_id], snapshot.effective_hours)
            for vehicle in snapshot.connected_vehicles]
    ordered = sorted(waiting, key=lambda vehicle: (vehicle.request.arrival_time, vehicle.vehicle_id))
    caps.extend(allowable_power_kw(replace(vehicle, current_status=VehicleStatus.CHARGING), point, snapshot.effective_hours)
                for vehicle, point in zip(ordered, free))
    demand = fsum(caps)
    if demand > snapshot.station_power_capacity_kw + TOLERANCE:
        return "power_competition", demand
    return ("empty" if not waiting and not points else "unambiguous_unconstrained"), demand


@dataclass
class _PendingAction:
    record: dict
    ports: dict[str, str]
    power: dict[str, float] | None


class RollingController:
    """Receive detached snapshots only and apply the single selected first-step action."""

    def __init__(self, method: RollingMethod, ga_config: GAConfig, scenario_count: int, forecasts: ForecastCache):
        self.method = method
        self.ga_config = ga_config
        self.scenario_count = scenario_count
        self.forecasts = forecasts
        self.decisions: list[dict] = []
        self.history: list[dict] = []
        self._pending: _PendingAction | None = None

    def queue(self, snapshot: StationSnapshot) -> tuple[str, ...]:
        if self._pending is not None or (self.decisions and snapshot.current_time <= self.decisions[-1]["issue_time"]):
            raise RuntimeError("Every queue decision must have exactly one subsequent power callback at the same boundary.")
        reason, demand = competition(snapshot)
        triggered = reason in {"queue_competition", "power_competition"}
        record = {"issue_time": snapshot.current_time, "triggered": triggered, "reason": reason,
                  "waiting_before": tuple(vehicle.vehicle_id for vehicle in snapshot.waiting_vehicles),
                  "connected_before": tuple(vehicle.vehicle_id for vehicle in snapshot.connected_vehicles),
                  "projected_usable_kw": demand, "forecast_seconds": 0.0, "optimizer_seconds": 0.0,
                  "shadow_seconds": 0.0, "unique_evaluations": 0, "scenario_rollouts": 0, "fitness_cache_hits": 0,
                  "shadow_evaluations": 0, "shadow_rollouts": 0, "forecast_cache_hit": False,
                  "bank_id": None, "forecast_seed": None, "evolution_seed": None, "random_search_seed": None,
                  "forecast_horizon_minutes": 0, "forecast_scenarios": 0, "forecast_fitness": None,
                  "forecast_mean_cost": None, "forecast_tail_cost": None, "shadow_fitness": None}
        record.update({f"gene_{index}": None for index in range(1, 7)})
        power = None
        if triggered:
            bank, seconds, hit = self.forecasts.get(snapshot.current_time, self.method.forecast_mode, self.scenario_count)
            config = replace(self.ga_config, random_seed=stream_seed(
                "evolution", self.forecasts.case_seed, snapshot.current_time, self.forecasts.nominal,
            ))
            begin = perf_counter()
            context = RolloutContext(snapshot, self.forecasts.station, bank.cases)
            winner, shadow = search(context, config, self.method)
            admissions, power = winner.first_admissions, winner.first_power_kw
            record.update(bank_id=bank.bank_id, forecast_seed=bank.seed, evolution_seed=config.random_seed,
                          forecast_horizon_minutes=bank.horizon_minutes, forecast_scenarios=len(context.cases),
                          forecast_seconds=seconds, forecast_cache_hit=hit, optimizer_seconds=winner.runtime_seconds,
                          optimization_callback_seconds=perf_counter() - begin,
                          unique_evaluations=winner.unique_evaluations, scenario_rollouts=winner.scenario_rollouts,
                          fitness_cache_hits=winner.cache_hits, forecast_fitness=winner.score.fitness,
                          forecast_mean_cost=winner.score.mean_cost, forecast_tail_cost=winner.score.tail_cost)
            record.update({f"gene_{index}": gene for index, gene in enumerate(winner.chromosome, start=1)})
            if shadow is not None:
                record.update(shadow_seconds=shadow.runtime_seconds, shadow_evaluations=shadow.unique_evaluations,
                              shadow_rollouts=shadow.scenario_rollouts, shadow_fitness=shadow.score.fitness,
                              random_search_seed=config.random_seed ^ 0x5EED)
            trace = winner.history or winner.evaluations
            self.history.extend({"issue_time": snapshot.current_time, "bank_id": bank.bank_id, **asdict(row)} for row in trace)
        else:
            admissions = tuple(first_come_first_served(snapshot))

        ports = {point.charger_id: point.connected_vehicle_id for point in snapshot.charging_points if not point.available}
        free = (point.charger_id for point in snapshot.charging_points if point.available)
        ports.update(zip(free, admissions))
        record["admissions"] = admissions
        self._pending = _PendingAction(record, ports, power)
        return admissions

    def power(self, snapshot: StationSnapshot) -> dict[str, float]:
        pending = self._pending
        if pending is None or pending.record["issue_time"] != snapshot.current_time:
            raise RuntimeError("Power allocation requires this boundary's admission decision.")
        attached = {point.charger_id: point.connected_vehicle_id for point in snapshot.charging_points if not point.available}
        if attached != pending.ports or set(attached.values()) != {item.vehicle_id for item in snapshot.connected_vehicles}:
            raise RuntimeError("Post-admission occupants differ from the decoded first-step decision.")
        allocation = capped_equal_share(snapshot) if pending.power is None else pending.power.copy()
        pending.record["power_kw"] = allocation.copy()
        self.decisions.append(pending.record)
        self._pending = None
        return allocation
