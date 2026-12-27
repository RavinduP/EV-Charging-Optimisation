"""Hold a fixed forecast bank and resume the actual station engine for each case."""

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from src.entities import StationConfig, VehicleRequest, VehicleStatus, validate_grid_time
from src.simulation import StationSnapshot, resume_simulation

if TYPE_CHECKING:
    from src.forecast_scenarios import ForecastScenario


@dataclass(frozen=True)
class RolloutCase:
    scenario_id: str
    requests: tuple[VehicleRequest, ...]
    end_time: datetime


@dataclass(frozen=True)
class RolloutContext:
    snapshot: StationSnapshot
    station: StationConfig
    cases: tuple[RolloutCase, ...]

    def __post_init__(self):
        snapshot = deepcopy(self.snapshot)
        object.__setattr__(self, "snapshot", snapshot)
        if not self.cases or len({case.scenario_id for case in self.cases}) != len(self.cases):
            raise ValueError("A forecast bank requires at least one case and unique case IDs.")
        visible = (*snapshot.waiting_vehicles, *snapshot.connected_vehicles)
        visible_ids = {vehicle.vehicle_id for vehicle in visible}
        if len(visible_ids) != len(visible):
            raise ValueError("Duplicate observed vehicles in the decision snapshot.")
        normalised = []
        for case in self.cases:
            requests = tuple(case.requests)
            ids = {request.vehicle_id for request in requests}
            if ids & visible_ids or len(ids) != len(requests):
                raise ValueError(f"Duplicate forecast or observed request in {case.scenario_id}.")
            if any(request.arrival_time <= snapshot.current_time for request in requests):
                raise ValueError("Forecast arrivals must be strictly after the issue boundary.")
            latest = max([case.end_time, *(request.departure_deadline for request in requests),
                          *(vehicle.request.departure_deadline for vehicle in visible)])
            validate_grid_time(latest, self.station.interval_minutes, "rollout end_time")
            normalised.append(RolloutCase(case.scenario_id, requests, latest))
        object.__setattr__(self, "cases", tuple(normalised))

    @classmethod
    def from_forecasts(cls, snapshot: StationSnapshot, station: StationConfig, forecasts: tuple["ForecastScenario", ...]):
        if any(case.issue_time != snapshot.current_time for case in forecasts):
            raise ValueError("Every forecast must be issued at the snapshot boundary.")
        if any(abs(case.weight - 1 / len(forecasts)) > 1e-9 for case in forecasts):
            raise ValueError("This objective requires an equally weighted forecast bank.")
        return cls(snapshot, station, tuple(RolloutCase(case.scenario_id, case.requests, case.end_time)
                                            for case in forecasts))

    @property
    def already_completed(self) -> frozenset[str]:
        return frozenset(vehicle.vehicle_id for vehicle in self.snapshot.connected_vehicles
                         if vehicle.current_status == VehicleStatus.COMPLETED)

    def run(self, case: RolloutCase, queue_policy, power_policy):
        return resume_simulation(self.snapshot, case.requests, self.station, end_time=case.end_time,
                                 queue_policy=queue_policy, power_policy=power_policy)
