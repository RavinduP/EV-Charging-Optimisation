"""Run wall-clock grid simulations with validated queue and power decisions."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from math import fsum

from src.entities import (
    TOLERANCE, ChargingPoint, StationConfig, VehicleRequest, VehicleState, VehicleStatus,
    is_finite_real, validate_grid_time,
)
from src.policies import (
    PowerPolicy, QueuePolicy, allowable_power_kw, capped_equal_share, first_come_first_served,
)


@dataclass(frozen=True)
class StationSnapshot:
    """Detached copies of the observable entities at a single decision time."""

    current_time: datetime
    station_power_capacity_kw: float
    interval_minutes: int
    charging_efficiency: float
    charging_points: tuple[ChargingPoint, ...]
    waiting_vehicles: tuple[VehicleState, ...]
    connected_vehicles: tuple[VehicleState, ...]
    total_allocated_power_kw: float

    @property
    def effective_hours(self) -> float:
        return self.interval_minutes / 60 * self.charging_efficiency


@dataclass
class StationState:
    config: StationConfig
    current_time: datetime
    charging_points: list[ChargingPoint]
    vehicles: dict[str, VehicleState] = field(default_factory=dict)
    waiting_ids: list[str] = field(default_factory=list)
    total_allocated_power_kw: float = 0.0

    def connected_points(self) -> dict[str, ChargingPoint]:
        return {point.connected_vehicle_id: point for point in self.charging_points if not point.available}

    def snapshot(self) -> StationSnapshot:
        return StationSnapshot(
            self.current_time, self.config.station_power_capacity_kw, self.config.interval_minutes,
            self.config.charging_efficiency, tuple(replace(point) for point in self.charging_points),
            tuple(replace(self.vehicles[vehicle_id]) for vehicle_id in self.waiting_ids),
            tuple(replace(self.vehicles[vehicle_id]) for vehicle_id in self.connected_points()),
            self.total_allocated_power_kw,
        )


@dataclass(frozen=True)
class StationInterval:
    interval_start: datetime
    interval_end: datetime
    connected_vehicle_count: int
    waiting_vehicle_count: int
    allocated_power_kw: float
    delivered_energy_kwh: float


@dataclass(frozen=True)
class PowerAllocation:
    interval_start: datetime
    vehicle_id: str
    charger_id: str
    allocated_power_kw: float
    remaining_before_kwh: float
    delivered_energy_kwh: float


@dataclass(frozen=True)
class StationEvent:
    timestamp: datetime
    event: str
    vehicle_id: str
    charger_id: str | None


@dataclass(frozen=True)
class SimulationResult:
    config: StationConfig
    start_time: datetime
    end_time: datetime
    vehicles: tuple[VehicleState, ...]
    intervals: tuple[StationInterval, ...]
    allocations: tuple[PowerAllocation, ...]
    events: tuple[StationEvent, ...]
    queue_policy_name: str
    power_policy_name: str
    initial_delivered_kwh: tuple[tuple[str, float], ...] = ()


class PolicyDecisionError(ValueError):
    """A policy proposed an inadmissible queue choice or charging allocation."""


def _finish_boundary(state: StationState, events: list[StationEvent]) -> None:
    """Close the preceding interval before processing any new arrivals."""
    time = state.current_time
    state.total_allocated_power_kw = 0.0
    for point in state.charging_points:
        point.current_allocated_power_kw = 0.0
        if point.available:
            continue
        vehicle = state.vehicles[point.connected_vehicle_id]
        if vehicle.current_status == VehicleStatus.CHARGING and vehicle.remaining_energy_kwh <= TOLERANCE:
            vehicle.current_status = VehicleStatus.COMPLETED
            vehicle.completion_time = time
            events.append(StationEvent(time, "completed", vehicle.vehicle_id, point.charger_id))

        completed = vehicle.current_status == VehicleStatus.COMPLETED
        at_deadline = time >= vehicle.request.departure_deadline
        if at_deadline or (completed and state.config.release_on_completion):
            vehicle.departure_time = time
            if not completed:
                vehicle.current_status = VehicleStatus.DEPARTED_INCOMPLETE
            event = "departed_completed" if completed else "departed_incomplete"
            events.append(StationEvent(time, event, vehicle.vehicle_id, point.charger_id))
            events.append(StationEvent(time, "charger_released", vehicle.vehicle_id, point.charger_id))
            point.connected_vehicle_id = None

    still_waiting = []
    for vehicle_id in state.waiting_ids:
        vehicle = state.vehicles[vehicle_id]
        if time >= vehicle.request.departure_deadline:
            vehicle.current_status = VehicleStatus.LEFT_QUEUE
            vehicle.departure_time = time
            events.append(StationEvent(time, "left_queue", vehicle_id, None))
        else:
            still_waiting.append(vehicle_id)
    state.waiting_ids = still_waiting


def _admit(state: StationState, policy: QueuePolicy, events: list[StationEvent]) -> None:
    decisions = policy(state.snapshot())
    points = [point for point in state.charging_points if point.available]
    if not isinstance(decisions, Sequence) or isinstance(decisions, (str, bytes)):
        raise PolicyDecisionError(f"{state.current_time}: queue policy must return a sequence of vehicle IDs.")
    if any(not isinstance(vehicle_id, str) for vehicle_id in decisions):
        raise PolicyDecisionError(f"{state.current_time}: queue policy returned a non-string vehicle ID.")
    if len(decisions) != len(set(decisions)):
        raise PolicyDecisionError(f"{state.current_time}: queue policy selected duplicate vehicle IDs.")
    if len(decisions) > len(points) or not set(decisions).issubset(state.waiting_ids):
        raise PolicyDecisionError(f"{state.current_time}: queue policy must select waiting vehicles for free points only.")

    for vehicle_id, point in zip(decisions, points):
        vehicle = state.vehicles[vehicle_id]
        state.waiting_ids.remove(vehicle_id)
        point.connected_vehicle_id = vehicle_id
        vehicle.connection_time = state.current_time
        vehicle.assigned_charger_id = point.charger_id
        vehicle.current_status = VehicleStatus.CHARGING
        events.append(StationEvent(state.current_time, "admitted", vehicle_id, point.charger_id))


def _validated_power(state: StationState, policy: PowerPolicy, points: dict[str, ChargingPoint]) -> dict[str, float]:
    decisions = policy(state.snapshot())
    time = state.current_time
    if not isinstance(decisions, Mapping):
        raise PolicyDecisionError(f"{time}: power policy must return a mapping of vehicle IDs to kW.")
    if not set(decisions).issubset(points):
        raise PolicyDecisionError(f"{time}: power policy allocated power to a vehicle that was not connected.")

    effective_hours = state.config.interval_hours * state.config.charging_efficiency
    allocations = {}
    for vehicle_id, point in points.items():
        proposed = decisions.get(vehicle_id, 0.0)
        cap = allowable_power_kw(state.vehicles[vehicle_id], point, effective_hours)
        if not is_finite_real(proposed) or proposed < 0.0 or proposed > cap + TOLERANCE:
            raise PolicyDecisionError(f"{time}: invalid power {proposed!r} kW for {vehicle_id}. Allowed range is 0 to {cap:g} kW.")
        allocations[vehicle_id] = min(proposed, cap)

    total = fsum(allocations.values())
    capacity = state.config.station_power_capacity_kw
    if total > capacity + TOLERANCE:
        raise PolicyDecisionError(f"{time}: power policy proposed {total:g} kW above the station limit of {capacity:g} kW.")
    if total > capacity:
        allocations = {vehicle_id: power * (capacity / total) for vehicle_id, power in allocations.items()}
    return allocations


def _charge_interval(state: StationState, policy: PowerPolicy, records: list[PowerAllocation]) -> StationInterval:
    points = state.connected_points()
    allocations = _validated_power(state, policy, points)
    effective_hours = state.config.interval_hours * state.config.charging_efficiency
    delivered = []
    for vehicle_id, power in allocations.items():
        vehicle, point = state.vehicles[vehicle_id], points[vehicle_id]
        remaining = vehicle.remaining_energy_kwh
        energy = min(remaining, power * effective_hours)
        vehicle.delivered_energy_kwh = min(vehicle.request.requested_energy_kwh, vehicle.delivered_energy_kwh + energy)
        point.current_allocated_power_kw = power
        delivered.append(energy)
        records.append(PowerAllocation(state.current_time, vehicle_id, point.charger_id, power, remaining, energy))
    state.total_allocated_power_kw = fsum(allocations.values())
    return StationInterval(
        state.current_time, state.current_time + state.config.interval, len(points), len(state.waiting_ids),
        state.total_allocated_power_kw, fsum(delivered),
    )


def simulate(
    requests: Iterable[VehicleRequest], config: StationConfig, *, start_time: datetime,
    end_time: datetime | None = None, queue_policy: QueuePolicy = first_come_first_served,
    power_policy: PowerPolicy = capped_equal_share,
) -> SimulationResult:
    """Run a scenario over a grid-aligned window, defaulting to the last deadline.

    The last boundary resolves completions and departures without supplying energy.
    A user-supplied window that leaves any requests unresolved raises an error.
    """
    points = [ChargingPoint(f"CP-{index + 1:02}", config.max_charging_point_power_kw)
              for index in range(config.charging_points)]
    return _run(StationState(config, start_time, points), requests, end_time, queue_policy, power_policy,
                boundary_ready=False)


def _restore(snapshot: StationSnapshot, config: StationConfig) -> StationState:
    """Restore observable state at the pre-admission boundary on independent copies."""
    time = snapshot.current_time
    validate_grid_time(time, config.interval_minutes, "snapshot time")
    if (snapshot.interval_minutes != config.interval_minutes or snapshot.charging_efficiency != config.charging_efficiency
            or snapshot.station_power_capacity_kw != config.station_power_capacity_kw):
        raise ValueError("Snapshot and station settings disagree.")
    points = [replace(point) for point in snapshot.charging_points]
    expected_ids = {f"CP-{index + 1:02}" for index in range(config.charging_points)}
    if len(points) != config.charging_points or {point.charger_id for point in points} != expected_ids or any(
        not is_finite_real(point.max_power_kw) or not 0 < point.max_power_kw <= config.max_charging_point_power_kw
        for point in points
    ):
        raise ValueError("Snapshot charging points do not match the station layout.")
    occupants = {point.connected_vehicle_id: point.charger_id for point in points if not point.available}
    connected = {vehicle.vehicle_id for vehicle in snapshot.connected_vehicles}
    if (set(occupants) != connected or len(occupants) != sum(not point.available for point in points)
            or len(connected) != len(snapshot.connected_vehicles)):
        raise ValueError("Snapshot occupancy and connected vehicles disagree.")
    vehicles = {}
    for vehicle in (*snapshot.waiting_vehicles, *snapshot.connected_vehicles):
        request = vehicle.request
        validate_grid_time(request.arrival_time, config.interval_minutes, f"{vehicle.vehicle_id} arrival_time")
        validate_grid_time(request.departure_deadline, config.interval_minutes, f"{vehicle.vehicle_id} departure_deadline")
        if vehicle.vehicle_id in vehicles or not request.arrival_time <= time < request.departure_deadline:
            raise ValueError(f"Duplicate or unobservable snapshot vehicle: {vehicle.vehicle_id}.")
        if (vehicle.departure_time is not None or not is_finite_real(vehicle.delivered_energy_kwh)
                or not 0 <= vehicle.delivered_energy_kwh <= request.requested_energy_kwh):
            raise ValueError(f"Invalid snapshot vehicle state: {vehicle.vehicle_id}.")
        if vehicle.vehicle_id in connected:
            validate_grid_time(vehicle.connection_time, config.interval_minutes, "snapshot connection_time")
            if (not request.arrival_time <= vehicle.connection_time <= time
                    or vehicle.assigned_charger_id != occupants[vehicle.vehicle_id]
                    or vehicle.current_status not in (VehicleStatus.CHARGING, VehicleStatus.COMPLETED)
                    or (vehicle.current_status == VehicleStatus.COMPLETED and (
                        config.release_on_completion or vehicle.completion_time is None
                        or not vehicle.connection_time <= vehicle.completion_time <= time
                        or vehicle.remaining_energy_kwh > TOLERANCE
                    )) or (vehicle.current_status == VehicleStatus.CHARGING and vehicle.completion_time is not None)):
                raise ValueError(f"Invalid snapshot connection: {vehicle.vehicle_id}.")
        elif (vehicle.current_status != VehicleStatus.WAITING or vehicle.connection_time is not None
              or vehicle.assigned_charger_id is not None or vehicle.completion_time is not None
              or vehicle.delivered_energy_kwh != 0):
            raise ValueError(f"Invalid snapshot waiting vehicle: {vehicle.vehicle_id}.")
        vehicles[vehicle.vehicle_id] = replace(vehicle)
    return StationState(config, time, points, vehicles, [vehicle.vehicle_id for vehicle in snapshot.waiting_vehicles])


def resume_simulation(
    snapshot: StationSnapshot, future_requests: Iterable[VehicleRequest], config: StationConfig, *,
    end_time: datetime | None = None, queue_policy: QueuePolicy = first_come_first_served,
    power_policy: PowerPolicy = capped_equal_share,
) -> SimulationResult:
    """Resume after issue-time departures and arrivals, before that interval's decisions."""
    return _run(_restore(snapshot, config), future_requests, end_time, queue_policy, power_policy, boundary_ready=True)


def first_interval_decisions(snapshot: StationSnapshot, config: StationConfig,
                             queue_policy: QueuePolicy, power_policy: PowerPolicy) -> tuple[tuple[str, ...], dict[str, float]]:
    """Decode admission and then validated power using the same transition as a rollout."""
    state = _restore(snapshot, config)
    events: list[StationEvent] = []
    _admit(state, queue_policy, events)
    return tuple(event.vehicle_id for event in events), _validated_power(state, power_policy, state.connected_points())


def _run(state: StationState, requests: Iterable[VehicleRequest], end_time: datetime | None,
         queue_policy: QueuePolicy, power_policy: PowerPolicy, *, boundary_ready: bool) -> SimulationResult:
    config, start_time = state.config, state.current_time
    validate_grid_time(start_time, config.interval_minutes, "start_time")
    schedule = tuple(requests)
    ids = set(state.vehicles)
    for request in schedule:
        if request.vehicle_id in ids:
            raise ValueError(f"Duplicate vehicle ID: {request.vehicle_id}.")
        ids.add(request.vehicle_id)
        validate_grid_time(request.arrival_time, config.interval_minutes, f"{request.vehicle_id} arrival_time")
        validate_grid_time(request.departure_deadline, config.interval_minutes, f"{request.vehicle_id} departure_deadline")
        if request.arrival_time < start_time:
            raise ValueError(f"{request.vehicle_id}: arrival_time precedes the simulation start.")
        if boundary_ready and request.arrival_time == start_time:
            raise ValueError(f"{request.vehicle_id}: forecast arrivals must occur strictly after the snapshot.")
    if end_time is None:
        deadlines = [request.departure_deadline for request in schedule]
        deadlines.extend(vehicle.request.departure_deadline for vehicle in state.vehicles.values())
        end_time = max(deadlines, default=start_time)
    stop = end_time
    validate_grid_time(stop, config.interval_minutes, "end_time")
    if stop < start_time:
        raise ValueError("end_time must be at or after start_time.")

    # Only this event scheduler sees the scenario. The station state gains a vehicle on arrival.
    pending = iter(sorted(schedule, key=lambda request: (request.arrival_time, request.vehicle_id)))
    next_request = next(pending, None)
    initial_delivered = tuple((vehicle.vehicle_id, vehicle.delivered_energy_kwh) for vehicle in state.vehicles.values())
    events, intervals, allocations = [], [], []
    while state.current_time < stop:
        if not boundary_ready:
            _finish_boundary(state, events)
        boundary_ready = False
        while next_request is not None and next_request.arrival_time == state.current_time:
            vehicle_id = next_request.vehicle_id
            state.vehicles[vehicle_id] = VehicleState(next_request, current_status=VehicleStatus.WAITING)
            state.waiting_ids.append(vehicle_id)
            events.append(StationEvent(state.current_time, "arrived", vehicle_id, None))
            next_request = next(pending, None)
        _admit(state, queue_policy, events)
        intervals.append(_charge_interval(state, power_policy, allocations))
        state.current_time += config.interval

    _finish_boundary(state, events)
    unresolved = ids.difference(vehicle.vehicle_id for vehicle in state.vehicles.values() if vehicle.departure_time is not None)
    if unresolved:
        raise ValueError(f"The horizon ending at {stop} leaves unresolved requests: {', '.join(sorted(unresolved))}.")
    return SimulationResult(
        config, start_time, stop, tuple(state.vehicles.values()), tuple(intervals), tuple(allocations), tuple(events),
        getattr(queue_policy, "__name__", type(queue_policy).__name__),
        getattr(power_policy, "__name__", type(power_policy).__name__),
        initial_delivered,
    )
