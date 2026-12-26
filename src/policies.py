"""Policy interfaces and deterministic conventional charging heuristics."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from math import fsum, inf
from typing import TYPE_CHECKING, Protocol

from src.entities import ChargingPoint, VehicleState, VehicleStatus

if TYPE_CHECKING:
    from src.simulation import StationSnapshot


class QueuePolicy(Protocol):
    def __call__(self, state: "StationSnapshot") -> Sequence[str]: ...


class PowerPolicy(Protocol):
    def __call__(self, state: "StationSnapshot") -> Mapping[str, float]: ...


def first_come_first_served(state: "StationSnapshot") -> list[str]:
    """Select the oldest arrivals first and break ties by vehicle ID."""
    free_points = sum(point.available for point in state.charging_points)
    ordered = sorted(state.waiting_vehicles, key=lambda vehicle: (vehicle.request.arrival_time, vehicle.vehicle_id))
    return [vehicle.vehicle_id for vehicle in ordered[:free_points]]


def earliest_deadline_first(state: "StationSnapshot") -> list[str]:
    """Choose the earliest deadlines, breaking ties by arrival time and ID."""
    free_points = sum(point.available for point in state.charging_points)
    ordered = sorted(state.waiting_vehicles, key=lambda vehicle: (
        vehicle.request.departure_deadline, vehicle.request.arrival_time, vehicle.vehicle_id,
    ))
    return [vehicle.vehicle_id for vehicle in ordered[:free_points]]


def minimum_charging_minutes(
    vehicle: VehicleState, point_power_kw: float, station_capacity_kw: float, efficiency: float,
) -> float:
    """Compute the optimistic remaining charging time with immediate solo access."""
    if vehicle.remaining_energy_kwh <= 0:
        return 0.0
    feasible_rate = min(vehicle.request.max_charging_power_kw, point_power_kw, station_capacity_kw) * efficiency
    return 60 * vehicle.remaining_energy_kwh / feasible_rate if feasible_rate > 0 else inf


def least_slack_time_first(state: "StationSnapshot") -> list[str]:
    """Keep negative slack in the ranking, since it denotes an already infeasible request."""
    free_points = [point for point in state.charging_points if point.available]
    if not free_points:
        return []
    best_point_power = max(point.max_power_kw for point in free_points)

    def priority(vehicle: VehicleState) -> tuple[float, datetime, str]:
        available_minutes = (vehicle.request.departure_deadline - state.current_time).total_seconds() / 60
        minimum_minutes = minimum_charging_minutes(
            vehicle, best_point_power, state.station_power_capacity_kw, state.charging_efficiency,
        )
        return available_minutes - minimum_minutes, vehicle.request.arrival_time, vehicle.vehicle_id

    ordered = sorted(state.waiting_vehicles, key=priority)
    return [vehicle.vehicle_id for vehicle in ordered[:len(free_points)]]


def allowable_power_kw(vehicle: VehicleState, point: ChargingPoint, effective_hours: float) -> float:
    """Limit a constant interval allocation by equipment and remaining energy."""
    if vehicle.current_status != VehicleStatus.CHARGING:
        return 0.0
    return min(vehicle.request.max_charging_power_kw, point.max_power_kw,
               vehicle.remaining_energy_kwh / effective_hours)


def _equal_share_with_caps(caps: dict[str, float], remaining_budget: float) -> dict[str, float]:
    """Satisfy the lowest caps first, redistributing unused shares to the rest."""
    ordered = sorted((cap, vehicle_id) for vehicle_id, cap in caps.items())
    allocations = {}
    for index, (cap, vehicle_id) in enumerate(ordered):
        share = remaining_budget / (len(ordered) - index)
        allocations[vehicle_id] = min(cap, share)
        remaining_budget = max(0.0, remaining_budget - allocations[vehicle_id])
    return allocations


def capped_equal_share(state: "StationSnapshot") -> dict[str, float]:
    """Share the station supply subject to interval and equipment caps."""
    points = {point.connected_vehicle_id: point for point in state.charging_points}
    caps = {vehicle.vehicle_id: allowable_power_kw(vehicle, points[vehicle.vehicle_id], state.effective_hours)
            for vehicle in state.connected_vehicles}
    return _equal_share_with_caps(caps, state.station_power_capacity_kw)


def required_average_power_kw(vehicle: VehicleState, current_time: datetime, efficiency: float) -> float:
    """Return average grid-side power needed to meet a still-active deadline."""
    hours_left = (vehicle.request.departure_deadline - current_time).total_seconds() / 3600
    effective_hours = hours_left * efficiency
    return vehicle.remaining_energy_kwh / effective_hours if effective_hours > 0 else 0.0


def deadline_aware_power_allocation(state: "StationSnapshot") -> dict[str, float]:
    """Cover active deadline rates first, then share spare power within the caps."""
    points = {point.connected_vehicle_id: point for point in state.charging_points}
    capacity = state.station_power_capacity_kw
    if capacity <= 0:
        return {vehicle.vehicle_id: 0.0 for vehicle in state.connected_vehicles}

    caps, requested = {}, {}
    for vehicle in state.connected_vehicles:
        vehicle_id = vehicle.vehicle_id
        hours_left = (vehicle.request.departure_deadline - state.current_time).total_seconds() / 3600
        available_hours = min(hours_left, state.interval_minutes / 60) * state.charging_efficiency
        caps[vehicle_id] = allowable_power_kw(vehicle, points[vehicle_id], available_hours) if available_hours > 0 else 0.0
        requested[vehicle_id] = min(caps[vehicle_id], required_average_power_kw(
            vehicle, state.current_time, state.charging_efficiency,
        ))

    total_requested = fsum(requested.values())
    if total_requested > capacity:
        scale = capacity / total_requested
        return {vehicle_id: power * scale for vehicle_id, power in requested.items()}

    headroom = {vehicle_id: cap - requested[vehicle_id] for vehicle_id, cap in caps.items()}
    extra = _equal_share_with_caps(headroom, capacity - total_requested)
    return {vehicle_id: min(caps[vehicle_id], power + extra[vehicle_id]) for vehicle_id, power in requested.items()}
