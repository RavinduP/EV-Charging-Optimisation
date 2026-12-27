"""Compute vehicle outcomes, system metrics and independent constraint checks."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from math import fsum
from statistics import mean

from src.entities import TOLERANCE, VehicleStatus
from src.simulation import SimulationResult


@dataclass(frozen=True)
class VehicleResult:
    vehicle_id: str
    arrival_time: datetime
    departure_deadline: datetime
    connection_time: datetime | None
    charger_id: str | None
    completion_time: datetime | None
    departure_time: datetime
    final_status: str
    max_charging_power_kw: float
    requested_energy_kwh: float
    delivered_energy_kwh: float
    unmet_energy_kwh: float
    waiting_time_minutes: float
    individually_infeasible: bool


def vehicle_results(result: SimulationResult) -> list[VehicleResult]:
    """Include every arrival, including those that never reached a charger."""
    rows = []
    for vehicle in result.vehicles:
        request = vehicle.request
        wait_end = vehicle.connection_time or vehicle.departure_time
        wait = (wait_end - request.arrival_time).total_seconds() / 60
        window_hours = (request.departure_deadline - request.arrival_time).total_seconds() / 3600
        feasible_energy = (result.config.maximum_feasible_power_kw(request.max_charging_power_kw)
                           * window_hours * result.config.charging_efficiency)
        rows.append(VehicleResult(
            request.vehicle_id, request.arrival_time, request.departure_deadline, vehicle.connection_time,
            vehicle.assigned_charger_id, vehicle.completion_time, vehicle.departure_time, str(vehicle.current_status),
            request.max_charging_power_kw, request.requested_energy_kwh, vehicle.delivered_energy_kwh,
            vehicle.remaining_energy_kwh, wait, request.requested_energy_kwh > feasible_energy + TOLERANCE,
        ))
    return rows


def audit_constraints(result: SimulationResult) -> list[str]:
    """Verify recorded capacities, occupancy, eligibility and energy conservation."""
    violations = []
    config = result.config
    known_vehicles = {vehicle.vehicle_id: vehicle for vehicle in result.vehicles}
    known_points = {f"CP-{index + 1:02}" for index in range(config.charging_points)}
    intervals = {interval.interval_start: interval for interval in result.intervals}
    grouped = defaultdict(list)
    cumulative = defaultdict(float, result.initial_delivered_kwh)
    effective_hours = config.interval_hours * config.charging_efficiency

    for row in result.allocations:
        time = row.interval_start
        grouped[time].append(row)
        vehicle = known_vehicles.get(row.vehicle_id)
        if vehicle is None or row.charger_id not in known_points or time not in intervals:
            violations.append(f"{time}: allocation has an unknown vehicle, point or interval.")
            continue
        request = vehicle.request
        if (vehicle.connection_time is None or time < vehicle.connection_time or time < request.arrival_time
                or intervals[time].interval_end > min(request.departure_deadline, vehicle.departure_time)
                or row.charger_id != vehicle.assigned_charger_id):
            violations.append(f"{time}: {row.vehicle_id} was allocated outside its admitted charging window.")

        power_cap = min(config.max_charging_point_power_kw, request.max_charging_power_kw)
        remaining = request.requested_energy_kwh - cumulative[row.vehicle_id]
        cumulative[row.vehicle_id] += row.delivered_energy_kwh
        if not 0 <= row.allocated_power_kw <= power_cap + TOLERANCE:
            violations.append(f"{time}: {row.vehicle_id} exceeded a point or vehicle power constraint.")
        if vehicle.completion_time is not None and time >= vehicle.completion_time and row.allocated_power_kw > TOLERANCE:
            violations.append(f"{time}: {row.vehicle_id} received power after completion.")
        if (not 0 <= row.delivered_energy_kwh <= remaining + TOLERANCE
                or abs(row.remaining_before_kwh - remaining) > TOLERANCE
                or abs(row.delivered_energy_kwh - row.allocated_power_kw * effective_hours) > TOLERANCE):
            violations.append(f"{time}: {row.vehicle_id} has inconsistent energy accounting.")

    for time, interval in intervals.items():
        rows = grouped[time]
        power = fsum(row.allocated_power_kw for row in rows)
        energy = fsum(row.delivered_energy_kwh for row in rows)
        if len(rows) > config.charging_points or len({row.charger_id for row in rows}) != len(rows):
            violations.append(f"{time}: station point capacity or exclusive occupancy was violated.")
        if len({row.vehicle_id for row in rows}) != len(rows) or len(rows) != interval.connected_vehicle_count:
            violations.append(f"{time}: station occupancy and vehicle assignments disagree.")
        if not 0 <= power <= config.station_power_capacity_kw + TOLERANCE:
            violations.append(f"{time}: station power capacity was violated.")
        if abs(power - interval.allocated_power_kw) > TOLERANCE or abs(energy - interval.delivered_energy_kwh) > TOLERANCE:
            violations.append(f"{time}: interval totals disagree with the allocation records.")

    for vehicle in result.vehicles:
        if (abs(cumulative[vehicle.vehicle_id] - vehicle.delivered_energy_kwh) > TOLERANCE
                or not 0 <= vehicle.delivered_energy_kwh <= vehicle.request.requested_energy_kwh + TOLERANCE):
            violations.append(f"{vehicle.vehicle_id}: final energy disagrees with allocation records or the request.")
    return violations


def compute_metrics(result: SimulationResult) -> dict[str, int | float]:
    """Aggregate across all arrivals and every interval of the observation window."""
    rows = vehicle_results(result)
    admitted = [row for row in rows if row.connection_time is not None]
    completed = sum(row.final_status == VehicleStatus.COMPLETED for row in rows)
    intervals = result.intervals
    occupied = sum(interval.connected_vehicle_count for interval in intervals)
    point_intervals = len(intervals) * result.config.charging_points
    return {
        "arrivals": len(rows),
        "admitted_vehicles": len(admitted),
        "fully_satisfied_vehicles": completed,
        "incomplete_charging_departures": sum(row.final_status == VehicleStatus.DEPARTED_INCOMPLETE for row in rows),
        "left_without_admission": sum(row.final_status == VehicleStatus.LEFT_QUEUE for row in rows),
        "average_wait_all_minutes": mean(row.waiting_time_minutes for row in rows) if rows else 0.0,
        "average_wait_admitted_minutes": mean(row.waiting_time_minutes for row in admitted) if admitted else 0.0,
        "maximum_wait_minutes": max((row.waiting_time_minutes for row in rows), default=0.0),
        "total_requested_energy_kwh": fsum(row.requested_energy_kwh for row in rows),
        "total_delivered_energy_kwh": fsum(row.delivered_energy_kwh for row in rows),
        "total_unmet_energy_kwh": fsum(row.unmet_energy_kwh for row in rows),
        "fully_satisfied_percentage": 100 * completed / len(rows) if rows else 0.0,
        "charging_point_utilization_percentage": 100 * occupied / point_intervals if point_intervals else 0.0,
        "peak_charging_power_kw": max((interval.allocated_power_kw for interval in intervals), default=0.0),
        "average_charging_power_kw": mean(interval.allocated_power_kw for interval in intervals) if intervals else 0.0,
        "individually_infeasible_requests": sum(row.individually_infeasible for row in rows),
        "peak_connected_vehicles": max((interval.connected_vehicle_count for interval in intervals), default=0),
        "peak_waiting_queue_length": max((interval.waiting_vehicle_count for interval in intervals), default=0),
        "interval_count": len(intervals),
        "constraint_violations": len(audit_constraints(result)),
    }
