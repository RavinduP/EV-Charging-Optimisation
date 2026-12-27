"""Decode six real-valued weights into non-preemptive station policies."""

from collections.abc import Iterable
from math import fsum

from src.entities import is_finite_real
from src.policies import allowable_power_kw, minimum_charging_minutes
from src.simulation import StationSnapshot


GENE_NAMES = ("queue_wait", "queue_urgency", "queue_fast_completion", "power_urgency",
              "power_remaining_fraction", "power_near_completion")
INITIAL_CHROMOSOME = (0.5,) * len(GENE_NAMES)


def validate_chromosome(genes: Iterable[float]) -> tuple[float, ...]:
    values = tuple(genes)
    if len(values) != len(GENE_NAMES) or any(not is_finite_real(value) or not 0 <= value <= 1 for value in values):
        raise ValueError("A chromosome must contain six finite real genes in [0, 1].")
    return tuple(float(value) for value in values)


def repair_chromosome(genes: Iterable[float]) -> tuple[float, ...]:
    values = tuple(genes)
    if len(values) != len(GENE_NAMES) or any(not is_finite_real(value) for value in values):
        raise ValueError("Bounded repair requires six finite real genes.")
    return tuple(min(1.0, max(0.0, value)) for value in values)


def _normalise(weights: tuple[float, ...]) -> tuple[float, ...]:
    total = fsum(weights)
    return tuple(weight / total for weight in weights) if total else (0.0,) * len(weights)


def _score(weights, features) -> float:
    return fsum(weight * feature for weight, feature in zip(weights, features, strict=True))


def _time_features(vehicle, point_power, state):
    available = (vehicle.request.departure_deadline - state.current_time).total_seconds() / 60
    needed = minimum_charging_minutes(vehicle, point_power, state.station_power_capacity_kw, state.charging_efficiency)
    return min(1.0, needed / max(available, 1e-9)), 1 / (1 + needed / 60)


def _weighted_share(caps: dict[str, float], scores: dict[str, float], budget: float) -> dict[str, float]:
    """Allocate proportional shares and redistribute whenever a cap is reached."""
    allocations = dict.fromkeys(caps, 0.0)
    active = [vehicle_id for vehicle_id, cap in caps.items() if cap > 0]
    while active and budget > 0:
        total = fsum(scores[vehicle_id] for vehicle_id in active)
        shares = {vehicle_id: budget * (scores[vehicle_id] / total if total else 1 / len(active))
                  for vehicle_id in active}
        limited = [vehicle_id for vehicle_id in active if shares[vehicle_id] >= caps[vehicle_id]]
        if not limited:
            allocations.update(shares)
            break
        for vehicle_id in limited:
            allocations[vehicle_id] = caps[vehicle_id]
        budget = max(0.0, budget - fsum(caps[vehicle_id] for vehicle_id in limited))
        active = [vehicle_id for vehicle_id in active if vehicle_id not in limited]
    return allocations


def decode_policies(genes: Iterable[float]):
    """Build deterministic policy callables over observable snapshots only."""
    chromosome = validate_chromosome(genes)
    queue_weights = _normalise(chromosome[:3])
    power_weights = _normalise(chromosome[3:])

    def ga_queue(state: StationSnapshot) -> list[str]:
        free = [point for point in state.charging_points if point.available]
        if not free:
            return []
        fastest = max(point.max_power_kw for point in free)

        def priority(vehicle):
            wait = (state.current_time - vehicle.request.arrival_time).total_seconds() / 60
            urgency, speed = _time_features(vehicle, fastest, state)
            score = _score(queue_weights, (wait / (wait + 120), urgency, speed))
            return -score, vehicle.request.arrival_time, vehicle.vehicle_id

        choices = (vehicle for vehicle in state.waiting_vehicles
                   if vehicle.request.arrival_time <= state.current_time < vehicle.request.departure_deadline)
        return [vehicle.vehicle_id for vehicle in sorted(choices, key=priority)[:len(free)]]

    def ga_power(state: StationSnapshot) -> dict[str, float]:
        points = {point.connected_vehicle_id: point for point in state.charging_points}
        caps, scores = {}, {}
        for vehicle in state.connected_vehicles:
            request = vehicle.request
            if not request.arrival_time <= state.current_time < request.departure_deadline:
                continue
            point = points[vehicle.vehicle_id]
            usable_hours = min(state.interval_minutes / 60,
                               (request.departure_deadline - state.current_time).total_seconds() / 3600)
            caps[vehicle.vehicle_id] = allowable_power_kw(vehicle, point, usable_hours * state.charging_efficiency)
            urgency, near_finish = _time_features(vehicle, point.max_power_kw, state)
            scores[vehicle.vehicle_id] = _score(power_weights, (
                urgency, vehicle.remaining_energy_kwh / request.requested_energy_kwh, near_finish,
            ))
        return _weighted_share(caps, scores, state.station_power_capacity_kw)

    return ga_queue, ga_power
