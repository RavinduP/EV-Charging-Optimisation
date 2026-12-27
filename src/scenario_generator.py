"""Build deterministic demonstrations and synthetic requests informed by training data."""

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import ceil
from pathlib import Path
from random import Random

from src.entities import StationConfig, VehicleRequest, is_finite_real, validate_grid_time


DEFAULT_DAY = datetime(2025, 1, 1)
DEMAND_LEVELS = ("low", "normal", "high", "stress")


@dataclass(frozen=True)
class CalibrationSession:
    source_row_id: int
    session_start: datetime
    delivered_energy_kwh: float
    elapsed_duration_minutes: float


@dataclass(frozen=True)
class Scenario:
    name: str
    start_time: datetime
    end_time: datetime
    requests: tuple[VehicleRequest, ...]
    seed: int | None = None
    calibration_source_rows: tuple[int, ...] = ()

    @property
    def input_type(self) -> str:
        return "synthetic_handcrafted" if self.seed is None else "synthetic_data_informed"


def load_training_calibration(path: Path) -> tuple[CalibrationSession, ...]:
    """Read paired observations and reject records outside the training split."""
    required = {"source_row_id", "session_start", "split", "delivered_energy_kwh", "elapsed_duration_minutes"}
    calibration = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Calibration CSV is missing fields: {', '.join(sorted(required - set(reader.fieldnames or [])))}.")
        for row in reader:
            if row["split"] != "train":
                raise ValueError(f"Calibration CSV line {reader.line_num} is outside the training split.")
            try:
                observation = CalibrationSession(
                    int(row["source_row_id"]), datetime.strptime(row["session_start"], "%Y-%m-%d %H:%M:%S"),
                    float(row["delivered_energy_kwh"]), float(row["elapsed_duration_minutes"]),
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"Malformed calibration record on CSV line {reader.line_num}.") from error
            if any(not is_finite_real(value) or value <= 0 for value in (
                observation.source_row_id, observation.delivered_energy_kwh, observation.elapsed_duration_minutes,
            )):
                raise ValueError(f"Calibration ID, delivered energy and duration must be positive on CSV line {reader.line_num}.")
            calibration.append(observation)
    if not calibration:
        raise ValueError("The training calibration CSV is empty.")
    return tuple(calibration)


def generate_informed_scenario(
    name: str, config: StationConfig, calibration: tuple[CalibrationSession, ...], *,
    seed: int | None = None, day_start: datetime = DEFAULT_DAY,
) -> Scenario:
    """Sample training rows with replacement and construct feasible individual windows."""
    if name not in DEMAND_LEVELS:
        raise ValueError(f"Unknown demand level: {name}.")
    seed = config.random_seed if seed is None else seed
    if type(seed) is not int or seed < 0:
        raise ValueError("Scenario seed must be a nonnegative integer.")
    validate_grid_time(day_start, config.interval_minutes, "day_start")
    if day_start.hour or day_start.minute:
        raise ValueError("day_start must be at midnight.")
    if not calibration:
        raise ValueError("At least one training observation is required.")

    generator = Random(seed)
    requests, source_ids = [], []
    count = getattr(config, f"{name}_daily_arrivals")
    for index in range(1, count + 1):
        observation = generator.choice(calibration)
        recorded_minute = observation.session_start.hour * 60 + observation.session_start.minute
        arrival_minute = recorded_minute // config.interval_minutes * config.interval_minutes
        arrival = day_start + timedelta(minutes=arrival_minute)
        vehicle_power = generator.choice(config.vehicle_power_options_kw)
        energy = observation.delivered_energy_kwh
        feasible_power = config.maximum_feasible_power_kw(vehicle_power)
        minimum_minutes = 60 * energy / (feasible_power * config.charging_efficiency)
        window = max(observation.elapsed_duration_minutes, minimum_minutes) + config.departure_buffer_minutes
        deadline = arrival + ceil(window / config.interval_minutes) * config.interval
        requests.append(VehicleRequest(f"{name}-{index:03}", arrival, energy, deadline, vehicle_power))
        source_ids.append(observation.source_row_id)

    latest_deadline = max((request.departure_deadline for request in requests), default=day_start)
    end_time = max(day_start + timedelta(days=1), latest_deadline)
    return Scenario(name, day_start, end_time, tuple(requests), seed, tuple(source_ids))


def make_demo(config: StationConfig, *, start_time: datetime = DEFAULT_DAY) -> Scenario:
    """Exercise one solo arrival, a full-station burst and deliberately short deadlines."""
    validate_grid_time(start_time, config.interval_minutes, "demo start_time")
    fast_power = max(config.vehicle_power_options_kw)
    slow_power = min(config.vehicle_power_options_kw)
    effective_hours = config.interval_hours * config.charging_efficiency

    def request(vehicle_id: str, arrival_step: int, deadline_step: int, energy: float, power: float) -> VehicleRequest:
        return VehicleRequest(vehicle_id, start_time + arrival_step * config.interval, energy,
                              start_time + deadline_step * config.interval, power)

    solo_rate = config.maximum_feasible_power_kw(fast_power)
    slow_rate = config.maximum_feasible_power_kw(slow_power)
    requests = [request("demo-solo", 0, 3, 1.5 * solo_rate * effective_hours, fast_power)]
    requests.append(request("demo-burst-001", 4, 5, 2 * slow_rate * effective_hours, slow_power))
    for index in range(2, config.charging_points + 1):
        power = config.vehicle_power_options_kw[(index - 1) % len(config.vehicle_power_options_kw)]
        requests.append(request(f"demo-burst-{index:03}", 4, 12, 6.0, power))
    requests.extend([
        request("demo-wait-short-1", 4, 5, 2.0, fast_power),
        request("demo-wait-short-2", 4, 5, 2.0, fast_power),
        request("demo-wait-until-free", 4, 12, 4.0, fast_power),
    ])
    return Scenario("demo", start_time, start_time + 12 * config.interval, tuple(requests))
