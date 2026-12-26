"""Station settings, immutable requests and the simulator's mutable entities."""

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from numbers import Real
from pathlib import Path


# Absolute tolerance for round-off only, in kW or kWh as appropriate.
TOLERANCE = 1e-9


def is_finite_real(value: object) -> bool:
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class StationConfig:
    charging_points: int = 8
    station_power_capacity_kw: float = 50.0
    max_charging_point_power_kw: float = 11.0
    interval_minutes: int = 15
    normal_daily_arrivals: int = 25
    low_daily_arrivals: int = 15
    high_daily_arrivals: int = 40
    stress_daily_arrivals: int = 60
    random_seed: int = 42
    charging_efficiency: float = 1.0
    vehicle_power_options_kw: tuple[float, ...] = (3.7, 7.0, 11.0)
    departure_buffer_minutes: int = 30
    release_on_completion: bool = True

    def __post_init__(self) -> None:
        for name in ("charging_points", "interval_minutes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if 1440 % self.interval_minutes:
            raise ValueError("interval_minutes must divide a 24-hour day into whole intervals.")
        for name in ("normal_daily_arrivals", "low_daily_arrivals", "high_daily_arrivals",
                     "stress_daily_arrivals", "random_seed", "departure_buffer_minutes"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        for name in ("station_power_capacity_kw", "max_charging_point_power_kw", "charging_efficiency"):
            value = getattr(self, name)
            if not is_finite_real(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number.")
        if self.charging_efficiency > 1:
            raise ValueError("charging_efficiency must be at most 1.")
        options = self.vehicle_power_options_kw
        if not isinstance(options, (list, tuple)) or not options or any(
            not is_finite_real(value) or value <= 0 for value in options
        ):
            raise ValueError("vehicle_power_options_kw must contain finite positive numbers.")
        object.__setattr__(self, "vehicle_power_options_kw", tuple(options))
        if type(self.release_on_completion) is not bool:
            raise ValueError("release_on_completion must be true or false.")

    @classmethod
    def from_json(cls, path: Path) -> "StationConfig":
        settings = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("Station configuration must be a JSON object.")
        try:
            return cls(**settings)
        except TypeError as error:
            raise ValueError(f"Invalid station configuration: {error}") from error

    @property
    def interval(self) -> timedelta:
        return timedelta(minutes=self.interval_minutes)

    @property
    def interval_hours(self) -> float:
        return self.interval_minutes / 60

    def maximum_feasible_power_kw(self, vehicle_limit_kw: float) -> float:
        """Return the grid-side power a vehicle could receive alone at the station."""
        return min(vehicle_limit_kw, self.max_charging_point_power_kw, self.station_power_capacity_kw)


def validate_grid_time(value: datetime, interval_minutes: int, label: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is not None:
        raise ValueError(f"{label} must be a timezone-naive datetime.")
    if value.second or value.microsecond or (value.hour * 60 + value.minute) % interval_minutes:
        raise ValueError(f"{label} ({value}) must align with the {interval_minutes}-minute simulation grid.")


@dataclass(frozen=True)
class VehicleRequest:
    vehicle_id: str
    arrival_time: datetime
    requested_energy_kwh: float
    departure_deadline: datetime
    max_charging_power_kw: float

    def __post_init__(self) -> None:
        if not isinstance(self.vehicle_id, str) or not self.vehicle_id.strip():
            raise ValueError("vehicle_id must be a nonempty string.")
        for name in ("arrival_time", "departure_deadline"):
            value = getattr(self, name)
            if not isinstance(value, datetime) or value.tzinfo is not None:
                raise ValueError(f"{self.vehicle_id}: {name} must be a timezone-naive datetime.")
        if self.departure_deadline <= self.arrival_time:
            raise ValueError(f"{self.vehicle_id}: departure_deadline must be after arrival_time.")
        for name in ("requested_energy_kwh", "max_charging_power_kw"):
            value = getattr(self, name)
            if not is_finite_real(value) or value <= 0:
                raise ValueError(f"{self.vehicle_id}: {name} must be a finite positive number.")


class VehicleStatus(StrEnum):
    NOT_ARRIVED = "NOT_ARRIVED"
    WAITING = "WAITING"
    CHARGING = "CHARGING"
    COMPLETED = "COMPLETED"
    DEPARTED_INCOMPLETE = "DEPARTED_INCOMPLETE"
    LEFT_QUEUE = "LEFT_QUEUE"


@dataclass
class VehicleState:
    request: VehicleRequest
    delivered_energy_kwh: float = 0.0
    connection_time: datetime | None = None
    assigned_charger_id: str | None = None
    completion_time: datetime | None = None
    departure_time: datetime | None = None
    current_status: VehicleStatus = VehicleStatus.NOT_ARRIVED

    @property
    def vehicle_id(self) -> str:
        return self.request.vehicle_id

    @property
    def remaining_energy_kwh(self) -> float:
        return max(0.0, self.request.requested_energy_kwh - self.delivered_energy_kwh)


@dataclass
class ChargingPoint:
    charger_id: str
    max_power_kw: float
    connected_vehicle_id: str | None = None
    current_allocated_power_kw: float = 0.0

    @property
    def available(self) -> bool:
        return self.connected_vehicle_id is None
