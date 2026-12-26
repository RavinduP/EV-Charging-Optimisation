"""Generate reusable synthetic request banks from observable forecast inputs."""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import RESERVED_FINAL_SEEDS
from src.entities import StationConfig, VehicleRequest, is_finite_real, validate_grid_time
from src.ml_data import timestamps
from src.ml_prediction import SavedModel, load_model, predict_delivered_energy, predict_demand_calendar, predict_elapsed_duration
from src.scenario_generator import DEMAND_LEVELS
from src.uncertainty import DemandResidualPool, JULY_START, JULY_STOP, add_residual, integer_counts, read_calibration, read_session_pairs, session_residual_group


class ForecastMode(StrEnum):
    RAW_POINT = "RAW_POINT"
    CALIBRATED_POINT = "CALIBRATED_POINT"
    UNCERTAINTY_AWARE = "UNCERTAINTY_AWARE"
    STATISTICAL_REFERENCE_POINT = "STATISTICAL_REFERENCE_POINT"


def validate_forecast_seed(seed: int) -> None:
    if type(seed) is not int or seed < 0 or seed in RESERVED_FINAL_SEEDS:
        raise ValueError("Choose a nonnegative integer development seed outside 1000–1019.")


@dataclass(frozen=True)
class UncertaintyConfig:
    forecast_horizon_minutes: int
    interval_minutes: int
    scenario_count: int
    random_seed: int
    demand_forecasting_method: str
    demand_scaling_method: str
    nominal_demand_level: str
    energy_residual_sampling: str
    duration_residual_sampling: str
    demand_block_sampling: str
    minimum_matching_days: int
    minimum_energy_kwh: float
    minimum_duration_minutes: float
    minimum_residual_subgroup_size: int
    nominal_interval_coverage: float
    station_venue: str
    station_charger_type: int
    diagnostic_cutoff: str
    demonstration_issue_times: tuple[str, ...]

    def __post_init__(self) -> None:
        for number in (self.forecast_horizon_minutes, self.interval_minutes, self.scenario_count,
                       self.minimum_matching_days, self.minimum_residual_subgroup_size):
            if type(number) is not int or number <= 0:
                raise ValueError("Forecast horizon, interval, scenario count and subgroup limits must be positive integers.")
        if 1440 % self.interval_minutes or self.forecast_horizon_minutes % self.interval_minutes:
            raise ValueError("Forecast intervals must divide both the horizon and a calendar day exactly.")
        validate_forecast_seed(self.random_seed)
        if self.nominal_demand_level not in DEMAND_LEVELS:
            raise ValueError("The nominal demand level must be low, normal, high or stress.")
        if (self.demand_forecasting_method != "frozen_calendar_a2" or
                self.demand_scaling_method != "nominal_over_training_daily_mean" or
                self.demand_block_sampling != "matching_calendar_day"):
            raise ValueError("Choose the supported frozen A2 forecast, training-mean scaling and calendar-day block sampling.")
        if (self.energy_residual_sampling != self.duration_residual_sampling or
                self.energy_residual_sampling not in {"paired_time_of_day", "paired_full_pool"}):
            raise ValueError("Energy and duration must use the same supported paired residual method.")
        if any(not is_finite_real(value) or value <= 0 for value in (self.minimum_energy_kwh, self.minimum_duration_minutes)):
            raise ValueError("Generated energy and duration floors must be finite and positive.")
        if not is_finite_real(self.nominal_interval_coverage) or not 0 < self.nominal_interval_coverage < 1:
            raise ValueError("Nominal interval coverage must be between zero and one.")
        if not isinstance(self.station_venue, str) or not self.station_venue.strip() or type(self.station_charger_type) is not int:
            raise ValueError("The hypothetical site needs a venue and integer charger type from training.")
        if not isinstance(self.demonstration_issue_times, (list, tuple)) or not self.demonstration_issue_times:
            raise ValueError("Supply at least one predetermined demonstration issue time.")
        object.__setattr__(self, "demonstration_issue_times", tuple(self.demonstration_issue_times))

    @classmethod
    def from_json(cls, path: Path):
        return cls(**json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class TrainingDemand:
    daily_mean: float
    slot_means: pd.Series
    fallback_mean: float
    days: int
    total: int

    def weekday_slot_prediction(self, times: pd.DatetimeIndex) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([times.day_of_week, times.hour, times.minute])
        return self.slot_means.reindex(keys).fillna(self.fallback_mean).to_numpy(dtype=float)


def read_training_demand(path: Path, boundaries: dict, interval_minutes: int) -> TrainingDemand:
    rows = pd.read_csv(path, usecols=["timestamp", "split", "session_start_count"])
    rows = rows.loc[rows["split"].eq("train")].sort_values("timestamp")
    stamp = pd.DatetimeIndex(timestamps(rows["timestamp"], "training demand timestamp"))
    start, stop = map(pd.Timestamp, (boundaries["train_start"], boundaries["selection_start"]))
    expected = pd.date_range(start, stop, freq=f"{interval_minutes}min", inclusive="left")
    y = rows["session_start_count"].to_numpy(dtype=float)
    if (not len(rows) or len(stamp) != len(expected) or not (stamp == expected).all()
            or not np.isfinite(y).all() or (y < 0).any() or not np.equal(y, np.floor(y)).all()):
        raise ValueError("Demand scaling needs the complete training interval grid with valid integer counts.")
    days = len(stamp.normalize().unique())
    slots = pd.Series(y).groupby([stamp.day_of_week, stamp.hour, stamp.minute]).mean()
    return TrainingDemand(float(y.sum() / days), slots, float(y.mean()), days, int(y.sum()))


def demand_scale(nominal_daily_arrivals: float, mean_training_daily_starts: float) -> float:
    if not is_finite_real(nominal_daily_arrivals) or nominal_daily_arrivals < 0:
        raise ValueError("Nominal daily arrivals must be finite and nonnegative.")
    if not is_finite_real(mean_training_daily_starts) or mean_training_daily_starts <= 0:
        raise ValueError("The complete historical training daily mean must be finite and positive.")
    return nominal_daily_arrivals / mean_training_daily_starts


@dataclass(frozen=True)
class IntervalForecast:
    arrival_time: datetime
    point_pooled_count: float
    sampled_demand_residual: float | None
    demand_source_day: datetime | None
    demand_block_group: str | None
    pooled_scenario_count: float
    virtual_expected_count: float
    arrivals: int
    demand_clip_share: float


@dataclass(frozen=True)
class ScenarioVehicle:
    scenario_id: str
    request: VehicleRequest
    duration_proxy_minutes: float
    predicted_energy_kwh: float
    predicted_duration_minutes: float
    source_row_id: int | None
    energy_residual: float | None
    duration_residual: float | None
    residual_group: str | None
    energy_clip_share: float
    duration_clip_share: float


@dataclass(frozen=True)
class ForecastScenario:
    scenario_id: str
    mode: ForecastMode
    issue_time: datetime
    nominal_daily_arrivals: float
    seed: int | None
    weight: float
    scale: float
    intervals: tuple[IntervalForecast, ...]
    vehicles: tuple[ScenarioVehicle, ...]

    @property
    def requests(self) -> tuple[VehicleRequest, ...]:
        return tuple(vehicle.request for vehicle in self.vehicles)

    @property
    def end_time(self) -> datetime:
        """Continue through deadlines, including when they exceed the arrivals horizon."""
        last_arrival_boundary = self.intervals[-1].arrival_time
        return max(last_arrival_boundary, max((request.departure_deadline for request in self.requests),
                                             default=last_arrival_boundary))


@dataclass(frozen=True)
class ForecastGenerator:
    config: UncertaintyConfig
    station: StationConfig
    training: TrainingDemand
    calendar_model: SavedModel
    energy_model: SavedModel
    duration_model: SavedModel
    demand_residuals: pd.DataFrame
    lag_residuals: pd.DataFrame
    session_pairs: pd.DataFrame
    demand_pool: DemandResidualPool
    station_operator: int

    def generate(self, issue_time: datetime, nominal_daily_arrivals: float | None = None, *,
                 horizon_minutes: int | None = None, seed: int | None = None, scenario_count: int | None = None,
                 mode: ForecastMode = ForecastMode.UNCERTAINTY_AWARE) -> tuple[ForecastScenario, ...]:
        """Issue a bank from clock time and nominal demand, after current arrivals are observed."""
        mode = ForecastMode(mode)
        config = self.config
        step = config.interval_minutes
        validate_grid_time(issue_time, step, "forecast issue_time")
        horizon = config.forecast_horizon_minutes if horizon_minutes is None else horizon_minutes
        requested_count = config.scenario_count if scenario_count is None else scenario_count
        if type(horizon) is not int or horizon <= 0 or horizon % step:
            raise ValueError("The forecast horizon must be a positive whole number of intervals.")
        if type(requested_count) is not int or requested_count <= 0:
            raise ValueError("The scenario count must be a positive integer.")
        seed = config.random_seed if seed is None else seed
        validate_forecast_seed(seed)
        nominal = (getattr(self.station, f"{config.nominal_demand_level}_daily_arrivals")
                   if nominal_daily_arrivals is None else nominal_daily_arrivals)
        scale = demand_scale(nominal, self.training.daily_mean)
        arrivals = pd.date_range(pd.Timestamp(issue_time) + pd.Timedelta(minutes=step), periods=horizon // step,
                                 freq=f"{step}min")
        count_point = (self.training.weekday_slot_prediction(arrivals) if mode is ForecastMode.STATISTICAL_REFERENCE_POINT
                       else predict_demand_calendar(self.calendar_model, arrivals))
        context = pd.DataFrame({"session_start": arrivals, "Location": config.station_venue,
                                "ChargerType": config.station_charger_type, "ChargerCompany": self.station_operator})
        energy_point = predict_delivered_energy(self.energy_model, context)
        duration_point = predict_elapsed_duration(self.duration_model, context)

        stochastic = mode is ForecastMode.UNCERTAINTY_AWARE
        size = requested_count if stochastic else 1
        banks = []
        streams = np.random.SeedSequence([seed, 6042]).spawn(size) if stochastic else [None]
        for index, stream in enumerate(streams, start=1):
            if stochastic:
                count_seed, vehicle_seed = stream.spawn(2)
                demand_rng, vehicle_rng = np.random.default_rng(count_seed), np.random.default_rng(vehicle_seed)
                residuals, days, groups = self.demand_pool.sample_blocks(arrivals, demand_rng)
                pooled, clipped = add_residual(count_point, residuals, 0.0)
                residuals = residuals.tolist()
                clip_share = clipped.astype(float)
            else:
                demand_rng = vehicle_rng = None
                residuals = days = groups = [None] * len(arrivals)
                if mode is ForecastMode.CALIBRATED_POINT:
                    samples = [add_residual(point, self.demand_pool.draws_at(time), 0.0)
                               for time, point in zip(arrivals, count_point, strict=True)]
                    pooled = np.array([values.mean() for values, _ in samples])
                    clip_share = np.array([clipped.mean() for _, clipped in samples])
                else:
                    pooled, clip_share = count_point, np.zeros(len(arrivals))

            virtual = pooled * scale
            counts = integer_counts(virtual, demand_rng)
            intervals = tuple(IntervalForecast(time.to_pydatetime(), float(point), residual,
                                               day.to_pydatetime() if day is not None else None, group,
                                               float(value), float(expected), int(count), float(clips))
                              for time, point, residual, day, group, value, expected, count, clips in zip(
                                  arrivals, count_point, residuals, days, groups, pooled, virtual, counts, clip_share, strict=True))
            bank_label = f"forecast-{issue_time:%Y%m%dT%H%M}-{horizon}-{nominal}-{mode}"
            scenario_id = f"{bank_label}-{seed}-{index:02}" if stochastic else bank_label
            vehicles = self._generate_vehicles(scenario_id, intervals, energy_point, duration_point, mode, vehicle_rng)
            banks.append(ForecastScenario(scenario_id, mode, issue_time, float(nominal), seed if stochastic else None,
                                          1 / size, scale, intervals, vehicles))
        return tuple(banks)

    def _generate_vehicles(self, scenario_id, intervals, energy_point, duration_point, mode, rng):
        result = []
        cfg = self.config
        options = self.station.vehicle_power_options_kw
        for interval, point_energy, point_duration in zip(intervals, energy_point, duration_point, strict=True):
            if not interval.arrivals:
                continue
            residual_group = None
            pool = None
            if mode in (ForecastMode.UNCERTAINTY_AWARE, ForecastMode.CALIBRATED_POINT):
                pool, residual_group = session_residual_group(self.session_pairs, interval.arrival_time.hour,
                                                             cfg.minimum_residual_subgroup_size, cfg.energy_residual_sampling)
            for _ in range(interval.arrivals):
                source_id = energy_error = duration_error = None
                if rng is not None:
                    row = pool.iloc[int(rng.integers(len(pool)))]
                    source_id, energy_error, duration_error = int(row.source_row_id), float(row.residual_energy), float(row.residual_duration)
                    re, rd = energy_error, duration_error
                    power = float(rng.choice(options))
                else:
                    re, rd = (pool["residual_energy"], pool["residual_duration"]) if pool is not None else (0.0, 0.0)
                    power = float(options[len(result) % len(options)])
                energy, energy_clips = add_residual(point_energy, re, cfg.minimum_energy_kwh)
                duration, duration_clips = add_residual(point_duration, rd, cfg.minimum_duration_minutes)
                energy_proxy, duration_proxy = float(energy.mean()), float(duration.mean())
                solo_power = self.station.maximum_feasible_power_kw(power) * self.station.charging_efficiency
                window = max(duration_proxy, 60 * energy_proxy / solo_power) + self.station.departure_buffer_minutes
                deadline = interval.arrival_time + timedelta(minutes=cfg.interval_minutes * ceil(window / cfg.interval_minutes))
                request = VehicleRequest(f"{scenario_id}/vehicle-{len(result) + 1:03}", interval.arrival_time,
                                         energy_proxy, deadline, power)
                result.append(ScenarioVehicle(scenario_id, request, duration_proxy, float(point_energy), float(point_duration),
                                              source_id, energy_error, duration_error, residual_group,
                                              float(energy_clips.mean()), float(duration_clips.mean())))
        return tuple(result)


def load_forecast_generator(root: Path, config: UncertaintyConfig, station: StationConfig) -> ForecastGenerator:
    """Load frozen models and training/July inputs. This interface has no realised future requests."""
    model_dir = root / "models"
    calibration = root / "outputs/results/ml"
    calendar_model, energy_model, duration_model = (load_model(model_dir, task) for task in ("demand_calendar", "energy", "duration"))
    if not config.interval_minutes == station.interval_minutes == calendar_model.metadata["forecast_settings"]["interval_minutes"]:
        raise ValueError("The uncertainty, station and frozen demand model intervals must match.")
    history = read_training_demand(root / "data/processed/demand_forecasting.csv", calendar_model.metadata["windows"], config.interval_minutes)
    demand = read_calibration(calibration / "calibration_demand_calendar.csv", "timestamp", "demand_calendar")
    lag = read_calibration(calibration / "calibration_demand_lag.csv", "timestamp", "demand_lag")
    expected = pd.date_range(JULY_START, JULY_STOP, freq=f"{config.interval_minutes}min", inclusive="left")
    if (len(demand) != len(expected) or not (demand["timestamp"].array == expected).all() or
            not lag[["timestamp", "actual"]].equals(demand[["timestamp", "actual"]])):
        raise ValueError("Both demand calibration exports must cover the same complete July observation grid.")
    if not demand["model_id"].eq(calendar_model.metadata["model_id"]).all() or not np.allclose(
        predict_demand_calendar(calendar_model, demand["timestamp"]), demand["predicted"], atol=1e-10, rtol=1e-12,
    ):
        raise ValueError("Calendar residuals disagree with the frozen A2 predictions.")
    pool = DemandResidualPool.from_frame(demand, config.interval_minutes, config.minimum_matching_days)
    pairs = read_session_pairs(calibration, root / "data/processed/cleaned_sessions.csv")
    context = pairs[["session_start", "Location", "ChargerType", "ChargerCompany"]]
    for model, prediction, name in ((energy_model, predict_delivered_energy, "energy"),
                                    (duration_model, predict_elapsed_duration, "duration")):
        if not pairs[f"model_id_{name}"].eq(model.metadata["model_id"]).all() or not np.allclose(
            prediction(model, context), pairs[f"predicted_{name}"], atol=1e-9, rtol=1e-12,
        ):
            raise ValueError(f"July {name} residuals disagree with the frozen model predictions.")

    training_categories = pd.read_csv(root / "data/processed/simulation_calibration_train.csv",
                                      usecols=["split", "Location", "ChargerType", "ChargerCompany"])
    if not training_categories["split"].eq("train").all():
        raise ValueError("Hypothetical station metadata must come from training only.")
    operator = training_categories.loc[training_categories["Location"].eq(config.station_venue)
                                      & training_categories["ChargerType"].eq(config.station_charger_type), "ChargerCompany"].mode()
    if operator.empty:
        raise ValueError("No training operator category matches the hypothetical venue and charger type.")
    return ForecastGenerator(config, station, history, calendar_model, energy_model, duration_model,
                             demand, lag, pairs, pool, int(operator.iloc[0]))
