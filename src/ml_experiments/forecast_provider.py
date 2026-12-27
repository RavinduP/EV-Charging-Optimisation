"""Bind versioned point models and their July pools to the original generator."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.entities import StationConfig
from src.forecast_scenarios import ForecastGenerator, ForecastMode, UncertaintyConfig, read_training_demand
from src.ml_prediction import SavedModel, load_model, predict_delivered_energy, predict_demand_calendar, predict_elapsed_duration
from src.preprocessing import CALENDAR_FEATURES
from src.scenario_generator import DEMAND_LEVELS
from src.uncertainty import DemandResidualPool, JULY_START, JULY_STOP, read_calibration, read_session_pairs
from src.ml_experiments.experiment_data import development_station_context
from src.ml_experiments.experiment_integrity import hash_file
from src.ml_experiments.prediction_adapter import load_experimental_model, model_directory, UNITS
from src.ml_experiments.refit_selection import read_json


DEFAULT = "original_phase9"
VERSIONS = (DEFAULT, "refitted_control", "experimental_ml")
TASKS = ("demand_calendar", "energy", "duration")
VERSION_ROLES = {"refitted_control": "refitted_control", "experimental_ml": "selected"}
UNCERTAINTY_DIR = Path("models/experiments/uncertainty")
REGISTRY_FILE = UNCERTAINTY_DIR / "version_registry.json"
ARCHIVE = Path("outputs/results/ml")
RESIDUAL_FILES = (
    "calibration_demand_calendar.csv", "calibration_energy.csv", "calibration_duration.csv", "calibration_session_pairs.csv",
)
FIXED_CONFIG = Path("config/uncertainty_config.json")
FIXED_STATION = Path("config/station_config.json")
DEMAND_GRID = Path("data/processed/demand_forecasting.csv")
CLEANED = Path("data/processed/cleaned_sessions.csv")
STATION_CONTEXT = Path("data/processed/simulation_calibration_train.csv")
SHARED_FILES = (FIXED_CONFIG, FIXED_STATION, DEMAND_GRID, CLEANED, STATION_CONTEXT)


def version_paths(version):
    """Use fixed, authorised local model and residual directories."""
    if version == DEFAULT:
        return Path("models"), ARCHIVE
    if version not in VERSION_ROLES:
        raise ValueError(f"Unknown forecast version: {version}")
    return model_directory(Path("models/experiments"), VERSION_ROLES[version]), UNCERTAINTY_DIR / version


def describe_models(root, version):
    model_dir, _ = version_paths(version)
    result = {}
    for task in TASKS:
        info_path, binary_path = (model_dir / f"{task}.{ext}" for ext in ("json", "joblib"))
        info = read_json(root / info_path)
        if version == DEFAULT:
            cutoff = info["windows"]["selection_start"]
            identity = info["model_id"]
        else:
            cutoff = info["training_population"]["stop_exclusive"]
            identity = info["candidate_id"]
            if not info["deployment_compatible"] or info["role"] != VERSION_ROLES[version]:
                raise ValueError(f"{version}/{task} cannot serve the operational forecast.")
        if info["task"] != task:
            raise ValueError(f"Unexpected task metadata for {version}/{task}.")
        if task in ("energy", "duration") and version != DEFAULT:
            if info["target_unit"] != UNITS[task] or info["training_population"]["label_cutoff_exclusive"] != cutoff:
                raise ValueError(f"Unexpected outcome units or label cutoff for {version}/{task}.")
        result[task] = dict(model_id=identity, model_configuration=info["hyperparameters"],
                            training_cutoff_exclusive=cutoff, input_features=info["input_features"],
                            prediction_unit=UNITS[task], binary_path=binary_path.as_posix(), metadata_path=info_path.as_posix(),
                            binary_sha256=hash_file(root / binary_path), metadata_sha256=hash_file(root / info_path),
                            target_treatment=info.get("target_treatment", "raw"))
    return result


@dataclass(frozen=True)
class CalendarBridge:
    """Extend the original generator's calendar frame for the sealed A2-11 schema."""

    model: SavedModel

    @property
    def metadata(self):
        return self.model.metadata

    def predict_features(self, original_calendar):
        features = self.metadata["input_features"]
        if (set(original_calendar) != set(CALENDAR_FEATURES)
                or set(features) != {*CALENDAR_FEATURES, "hour_weekend", "month_sin", "month_cos"}):
            raise ValueError("The experimental A2 calendar schema is incompatible with the Phase 6 bridge.")
        angle = 2 * np.pi * (original_calendar["month"] - 1) / 12
        extended = original_calendar.assign(
            hour_weekend=original_calendar["hour"].astype("string") + "|" + original_calendar["is_weekend"].astype("string"),
            month_sin=np.sin(angle), month_cos=np.cos(angle),
        )
        return self.model.predict_features(extended.loc[:, features])


def load_point_models(root, version):
    directory, _ = version_paths(version)
    if version == DEFAULT:
        return {task: load_model(root / directory, task) for task in TASKS}
    loaded = {task: load_experimental_model(root / "models/experiments", task, role=VERSION_ROLES[version]) for task in TASKS}
    if version == "experimental_ml":
        loaded["demand_calendar"] = CalendarBridge(loaded["demand_calendar"])
    return loaded


def read_pools(root, version, models, descriptors, config):
    """Verify residual sign, membership and that the frozen model generated the points."""
    _, residual_dir = version_paths(version)
    directory = root / residual_dir
    demand = read_calibration(directory / RESIDUAL_FILES[0], "timestamp", "demand_calendar")
    minutes = pd.Timedelta(minutes=config.interval_minutes)
    expected = pd.date_range(JULY_START, JULY_STOP, freq=minutes, inclusive="left")
    if (not pd.DatetimeIndex(demand.timestamp).equals(expected)
            or not demand.actual.mod(1).eq(0).all()
            or not demand.model_id.eq(descriptors["demand_calendar"]["model_id"]).all()
            or not np.allclose(demand.predicted, predict_demand_calendar(models["demand_calendar"], demand.timestamp),
                               rtol=1e-12, atol=1e-10)):
        raise ValueError(f"{version} demand residuals do not match the complete July grid and frozen point model.")
    pairs = read_session_pairs(directory, root / CLEANED)
    context = pairs.loc[:, ["session_start", "Location", "ChargerType", "ChargerCompany"]]
    for task, estimate in (("energy", predict_delivered_energy), ("duration", predict_elapsed_duration)):
        if (not pairs[f"model_id_{task}"].eq(descriptors[task]["model_id"]).all()
                or not np.allclose(pairs[f"predicted_{task}"], estimate(models[task], context), rtol=1e-12, atol=1e-9)):
            raise ValueError(f"{version} paired {task} residuals do not match the frozen model.")
    return demand, pairs


def shared_fingerprints(root):
    return {path.as_posix(): hash_file(root / path) for path in SHARED_FILES}


def registry_entry(root, version, config):
    _, directory = version_paths(version)
    models = describe_models(root, version)
    hashes = {name: hash_file(root / directory / name) for name in RESIDUAL_FILES}
    metadata = UNCERTAINTY_DIR / version / "calibration_metadata.json"
    return dict(models=models, residual_directory=directory.as_posix(), residual_sha256=hashes,
                residual_calibration_source="archived Phase 6" if version == DEFAULT else "Phase 12A full eligible July",
                calibration_metadata=metadata.as_posix(), calibration_metadata_sha256=hash_file(root / metadata),
                calibration_start=JULY_START.date().isoformat(), calibration_stop_exclusive=JULY_STOP.date().isoformat(),
                uncertainty_config={**asdict(config), "demonstration_issue_times": list(config.demonstration_issue_times)},
                forward_compatible=True,
                forecast_interface="Phase 6 ForecastScenario with clock-only A2 and paired B/C residuals")


def _verify_registry(root, version, config):
    path = root / REGISTRY_FILE
    if not path.is_file():
        if version == DEFAULT:
            return describe_models(root, version)
        raise FileNotFoundError(f"{path} is required for experimental versions. Run Phase 12A calibration first.")
    registry = read_json(path)
    if registry["default_version"] != DEFAULT or registry["schema_version"] != 1:
        raise ValueError("Unsupported forecast version registry.")
    if version not in registry["versions"]:
        raise ValueError(f"Forecast registry has no calibration entry for {version}.")
    expected = registry_entry(root, version, config)
    if shared_fingerprints(root) != registry["shared_sha256"]:
        raise ValueError("Original scaling, station settings or historical calibration inputs changed.")
    if registry["versions"][version] != expected:
        raise ValueError(f"{version} model or residual fingerprints differ from its calibration registry.")
    return expected["models"]


@dataclass(frozen=True)
class ForecastProvider:
    """A version-bound provider retaining the original rolling forecast call signature."""

    generator: ForecastGenerator
    version: str

    @property
    def station(self):
        return self.generator.station

    @property
    def config(self):
        return self.generator.config

    def generate(self, issue_time, nominal_daily_arrivals=None, *, demand_level=None, horizon_minutes=None,
                 seed=None, scenario_count=None, mode=ForecastMode.UNCERTAINTY_AWARE):
        if demand_level is not None:
            if demand_level not in DEMAND_LEVELS or nominal_daily_arrivals is not None:
                raise ValueError("Choose one configured demand level or a numeric nominal demand.")
            nominal_daily_arrivals = getattr(self.station, f"{demand_level}_daily_arrivals")
        return self.generator.generate(issue_time, nominal_daily_arrivals, horizon_minutes=horizon_minutes,
                                       seed=seed, scenario_count=scenario_count, mode=mode)


def load_forecast_provider(root, *, version=DEFAULT, station=None):
    """Load a registered version without accepting a realised future request stream."""
    root = Path(root)
    fixed_station = StationConfig.from_json(root / FIXED_STATION)
    if station is not None and station != fixed_station:
        raise ValueError("Version comparisons require the original station configuration.")
    config = UncertaintyConfig.from_json(root / FIXED_CONFIG)
    if config.interval_minutes != fixed_station.interval_minutes:
        raise ValueError("Forecast and station grid intervals differ.")
    descriptors = _verify_registry(root, version, config)
    models = load_point_models(root, version)
    demand, pairs = read_pools(root, version, models, descriptors, config)
    windows = read_json(root / "models/demand_calendar.json")["windows"]
    training = read_training_demand(root / DEMAND_GRID, windows, config.interval_minutes)
    operator = int(development_station_context(root, asdict(config))["ChargerCompany"])
    pool = DemandResidualPool.from_frame(demand, config.interval_minutes, config.minimum_matching_days)
    # The generator uses A2 and matched session pairs. Its legacy A1 diagnostic field is inert.
    generator = ForecastGenerator(config, fixed_station, training, models["demand_calendar"], models["energy"],
                                  models["duration"], demand, pd.DataFrame(), pairs, pool, operator)
    return ForecastProvider(generator, version)
