"""Read existing demonstration artifacts and invoke frozen scientific APIs on request."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from pickle import UnpicklingError

import pandas as pd
import streamlit as st

from dashboard.services.results import ROOT, DataError, _json
from dashboard.services.research import MODEL_LABELS, file_signature
from dashboard.services.station import validate_development_seed
from scripts.run_ga_demo import demo_snapshot
from src.baselines import BASELINES
from src.fitness import evaluate_policies
from src.forecast_scenarios import ForecastMode, UncertaintyConfig, load_forecast_generator
from src.ga_policies import GENE_NAMES, INITIAL_CHROMOSOME, decode_policies, validate_chromosome
from src.genetic_algorithm import GAConfig, optimise, random_search
from src.ml_experiments.forecast_provider import DEFAULT, REGISTRY_FILE, RESIDUAL_FILES, SHARED_FILES, load_forecast_provider
from src.rollout import RolloutContext


UNCERTAINTY = ROOT / "config/uncertainty_config.json"
GA_ARCHIVE = ROOT / "outputs/results/ga"
FORECAST_DATA = (
    "data/processed/demand_forecasting.csv", "data/processed/cleaned_sessions.csv",
    "data/processed/simulation_calibration_train.csv",
    *(f"outputs/results/ml/calibration_{name}.csv"
      for name in ("demand_calendar", "demand_lag", "energy", "duration", "session_pairs")),
)


def uses_original_models(version):
    return version.models_dir == (ROOT / "models").resolve()


def frozen_forecaster(version, station):
    """Check all files used by the scientific loader before reusing the cached generator."""
    # The scientific loader binds its calibration inputs to the original repository paths.
    if not uses_original_models(version):
        raise DataError("Forecast generation requires the registered original models and their calibration artifacts.")
    paths = (UNCERTAINTY, *(ROOT / name for name in FORECAST_DATA),
             *(version.models_dir / f"{model}.{extension}"
               for model in ("demand_calendar", "energy", "duration") for extension in ("json", "joblib")))
    signature = []
    for path in paths:
        try:
            info = path.stat()
        except OSError as error:
            raise DataError(f"Forecast input unavailable: {path.name}. Restore the original project artifact.") from error
        signature.append((path, info.st_mtime_ns, info.st_size))
    return _cached_forecaster(station, tuple(signature))


@st.cache_resource(max_entries=4, show_spinner=False)
def _cached_forecaster(station, signature):
    try:
        return load_forecast_generator(ROOT, UncertaintyConfig.from_json(UNCERTAINTY), station)
    except (EOFError, UnpicklingError) as error:
        raise DataError("Cannot load a frozen forecast pipeline. Restore the original model artifacts.") from error


def versioned_forecaster(station, model_version):
    """Bind an explicitly selected experimental provider and its saved uncertainty pool."""
    if model_version not in MODEL_LABELS or model_version == DEFAULT:
        raise DataError("Choose an experimental or refitted forecast provider for this loader.")
    try:
        registry = _json(ROOT / REGISTRY_FILE)["versions"][model_version]
        paths = [ROOT / REGISTRY_FILE, ROOT / "models/experiments/selected_models.json",
                 ROOT / registry["calibration_metadata"], *(ROOT / path for path in SHARED_FILES)]
        paths.extend(ROOT / description[key] for description in registry["models"].values()
                     for key in ("metadata_path", "binary_path"))
        paths.extend(ROOT / registry["residual_directory"] / name for name in RESIDUAL_FILES)
        paths.append(ROOT / "models/demand_calendar.json")
        signature = file_signature(paths)
        return _cached_versioned(station, model_version, signature)
    except (DataError, OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        raise DataError(f"{MODEL_LABELS[model_version]} is unavailable. Restore its Phase 11C models and Phase 12A calibration. {error}") from error


@st.cache_resource(max_entries=4, show_spinner=False)
def _cached_versioned(station, model_version, signature):
    try:
        return load_forecast_provider(ROOT, station=station, version=model_version)
    except (EOFError, UnpicklingError) as error:
        raise DataError("Cannot load the selected saved model pipeline.") from error


def model_metadata(version, model):
    if model not in version.model_ids:
        raise DataError("Select a model from the active registry entry.")
    return _json(version.models_dir / f"{model}.json")


def forecast_demo(generator, issue, nominal, mode):
    """Keep continuous expected counts separate from rounded scenario arrivals."""
    bank = generator.generate(issue, nominal, mode=mode)
    rows, vehicles = [], []
    for index, scenario in enumerate(bank, start=1):
        rows.extend({"case": index, "timestamp": row.arrival_time, "expected": row.virtual_expected_count,
                     "arrivals": row.arrivals, "weight": scenario.weight} for row in scenario.intervals)
        vehicles.extend({"case": index, "vehicle": row.request.vehicle_id, "arrival": row.request.arrival_time,
                         "energy_kwh": row.request.requested_energy_kwh, "duration_minutes": row.duration_proxy_minutes,
                         "deadline": row.request.departure_deadline} for row in scenario.vehicles)
    return pd.DataFrame(rows), pd.DataFrame(vehicles, columns=(
        "case", "vehicle", "arrival", "energy_kwh", "duration_minutes", "deadline",
    ))


@dataclass
class GADemo:
    initial: tuple
    best: tuple
    config: dict
    scenarios: int
    issue: str
    history: pd.DataFrame
    scores: pd.DataFrame
    decisions: pd.DataFrame
    evaluations: int
    seconds: float


def _csv(path, columns):
    try:
        return pd.read_csv(path, usecols=list(columns))
    except (OSError, ValueError) as error:
        raise DataError(f"Cannot read {path.name}: {error}") from error


SCORE_COLUMNS = ("method", "fitness", "mean_cost", "tail_cost")
HISTORY_COLUMNS = ("generation", "unique_evaluations", "best_fitness", "mean_fitness", "best_so_far")
DECISION_COLUMNS = ("decision", "vehicle_id", "queue_rank", "power_kw")


def archived_ga(directory=GA_ARCHIVE):
    metadata = _json(directory / "experiment_metadata.json")
    best = _json(directory / "best_chromosome.json")
    actions = _csv(directory / "first_step_decisions.csv", ("method", *DECISION_COLUMNS))
    return GADemo(
        validate_chromosome(best["initial"]), validate_chromosome(best["ga"]), metadata["ga_config"],
        len(metadata["forecast_cases"]), metadata["snapshot"]["current_time"],
        _csv(directory / "convergence_history.csv", HISTORY_COLUMNS),
        _csv(directory / "fitness_comparison.csv", SCORE_COLUMNS),
        actions.loc[actions["method"].eq("GA"), list(DECISION_COLUMNS)].reset_index(drop=True),
        best["unique_evaluations"], best["runtime_seconds"],
    )


def quick_ga_demo(station, generator, seed, progress=None):
    """Use the same fixture, objective and search budget as the Phase 7 quick run."""
    validate_development_seed(seed)
    quick = _json(GA_ARCHIVE / "quick/experiment_metadata.json")
    budget = quick["ga_config"]
    population = budget["population_size"]
    config = replace(GAConfig.from_json(ROOT / "config/ga_config.json"), population_size=population,
                     generations=budget["generations"], elite_count=budget["elite_count"],
                     tournament_size=budget["tournament_size"], random_seed=seed)
    count = len(quick["forecast_cases"])
    snapshot = demo_snapshot(station)
    if progress:
        progress(0.2, "Generating the forecast bank")
    bank = generator.generate(snapshot.current_time, station.stress_daily_arrivals, seed=seed,
                              scenario_count=count, mode=ForecastMode.UNCERTAINTY_AWARE)
    context = RolloutContext.from_forecasts(snapshot, station, bank)
    if progress:
        progress(0.35, "Running DEAP optimisation")
    ga = optimise(context, config)
    if progress:
        progress(0.65, "Evaluating matched random search and baseline policies")
    random = random_search(context, config, ga.unique_evaluations)
    scores = []
    for baseline in (BASELINES[0], BASELINES[1], BASELINES[4]):
        score = evaluate_policies(context, baseline.queue_policy, baseline.power_policy, config.objective)
        scores.append((baseline.baseline_id.split("_", 1)[0], score))
    scores.extend((("Initial weights", ga.initial_score), ("GA", ga.score), ("Random search", random.score)))
    comparison = pd.DataFrame([{"method": name, "fitness": score.fitness, "mean_cost": score.mean_cost,
                                "tail_cost": score.tail_cost} for name, score in scores])
    decisions = pd.DataFrame(
        [{"decision": "admit", "vehicle_id": vehicle, "queue_rank": rank}
         for rank, vehicle in enumerate(ga.first_admissions, start=1)]
        + [{"decision": "power", "vehicle_id": vehicle, "power_kw": power} for vehicle, power in ga.first_power_kw.items()],
        columns=DECISION_COLUMNS,
    )
    if progress:
        progress(1.0, "Quick comparison complete")
    return GADemo(INITIAL_CHROMOSOME, ga.chromosome, asdict(config), count, str(snapshot.current_time),
                  pd.DataFrame(asdict(row) for row in ga.history), comparison, decisions,
                  ga.unique_evaluations, ga.runtime_seconds)
