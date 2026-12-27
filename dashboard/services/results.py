"""Load and validate archived research results without running an experiment."""

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = Path("dashboard/assets/registry.json")


class DataError(ValueError):
    """A registry entry or source file cannot support the dashboard."""


@dataclass(frozen=True)
class Metric:
    label: str
    unit: str
    preferred: str
    digits: int

    @property
    def axis_label(self):
        return self.label if self.unit == "cost" else f"{self.label} ({self.unit})"


METRICS = {
    "realized_service_cost": Metric("Realised composite service cost", "cost", "Lower", 4),
    "fully_satisfied_percentage": Metric("Fully satisfied", "%", "Higher", 2),
    "average_wait_all_minutes": Metric("Mean wait", "min", "Lower", 2),
    "p95_wait_all_minutes": Metric("P95 wait", "min", "Lower", 2),
    "total_unmet_energy_kwh": Metric("Unmet energy", "kWh", "Lower", 2),
    "total_simulation_seconds": Metric("Simulation wall time", "s", "Lower", 3),
    "energy_fulfilment_percentage": Metric("Energy fulfilment", "%", "Higher", 2),
    "charging_point_utilization_percentage": Metric("Port utilisation", "%", "Higher", 2),
    "peak_charging_power_kw": Metric("Peak allocated power", "kW", "Lower", 2),
    "left_without_admission": Metric("Left without admission", "vehicles", "Lower", 2),
}

METHOD_NAMES = {
    "B1": "FCFS + equal share", "B2": "Earliest deadline + equal share", "B3": "Least slack + equal share",
    "B4": "FCFS + deadline power", "B5": "Earliest deadline + deadline power", "B6": "Least slack + deadline power",
    "G0": "GA observed only", "G1": "GA statistical point", "G2": "GA raw ML point", "G3": "GA calibrated point",
    "G4": "GA risk-neutral", "G5": "GA risk-aware", "R5": "Rolling random search",
}
SCENARIOS = ("low", "normal", "high", "stress")
PAIR_TEXT = ("question", "scenario", "method", "reference", "metric", "units")
PAIR_NUMBERS = ("candidate_mean", "reference_mean", "mean_difference", "median_difference", "ci_low", "ci_high")
PAIR_COUNTS = ("n_pairs", "wins", "ties", "losses")
PAIR_KEY = ["question", "scenario", "method", "reference", "metric"]
RUN_KEY = ["scenario", "seed", "method"]
SUMMARY_KEY = ["scenario", "method", "metric"]
AUDIT_FLAGS = ("passed", "deadlines_ok", "occupancy_ok", "point_vehicle_power_ok", "station_power_ok",
               "energy_accounting_ok", "requests_match", "observation_window_matches", "simulator_audit_ok")


@dataclass(frozen=True)
class Schema:
    text: tuple[str, ...] = ()
    numbers: tuple[str, ...] = ()
    counts: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()


PAIR_SCHEMA = Schema(PAIR_TEXT, PAIR_NUMBERS, PAIR_COUNTS, ("is_primary",))
TABLES = {
    "runs": ("final_run_metrics.csv", Schema(("scenario", "method", "request_sha256"), tuple(METRICS),
                                             ("seed", "arrivals", "constraint_violations"))),
    "summary": ("final_summary.csv", Schema(("scenario", "method", "metric"), ("mean", "median", "minimum", "maximum",
                                                                              "ci_low", "ci_high"), ("n_runs",))),
    "paired": ("paired_comparisons.csv", PAIR_SCHEMA),
    "ablations": ("ablation_results.csv", PAIR_SCHEMA),
    "intervals": ("confidence_intervals.csv", Schema(("scenario", "method", "metric", "interval_type"),
                                                      ("estimate", "ci_low", "ci_high"), ("n_seeds",))),
    "runtime": ("runtime_analysis.csv", Schema(("scenario", "method"),
                  ("mean_run_seconds", "max_run_seconds", "mean_optimization_seconds_per_search",
                   "mean_trigger_percentage", "total_forecast_seconds", "total_optimizer_seconds"),
                  ("n_runs", "total_decision_boundaries", "total_optimizations_triggered",
                   "total_unique_evaluations", "total_scenario_rollouts"))),
    "audit": ("constraint_audit.csv", Schema(("scenario", "method", "request_sha256"), (),
                                             ("seed", "constraint_violations"), AUDIT_FLAGS)),
}


def _json(path):
    try:
        contents = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise DataError(f"Cannot read {path.name}: {error}") from error
    if not isinstance(contents, dict):
        raise DataError(f"{path.name} must contain a JSON object.")
    return contents


def read_table(path, schema):
    """Validate the fields used by the interface while retaining source columns."""
    try:
        frame = pd.read_csv(path)
    except (OSError, UnicodeError, ValueError) as error:
        raise DataError(f"Cannot read {path.name}: {error}") from error
    missing = set(schema.text + schema.numbers + schema.counts + schema.flags) - set(frame)
    if missing:
        raise DataError(f"{path.name} is missing columns: {', '.join(sorted(missing))}.")
    if frame.empty:
        raise DataError(f"{path.name} contains no records.")
    for column in schema.text:
        values = frame[column]
        if not pd.api.types.is_string_dtype(values) or values.isna().any() or values.str.strip().eq("").any():
            raise DataError(f"{path.name}: {column} must contain nonempty text.")
    for column in schema.numbers + schema.counts:
        values = pd.to_numeric(frame[column], errors="coerce")
        if pd.api.types.is_bool_dtype(values) or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise DataError(f"{path.name}: {column} must contain finite numbers.")
        if column in schema.counts:
            if (values.lt(0) | values.mod(1).ne(0)).any():
                raise DataError(f"{path.name}: {column} must contain nonnegative integers.")
            values = values.astype("int64")
        frame[column] = values
    for column in schema.flags:
        values = frame[column]
        if not pd.api.types.is_bool_dtype(values) or values.isna().any():
            raise DataError(f"{path.name}: {column} must contain True or False.")
    return frame


@dataclass(frozen=True)
class Version:
    key: str
    label: str
    results_dir: Path
    models_dir: Path
    model_ids: tuple[str, ...]
    historical_metrics: Path
    quality_summary: Path
    dataset_config: Path
    station_config: Path
    random_comparisons: Path | None

    def required_files(self):
        return (
            self.results_dir / "experiment_metadata.json",
            *(self.results_dir / filename for filename, _ in TABLES.values()),
            self.historical_metrics, self.quality_summary, self.dataset_config, self.station_config,
            *(self.models_dir / f"{model}.{extension}" for model in self.model_ids for extension in ("json", "joblib")),
        )

    def missing_files(self):
        return tuple(path for path in self.required_files() if not path.is_file())

    def signature(self):
        paths = self.required_files()
        if self.random_comparisons is not None and self.random_comparisons.is_file():
            paths += (self.random_comparisons,)
        return tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths)


def read_registry(root=ROOT):
    entries = _json(root / REGISTRY_PATH)
    path_fields = ("results_dir", "models_dir", "historical_metrics", "quality_summary", "dataset_config", "station_config")
    versions = []
    for key, entry in entries.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("label"), str):
            raise DataError(f"Invalid registry entry for {key}.")
        ids = entry.get("model_ids")
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(item, str) or not item or Path(item).name != item for item in ids)
                or len(set(ids)) != len(ids)):
            raise DataError(f"{key} must list the frozen model IDs.")
        try:
            paths = {name: (root / entry[name]).resolve() for name in path_fields}
            random = entry.get("random_comparisons")
            random = (root / random).resolve() if random else None
        except (KeyError, TypeError) as error:
            raise DataError(f"Invalid paths in registry entry {key}.") from error
        if any(not path.is_relative_to(root.resolve()) for path in (*paths.values(), *((random,) if random else ()))):
            raise DataError(f"{key} has paths outside the project.")
        versions.append(Version(key, entry["label"], model_ids=tuple(ids), random_comparisons=random, **paths))
    return versions


def _index(frame, columns, source):
    if frame.duplicated(columns).any():
        raise DataError(f"{source} has duplicate keys for {', '.join(columns)}.")
    return set(frame[columns].itertuples(index=False, name=None))


def _quality_count(frame, stage, scope, metric):
    match = frame[frame["stage"].eq(stage) & frame["scope"].eq(scope) & frame["metric"].eq(metric)]
    if len(match) != 1:
        raise DataError(f"Data quality summary must contain one count for {stage}/{scope}/{metric}.")
    return int(match["count"].iloc[0])


def short_name(method):
    return method.split("_", 1)[0]


@dataclass(frozen=True)
class Experiment:
    version: Version
    metadata: dict
    station: dict
    cohort: tuple[str, ...]
    charger_type: int
    historical_count: int
    cohort_count: int
    methods: tuple[str, ...]
    seeds: tuple[int, ...]
    demand: dict[str, int]
    primary: dict
    runs: pd.DataFrame
    summary: pd.DataFrame
    paired: pd.DataFrame
    ablations: pd.DataFrame
    intervals: pd.DataFrame
    runtime: pd.DataFrame
    audit: pd.DataFrame
    historical: pd.DataFrame
    random: pd.DataFrame | None

    def means(self, scenario, metric, methods):
        selectors = {"scenario": scenario, "metric": metric}
        summary = self.summary
        intervals = self.intervals[self.intervals["interval_type"].eq("mean")]
        for name, value in selectors.items():
            summary = summary[summary[name].eq(value)]
            intervals = intervals[intervals[name].eq(value)]
        values = summary.drop(columns=["ci_low", "ci_high"]).merge(
            intervals[["method", "ci_low", "ci_high"]], on="method", validate="one_to_one")
        return values.set_index("method").loc[list(methods)].reset_index()

    def pair(self, scenario, method, reference, metric, *, source="paired"):
        frame = getattr(self, source)
        if frame is None:
            return None
        for column, value in (("scenario", scenario), ("method", short_name(method)),
                              ("reference", short_name(reference)), ("metric", metric)):
            frame = frame[frame[column].eq(value)]
        return frame.iloc[0] if len(frame) == 1 else None


def _validate_tables(tables, demand, methods, seeds):
    runs, audit, summary, intervals = (tables[name] for name in ("runs", "audit", "summary", "intervals"))
    expected = set(product(demand, seeds, methods))
    if _index(runs, RUN_KEY, "Run metrics") != expected or _index(audit, RUN_KEY, "Constraint audit") != expected:
        raise DataError("Run metrics and constraint audit must contain the complete registered seed, demand and method grid.")
    if runs.groupby(["scenario", "seed"])["request_sha256"].nunique().ne(1).any():
        raise DataError("Matched methods have different request IDs.")
    if not runs["arrivals"].eq(runs["scenario"].map(demand)).all():
        raise DataError("Observed run arrival counts disagree with the registered demand.")
    matched = runs[RUN_KEY + ["request_sha256", "constraint_violations"]].merge(
        audit[RUN_KEY + ["request_sha256", "constraint_violations"]], on=RUN_KEY, suffixes=("_run", "_audit"))
    if any(not matched[f"{name}_run"].eq(matched[f"{name}_audit"]).all() for name in ("request_sha256", "constraint_violations")):
        raise DataError("Run metrics do not match the recorded request IDs or constraint audit.")
    mean_ci = intervals[intervals["interval_type"].eq("mean")]
    expected_summary = set(product(demand, methods, METRICS))
    summary_keys = _index(summary, SUMMARY_KEY, "Final summary")
    interval_keys = _index(mean_ci, SUMMARY_KEY, "Mean confidence intervals")
    if not expected_summary <= (summary_keys & interval_keys):
        raise DataError("The final summary or confidence intervals are incomplete.")
    joined = summary.merge(mean_ci, on=SUMMARY_KEY, suffixes=("_summary", "_interval"))
    if (not joined["n_runs"].eq(len(seeds)).all() or not joined["n_seeds"].eq(len(seeds)).all()
            or not np.allclose(joined["mean"], joined["estimate"], rtol=1e-12, atol=1e-12)
            or any(not np.allclose(joined[f"{bound}_summary"], joined[f"{bound}_interval"], rtol=1e-12, atol=1e-12)
                   for bound in ("ci_low", "ci_high"))):
        raise DataError("Final summary and saved confidence intervals disagree.")
    runtime = tables["runtime"]
    if (_index(runtime, ["scenario", "method"], "Runtime analysis") != set(product(demand, methods))
            or not runtime["n_runs"].eq(len(seeds)).all()):
        raise DataError("Runtime analysis has an incomplete demand and method grid.")
    for name in ("paired", "ablations"):
        frame = tables[name]
        _index(frame, PAIR_KEY, name)
        if (not frame["n_pairs"].eq(len(seeds)).all()
                or not frame[["wins", "ties", "losses"]].sum(axis=1).eq(frame["n_pairs"]).all()
                or frame["ci_low"].gt(frame["ci_high"]).any()):
            raise DataError(f"{name.title()} has inconsistent intervals or pair counts.")


def load_experiment(version):
    missing = version.missing_files()
    if missing:
        raise DataError(f"{version.label} is missing {', '.join(path.name for path in missing)}.")
    tables = {name: read_table(version.results_dir / filename, schema) for name, (filename, schema) in TABLES.items()}
    metadata = _json(version.results_dir / "experiment_metadata.json")
    station = _json(version.station_config)
    config = _json(version.dataset_config)
    try:
        protocol = metadata["protocol"]
        methods, seeds, demand = tuple(protocol["methods"]), tuple(protocol["seeds"]), protocol["demand_levels"]
        primary = protocol["primary_comparison"]
        cohort, charger_type = tuple(config["cohort"]["locations"]), config["cohort"]["charger_type"]
        station_values = [station[name] for name in ("charging_points", "station_power_capacity_kw", "interval_minutes")]
        for name in ("scenario", "method", "reference", "metric"):
            primary[name]
    except (KeyError, TypeError) as error:
        raise DataError("Dataset, station or experiment metadata is incomplete.") from error
    if (set(demand) != set(SCENARIOS) or len(set(methods)) != len(methods) or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or any(not isinstance(method, str) or not method for method in methods)
            or any(type(value) not in (float, int) or not np.isfinite(value) or value <= 0 for value in station_values)
            or any(type(value) is not int or value <= 0 for value in demand.values())
            or type(charger_type) is not int or not cohort or any(not isinstance(value, str) for value in cohort)):
        raise DataError("The registered station, dataset or evaluation design is invalid.")
    _validate_tables(tables, demand, methods, seeds)
    historical = read_table(version.historical_metrics, Schema(
        ("task", "partition", "model_id", "subset"), ("mae", "rmse"), ("n",), ("selected", "is_reference")))
    if "r2" not in historical:
        raise DataError("Historical prediction metrics are missing R-squared.")
    complete_test = historical["partition"].eq("test") & historical["subset"].eq("all")
    historical["r2"] = pd.to_numeric(historical["r2"], errors="coerce")
    test_models = historical[complete_test & historical["selected"]]
    if (test_models.empty or test_models["task"].duplicated().any()
            or not np.isfinite(test_models["r2"].to_numpy(dtype=float)).all()):
        raise DataError("Historical prediction metrics must include one finite held-out score per selected task.")
    quality = read_table(version.quality_summary, Schema(("stage", "scope", "metric"), counts=("count",)))
    random = (read_table(version.random_comparisons, PAIR_SCHEMA)
              if version.random_comparisons and version.random_comparisons.is_file() else None)
    return Experiment(version, metadata, station, cohort, charger_type,
                      _quality_count(quality, "cleaning", "full", "original_records"),
                      _quality_count(quality, "cohort", "selected", "cleaned_records"),
                      methods, seeds, {level: demand[level] for level in SCENARIOS}, primary,
                      historical=historical, random=random, **tables)
