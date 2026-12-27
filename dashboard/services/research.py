"""Read the pilot and independent study archives without starting a simulation."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.services.results import (
    AUDIT_FLAGS, METRICS, PAIR_COUNTS, PAIR_NUMBERS, ROOT, RUN_KEY, SUMMARY_KEY, DataError, Schema,
    _index, _json, load_experiment, read_registry, read_table,
)
from src.final_evaluation import digest
from src.statistical_analysis import PAIRED_METRICS


SUITE_LABELS = {"phase9": "Original comprehensive evaluation", "phase12b": "ML–GA pilot evaluation",
                "phase12c": "Independent ML–GA evaluation"}
MODEL_LABELS = {"original_phase9": "Original ML", "refitted_control": "Refitted control ML",
                "experimental_ml": "Experimental ML"}
POLICIES = ("B1", "G4-O", "G5-O", "G4-R", "G5-R", "G4-E", "G5-E")
DEMAND = {"high": 40, "stress": 60}
COST = "realized_service_cost"
WORK = ("optimizations_triggered", "unique_evaluations", "scenario_rollouts")
ARCHIVES = Path("outputs/results/ml_experiments")
PAIRED_FIELDS = ("scenario", "method", "reference", "metric")
FILES = {
    "phase12b": ("pilot_run_metrics.csv", "pilot_summary.csv", "constraint_audit.csv", "runtime_summary.csv",
                 "scenario_fingerprints.csv", "paired_policy_comparisons.csv", "progress.json"),
    "phase12c": ("final_run_metrics.csv", "final_summary.csv", "constraint_audit.csv", "runtime_analysis.csv",
                 "scenario_fingerprints.csv", "confidence_intervals.csv", "paired_comparisons.csv",
                 "risk_tail_analysis.csv", "primary_comparison.json", "experiment_protocol.json", "run_completeness.json"),
}
RUN_NUMBERS = tuple(metric for metric in METRICS if metric != "energy_fulfilment_percentage")


def file_signature(paths):
    stamps = []
    for path in paths:
        try:
            info = path.stat()
            if not path.is_file():
                raise OSError("Expected a file")
        except OSError as error:
            raise DataError(f"Missing {path.name}. Restore the saved artifact under {path.parent}.") from error
        stamps.append((path, info.st_mtime_ns, info.st_size))
    return tuple(stamps)


@dataclass(frozen=True)
class EvaluationSuite:
    key: str
    seeds: tuple
    demand: dict
    methods: tuple
    runs: pd.DataFrame
    summary: pd.DataFrame
    audit: pd.DataFrame
    runtime: pd.DataFrame
    scenarios: pd.DataFrame
    paired: pd.DataFrame
    seed_pairs: pd.DataFrame
    primary: dict | None = None
    risk: pd.DataFrame | None = None

    def means(self, scenario, metric, methods):
        rows = self.summary[self.summary["scenario"].eq(scenario) & self.summary["metric"].eq(metric)]
        return rows.set_index("method").loc[list(methods)].reset_index()


def _same_values(left, right):
    return np.allclose(left, right, rtol=1e-10, atol=1e-10)


def _matched_grid(runs, audit, scenarios, seeds):
    expected = set(product(DEMAND, seeds, POLICIES))
    keys = ["scenario", "seed"]
    if (_index(runs, RUN_KEY, "Run metrics") != expected or _index(audit, RUN_KEY, "Constraint audit") != expected
            or _index(scenarios, keys, "Scenario fingerprints") != set(product(DEMAND, seeds))):
        raise DataError("Run metrics, scenario fingerprints and audits must cover the complete registered grid.")
    if (scenarios["request_sha256"].duplicated().any() or not runs["arrivals"].eq(runs["scenario"].map(DEMAND)).all()
            or not scenarios["arrivals"].eq(scenarios["scenario"].map(DEMAND)).all()):
        raise DataError("Saved scenario fingerprints or demand counts are inconsistent.")
    windows = ["simulation_start", "arrival_window_stop_exclusive", "simulation_end"]
    columns = ["request_sha256", *windows]
    matching = runs.merge(scenarios[keys + columns], on=keys, suffixes=("_run", "_scenario"), validate="many_to_one")
    for name in columns:
        left, right = matching[f"{name}_run"], matching[f"{name}_scenario"]
        if name in windows:
            left, right = (pd.to_datetime(values, errors="coerce", format="mixed") for values in (left, right))
        if not left.eq(right).all():
            raise DataError(f"Matched runs disagree with the saved {name}.")
    key_fields = RUN_KEY + ["request_sha256", "constraint_violations"]
    audit_rows = runs[key_fields].merge(audit[key_fields], on=RUN_KEY, suffixes=("_run", "_audit"), validate="one_to_one")
    for name in ("request_sha256", "constraint_violations"):
        if not audit_rows[f"{name}_run"].eq(audit_rows[f"{name}_audit"]).all():
            raise DataError("Saved runs and physical audits disagree.")


def _validate_means(summary, runs, seeds):
    expected = set(product(DEMAND, POLICIES, METRICS))
    if not expected <= _index(summary, SUMMARY_KEY, "Saved summary") or not summary["n_runs"].eq(len(seeds)).all():
        raise DataError("The saved summary lacks the required metrics or registered seed counts.")
    computed = runs.groupby(["scenario", "method"])[list(METRICS)].mean().stack().rename("run_mean")
    computed.index.names = SUMMARY_KEY
    joined = summary.join(computed, on=SUMMARY_KEY).dropna(subset=["run_mean"])
    if not _same_values(joined["mean"], joined["run_mean"]):
        raise DataError("Saved summary means do not match the run-level results.")


def primary_interpretation(primary):
    low, high = primary["ci_low"], primary["ci_high"]
    if low <= 0 <= high:
        return "Inconclusive. The saved interval includes zero, so the direction of the mean cost difference is uncertain."
    winner = primary["method"] if high < 0 else primary["reference"]
    return f"The saved interval favours {winner} for mean realised cost in this synthetic demand condition."


def _validate_pairs(runs, intervals, pairs, seeds):
    if _index(intervals, list(PAIRED_FIELDS), "Paired intervals") != _index(
            pairs[list(PAIRED_FIELDS)].drop_duplicates(), list(PAIRED_FIELDS), "Paired results"):
        raise DataError("Paired intervals and seed-level comparisons describe different contrasts.")
    _index(pairs, [*PAIRED_FIELDS, "seed"], "Paired seed results")
    source = runs.melt(id_vars=RUN_KEY + ["request_sha256"], value_vars=list(METRICS),
                       var_name="metric", value_name="run_value")
    for policy, value in (("method", "candidate_value"), ("reference", "reference_value")):
        checked = pairs.merge(source.rename(columns={"method": policy, "request_sha256": "run_sha"}),
                              how="left", on=["scenario", "seed", policy, "metric"], validate="many_to_one")
        if not _same_values(checked[value], checked["run_value"]) or not checked["request_sha256"].eq(checked["run_sha"]).all():
            raise DataError("A saved contrast does not match its two run values and shared request fingerprint.")
    counts = pairs.groupby(list(PAIRED_FIELDS))["seed"].agg(lambda values: set(values) == set(seeds))
    if (not counts.all() or not intervals["n_pairs"].eq(len(seeds)).all()
            or not intervals[["wins", "ties", "losses"]].sum(axis=1).eq(len(seeds)).all()
            or intervals["ci_low"].gt(intervals["ci_high"]).any()
            or not _same_values(pairs["difference"], pairs["candidate_value"] - pairs["reference_value"])):
        raise DataError("Saved intervals or paired differences have inconsistent seed counts or values.")


def _primary(path, intervals, pairs, design):
    primary = _json(path)
    try:
        contrast = {field: primary[field] for field in PAIRED_FIELDS}
        if contrast != design or contrast != dict(scenario="stress", method="G5-E", reference="G5-R", metric=COST):
            raise DataError("The primary result differs from the frozen Phase 12C protocol.")
        row, = intervals.loc[intervals["is_primary"]].to_dict("records")
        fields = (*PAIRED_FIELDS, *PAIR_NUMBERS, *PAIR_COUNTS, "relative_improvement_percent")
        if any(primary[name] != row[name] if name in (*PAIRED_FIELDS, *PAIR_COUNTS)
               else not np.isclose(primary[name], row[name], rtol=1e-10, atol=1e-10) for name in fields):
            raise DataError("The primary JSON and the saved interval disagree.")
        selected = pairs.loc[pairs["is_primary"]].sort_values("seed")
        details = pd.DataFrame(primary["paired_seed_effects"]).sort_values("seed")
        if (len(details) != len(selected) or not details["seed"].tolist() == selected["seed"].tolist()
                or not _same_values(details["difference"], selected["difference"])
                or not _same_values(
                    [primary["mean_difference"], primary["median_difference"]],
                    [selected["difference"].mean(), selected["difference"].median()])):
            raise DataError("The primary JSON and saved per-seed effects disagree.")
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, DataError):
            raise
        raise DataError("primary_comparison.json has missing or malformed comparison fields.") from error
    return primary


@st.cache_data(max_entries=6, show_spinner=False)
def _load_suite(key, directory, signature):
    def read(name, schema):
        return read_table(directory / name, schema)

    run_name, summary_name, audit_name, runtime_name, scenario_name, intervals_name, *rest = FILES[key]
    pilot = key == "phase12b"
    seeds = (42,) if pilot else tuple(range(2000, 2020))
    windows = ("simulation_start", "arrival_window_stop_exclusive", "simulation_end")
    runs = read(run_name, Schema(("scenario", "method", "request_sha256", *windows),
                                 RUN_NUMBERS if pilot else tuple(METRICS), ("seed", "arrivals", "constraint_violations", *WORK)))
    audit = read(audit_name, Schema(("scenario", "method", "request_sha256"), counts=("seed", "constraint_violations"),
                                   flags=(*AUDIT_FLAGS, "completion_accounting_ok", "queue_accounting_ok")))
    scenario_windows = ("admission_start", "admission_stop_exclusive", "simulation_end") if pilot else windows
    scenarios = read(scenario_name, Schema(("scenario", "request_sha256", *scenario_windows),
                                          counts=("seed", "requests" if pilot else "arrivals")))
    scenarios = scenarios.rename(columns={"requests": "arrivals", **dict(zip(scenario_windows, windows, strict=True))})
    _matched_grid(runs, audit, scenarios, seeds)
    if pilot:
        if _json(directory / rest[0]).get("completed") != len(runs):
            raise DataError("The Phase 12B progress record does not match the saved run count.")
        runs["energy_fulfilment_percentage"] = 100 * (1 - runs["unmet_energy_proportion"])
        source = read(summary_name, Schema(("scenario", "method"), tuple(
            metric for metric in RUN_NUMBERS if metric != "total_simulation_seconds"), ("n_runs",)))
        fields = ["scenario", "method"]
        values = runs[fields + ["energy_fulfilment_percentage", "total_simulation_seconds"]]
        summary = source.merge(values, on=fields, validate="one_to_one").melt(
            id_vars=fields + ["n_runs"], value_vars=list(METRICS), var_name="metric", value_name="mean")
        runtime = read(runtime_name, Schema(("scenario", "method"), ("total_simulation_seconds",), WORK))
        pairs = read(intervals_name, Schema((*PAIRED_FIELDS, "difference_unit"), ("absolute_difference",), ("seed",)))
        _index(pairs, [*PAIRED_FIELDS, "seed"], "Pilot contrasts")
        _validate_means(summary, runs, seeds)
        pairs = pairs.rename(columns={"absolute_difference": "mean_difference", "difference_unit": "units"})
        units = {name: metric.unit for name, metric in METRICS.items()}
        pairs["units"] = pairs["units"].where(pairs["units"].eq("percentage_points"), pairs.metric.map(units)).str.replace("_", " ")
        return EvaluationSuite(key, seeds, DEMAND, POLICIES, runs, summary, audit, runtime, scenarios, pairs, pd.DataFrame())
    pairs_name, risk_name, primary_name, protocol_name, progress_name = rest
    try:
        manifest = _json(directory / protocol_name)
        design = manifest["details"]["protocol"]
        completeness = _json(directory / progress_name)
        if (tuple(design["seeds"]) != seeds or tuple(design["methods"]) != POLICIES or design["demand_levels"] != DEMAND
                or completeness["completed_runs"] != len(runs) or completeness["remaining_runs"] != 0
                or completeness["status"] != "complete" or completeness["protocol_sha256"] != manifest["sha256"]
                or digest(manifest["details"]) != manifest["sha256"]):
            raise DataError("Phase 12C metadata does not describe the complete frozen study.")
        expected_pairs = {(level, method, reference, metric) for level in DEMAND
                          for method, reference in design["comparisons"] for metric in PAIRED_METRICS}
        required_contrasts = {(level, "G5-E", reference, COST) for level in DEMAND for reference in ("B1", "G5-O", "G5-R")}
        if not required_contrasts <= expected_pairs:
            raise DataError("The frozen metadata lacks required policy comparisons.")
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, DataError):
            raise
        raise DataError("Malformed Phase 12C protocol or completeness metadata.") from error
    summary = read(summary_name, Schema(("scenario", "method", "metric"),
                                       ("mean", "median", "sample_sd", "ci_low", "ci_high"), ("n_runs",)))
    _validate_means(summary, runs, seeds)
    intervals = read(intervals_name, Schema((*PAIRED_FIELDS, "units"), PAIR_NUMBERS, PAIR_COUNTS, ("is_primary",)))
    if _index(intervals, list(PAIRED_FIELDS), "Paired confidence intervals") != expected_pairs:
        raise DataError("Saved paired intervals do not cover the frozen contrast population.")
    pairs = read(pairs_name, Schema((*PAIRED_FIELDS, "units", "request_sha256", "candidate_outcome"),
                                   ("candidate_value", "reference_value", "difference"), ("seed",), ("is_primary",)))
    _validate_pairs(runs, intervals, pairs, seeds)
    risk = read(risk_name, Schema(("scenario", "method"),
                                 ("mean_cost", "max_cost", "p90_cost", "worst_tail_mean_cost"), ("n_runs", "tail_n")))
    if _index(risk, ["scenario", "method"], "Risk analysis") != set(product(DEMAND, POLICIES)) or not risk["tail_n"].eq(2).all():
        raise DataError("The saved realised risk analysis has missing groups or invalid worst-tail counts.")
    runtime = read(runtime_name, Schema(("scenario", "method"), ("mean_run_seconds", "max_run_seconds"), ("n_runs",)))
    return EvaluationSuite(key, seeds, DEMAND, POLICIES, runs, summary, audit, runtime, scenarios, intervals, pairs,
                           _primary(directory / primary_name, intervals, pairs, design.get("primary")), risk)


def load_suite(key, root=ROOT, *, original=None):
    if key == "phase9":
        if original is not None:
            return original
        return load_experiment(read_registry(root)[0])
    if key not in FILES:
        raise DataError(f"Unknown evaluation suite {key}.")
    directory = root / ARCHIVES / key
    return _load_suite(key, directory, file_signature(directory / name for name in FILES[key]))
