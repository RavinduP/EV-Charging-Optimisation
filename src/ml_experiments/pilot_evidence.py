"""Check matched pilot evidence against the original development exports."""

import csv
import json
from collections import defaultdict
from dataclasses import fields
from datetime import datetime, timedelta
from hashlib import sha256
from math import isclose

import pandas as pd

from src.entities import TOLERANCE, VehicleRequest
from src.final_evaluation import digest, read_json
from src.integration_experiments import OUTCOMES, RUNTIME_COLS
from src.ml_experiments.experiment_integrity import PROTECTED, hash_file
from src.ml_experiments.ga_integration import ARCHIVE, CONFIG, GA_FIELDS, REPORT


PHASE_FILES = {
    CONFIG, REPORT, "docs/ml_ga_independent_protocol.md", "scripts/run_ml_ga_pilot.py",
    "src/ml_experiments/ga_integration.py", "src/ml_experiments/pilot_evidence.py",
    "src/ml_experiments/integration_reporting.py", "tests/test_ml_ga_pilot.py",
}
DECISION_FIELDS = (
    "issue_time", "triggered", "reason", "waiting_before", "connected_before", "projected_usable_kw",
    "unique_evaluations", "scenario_rollouts", "fitness_cache_hits", "bank_id", "forecast_seed", "evolution_seed",
    "forecast_horizon_minutes", "forecast_scenarios", "forecast_fitness", "forecast_mean_cost", "forecast_tail_cost",
    *GA_FIELDS, "admissions", "power_kw",
)
RUN_FIELDS = (*OUTCOMES, *(key for key in RUNTIME_COLS if "seconds" not in key and key != "forecast_cache_hits"),
              "arrival_window_stop_exclusive", "simulation_start", "simulation_end", "nominal_daily_arrivals")
SEED_KEYS = {"seed", "seeds", "random_seed", "forecast_seed", "actual_generator_seed", "case_seed", "development_seed",
             "representative_cases"}


def pilot_snapshot(root):
    """Fingerprint original and Phase 11/12A files without changing their audit code."""
    groups = (*PROTECTED, "docs", "scripts", "tests")
    paths = (path.relative_to(root) for group in groups for path in (root / group).rglob("*") if path.is_file())
    protected = sorted(path for path in paths if path.as_posix() not in PHASE_FILES
                       and "phase12b" not in path.parts and "dashboard_development" not in path.parts
                       and "__pycache__" not in path.parts and path.suffix not in {".pyc", ".lock"})
    combined = sha256()
    for path in protected:
        combined.update(path.as_posix().encode())
        combined.update(bytes.fromhex(hash_file(root / path)))
    return {"file_count": len(protected), "sha256": combined.hexdigest()}


def _recorded_seeds(data):
    if isinstance(data, dict):
        for key, value in data.items():
            if key in SEED_KEYS:
                yield from _seed_values(value)
            elif isinstance(value, (dict, list)):
                yield from _recorded_seeds(value)
    elif isinstance(data, list):
        for element in data:
            yield from _recorded_seeds(element)


def _seed_values(value):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _seed_values(item)
    elif type(value) is int or (isinstance(value, str) and value.isdecimal()):
        yield int(value)


def audit_reserved_seeds(root, plan):
    """Search available experiment configs and local run records for seed reuse."""
    reserved = set(range(plan["first_reserved_seed"], plan["last_reserved_seed"] + 1))
    if reserved != set(range(2000, 2020)):
        raise ValueError("The proposed reserved range is 2000–2019.")
    scanned, found = {"json": 0, "csv": 0}, []
    for relative in ("config", "outputs/results"):
        for path in (root / relative).rglob("*"):
            relative_path = path.relative_to(root)
            if {"phase12b", "phase12c"} & set(relative_path.parts) or relative_path.as_posix() == CONFIG:
                continue
            if path.suffix == ".json":
                seeds = set(_recorded_seeds(read_json(path)))
                scanned["json"] += 1
            elif path.suffix == ".csv":
                with path.open(encoding="utf-8-sig", newline="") as source:
                    reader = csv.DictReader(source)
                    names = set(reader.fieldnames or ()) & SEED_KEYS
                    if not names:
                        continue
                    seeds = set(seed for row in reader for field in names for seed in _seed_values(row[field]))
                scanned["csv"] += 1
            else:
                continue
            if reserved & seeds:
                found.append({"file": relative_path.as_posix(), "seeds": sorted(reserved & seeds)})
    return {"reserved_seeds": sorted(reserved), "scanned": scanned, "matches": found, "scope": "local config and result archives"}


def _scalar(value):
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def _same(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if isinstance(right, datetime):
        return right == (datetime.fromisoformat(left) if isinstance(left, str) else left)
    if isinstance(left, float) or isinstance(right, float):
        return isinstance(left, (int, float)) and isinstance(right, (int, float)) and isclose(
            left, right, rel_tol=1e-12, abs_tol=1e-10)
    return left == right


def _csv(root, name, **kwargs):
    return pd.read_csv(root / ARCHIVE / f"{name}.csv", **kwargs)


class OriginalReplay:
    """Compare archived seed-42 requests, bank IDs, decisions and operational metrics."""

    def __init__(self, root, station):
        self.power_options = {float(kw): kw for kw in station.vehicle_power_options_kw}
        self.actual = _csv(root, "actual_requests", dtype={"requested_energy_kwh": str, "max_charging_power_kw": str})
        self.runs = _csv(root, "integrated_run_metrics")
        self.decisions = _csv(root, "decision_log")
        self.banks = _csv(root, "forecast_bank_cases")

    def requests(self, case, request_sha):
        past = self.actual.loc[self.actual.scenario.eq(case.name) & self.actual.seed.eq(case.seed)]
        metric = self.runs.loc[self.runs.scenario.eq(case.name) & self.runs.seed.eq(case.seed)].iloc[0]
        rows = []
        request_fields = [field.name for field in fields(VehicleRequest)]
        for record in past[request_fields].to_dict("records"):
            rows.append({**record, **{name: datetime.fromisoformat(record[name])
                                    for name in ("arrival_time", "departure_deadline")},
                         "requested_energy_kwh": float(record["requested_energy_kwh"]),
                         "max_charging_power_kw": self.power_options[float(record["max_charging_power_kw"])]})
        archive_digest = digest(dict(scenario=case.name, seed=case.seed, requests=rows,
                                     start=datetime.fromisoformat(metric.simulation_start),
                                     end=datetime.fromisoformat(metric.simulation_end),
                                     source_rows=past.calibration_source_row_id.tolist()))
        admission_stop_matches = datetime.fromisoformat(metric.arrival_window_stop_exclusive) == case.start_time + timedelta(days=1)
        if archive_digest != request_sha or not admission_stop_matches:
            raise ValueError(f"Saved and reproduced Phase 8 realised requests or windows differ for {case.name}.")
        return dict(scenario=case.name, seed=case.seed, scenario_id=f"{case.name}-{case.seed}", request_sha256=request_sha,
                    archived_request_sha256=archive_digest, requests=len(case.requests), admission_start=case.start_time,
                    admission_stop_exclusive=case.start_time + timedelta(days=1), simulation_end=case.end_time,
                    tail_minutes=(case.end_time - case.start_time - timedelta(days=1)).total_seconds() / 60, passed=True)

    def compare(self, payload):
        run = payload["metrics"]
        level, seed, method = run["scenario"], run["seed"], run["controller_method"]
        select = lambda frame: frame.loc[frame.scenario.eq(level) & frame.seed.eq(seed) & frame.method.eq(method)]
        prior = select(self.runs)
        if len(prior) != 1:
            raise ValueError(f"Expected one Phase 8 metrics row for {level} {method}.")
        metrics = prior.iloc[0]
        time_fields = {"arrival_window_stop_exclusive", "simulation_start", "simulation_end"}
        errors = [key for key in RUN_FIELDS if not _same(
            run[key], datetime.fromisoformat(metrics[key]) if key in time_fields else _scalar(metrics[key]))]
        expected = select(self.decisions)
        compared = 0
        differences = []
        if len(expected) != len(payload["decisions"]):
            differences.append("decision count")
        for (_, old), new in zip(expected.iterrows(), payload["decisions"]):
            for field in DECISION_FIELDS:
                archived = _scalar(old[field])
                if field in {"waiting_before", "connected_before", "admissions", "power_kw"}:
                    archived = json.loads(archived)
                if field == "issue_time":
                    archived = datetime.fromisoformat(archived)
                if not _same(new[field], archived):
                    differences.append(f"{new['issue_time']} {field}")
            compared += 1
        cases = self.banks.loc[self.banks.scenario.eq(level) & self.banks.seed.eq(seed)].groupby("bank_id").forecast_case_id.size()
        observed = payload["banks"]
        bank_matches = all(cases.get(row["bank_id"]) == row["forecast_scenarios"] for row in observed)
        if errors or differences or not bank_matches or not payload["audit"]["passed"]:
            raise RuntimeError(f"Phase 8 regression failed for {level} {method}. Metrics {errors}, "
                               f"decisions {differences[:8]}, bank match {bank_matches}.")
        return dict(scenario=level, seed=seed, method=run["method"], reference="Phase 8 saved rolling seed 42",
                    metrics_checked=len(RUN_FIELDS), decisions_checked=compared, bank_uses_checked=len(observed),
                    request_fingerprint_match=True, constraints_passed=True, passed=True)


def compare_default(default, explicit):
    """Check a fresh production-default replay against the explicit archived version."""
    a, b = default["metrics"], explicit["metrics"]
    fields_to_check = (*RUN_FIELDS, "request_sha256")
    matches = all(_same(a[key], b[key]) for key in fields_to_check)
    decisions = (*DECISION_FIELDS, "applied_power_kw", "observed_state_sha256")
    paired = list(zip(default["decisions"], explicit["decisions"], strict=True))
    bank_count = len(default["banks"])
    if (not matches or not all(_same(left[key], right[key]) for left, right in paired for key in decisions)
            or [row["bank_id"] for row in default["banks"]] != [row["bank_id"] for row in explicit["banks"]]
            or not default["audit"]["passed"] or not explicit["audit"]["passed"]):
        raise RuntimeError("The production-default replay differs from explicit original_phase9.")
    return dict(scenario=a["scenario"], seed=a["seed"], method=a["method"], reference="production default replay",
                metrics_checked=len(fields_to_check), decisions_checked=len(paired), bank_uses_checked=bank_count,
                request_fingerprint_match=True, constraints_passed=True, passed=True)


def verify_banks(rows):
    """Require G4 and G5 to use identical banks at the same public context."""
    by_context = defaultdict(list)
    by_issue = defaultdict(list)
    for row in rows:
        key = (row["scenario"], row["seed"], row["issue_time"])
        by_context[(*key, row["model_version"])].append(row)
        by_issue[key].append(row)
    for group in by_issue.values():
        fields = ("forecast_seed", "evolution_seed", "horizon_minutes", "forecast_scenarios")
        if any(len({row[field] for row in group}) != 1 for field in fields):
            raise RuntimeError("Public seed or bank dimensions changed across matched policies.")
    for group in by_context.values():
        if len({row["bank_id"] for row in group}) != 1 or len({row["method"] for row in group}) != len(group):
            raise RuntimeError("G4 and G5 used different banks or repeated an issue.")
        for row in group:
            row["equivalent_peer_checked"] = len(group) == 2
            row["matching_context_policy_count"] = len(group)
    return rows


def decision_differences(rows):
    """Show action differences only where models faced identical observed states."""
    contexts = defaultdict(dict)
    for row in rows:
        if row["triggered"] and row["method"].startswith("G5-"):
            contexts[(row["scenario"], row["issue_time"], row["observed_state_sha256"])][row["method"]] = row
    results = []
    for (scenario, issue, state), policies in contexts.items():
        if "G5-E" not in policies:
            continue
        trial = policies["G5-E"]
        for reference in ("G5-R", "G5-O"):
            if reference not in policies:
                continue
            control = policies[reference]
            power = trial["applied_power_kw"]
            other = control["applied_power_kw"]
            delta = {car: power.get(car, 0) - other.get(car, 0) for car in sorted(power.keys() | other.keys())}
            max_delta = max((abs(value) for value in delta.values()), default=0.0)
            changed = trial["admissions"] != control["admissions"]
            if changed or max_delta > TOLERANCE:
                results.append(dict(scenario=scenario, issue_time=issue, observed_state_sha256=state,
                                    method="G5-E", reference=reference, bank_id=trial["bank_id"],
                                    reference_bank_id=control["bank_id"], admissions_changed=changed,
                                    admissions=trial["admissions"], reference_admissions=control["admissions"],
                                    max_vehicle_power_difference_kw=max_delta, applied_power_difference_kw=delta))
    return results
