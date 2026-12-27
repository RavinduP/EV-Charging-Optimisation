"""Freeze and execute matched Phase 12C cases using the Phase 12B policies."""

import csv
import platform
from collections import Counter
from dataclasses import asdict, replace
from datetime import timedelta
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path

from threadpoolctl import threadpool_limits

from src.entities import VehicleRequest
from src.final_evaluation import (checked_record, checkpoint_path, digest, exclusive_lock,
                                  read_json, request_file, shared_requests, write_json)
from src.scenario_generator import DEFAULT_DAY, Scenario, load_training_calibration
from src.ml_experiments.experiment_integrity import PROTECTED, hash_file, verify_snapshot
from src.ml_experiments.forecast_provider import DEFAULT, REGISTRY_FILE, VERSIONS, registry_entry, shared_fingerprints
from src.ml_experiments.ga_integration import POLICIES, Pilot
from src.ml_experiments.pilot_evidence import DECISION_FIELDS, SEED_KEYS, _recorded_seeds, _seed_values, verify_banks


CONFIG = "config/ml_ga_final_evaluation_config.json"
OUTPUT = "outputs/results/ml_experiments/phase12c"
FIGURES = "outputs/figures/ml_experiments/phase12c"
REPORT = "reports/improved_ml_ga_evaluation.md"
RUNNER = "scripts/run_ml_ga_final_evaluation.py"
CODE = ("src/ml_experiments/independent_evaluation.py", RUNNER,
        "src/ml_experiments/independent_statistics.py")
PHASE_FILES = {*CODE, CONFIG, REPORT, "src/ml_experiments/independent_reporting.py",
               "tests/test_ml_ga_independent.py"}
CALIBRATION = "data/processed/simulation_calibration_train.csv"
SEEDS = tuple(range(2000, 2020))
_WORKER = None
_THREAD_LIMIT = None


def keys(protocol):
    return tuple(product(protocol["demand_levels"], protocol["seeds"], protocol["methods"]))


def validate_protocol(protocol, pilot_plan):
    """Require the preregistered design, alongside all requested contrasts."""
    registered = pilot_plan["next_phase"]
    comparisons = [("G5-E", "G5-R"), ("G5-E", "G5-O"), ("G5-R", "G5-O"),
                   ("G4-E", "G4-R"), ("G4-E", "G4-O"), ("G4-R", "G4-O"),
                   *((f"G5-{label}", f"G4-{label}") for label in ("O", "R", "E")),
                   *((label, "B1") for label in POLICIES if label != "B1")]
    expected_bootstrap = {key: registered["bootstrap"][key] for key in ("resamples", "seed", "confidence")}
    if (protocol["schema_version"] != 1 or tuple(protocol["seeds"]) != SEEDS
            or tuple(range(registered["first_reserved_seed"], registered["last_reserved_seed"] + 1)) != SEEDS
            or list(protocol["demand_levels"].items()) != list(pilot_plan["demand_levels"].items())
            or tuple(protocol["methods"]) != tuple(POLICIES) or protocol["methods"] != pilot_plan["policies"]
            or protocol["primary"] != registered["primary"]
            or [tuple(pair) for pair in protocol["comparisons"]] != comparisons
            or protocol["bootstrap"] != {**expected_bootstrap, "tie_tolerance": 1e-9}
            or protocol["default_model_version"] != DEFAULT or protocol["statistics"]["realised_tail_fraction"] != .1):
        raise ValueError("The Phase 12C protocol differs from the registered seeds, methods or analysis.")
    if len(keys(protocol)) != len(set(keys(protocol))) or len(keys(protocol)) != 280:
        raise ValueError("The independent protocol must contain 280 unique run keys.")


def protected_inputs(root):
    groups = (*PROTECTED, "docs", "scripts", "tests")
    combined = sha256()
    protected = []
    for group in groups:
        for path in (root / group).rglob("*"):
            relative = path.relative_to(root)
            if (path.is_file() and relative.as_posix() not in PHASE_FILES and path.suffix not in (".pyc", ".lock")
                    and not {"phase12c", "__pycache__", "dashboard_development"}.intersection(relative.parts)):
                protected.append(relative)
    for relative in sorted(protected):
        combined.update(relative.as_posix().encode())
        combined.update(bytes.fromhex(hash_file(root / relative)))
    return {"file_count": len(protected), "sha256": combined.hexdigest()}


def confirm_reservation(root):
    """Check previous saved results, including Phase 12B and historical run files."""
    previous = read_json(root / "outputs/results/ml_experiments/phase12b/reserved_seed_audit.json")
    if previous["matches"] or tuple(previous["reserved_seeds"]) != SEEDS:
        raise ValueError("The Phase 12B seed reservation is absent or conflicted.")
    observed, inspected = [], Counter()
    reserved = set(SEEDS)
    for folder in ("config", "outputs/results"):
        for path in (root / folder).rglob("*"):
            relative = path.relative_to(root)
            if not path.is_file() or "phase12c" in relative.parts or relative.as_posix() == CONFIG:
                continue
            found = set()
            if path.suffix == ".json":
                found.update(_recorded_seeds(read_json(path)))
                found.update(_seed_values(path.stem))
                inspected["json"] += 1
            elif path.suffix == ".csv":
                with path.open(encoding="utf-8-sig", newline="") as source:
                    reader = csv.DictReader(source)
                    names = set(reader.fieldnames or ()) & SEED_KEYS
                    if names:
                        found.update(seed for row in reader for name in names for seed in _seed_values(row[name]))
                        inspected["csv_with_seed_columns"] += 1
            if reserved & found:
                observed.append({"path": relative.as_posix(), "seeds": sorted(reserved & found)})
    return {"scope": "available local configurations and prior experiment results", "previous_audit": previous,
            "files_inspected": dict(inspected), "matches": observed, "reserved_seeds": SEEDS}


def seal(root, output, protocol, pilot, before):
    """Verify every version against Phase 12A and freeze settings before any realisation."""
    registry = read_json(root / REGISTRY_FILE)
    if registry["default_version"] != DEFAULT or set(registry["versions"]) != set(VERSIONS):
        raise ValueError("Unexpected Phase 12A version registry.")
    versions = {name: registry_entry(root, name, pilot.uncertainty) for name in VERSIONS}
    if versions != registry["versions"] or shared_fingerprints(root) != registry["shared_sha256"]:
        raise ValueError("A frozen model, residual pool or shared source differs from Phase 12A.")
    details = {
        "protocol": protocol, "protected_inputs": before, "model_versions": versions,
        "registry_sha256": hash_file(root / REGISTRY_FILE),
        "station": asdict(pilot.station), "ga": asdict(pilot.base), "search_budget": asdict(pilot.budget),
        "maximum_forecast_minutes": pilot.horizon, "risk_weight": pilot.risk, "policy_mapping": POLICIES,
        "simulation": {"calendar_day": DEFAULT_DAY, "admission_hours": 24, "full_departure_tail": True,
                       "calibration_path": CALIBRATION, "calibration_sha256": hash_file(root / CALIBRATION)},
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "deap", "joblib")},
        "evaluation_code_sha256": {name: hash_file(root / name) for name in CODE},
    }
    fingerprint = digest(details)
    path = output / "experiment_protocol.json"
    if path.exists():
        saved = read_json(path)
        if saved["sha256"] != fingerprint or digest(saved["details"]) != fingerprint or saved["reservation"]["matches"]:
            raise ValueError("The existing Phase 12C protocol or fingerprints differ. Preserve the experiment and investigate.")
    else:
        if any((output / "checkpoints").glob("*")):
            raise ValueError("Phase 12C checkpoints exist without a verified protocol. Check for earlier reserved-seed use.")
        reservation = confirm_reservation(root)
        write_json(output / "seed_reservation_audit.json", reservation)
        if reservation["matches"]:
            raise ValueError("Prior use of a reserved seed was found. See seed_reservation_audit.json.")
        write_json(path, {"sha256": fingerprint, "details": details, "reservation": reservation})
    return fingerprint


def initialise_worker(root, fingerprint):
    """Limit native threads before the first estimator call in each Windows worker."""
    global _WORKER, _THREAD_LIMIT
    _THREAD_LIMIT = threadpool_limits(limits=1)
    root = Path(root)
    _WORKER = (Pilot(root), load_training_calibration(root / CALIBRATION), fingerprint)


def _paired_cache(pilot, scenario, model_version):
    cache = pilot.cache(scenario.name, scenario.start_time + timedelta(days=1), model_version=model_version)
    return replace(cache, case_seed=scenario.seed)


def evaluate_case(pilot, scenario, label, cache, request_sha, fingerprint):
    payload = pilot.simulate(scenario, label, cache, request_sha, fingerprint)
    decisions = payload.pop("decisions")
    payload["decision_sha256"] = digest([{key: row[key] for key in (
        *DECISION_FIELDS, "observed_state_sha256", "applied_power_kw")} for row in decisions])
    run = payload["metrics"]
    run.update(energy_fulfilment_percentage=100 * (1 - run["unmet_energy_proportion"]),
               optimization_trigger_percentage=100 * run["optimizations_triggered"] / run["decision_boundaries"])
    return payload


def run_group(destination, level, seed, retry_failed):
    """Use one immutable realised request set and three case-local forecast caches."""
    from scripts.run_ml_ga_pilot import _checkpoint

    pilot, calibration, fingerprint = _WORKER
    destination = Path(destination)
    with exclusive_lock(destination / "locks" / level / f"{seed}.lock"):
        request_path = request_file(destination, level, seed)
        any_completed = any(checkpoint_path(destination, (level, seed, label)).exists() for label in POLICIES)
        case, request_sha = shared_requests(request_path, level, seed, pilot.station, calibration, fingerprint,
                                            generate=not any_completed)
        caches, uses = {}, []
        for label, (_, model_version) in POLICIES.items():
            key = (level, seed, label)
            path = checkpoint_path(destination, key)
            if path.exists():
                result = checked_record(path, key, fingerprint)
            else:
                if model_version is not None and model_version not in caches:
                    caches[model_version] = _paired_cache(pilot, case, model_version)
                attempts = sorted((path.parent / "attempts" / path.stem).glob("*.json"))
                if attempts:
                    last_payload = read_json(attempts[-1]).get("payload")
                    if last_payload and not last_payload["audit"]["passed"]:
                        raise RuntimeError(f"Invalid simulation audit for {key}. Preserve the attempt and investigate.")
                identity = dict(scenario=level, seed=seed, method=label, protocol_sha256=fingerprint,
                                request_sha256=request_sha)
                result = _checkpoint(path, identity, lambda: evaluate_case(
                    pilot, case, label, caches.get(model_version), request_sha, fingerprint), retry_failed=retry_failed)
            validate_record(result, case, request_sha, label)
            uses.extend(result["banks"])
        verify_banks(uses)
    return level, seed


def validate_record(record, case, request_sha, label):
    run, audit = record["metrics"], record["audit"]
    stop = case.start_time + timedelta(days=1)
    if (run["request_sha256"] != request_sha or not audit["passed"] or audit["constraint_violations"] != 0
            or audit["request_sha256"] != request_sha or audit["method"] != label
            or (audit["scenario"], audit["seed"]) != (case.name, case.seed)
            or run["arrivals"] != len(case.requests)
            or str(run["simulation_start"]) != str(case.start_time) or str(run["simulation_end"]) != str(case.end_time)
            or str(run["arrival_window_stop_exclusive"]) != str(stop)
            or run["model_version"] != (POLICIES[label][1] or "")
            or len(record["banks"]) != run["optimizations_triggered"]):
        raise ValueError(f"Unmatched request, version, window, or audit for {case.name} seed {case.seed} {label}.")


def smoke_records(root):
    """Evaluate a deterministic, one-boundary contention fixture using real providers."""
    pilot = Pilot(Path(root))
    issue = DEFAULT_DAY + timedelta(hours=9)
    end = issue + timedelta(minutes=15)
    requests = tuple(VehicleRequest(f"smoke-{number}", issue, 2.75, end, 11) for number in range(6))
    case = Scenario("high", DEFAULT_DAY, end, requests, 42)
    records = []
    caches = {name: _paired_cache(pilot, case, name) for name in VERSIONS}
    for label, (_, model_version) in POLICIES.items():
        payload = evaluate_case(pilot, case, label, caches.get(model_version), digest(asdict(case)), "seed-42-smoke")
        validate_record(payload, case, digest(asdict(case)), label)
        records.append({
            "metric": {key: value for key, value in payload["metrics"].items() if "seconds" not in key},
            "audit": payload["audit"], "decision_sha256": payload["decision_sha256"],
            "banks": payload["banks"],
        })
    verify_banks([row for record in records for row in record["banks"]])
    return records


def completed_keys(destination, wanted):
    files = {checkpoint_path(destination, item): item for item in wanted}
    current = set((destination / "runs").glob("*/*/*.json"))
    if current - files.keys():
        raise ValueError(f"Unexpected checkpoint paths: {sorted(current - files.keys())[:5]}.")
    return {files[path] for path in current}


def attempts_summary(destination):
    counts, problems = Counter(), []
    for path in sorted((destination / "runs").glob("*/*/attempts/*/*.json")):
        attempt = read_json(path)
        counts[attempt["status"]] += 1
        if attempt["status"] != "completed":
            problems.append({"path": path.relative_to(destination).as_posix(), "status": attempt["status"],
                             "detail": attempt.get("detail"), "error_type": attempt.get("error_type")})
    return dict(counts), problems


def collect(destination, protocol, fingerprint, pilot, calibration):
    runs, audits, scenarios, banks = [], [], [], []
    for level, seed in product(protocol["demand_levels"], protocol["seeds"]):
        case, request_sha = shared_requests(request_file(destination, level, seed), level, seed, pilot.station,
                                            calibration, fingerprint, generate=False)
        stop = case.start_time + timedelta(days=1)
        scenario = {"scenario": level, "seed": seed, "scenario_id": f"{level}-{seed}", "request_sha256": request_sha,
                    "arrivals": len(case.requests), "simulation_start": case.start_time,
                    "arrival_window_stop_exclusive": stop, "simulation_end": case.end_time,
                    "window_sha256": digest((case.start_time, stop, case.end_time)),
                    "match_sha256": digest((request_sha, case.start_time, stop, case.end_time))}
        scenarios.append(scenario)
        for label in protocol["methods"]:
            key = level, seed, label
            record = checked_record(checkpoint_path(destination, key), key, fingerprint)
            validate_record(record, case, request_sha, label)
            runs.append(record["metrics"])
            audits.append(record["audit"])
            banks.extend(record["banks"])
    if len({row["match_sha256"] for row in scenarios}) != 40:
        raise ValueError("The independent design requires 40 unique request and observation-window fingerprints.")
    return runs, audits, scenarios, verify_banks(banks)
