"""Run frozen, paired station simulations and persist one atomic record per run."""

import json
import os
import platform
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter, sleep

import pandas as pd

from src.entities import StationConfig, TOLERANCE, VehicleRequest
from src.forecast_scenarios import UncertaintyConfig, load_forecast_generator
from src.genetic_algorithm import GAConfig
from src.integration_experiments import BASELINE_BY_ID, DEFAULT_METHODS, ROLLING_BY_ID, _runtime, realised_metrics, run_realised_day
from src.metrics import audit_constraints, vehicle_results
from src.rolling_controller import RollingController
from src.rolling_optimizer import ForecastCache, RollingConfig
from src.scenario_generator import DEFAULT_DAY, Scenario, generate_informed_scenario, load_training_calibration


FINAL_SEEDS = tuple(range(1000, 1020))
CONFIG_PATH = "config/final_evaluation_config.json"
PROTOCOL_PATH = "reports/final_evaluation_protocol.md"
CALIBRATION_PATH = "data/processed/simulation_calibration_train.csv"


def read_json(path):
    return json.loads(_retry_file_access(lambda: path.read_text(encoding="utf-8")))


def _retry_file_access(operation):
    """Windows can briefly deny sharing during another process's file replacement."""
    for attempt in range(15):
        try:
            return operation()
        except PermissionError:
            if attempt == 14:
                raise
            sleep(0.015 * (attempt + 1))


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str, allow_nan=False).encode("utf-8")


def digest(value):
    return sha256(json_bytes(value)).hexdigest()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False)
    pending = Path(file.name)
    try:
        with file as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        _retry_file_access(lambda: pending.replace(path))
    finally:
        pending.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, json_bytes(value) + b"\n")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def exclusive_lock(path):
    """An OS-owned lock is released even if a process is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another process owns {path}.") from error
        yield


def read_protocol(root):
    protocol = read_json(root / CONFIG_PATH)
    if tuple(protocol["seeds"]) != FINAL_SEEDS or tuple(protocol["methods"]) != DEFAULT_METHODS:
        raise ValueError("The final protocol must retain all 20 held-out seeds and all 12 methods.")
    if protocol["demand_levels"] != {"low": 15, "normal": 25, "high": 40, "stress": 60}:
        raise ValueError("The final protocol requires the four original demand levels.")
    batches = tuple(seed for first, last in protocol["batches"].values() for seed in range(first, last + 1))
    if batches != FINAL_SEEDS:
        raise ValueError("The batches must partition the final seeds in order.")
    return protocol


def protocol_hashes(root, protocol):
    inputs = {CONFIG_PATH, PROTOCOL_PATH, *protocol["frozen_inputs"]}
    inputs.update(protocol[name] for name in ("station_config", "ga_config", "uncertainty_config", "rolling_config"))
    inputs.update(p.relative_to(root).as_posix() for p in (root / "src").glob("*.py")
                  if p.name != "final_reporting.py")
    inputs.add("scripts/run_final_evaluation.py")
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in sorted(inputs)}


def freeze_protocol(root, destination, protocol, *, allow_create):
    hashes = protocol_hashes(root, protocol)
    fingerprint = digest(hashes)
    path = destination / "experiment_metadata.json"
    if path.exists():
        saved = read_json(path)
        expected = saved["file_sha256"].copy()
        revision = saved.get("infrastructure_revision")
        if revision is not None:
            source = "src/final_evaluation.py"
            prior_source = destination / "infrastructure/final_evaluation_before_windows_retry.py.txt"
            if (revision["old_sha256"] != expected[source]
                    or sha256(prior_source.read_bytes()).hexdigest() != expected[source]):
                raise ValueError("The archived pre-retry source is inconsistent with the frozen protocol.")
            expected[source] = revision["new_sha256"]
        if saved["protocol_sha256"] != digest(saved["file_sha256"]) or expected != hashes:
            raise ValueError("The frozen protocol, code or input artifact checksums have changed.")
        if saved["python"] != platform.python_version() or saved["dependencies"] != _dependency_versions():
            raise ValueError("The frozen Python or dependency versions have changed.")
        return saved
    if not allow_create or any(destination.glob("*/**/*.json")):
        raise ValueError("Cannot create a new freeze over existing evaluation records.")
    metadata = {"protocol_sha256": fingerprint, "file_sha256": hashes, "protocol": protocol,
                "frozen_utc": utc_now(), "python": platform.python_version(), "platform": platform.platform(),
                "dependencies": _dependency_versions(), "expected_primary_runs": 960, "expected_random_runs": 20}
    write_json(path, metadata)
    return metadata


def _dependency_versions():
    from importlib.metadata import version

    return {package: version(package) for package in ("pandas", "numpy", "scikit-learn", "deap", "joblib", "scipy")}


def expected_keys(protocol, *, random=False):
    if random:
        comparator = protocol["random_comparator"]
        return list(product((comparator["scenario"],), protocol["seeds"], (comparator["method"],)))
    return list(product(protocol["demand_levels"], protocol["seeds"], protocol["methods"]))


def checkpoint_path(destination, key):
    level, seed, method = key
    return destination / "runs" / level / str(seed) / f"{method}.json"


def _key(record):
    return (record["scenario"], record["seed"], record["method"])


def checked_record(path, key, fingerprint):
    saved = read_json(path)
    payload = saved["payload"]
    if _key(payload["metrics"]) != key or payload["protocol_sha256"] != fingerprint or digest(payload) != saved["sha256"]:
        raise ValueError(f"Checkpoint identity or checksum mismatch at {path}.")
    return payload


def inventory(destination, keys, fingerprint):
    expected = {checkpoint_path(destination, key): key for key in keys}
    actual = set((destination / "runs").glob("*/*/*.json"))
    if actual - expected.keys():
        raise ValueError(f"Unexpected or duplicate run checkpoints: {sorted(actual - expected.keys())}.")
    records = {}
    for path, key in expected.items():
        if path in actual:
            records[key] = checked_record(path, key, fingerprint)["metrics"]
    return records


def request_file(destination, level, seed):
    return destination / "requests" / level / f"{seed}.json"


def shared_requests(path, level, seed, station, calibration, fingerprint, *, generate):
    if not path.exists():
        if not generate:
            raise ValueError(f"Missing frozen primary request set at {path}.")
        case = generate_informed_scenario(level, station, calibration, seed=seed)
        payload = {"scenario": level, "seed": seed, "start": case.start_time, "end": case.end_time,
                   "requests": [asdict(request) for request in case.requests],
                   "source_rows": case.calibration_source_rows}
        write_json(path, {"payload": payload, "request_sha256": digest(payload), "protocol_sha256": fingerprint})
    saved = read_json(path)
    payload = saved["payload"]
    if (saved["protocol_sha256"] != fingerprint or digest(payload) != saved["request_sha256"]
            or (payload["scenario"], payload["seed"]) != (level, seed)):
        raise ValueError(f"Request set checksum or identity mismatch at {path}.")
    requests = tuple(VehicleRequest(**{
        **row, "arrival_time": datetime.fromisoformat(row["arrival_time"]),
        "departure_deadline": datetime.fromisoformat(row["departure_deadline"]),
    }) for row in payload["requests"])
    stop = DEFAULT_DAY + timedelta(days=1)
    end = datetime.fromisoformat(payload["end"])
    if (len(requests) != getattr(station, f"{level}_daily_arrivals") or len(requests) != len(payload["source_rows"])
            or len({request.vehicle_id for request in requests}) != len(requests)
            or datetime.fromisoformat(payload["start"]) != DEFAULT_DAY
            or any(not DEFAULT_DAY <= request.arrival_time < stop for request in requests)
            or end != max(stop, *(request.departure_deadline for request in requests))):
        raise ValueError(f"Unexpected request count, arrival day or observation window at {path}.")
    return Scenario(level, DEFAULT_DAY, end, requests, seed, tuple(payload["source_rows"])), saved["request_sha256"]


class Evaluation:
    """Load the frozen station and models once for each serial runner or worker."""

    def __init__(self, root, protocol, fingerprint):
        self.protocol = protocol
        self.fingerprint = fingerprint
        self.station = StationConfig.from_json(root / protocol["station_config"])
        self.ga = GAConfig.from_json(root / protocol["ga_config"])
        rolling = RollingConfig.from_json(root / protocol["rolling_config"])
        self.budget = rolling.budgets["rolling"]
        self.risk = rolling.risk_weight
        self.horizon = rolling.forecast_horizon_minutes
        if (asdict(self.budget) != protocol["search_budget"] or self.risk != protocol["risk_weight"]
                or self.horizon != protocol["forecast_horizon_minutes"]
                or any(getattr(self.station, f"{level}_daily_arrivals") != count
                       for level, count in protocol["demand_levels"].items())
                or (self.station.charging_points, self.station.station_power_capacity_kw,
                    self.station.max_charging_point_power_kw, self.station.interval_minutes) != (8, 50, 11, 15)):
            raise ValueError("The existing station and rolling settings must match the final protocol.")
        self.calibration = load_training_calibration(root / CALIBRATION_PATH)
        uncertainty = UncertaintyConfig.from_json(root / protocol["uncertainty_config"])
        self.generator = load_forecast_generator(root, uncertainty, self.station)

    def run_case(self, level, seed, methods, destination, requests_root, retry_failed=False, *, development=False):
        if development == (seed in FINAL_SEEDS) or type(seed) is not int or seed < 0:
            raise ValueError("Only the final runner can run the 20 reserved seeds. Preflight requires a development seed.")
        case_path = request_file(requests_root, level, seed)
        variant = destination != requests_root
        with exclusive_lock(destination / "locks" / level / f"{seed}.lock"):
            case, request_hash = shared_requests(case_path, level, seed, self.station, self.calibration,
                                                 self.fingerprint, generate=not variant)
            nominal = self.protocol["demand_levels"][level]
            stop = case.start_time + timedelta(days=1)
            public_seed = seed if development else seed + self.protocol["forecast_case_seed_offset"]
            cache = ForecastCache(self.generator, self.station, public_seed, nominal, stop, self.horizon)
            bank_by_issue = {}
            for method in methods:
                key = (level, seed, method)
                self._checkpoint(case, cache, request_hash, destination, key, development, retry_failed, bank_by_issue)
        return level, seed

    def _checkpoint(self, case, cache, request_hash, destination, key, development, retry_failed, bank_by_issue):
        path = checkpoint_path(destination, key)
        if path.exists():
            payload = checked_record(path, key, self.fingerprint)
            if payload["metrics"]["request_sha256"] != request_hash:
                raise ValueError(f"Run and request checksums disagree at {path}.")
            _check_shared_banks(bank_by_issue, payload)
            return
        attempt_dir = destination / "attempts" / key[0] / str(key[1]) / key[2]
        attempts = sorted(attempt_dir.glob("*.json"))
        if attempts and read_json(attempts[-1])["status"] == "failed" and not retry_failed:
            raise RuntimeError(f"{key} previously failed. See {attempts[-1]} and use --retry-failed for an identical retry.")
        if attempts:
            previous = read_json(attempts[-1])
            if previous["status"] == "running":
                write_json(attempts[-1], {**previous, "status": "interrupted", "noticed_utc": utc_now()})
        attempt = attempt_dir / f"{len(attempts) + 1:03d}.json"
        started = {"status": "running", "started_utc": utc_now(), "protocol_sha256": self.fingerprint,
                   "scenario": key[0], "seed": key[1], "method": key[2], "request_sha256": request_hash,
                   "attempt": len(attempts) + 1, "process_id": os.getpid()}
        write_json(attempt, started)
        try:
            capture = (list(key[:2]) in self.protocol["representative_cases"]) or development
            payload = self._simulate(case, key[2], cache, request_hash, capture)
            _check_shared_banks(bank_by_issue, payload)
            if not payload["audit"]["passed"]:
                raise RuntimeError(f"Constraint audit failed: {payload['audit']}")
            if path.exists():
                raise RuntimeError(f"Duplicate completed run detected at {path}.")
            write_json(path, {"sha256": digest(payload), "payload": payload})
        except Exception as error:
            write_json(attempt, {**started, "status": "failed", "ended_utc": utc_now(),
                                 "error_type": type(error).__name__, "message": str(error)})
            raise
        write_json(attempt, {**started, "status": "completed", "ended_utc": utc_now()})
        return payload["metrics"]

    def _simulate(self, case, method, cache, request_hash, capture):
        controller = None
        if method in BASELINE_BY_ID:
            baseline = BASELINE_BY_ID[method]
            queue, power = baseline.queue_policy, baseline.power_policy
        else:
            spec = ROLLING_BY_ID[method]
            config = self.budget.apply(self.ga, risk=self.risk if spec.risk_aware else 0.0)
            controller = RollingController(spec, config, self.budget.scenario_count, cache)
            queue, power = controller.queue, controller.power
        begin = perf_counter()
        result = run_realised_day(case, self.station, queue, power)
        simulated = perf_counter() - begin
        begin = perf_counter()
        metrics = realised_metrics(result, self.ga.objective)
        vehicles = vehicle_results(result)
        audit = validate_run(case, result, metrics, vehicles)
        measured = perf_counter() - begin
        decisions = controller.decisions if controller else []
        if controller and len(decisions) != len(result.intervals):
            raise RuntimeError("A rolling decision is missing.")
        runtime = _runtime(result, decisions, simulated, measured)
        if method == "R5_ROLLING_RANDOM" and any(
            row["unique_evaluations"] != row["shadow_evaluations"] or row["scenario_rollouts"] != row["shadow_rollouts"]
            for row in decisions if row["triggered"]
        ):
            raise RuntimeError("Random search and its shadow GA evaluated different unique budgets.")
        return {
            "protocol_sha256": self.fingerprint,
            "metrics": {"scenario": case.name, "seed": case.seed, "method": method, "request_sha256": request_hash,
                        "simulation_start": case.start_time, "simulation_end": case.end_time,
                        "energy_fulfilment_percentage": 100 * (1 - metrics["unmet_energy_proportion"]),
                        "optimization_trigger_percentage": 100 * runtime["optimizations_triggered"] / len(result.intervals),
                        "total_simulation_seconds": simulated, **metrics, **runtime},
            "audit": audit,
            "vehicle_outcomes": [asdict(vehicle) for vehicle in vehicles],
            "bank_ids": {str(row["issue_time"]): row["bank_id"] for row in decisions if row["triggered"]}
                        if method.startswith(("G4_", "G5_")) else {},
            "random_contexts": [{k: row[k] for k in ("issue_time", "unique_evaluations", "shadow_evaluations",
                                 "scenario_rollouts", "shadow_rollouts", "forecast_fitness", "shadow_fitness")}
                                for row in decisions if row["triggered"]] if method.startswith("R5_") else [],
            "trace": {"decisions": decisions, "intervals": [asdict(row) for row in result.intervals],
                      "allocations": [asdict(row) for row in result.allocations]} if capture else {},
        }


def _check_shared_banks(seen, payload):
    for issue, bank in payload["bank_ids"].items():
        if seen.setdefault(issue, bank) != bank:
            raise ValueError(f"G4 and G5 did not use the same forecast bank at {issue}.")


def validate_run(case, result, metrics, vehicles):
    config = result.config
    requests_match = {v.request for v in result.vehicles} == set(case.requests) and len(vehicles) == len(case.requests)
    same_window = (result.start_time, result.end_time) == (case.start_time, case.end_time)
    energy_ok = abs(metrics["total_requested_energy_kwh"] - metrics["total_delivered_energy_kwh"]
                    - metrics["total_unmet_energy_kwh"]) <= TOLERANCE
    deadlines_ok = all(row.departure_time is not None and row.arrival_time <= row.departure_time <= row.departure_deadline
                       for row in vehicles)
    occupancy_ok = all(0 <= row.connected_vehicle_count <= config.charging_points for row in result.intervals)
    limits = {row.vehicle_id: min(row.max_charging_power_kw, config.max_charging_point_power_kw) for row in vehicles}
    point_vehicle_limits_ok = all(0 <= row.allocated_power_kw <= limits[row.vehicle_id] + TOLERANCE for row in result.allocations)
    site_limit_ok = metrics["peak_charging_power_kw"] <= config.station_power_capacity_kw + TOLERANCE
    violations = audit_constraints(result)
    checks = dict(requests_match=requests_match, observation_window_matches=same_window, energy_accounting_ok=energy_ok,
                  deadlines_ok=deadlines_ok, occupancy_ok=occupancy_ok, point_vehicle_power_ok=point_vehicle_limits_ok,
                  station_power_ok=site_limit_ok, simulator_audit_ok=not violations)
    return {**checks, "passed": all(checks.values()), "constraint_violations": len(violations), "details": violations}


def record_progress(destination, keys, fingerprint, *, export=False):
    records = inventory(destination, keys, fingerprint)
    failures, interrupted, running, missing = [], [], [], []
    for level, seed, method in keys:
        if (level, seed, method) not in records:
            missing.append([level, seed, method])
        attempts = (destination / "attempts" / level / str(seed) / method).glob("*.json")
        for attempt in sorted(attempts):
            status = read_json(attempt)
            if status["status"] == "failed":
                failures.append(status)
            elif status["status"] == "interrupted":
                interrupted.append(status)
            elif status["status"] == "running" and (level, seed, method) not in records:
                running.append(status)
    progress = {"protocol_sha256": fingerprint, "updated_utc": utc_now(), "expected_runs": len(keys),
                "completed_runs": len(records), "missing_runs": missing, "failed_attempts": failures,
                "interrupted_attempts": interrupted, "in_progress_attempts": running}
    write_json(destination / "progress_manifest.json", progress)
    if export and records:
        write_csv(destination / "final_run_metrics.csv", records.values())
    return progress


def write_csv(path, records):
    frame = pd.DataFrame(list(records))
    atomic_write(path, frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def export_completed(destination, requests_root, keys, fingerprint):
    audits, outcomes, traces, banks, random_contexts = [], [], {}, [], []
    seen_requests = set()
    request_rows = []
    for key in keys:
        level, seed, method = key
        payload = checked_record(checkpoint_path(destination, key), key, fingerprint)
        request_sha = payload["metrics"]["request_sha256"]
        case_key = {"scenario": level, "seed": seed, "request_sha256": request_sha}
        run_key = {**case_key, "method": method}
        audits.append({**run_key, **payload["audit"]})
        outcomes.extend({**run_key, **row} for row in payload["vehicle_outcomes"])
        for name, trace in payload["trace"].items():
            traces.setdefault(name, []).extend({**run_key, **row} for row in trace)
        banks.extend({**run_key, "issue_time": issue, "bank_id": bank} for issue, bank in payload["bank_ids"].items())
        random_contexts.extend({**run_key, **row} for row in payload["random_contexts"])
        if (level, seed) not in seen_requests:
            saved = read_json(request_file(requests_root, level, seed))
            if (saved["request_sha256"] != request_sha or digest(saved["payload"]) != request_sha
                    or saved["protocol_sha256"] != fingerprint):
                raise ValueError(f"Request checksum mismatch in {level} seed {seed}.")
            request_rows.extend({**case_key, "calibration_source_row_id": source, **row}
                                for row, source in zip(saved["payload"]["requests"], saved["payload"]["source_rows"], strict=True))
            seen_requests.add((level, seed))
    write_csv(destination / "constraint_audit.csv", audits)
    write_csv(destination / "actual_requests.csv", request_rows)
    write_csv(destination / "vehicle_outcomes.csv", outcomes)
    for name, rows in traces.items():
        write_csv(destination / f"representative_{name}.csv", rows)
    if banks:
        write_csv(destination / "stochastic_bank_ids.csv", banks)
    if random_contexts:
        write_csv(destination / "matched_random_contexts.csv", random_contexts)
