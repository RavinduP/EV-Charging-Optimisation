"""Smoke-test and resume the bounded, seed-42 Phase 12B rolling pilot."""

import argparse
from datetime import timedelta
from pathlib import Path
from time import perf_counter

from src.final_evaluation import (checked_record, checkpoint_path, digest, exclusive_lock, read_json, request_file,
                                  shared_requests, utc_now, write_json)
from src.scenario_generator import load_training_calibration
from src.ml_experiments.experiment_integrity import hash_file, verify_snapshot
from src.ml_experiments.ga_integration import CONFIG, DESTINATION, FIGURES, POLICIES, REPORT, Pilot
from src.ml_experiments.pilot_evidence import OriginalReplay, audit_reserved_seeds, compare_default, pilot_snapshot, verify_banks


ROOT = Path(__file__).resolve().parents[1]


def _checkpoint(path, started, calculate, *, retry_failed):
    attempts = path.parent / "attempts" / path.stem
    prior = sorted(attempts.glob("*.json"))
    if prior:
        last = read_json(prior[-1])
        if last["status"] == "failed" and not retry_failed:
            raise RuntimeError(f"See the failed attempt at {prior[-1]} and use --retry-failed to retry.")
        if last["status"] == "running":
            write_json(prior[-1], {**last, "status": "interrupted", "noticed_utc": utc_now()})
    attempt = attempts / f"{len(prior) + 1:03}.json"
    started = {**started, "status": "running", "started_utc": utc_now()}
    write_json(attempt, started)
    payload = None
    try:
        payload = calculate()
        if not payload["audit"]["passed"]:
            raise RuntimeError(f"Constraint audit failed: {payload['audit']['details']}")
        write_json(path, {"payload": payload, "sha256": digest(payload)})
    except Exception as error:
        write_json(attempt, {**started, "status": "failed", "ended_utc": utc_now(),
                             "error_type": type(error).__name__, "detail": str(error), "payload": payload})
        raise
    write_json(attempt, {**started, "status": "completed", "ended_utc": utc_now()})
    return checked_record(path, (started["scenario"], started["seed"], started["method"]), started["protocol_sha256"])


def run(root, *, smoke=False, retry_failed=False):
    started = perf_counter()
    workspace = root / DESTINATION
    output = workspace / "smoke" if smoke else workspace
    with exclusive_lock(workspace / "pilot.lock"):
        before = pilot_snapshot(root)
        try:
            summary = _run(root, output, before, smoke=smoke, retry_failed=retry_failed)
        finally:
            after = pilot_snapshot(root)
            write_json(output / "artifact_integrity.json", {"before": before, "after": after, "matched": before == after})
            verify_snapshot(before, after)
        print(f"{'Smoke test' if smoke else 'Phase 12B pilot'} verified {summary} runs in "
              f"{perf_counter() - started:.2f}s. Protected files matched ({after['file_count']:,}).", flush=True)


def _run(root, output, integrity, *, smoke, retry_failed):
    settings = Pilot(root)
    archive = OriginalReplay(root, settings.station)
    seed = settings.protocol["development_seed"]
    levels = ("high",) if smoke else tuple(settings.protocol["demand_levels"])
    methods = ("B1", "G5-O", "G5-R", "G5-E") if smoke else tuple(POLICIES)
    source_files = (CONFIG, "scripts/run_ml_ga_pilot.py", "src/ml_experiments/ga_integration.py",
                    "src/ml_experiments/pilot_evidence.py")
    protocol = dict(protected_inputs=integrity, smoke=smoke, levels=levels, methods=methods, development_seed=seed,
                    phase_sources={name: hash_file(root / name) for name in source_files})
    fingerprint = digest(protocol)
    manifest_path = output / "protocol.json"
    if manifest_path.exists():
        saved = read_json(manifest_path)
        if saved["sha256"] != fingerprint or digest(saved["protocol"]) != fingerprint:
            raise RuntimeError(f"Checkpoint protocol differs at {manifest_path}. Preserve those records before starting a new run.")
    else:
        write_json(manifest_path, {"sha256": fingerprint, "protocol": protocol})
    if not smoke:
        reservation = audit_reserved_seeds(root, settings.protocol["next_phase"])
        write_json(output / "reserved_seed_audit.json", reservation)
        if reservation["matches"]:
            print("The reserved seed audit found prior records. Review them before Phase 12C.", flush=True)
    calibration_path = "data/processed/simulation_calibration_train.csv"
    calibration = load_training_calibration(root / calibration_path)
    realise_inputs = ("src/scenario_generator.py", "src/entities.py", "config/station_config.json", calibration_path)
    request_protocol = digest({"seed": seed, "inputs": {name: hash_file(root / name) for name in realise_inputs}})
    runs, requests, comparisons = [], [], []
    total = len(levels) * len(methods)
    for level in levels:
        case, request_sha = shared_requests(request_file(root / DESTINATION, level, seed), level, seed, settings.station,
                                            calibration, request_protocol, generate=True)
        requests.append(archive.requests(case, request_sha))
        stop = case.start_time + timedelta(days=1)
        caches = {}
        for label in methods:
            key = (level, seed, label)
            path = checkpoint_path(output, key)
            print(f"[{len(runs) + 1:02}/{total:02}] {level} {label}", flush=True)
            if path.exists():
                payload = checked_record(path, key, fingerprint)
                activity = "resumed"
            else:
                _, version = POLICIES[label]
                if version is not None and version not in caches:
                    caches[version] = settings.cache(level, stop, model_version=version)
                identity = dict(scenario=level, seed=seed, method=label, protocol_sha256=fingerprint, request_sha256=request_sha)
                payload = _checkpoint(path, identity,
                                      lambda: settings.simulate(case, label, caches.get(version), request_sha, fingerprint),
                                      retry_failed=retry_failed)
                activity = "saved"
            metric = payload["metrics"]
            if metric["request_sha256"] != request_sha or not payload["audit"]["passed"]:
                raise RuntimeError(f"Invalid matched run at {path}.")
            if label == "B1" or label.endswith("-O"):
                comparisons.append(archive.compare(payload))
            runs.append(payload)
            write_json(output / "progress.json", {"completed": len(runs), "expected": total,
                                                  "last": list(key), "protocol_sha256": fingerprint})
            print(f"  {activity} in {metric['total_wall_seconds']:.2f}s, {metric['optimizations_triggered']} searches, "
                  f"realised cost {metric['realized_service_cost']:.6f}", flush=True)
        if not smoke and level == "high":
            key = (level, seed, "G5-O")
            path = output / "regression" / "production_default.json"
            if path.exists():
                default = checked_record(path, key, fingerprint)
            else:
                print("  Replaying high G5 with the production default provider.", flush=True)
                identity = dict(scenario=level, seed=seed, method="G5-O", protocol_sha256=fingerprint, request_sha256=request_sha)
                default = _checkpoint(path, identity,
                                      lambda: settings.simulate(case, "G5-O", settings.cache(level, stop), request_sha, fingerprint),
                                      retry_failed=retry_failed)
            comparisons.append(compare_default(default, next(run for run in runs if run["metrics"]["method"] == "G5-O")))
    bank_audit = verify_banks([bank for record in runs for bank in record["banks"]])
    if smoke:
        write_json(output / "smoke_verification.json", {"runs": [record["metrics"] for record in runs],
                   "regressions": comparisons, "scenario_fingerprints": requests, "forecast_bank_audits": len(bank_audit)})
    else:
        from src.ml_experiments.integration_reporting import export_pilot

        export_pilot(output, root / FIGURES, root / REPORT, settings, runs, requests, comparisons, bank_audit,
                     reservation, integrity)
    return len(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run B1 and the three G5 versions on high demand.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry a failed checkpoint with the same frozen protocol.")
    options = parser.parse_args()
    try:
        run(ROOT, smoke=options.smoke, retry_failed=options.retry_failed)
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"Phase 12B: {error}\n")


if __name__ == "__main__":
    main()
