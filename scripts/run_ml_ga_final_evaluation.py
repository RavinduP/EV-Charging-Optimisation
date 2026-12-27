"""Validate, run or resume the frozen 280-run Phase 12C experiment."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import product
from multiprocessing import get_context
import os
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from src.final_evaluation import (checked_record, checkpoint_path, digest, exclusive_lock, read_json,
                                  utc_now, write_csv, write_json)
from src.scenario_generator import load_training_calibration
from src.ml_experiments.experiment_integrity import verify_snapshot
from src.ml_experiments.ga_integration import Pilot
from src.ml_experiments.independent_evaluation import (
    CALIBRATION, CODE, CONFIG, FIGURES, OUTPUT, REPORT, attempts_summary, collect, completed_keys,
    initialise_worker, keys, protected_inputs, run_group, seal, smoke_records, validate_protocol,
)
from src.ml_experiments.independent_statistics import analyse
from src.ml_experiments.experiment_integrity import hash_file


ROOT = Path(__file__).resolve().parents[1]


def _thread_environment():
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


def smoke(root, output):
    with threadpool_limits(limits=1):
        serial = smoke_records(root)
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        parallel = pool.submit(smoke_records, root).result()
    if digest(serial) != digest(parallel):
        raise RuntimeError("The serial and Windows spawn smoke results disagree.")
    write_json(output / "smoke_verification.json", {
        "passed": True, "seed": 42, "methods": len(serial), "scientific_sha256": digest(serial),
        "code_sha256": {name: hash_file(root / name) for name in CODE}, "completed_utc": utc_now(),
    })
    print("Seed-42 smoke passed for seven methods in serial and Windows spawn execution.", flush=True)


def progress(output, destination, wanted, started, initial, *, status, fingerprint):
    complete = completed_keys(destination, wanted)
    elapsed = perf_counter() - started
    remaining = len(wanted) - len(complete)
    measured = len(complete) - initial
    estimate = elapsed / measured * remaining if measured > 0 else None
    state = {
        "status": status, "protocol_sha256": fingerprint, "expected_runs": len(wanted),
        "completed_runs": len(complete), "remaining_runs": remaining, "elapsed_seconds": elapsed,
        "estimated_remaining_seconds": estimate, "missing_run_keys": [key for key in wanted if key not in complete],
    }
    write_json(output / "run_completeness.json", state)
    eta = f"{estimate / 60:.1f} min" if estimate is not None else "pending completed work"
    print(f"{len(complete)}/{len(wanted)} saved, {remaining} remaining, {elapsed / 60:.1f} min elapsed, ETA {eta}.", flush=True)
    return state


def execute(root, output, destination, protocol, fingerprint, workers, started, retry_failed):
    wanted = keys(protocol)
    initial = completed_keys(destination, wanted)
    for key in initial:
        checked_record(checkpoint_path(destination, key), key, fingerprint)
    progress(output, destination, wanted, started, len(initial), status="running", fingerprint=fingerprint)
    # Start both demand levels throughout the schedule. A worker owns an entire matched group.
    missing_groups = {(level, seed) for level, seed, method in wanted if (level, seed, method) not in initial}
    groups = [(level, seed) for seed, level in product(protocol["seeds"], reversed(tuple(protocol["demand_levels"])))
              if (level, seed) in missing_groups]
    if groups and workers == 1:
        initialise_worker(root, fingerprint)
        for level, seed in groups:
            run_group(destination, level, seed, retry_failed)
            progress(output, destination, wanted, started, len(initial), status="running", fingerprint=fingerprint)
    elif groups:
        pool = ProcessPoolExecutor(max_workers=min(workers, len(groups)), mp_context=get_context("spawn"),
                                   initializer=initialise_worker, initargs=(root, fingerprint))
        pending = {pool.submit(run_group, destination, level, seed, retry_failed) for level, seed in groups}
        try:
            while pending:
                finished, pending = wait(pending, timeout=20, return_when=FIRST_COMPLETED)
                for future in finished:
                    future.result()
                progress(output, destination, wanted, started, len(initial), status="running", fingerprint=fingerprint)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    return len(initial)


def run(root, *, workers, smoke_only, retry_failed):
    _thread_environment()
    output = root / OUTPUT
    destination = output / "checkpoints"
    started = perf_counter()
    with exclusive_lock(output / "evaluation.lock"):
        before = protected_inputs(root)
        if smoke_only:
            smoke(root, output)
            verify_snapshot(before, protected_inputs(root))
            return
        protocol = read_json(root / CONFIG)
        pilot = Pilot(root)
        validate_protocol(protocol, pilot.protocol)
        evidence = output / "smoke_verification.json"
        if not evidence.exists():
            smoke(root, output)
        verified = read_json(evidence)
        if not verified["passed"] or verified["code_sha256"] != {name: hash_file(root / name) for name in CODE}:
            if (output / "experiment_protocol.json").exists():
                raise ValueError("The verified smoke implementation differs from the frozen experiment.")
            smoke(root, output)
        fingerprint = seal(root, output, protocol, pilot, before)
        print(f"Frozen Phase 12C protocol {fingerprint}. Configured workers: {workers}.", flush=True)
        first_session = output / "execution_sessions.json"
        sessions = read_json(first_session) if first_session.exists() else []
        if sessions and sessions[-1]["status"] == "running":
            sessions[-1].update(status="interrupted", noticed_utc=utc_now())
        initial = len(completed_keys(destination, keys(protocol)))
        session = {"started_utc": utc_now(), "workers": workers, "initial_completed_runs": initial, "status": "running"}
        sessions.append(session)
        write_json(first_session, sessions)
        try:
            execute(root, output, destination, protocol, fingerprint, workers, started, retry_failed)
            complete = completed_keys(destination, keys(protocol))
            if complete != set(keys(protocol)):
                raise RuntimeError("The planned simulation grid is incomplete.")
            calibration = load_training_calibration(root / CALIBRATION)
            runs, audits, scenarios, banks = collect(destination, protocol, fingerprint, pilot, calibration)
            results = analyse(runs, protocol)
            for name, records in {
                "final_run_metrics": runs, "final_summary": results["summary"].to_dict("records"),
                "paired_comparisons": results["paired"].to_dict("records"),
                "confidence_intervals": results["intervals"].to_dict("records"),
                "risk_tail_analysis": results["risk"].to_dict("records"),
                "runtime_analysis": results["runtime"].to_dict("records"), "scenario_fingerprints": scenarios,
                "forecast_bank_audit": banks, "constraint_audit": audits,
            }.items():
                write_csv(output / f"{name}.csv", records)
            write_json(output / "primary_comparison.json", results["primary"])
            session.update(status="complete", completed_runs=len(complete), theory_checked_scenarios=len(scenarios))
            state = progress(output, destination, keys(protocol), started, initial, status="complete", fingerprint=fingerprint)
            attempts, exceptions = attempts_summary(destination)
            summary = {
                **{key: state[key] for key in ("expected_runs", "completed_runs", "protocol_sha256")},
                "scenarios": len(scenarios), "current_workers": workers, "initial_completed_runs": initial,
                "wall_seconds_this_session": perf_counter() - started,
                "run_wall_seconds_sum": float(results["runs"]["total_simulation_seconds"].sum()),
                "attempt_counts": attempts, "incomplete_or_failed_attempts": exceptions,
                "timeline": sessions,
            }
            write_json(output / "execution_summary.json", summary)
            from src.ml_experiments.independent_reporting import write_report_and_figures

            write_report_and_figures(root / REPORT, root / FIGURES, results, summary, before, audits, banks)
        except BaseException as error:
            session.update(status="failed" if isinstance(error, Exception) else "interrupted",
                           error_type=type(error).__name__, detail=str(error))
            progress(output, destination, keys(protocol), started, initial, status=session["status"], fingerprint=fingerprint)
            write_json(output / "execution_status_error.json", {
                **session, "protocol_sha256": fingerprint, "attempts": attempts_summary(destination),
            })
            raise
        finally:
            session.update(ended_utc=utc_now(), wall_seconds=perf_counter() - started)
            write_json(first_session, sessions)
            after = protected_inputs(root)
            write_json(output / "artifact_integrity.json", {"before": before, "after": after, "matched": before == after})
            verify_snapshot(before, after)
        print(f"Phase 12C verified all 280 runs. Session elapsed {perf_counter() - started:.2f}s.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true", help="Use only the fixed seed-42 development fixture.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry recorded transient failures under the same protocol.")
    options = parser.parse_args()
    if not 1 <= options.workers <= min(61, os.cpu_count() or 1):
        parser.error("Worker count must fit the available logical processors and the Windows process-pool limit.")
    try:
        run(ROOT, workers=options.workers, smoke_only=options.smoke, retry_failed=options.retry_failed)
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"Phase 12C: {error}\n")


if __name__ == "__main__":
    main()
