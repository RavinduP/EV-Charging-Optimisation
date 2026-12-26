"""Run or resume the frozen Phase 9 simulation protocol."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import groupby
from pathlib import Path
from time import perf_counter

from src.final_evaluation import (
    Evaluation, checked_record, checkpoint_path, exclusive_lock, expected_keys, export_completed, freeze_protocol,
    read_json, read_protocol, record_progress, utc_now, write_json,
)
from src.integration_experiments import DEFAULT_METHODS, RUNTIME_COLS


ROOT = Path(__file__).resolve().parents[1]
WORKER = None
DEV_CASES = (("normal", 42), ("high", 42))
DEV_METHODS = tuple(DEFAULT_METHODS[index] for index in (0, 6, 10, 11))


def _worker_init(root, protocol, fingerprint):
    global WORKER
    WORKER = Evaluation(root, protocol, fingerprint)


def _work(task):
    return WORKER.run_case(*task[:-1], development=task[-1])


def _preflight(destination, protocol, fingerprint):
    workspace = destination / "preflight"
    evaluation = Evaluation(ROOT, protocol, fingerprint)
    serial = workspace / "serial"
    parallel = workspace / "parallel"
    for level, seed in DEV_CASES:
        print(f"Development preflight: serial {level}, seed {seed}", flush=True)
        evaluation.run_case(level, seed, DEV_METHODS, serial, serial, development=True)
    with ProcessPoolExecutor(2, initializer=_worker_init, initargs=(ROOT, protocol, fingerprint)) as pool:
        tasks = [(level, seed, DEV_METHODS, parallel, parallel, False, True) for level, seed in DEV_CASES]
        for level, seed in pool.map(_work, tasks):
            print(f"Development preflight: worker {level}, seed {seed}", flush=True)
    timing_keys = {*RUNTIME_COLS, "total_simulation_seconds"}
    ignore = {"optimizer_seconds", "forecast_seconds", "shadow_seconds", "optimization_callback_seconds"}
    for level, seed in DEV_CASES:
        for method in DEV_METHODS:
            key = (level, seed, method)
            snapshots = [checked_record(checkpoint_path(folder, key), key, fingerprint) for folder in (serial, parallel)]
            for snapshot in snapshots:
                snapshot["metrics"] = {k: val for k, val in snapshot["metrics"].items() if k not in timing_keys}
                snapshot["trace"]["decisions"] = [{k: val for k, val in row.items() if k not in ignore}
                                                   for row in snapshot["trace"]["decisions"]]
            if snapshots[0] != snapshots[1]:
                raise RuntimeError(f"Serial/worker preflight differs for {key}.")
    write_json(destination / "preflight_verification.json",
               {"protocol_sha256": fingerprint, "completed_utc": utc_now(), "serial_worker_runs": 16,
                "development_cases": DEV_CASES, "methods": DEV_METHODS, "matched": True})
    print("Preflight passed: serial and worker outcomes, allocations, decisions and bank IDs agree.", flush=True)


def _parallel(tasks, workers, protocol, fingerprint, notify):
    with ProcessPoolExecutor(workers, initializer=_worker_init, initargs=(ROOT, protocol, fingerprint)) as executor:
        pending = set()
        iterator = iter(tasks)

        def submit():
            task = next(iterator, None)
            if task is not None:
                pending.add(executor.submit(_work, task))

        for _ in range(workers):
            submit()
        while pending:
            done, pending = wait(pending, timeout=25, return_when=FIRST_COMPLETED)
            if not done:
                notify(None)
            for finished in done:
                notify(finished.result())
                submit()


def _evaluate(args, primary, protocol, fingerprint):
    random = args.random_comparator
    target = primary / "random_comparator" if random else primary
    keys = expected_keys(protocol, random=random)
    if random and record_progress(primary, expected_keys(protocol), fingerprint)["missing_runs"]:
        raise ValueError("The random comparator requires all 960 primary runs and their frozen requests.")
    if not args.resume and (target / "runs").exists():
        raise ValueError("Checkpoint data already exists. Use --resume.")
    report = record_progress(target, keys, fingerprint, export=True)
    if report["failed_attempts"] and not args.retry_failed:
        unresolved = set(map(tuple, report["missing_runs"]))
        if any((row["scenario"], row["seed"], row["method"]) in unresolved for row in report["failed_attempts"]):
            raise RuntimeError("The manifest records an unresolved failure. Use --retry-failed for an identical retry.")
    first, last = protocol["batches"][args.batch] if args.batch else (protocol["seeds"][0], protocol["seeds"][-1])
    missing = set(map(tuple, report["missing_runs"]))
    grouped = [(case, tuple(key[2] for key in group))
               for case, group in groupby(keys, key=lambda key: key[:2])
               if first <= case[1] <= last]
    work = [(level, seed, methods, target, primary, args.retry_failed, False)
            for (level, seed), methods in sorted(grouped, key=lambda item: (item[0][1], -protocol["demand_levels"][item[0][0]]))
            if any((level, seed, method) in missing for method in methods)]
    start = perf_counter()
    weights = {"low": 0.2, "normal": 4, "high": 30, "stress": 147}
    remaining = {(task[0], task[1]): weights[task[0]] for task in work}
    total_weight = sum(remaining.values())

    def notify(case):
        if case is not None:
            remaining.pop(case)
        progress = record_progress(target, keys, fingerprint, export=case is not None)
        elapsed = perf_counter() - start
        left = sum(remaining.values())
        finished = total_weight - left
        eta = f"{elapsed * left / finished / 60:.1f} min remaining in this batch" if finished else "ETA after first case"
        print(f"{progress['completed_runs']}/{len(keys)} runs saved, {len(remaining)} scheduled cases left, "
              f"{elapsed / 60:.1f} min elapsed, {eta}", flush=True)

    print(f"{len(work)} matched cases pending with {args.workers} worker(s); "
          f"seeds {first}–{last}. Results: {target}", flush=True)
    try:
        if work and args.workers == 1:
            evaluation = Evaluation(ROOT, protocol, fingerprint)
            for task in work:
                notify(evaluation.run_case(*task[:-1]))
        elif work:
            _parallel(work, args.workers, protocol, fingerprint, notify)
    finally:
        report = record_progress(target, keys, fingerprint, export=True)
    if not report["missing_runs"]:
        export_completed(target, primary, keys, fingerprint)
        print(f"Completed and exported all {len(keys)} runs in {target}.", flush=True)
    else:
        print(f"Batch complete. {len(report['missing_runs'])} runs remain in the frozen experiment.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Verify hashes and resume existing checkpoints.")
    parser.add_argument("--batch", choices=("1", "2", "3", "4"), help="Run one frozen five-seed batch.")
    parser.add_argument("--workers", type=int, default=1, help="Independent case processes. Default is serial.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry failures using identical frozen inputs.")
    parser.add_argument("--preflight", action="store_true", help="Freeze protocol and validate seed-42 execution only.")
    parser.add_argument("--random-comparator", action="store_true", help="Run the separate stress-only random comparator.")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or (args.retry_failed and not args.resume):
        parser.error("Use 1–16 workers. Retrying failures requires --resume.")
    destination = ROOT / "outputs/results/final"
    try:
        protocol = read_protocol(ROOT)
        with exclusive_lock(destination / "evaluation.lock"):
            metadata = freeze_protocol(ROOT, destination, protocol, allow_create=True)
            fingerprint = metadata["protocol_sha256"]
            preflight = destination / "preflight_verification.json"
            if args.preflight or not preflight.exists():
                _preflight(destination, protocol, fingerprint)
            if read_json(preflight)["protocol_sha256"] != fingerprint:
                raise ValueError("The preflight belongs to a different protocol.")
            if not args.preflight:
                _evaluate(args, destination, protocol, fingerprint)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Evaluation stopped: {error}\n")


if __name__ == "__main__":
    main()
