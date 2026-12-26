"""Conventional policy combinations and matched-run experiment statistics."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from math import isclose
from time import perf_counter

import numpy as np
import pandas as pd

from src.entities import TOLERANCE, StationConfig
from src.metrics import compute_metrics, vehicle_results
from src.policies import (
    PowerPolicy, QueuePolicy, capped_equal_share, deadline_aware_power_allocation,
    earliest_deadline_first, first_come_first_served, least_slack_time_first,
)
from src.scenario_generator import Scenario
from src.simulation import SimulationResult, simulate


@dataclass(frozen=True)
class Baseline:
    baseline_id: str
    queue_policy: QueuePolicy
    power_policy: PowerPolicy


BASELINES = (
    Baseline("B1_FCFS_EQUAL", first_come_first_served, capped_equal_share),
    Baseline("B2_EDF_EQUAL", earliest_deadline_first, capped_equal_share),
    Baseline("B3_LSTF_EQUAL", least_slack_time_first, capped_equal_share),
    Baseline("B4_FCFS_DEADLINE", first_come_first_served, deadline_aware_power_allocation),
    Baseline("B5_EDF_DEADLINE", earliest_deadline_first, deadline_aware_power_allocation),
    Baseline("B6_LSTF_DEADLINE", least_slack_time_first, deadline_aware_power_allocation),
)
B1 = BASELINES[0].baseline_id
REGRESSION_SEED = 42
RESERVED_FINAL_SEEDS = range(1000, 1020)
RUN_METRICS = (
    "arrivals", "admitted_vehicles", "fully_satisfied_vehicles", "fully_satisfied_percentage",
    "incomplete_charging_departures", "left_without_admission", "average_wait_all_minutes",
    "average_wait_admitted_minutes", "maximum_wait_minutes", "p95_wait_all_minutes",
    "total_requested_energy_kwh", "total_delivered_energy_kwh", "total_unmet_energy_kwh",
    "unmet_energy_proportion", "charging_point_utilization_percentage", "peak_charging_power_kw",
    "average_charging_power_kw", "peak_waiting_queue_length", "constraint_violations", "runtime_seconds",
    "individually_infeasible_requests", "peak_connected_vehicles", "interval_count",
)


def baseline_metrics(result: SimulationResult) -> dict[str, int | float]:
    """Extend the Phase 3 metrics using the same population of vehicle outcomes."""
    metrics = compute_metrics(result)
    waits = [vehicle.waiting_time_minutes for vehicle in vehicle_results(result)]
    metrics["p95_wait_all_minutes"] = float(np.percentile(waits, 95)) if waits else 0.0
    requested = metrics["total_requested_energy_kwh"]
    metrics["unmet_energy_proportion"] = metrics["total_unmet_energy_kwh"] / requested if requested else 0.0
    return metrics


def run_baseline_suite(scenario: Scenario, config: StationConfig) -> Iterator[tuple[dict, SimulationResult]]:
    """Run independent station states against one immutable scenario and window."""
    for baseline in BASELINES:
        before = perf_counter()
        result = simulate(
            scenario.requests, config, start_time=scenario.start_time, end_time=scenario.end_time,
            queue_policy=baseline.queue_policy, power_policy=baseline.power_policy,
        )
        runtime = perf_counter() - before
        row = {
            "scenario": scenario.name, "seed": scenario.seed, "baseline_id": baseline.baseline_id,
            "start_time": scenario.start_time, "end_time": scenario.end_time,
            **baseline_metrics(result), "runtime_seconds": runtime,
        }
        yield row, result


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Return one row per scenario, policy and metric with across-seed statistics."""
    long = runs.melt(id_vars=["scenario", "baseline_id", "seed"], value_vars=list(RUN_METRICS),
                     var_name="metric", value_name="value")
    return (long.groupby(["scenario", "baseline_id", "metric"], sort=False, as_index=False)["value"]
            .agg(n_seeds="count", mean="mean", std="std", median="median", minimum="min", maximum="max"))


def paired_comparisons(runs: pd.DataFrame) -> pd.DataFrame:
    """Subtract the B1 outcome for each matching scenario and seed, in original units."""
    keys = ["scenario", "seed"]
    if runs.duplicated(keys + ["baseline_id"]).any():
        raise ValueError("Each scenario, seed and baseline must have exactly one run.")
    b1 = runs.loc[runs["baseline_id"].eq(B1), keys + list(RUN_METRICS)]
    challengers = runs.loc[~runs["baseline_id"].eq(B1), keys + ["baseline_id", *RUN_METRICS]]
    matched = challengers.merge(b1, on=keys, how="left", suffixes=("", "_b1"), indicator=True, validate="many_to_one")
    if not matched["_merge"].eq("both").all():
        raise ValueError("Every comparison requires a B1 run with the same scenario and seed.")
    differences = {f"delta_{metric}": matched[metric] - matched[f"{metric}_b1"] for metric in RUN_METRICS}
    return matched[keys + ["baseline_id"]].assign(reference_baseline_id=B1, **differences)


def compare_phase3_metrics(row: Mapping, reference_metrics: Mapping) -> list[dict]:
    """Check every metric stored by the Phase 3 runner using its absolute tolerance."""
    return [
        {"scenario": row["scenario"], "seed": row["seed"], "baseline_id": row["baseline_id"],
         "metric": metric, "phase3_value": reference, "phase4_value": row[metric],
         "difference": row[metric] - reference, "absolute_tolerance": TOLERANCE,
         "passed": isclose(row[metric], reference, rel_tol=0.0, abs_tol=TOLERANCE)}
        for metric, reference in reference_metrics.items()
    ]
