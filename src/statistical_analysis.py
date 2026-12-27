"""Summarise complete matched outcomes using the simulation seed as the unit."""

from dataclasses import dataclass
from functools import lru_cache
from math import isclose

import numpy as np
import pandas as pd

from src.integration_experiments import OUTCOMES, RUNTIME_COLS


RUN_METRICS = (*OUTCOMES, *RUNTIME_COLS, "energy_fulfilment_percentage", "optimization_trigger_percentage",
               "total_simulation_seconds")
PAIRED_METRICS = {
    "realized_service_cost": (-1, "cost"),
    "fully_satisfied_percentage": (1, "percentage points"),
    "average_wait_all_minutes": (-1, "minutes"),
    "p95_wait_all_minutes": (-1, "minutes"),
    "total_unmet_energy_kwh": (-1, "kWh"),
    "energy_fulfilment_percentage": (1, "percentage points"),
    "left_without_admission": (-1, "vehicles"),
}


@dataclass(frozen=True)
class Bootstrap:
    resamples: int
    seed: int
    confidence: float
    tie_tolerance: float

    @lru_cache(maxsize=16)
    def draws(self, count):
        indexes = np.random.default_rng(self.seed).integers(0, count, size=(self.resamples, count))
        indexes.flags.writeable = False
        return indexes

    def interval(self, values):
        values = np.asarray(values, dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Bootstrap requires finite values from at least one simulation seed.")
        tail = (1 - self.confidence) / 2
        means = values[self.draws(len(values))].mean(axis=1)
        return [float(bound) for bound in np.quantile(means, (tail, 1 - tail))]


def paired_difference(candidate, reference, metric, bootstrap):
    """The input Series are indexed by seed and request IDs are validated upstream."""
    if (not candidate.index.is_unique or not reference.index.is_unique
            or not candidate.index.sort_values().equals(reference.index.sort_values())):
        raise ValueError("Paired samples must contain the same unique simulation seeds.")
    direction, units = PAIRED_METRICS[metric]
    candidate, reference = candidate.sort_index(), reference.sort_index()
    delta = candidate.to_numpy(dtype=float) - reference.to_numpy(dtype=float)
    low, high = bootstrap.interval(delta)
    improvement = direction * delta
    mean_delta = float(delta.mean())
    mean_ref = float(reference.mean())
    tolerance = bootstrap.tie_tolerance
    return {"n_pairs": len(delta), "candidate_mean": float(candidate.mean()), "reference_mean": mean_ref,
            "mean_difference": mean_delta, "median_difference": float(np.median(delta)), "ci_low": low, "ci_high": high,
            "wins": int((improvement > tolerance).sum()), "ties": int((abs(improvement) <= tolerance).sum()),
            "losses": int((improvement < -tolerance).sum()), "signed_improvement": direction * mean_delta,
            "relative_improvement_percent": (100 * direction * mean_delta / abs(mean_ref)) if mean_ref != 0 else None,
            "units": units}


def require_matched(runs, keys):
    identity = ["scenario", "seed", "method"]
    if runs.duplicated(identity).any():
        raise ValueError("Duplicate method runs in the analysis data.")
    actual = set(runs[identity].itertuples(index=False, name=None))
    required = set(keys)
    if actual != required:
        raise ValueError(f"Incomplete or unexpected analysis data. Missing {len(required - actual)}, "
                         f"unexpected {len(actual - required)} of {len(required)} expected runs.")
    if runs["request_sha256"].isna().any() or runs.groupby(["scenario", "seed"])["request_sha256"].nunique().ne(1).any():
        raise ValueError("Matched methods must use exactly the same request hash per seed and demand level.")
    for field in ("simulation_start", "simulation_end"):
        if runs.groupby(["scenario", "seed"])[field].nunique().ne(1).any():
            raise ValueError(f"Observation windows differ across methods ({field}).")


def describe_runs(runs, bootstrap):
    rows = []
    for (level, method), group in runs.groupby(["scenario", "method"], sort=False):
        group = group.sort_values("seed")
        for metric in RUN_METRICS:
            values = group[metric].to_numpy(dtype=float)
            low, high = bootstrap.interval(values)
            first, third = np.quantile(values, (0.25, 0.75))
            row = {"scenario": level, "method": method, "metric": metric, "n_runs": len(values),
                   "mean": values.mean(), "sample_sd": values.std(ddof=1) if len(values) > 1 else None,
                   "median": np.median(values), "minimum": values.min(), "maximum": values.max(),
                   "iqr": third - first, "ci_low": low, "ci_high": high}
            if metric == "realized_service_cost" and len(values) == 20:
                row["worst_decile_mean"] = np.sort(values)[-2:].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def compare_runs(runs, protocol, bootstrap, *, random=False):
    names = {name.split("_", 1)[0]: name for name in runs["method"].unique()}
    primary = protocol["primary_comparison"]
    comparisons = {"RANDOM": [["R5", "G5"]]} if random else protocol["comparisons"]
    rows = []
    for level, group in runs.groupby("scenario", sort=False):
        by_method = {method: samples.set_index("seed") for method, samples in group.groupby("method")}
        for question, pairings in comparisons.items():
            for method, reference in pairings:
                lhs, rhs = by_method[names[method]], by_method[names[reference]]
                for metric in PAIRED_METRICS:
                    comparison = {"question": question, "scenario": level, "method": method, "reference": reference, "metric": metric}
                    rows.append({**comparison, "is_primary": comparison == primary,
                                 **paired_difference(lhs[metric], rhs[metric], metric, bootstrap)})
    return pd.DataFrame(rows)


def algorithm_rankings(summary, tolerance):
    """Rank cost means with anchored competition ties, retaining all methods."""
    cost = summary[summary["metric"].eq("realized_service_cost")]
    rows = []
    for _, group in cost.groupby("scenario", sort=False):
        ordered = group.sort_values(["mean", "method"])
        anchor, rank = None, 0
        for index, row in enumerate(ordered.to_dict("records"), start=1):
            if anchor is None or not isclose(row["mean"], anchor, rel_tol=0, abs_tol=tolerance):
                anchor, rank = row["mean"], index
            rows.append({"scenario": row["scenario"], "method": row["method"], "rank": rank,
                         "n_runs": row["n_runs"], "mean_cost": row["mean"], "median_cost": row["median"],
                         "worst_cost": row["maximum"], "worst_decile_mean": row.get("worst_decile_mean")})
    return pd.DataFrame(rows)


def runtime_analysis(runs):
    rows = []
    for (level, method), group in runs.groupby(["scenario", "method"], sort=False):
        searches = group["optimizations_triggered"].sum()
        rows.append({"scenario": level, "method": method, "n_runs": len(group),
                     "mean_run_seconds": group["total_simulation_seconds"].mean(),
                     "max_run_seconds": group["total_simulation_seconds"].max(),
                     "mean_optimization_seconds_per_search": group["optimizer_seconds"].sum() / searches if searches else 0,
                     "max_optimization_seconds_per_search": group["max_optimizer_seconds"].max(),
                     "total_simulation_seconds": group["total_simulation_seconds"].sum(),
                     "mean_trigger_percentage": group["optimization_trigger_percentage"].mean(),
                     **{f"total_{key}": group[key].sum() for key in (
                         "decision_boundaries", "optimizations_triggered", "optimizations_skipped", "queue_triggers",
                         "power_triggers", "unique_evaluations", "scenario_rollouts", "forecast_seconds",
                         "forecast_cache_hits", "optimizer_seconds", "simulator_seconds", "metric_seconds",
                         "shadow_seconds", "shadow_evaluations", "shadow_rollouts",
                     )}})
    return pd.DataFrame(rows)
