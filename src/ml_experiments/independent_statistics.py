"""Analyse the frozen, complete seed-paired Phase 12C experiment."""

from math import ceil

import numpy as np
import pandas as pd

from src.statistical_analysis import (
    Bootstrap, PAIRED_METRICS, describe_runs, paired_difference, require_matched, runtime_analysis,
)
from src.ml_experiments.independent_evaluation import keys


def analyse(records, protocol):
    runs = pd.DataFrame(records)
    population = keys(protocol)
    require_matched(runs, population)
    window = runs.groupby(["scenario", "seed"])["arrival_window_stop_exclusive"]
    if window.nunique().ne(1).any() or runs.constraint_violations.ne(0).any():
        raise ValueError("Matched analysis requires one admission window and a passed audit for every run.")
    bootstrap = Bootstrap(**protocol["bootstrap"])
    paired, effects = [], []
    for level, group in runs.groupby("scenario", sort=False):
        methods = {name: rows.set_index("seed").sort_index() for name, rows in group.groupby("method")}
        for candidate, reference in protocol["comparisons"]:
            left, right = methods[candidate], methods[reference]
            for metric, (direction, units) in PAIRED_METRICS.items():
                context = dict(scenario=level, method=candidate, reference=reference, metric=metric)
                primary = context == protocol["primary"]
                deltas = left[metric] - right[metric]
                stats = paired_difference(left[metric], right[metric], metric, bootstrap)
                if units == "percentage points":
                    stats["relative_improvement_percent"] = None
                stats["sample_sd_difference"] = float(deltas.std(ddof=1))
                paired.append({**context, "is_primary": primary, **stats})
                tolerance = bootstrap.tie_tolerance
                for seed, difference in deltas.items():
                    score = direction * difference
                    outcome = "win" if score > tolerance else "loss" if score < -tolerance else "tie"
                    effects.append({**context, "seed": seed, "is_primary": primary, "units": units,
                                    "request_sha256": left.loc[seed, "request_sha256"],
                                    "candidate_value": left.loc[seed, metric], "reference_value": right.loc[seed, metric],
                                    "difference": difference, "candidate_outcome": outcome})
    primary_rows = [item for item in paired if item["is_primary"]]
    if len(primary_rows) != 1:
        raise ValueError("Exactly one preregistered primary comparison is required.")
    primary = primary_rows[0]
    primary.update(confidence=bootstrap.confidence, bootstrap_resamples=bootstrap.resamples, bootstrap_seed=bootstrap.seed,
                   includes_zero=primary["ci_low"] <= 0 <= primary["ci_high"],
                   paired_seed_effects=[row for row in effects if row["is_primary"]])
    return {"runs": runs, "summary": describe_runs(runs, bootstrap), "paired": pd.DataFrame(effects),
            "intervals": pd.DataFrame(paired).drop(columns=["paired_seed_effects", "confidence",
                                                           "bootstrap_resamples", "bootstrap_seed", "includes_zero"]),
            "primary": primary, "risk": risk_tail(runs, protocol["statistics"]["realised_tail_fraction"]),
            "runtime": runtime_analysis(runs)}


def risk_tail(runs, fraction):
    """Use the worst ceil(fraction × n) realised seed outcomes within each policy."""
    rows = []
    for (level, method), group in runs.groupby(["scenario", "method"], sort=False):
        ordered = group.sort_values(["realized_service_cost", "seed"], ascending=[False, True])
        count = ceil(len(group) * fraction)
        worst = ordered.iloc[0]
        costs = group.realized_service_cost
        rows.append({"scenario": level, "method": method, "n_runs": len(group), "tail_n": count,
                     "mean_cost": costs.mean(), "sample_sd_cost": costs.std(ddof=1), "max_cost": costs.max(),
                     "p90_cost": np.quantile(costs, .9), "p90_of_run_p95_wait_minutes": np.quantile(group.p95_wait_all_minutes, .9),
                     "worst_tail_mean_cost": ordered.realized_service_cost.iloc[:count].mean(),
                     "tail_seeds": ",".join(str(seed) for seed in ordered.seed.iloc[:count]),
                     "worst_seed": worst.seed, "worst_p95_wait_minutes": worst.p95_wait_all_minutes,
                     "worst_satisfaction_percent": worst.fully_satisfied_percentage,
                     "worst_unmet_kwh": worst.total_unmet_energy_kwh})
    return pd.DataFrame(rows)
