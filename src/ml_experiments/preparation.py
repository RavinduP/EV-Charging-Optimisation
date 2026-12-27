"""Assemble reproducible per-fold feature tables without fitting regressors."""

import pandas as pd

from src.ml_data import TASKS
from src.preprocessing import COUNT_TARGET, DURATION_TARGET, ENERGY_TARGET
from src.ml_experiments.diagnostics import demand_sanity
from src.ml_experiments.feature_engineering import (
    calendar_features, demand_profiles, observed_history, session_context, session_group_statistics,
)
from src.ml_experiments.feature_registry import CATEGORIES, DEMAND, SESSIONS, check_feature_schema, feature_blocks
from src.ml_experiments.temporal_validation import demand_horizons, full_a2_blocks, make_folds, split_fold


def demand_grid(original_task, development_cohort, boundaries, forecast):
    """Cross-check the original Phase 5 count grid against the unchanged cohort."""
    time = "timestamp"
    original = pd.concat([original_task.partitions[role][[time, COUNT_TARGET]] for role in ("train", "selection")])
    edge = pd.Timestamp(boundaries["calibration_start"])
    gap = pd.Timedelta(minutes=forecast["interval_minutes"])
    expected_grid = pd.date_range(boundaries["train_start"], edge, freq=gap, inclusive="left")
    counts = development_cohort.session_start.dt.floor(gap).value_counts()
    if (not pd.DatetimeIndex(original[time]).equals(expected_grid)
            or not (counts.reindex(expected_grid, fill_value=0).to_numpy() == original[COUNT_TARGET]).all()):
        raise ValueError("Development counts disagree with recorded starts in the original cohort.")
    return original


def eligible_sessions(cohort):
    """Keep the original shared positive-duration and valid-energy population."""
    selected = cohort.loc[cohort[DURATION_TARGET].gt(0) & ~cohort["invalid_delivered_energy"]].copy()
    base = selected[["source_row_id", "session_start", "session_end", ENERGY_TARGET, DURATION_TARGET]]
    return base.join(session_context(selected))


def _layout(frame, task, blocks):
    _, target, time = TASKS[task]
    metadata = [time, "issue_time", "lead_minutes"] if task in DEMAND else [time]
    features = [name for columns in blocks[task].values() for name in columns]
    table = frame.loc[:, [*metadata, target, *features]].copy()
    check_feature_schema(task, table, blocks)
    return table


def _record_horizon_exclusions(counts, portions):
    for row in counts:
        n = len(portions[row["partition"]])
        row["horizon_edge_excluded"] = row["eligible_rows"] - n
        row["eligible_rows"] = n


def prepare_tables(grid, sessions, forecast, original, config):
    """Compute shared fold populations and return tables plus baseline diagnostics."""
    blocks = feature_blocks(forecast, config)
    folds = make_folds(original["boundaries"], config)
    grid = grid.join(calendar_features(grid["timestamp"]))
    history = observed_history(grid["timestamp"], grid[COUNT_TARGET], forecast,
                               config["historical_windows_intervals"], config["ewm_span_intervals"])
    interval = config["interval_minutes"]
    steps = config["future_horizon_minutes"] // interval
    a1 = grid.join(history).assign(issue_time=grid["timestamp"], lead_minutes=0)
    a2 = grid.join(demand_horizons(grid["timestamp"], steps=steps, interval=interval))
    data, log, baseline = {}, [], []
    for fold in folds:
        lag, counts = split_fold(a1, "timestamp", fold, eligible=history.notna().all(axis=1))
        log.extend(dict(task="demand_lag", **row) for row in counts)
        baseline.extend(demand_sanity(fold.name, lag["train"], lag["validation"], "demand_lag", config["high_target_quantile"]))
        calendar, counts = split_fold(a2, "timestamp", fold)
        train_grid = calendar["train"]
        calendar["validation"] = full_a2_blocks(calendar["validation"], fold.origin, fold.stop, steps=steps, interval=interval)
        prior, frozen = demand_profiles(train_grid, calendar["validation"], COUNT_TARGET)
        calendar["train"] = full_a2_blocks(train_grid.join(prior), fold.train_start, fold.origin, steps=steps, interval=interval)
        calendar["validation"] = calendar["validation"].join(frozen)
        _record_horizon_exclusions(counts, calendar)
        log.extend(dict(task="demand_calendar", **row) for row in counts)
        baseline.extend(demand_sanity(fold.name, train_grid, calendar["validation"], "demand_calendar", config["high_target_quantile"]))
        cases, counts = split_fold(sessions, "session_start", fold, label_end="session_end")
        for task in SESSIONS:
            target = TASKS[task][1]
            by_role = {}
            for role, rows in cases.items():
                stats = session_group_statistics(cases["train"], rows, target, cutoff=fold.origin,
                                                 minimum_group_rows=config["minimum_group_rows"], past_only=role == "train")
                by_role[role] = _layout(rows.join(stats), task, blocks)
            data[fold.name, task] = by_role
            log.extend(dict(task=task, **row) for row in counts)
        for task, portions in zip(DEMAND, (lag, calendar), strict=True):
            data[fold.name, task] = {role: _layout(rows, task, blocks) for role, rows in portions.items()}
    return data, pd.DataFrame(log).fillna({"horizon_edge_excluded": 0}), pd.DataFrame(baseline)


def summarize_blocks(blocks):
    rows = []
    for task, definitions in blocks.items():
        _, target, time = TASKS[task]
        for name, fields in definitions.items():
            rows.append(dict(task=task, block=name, features="; ".join(fields), feature_count=len(fields),
                             categorical="; ".join(field for field in fields if field in CATEGORIES),
                             target=target, metadata=time + ("; issue_time; lead_minutes" if task in DEMAND else "")))
    return pd.DataFrame(rows)
