"""Prepare matched temporal populations for the frozen Phase 11C configs."""

from dataclasses import dataclass
from hashlib import sha256

import pandas as pd

from src.ml_experiments.experiment_data import develop_rows
from src.ml_experiments.feature_engineering import calendar_features, observed_history
from src.ml_experiments.preparation import eligible_sessions
from src.ml_experiments.temporal_validation import demand_horizons, full_a2_blocks
from src.preprocessing import COUNT_TARGET, DURATION_TARGET, ENERGY_TARGET, SESSION_CATEGORIES


@dataclass
class Population:
    rows: dict
    grid: pd.DataFrame
    counts: dict


def complete_session_rows(sessions, cohort, start, stop, label_cutoff):
    """Select the shared original cohort and labels complete before the cutoff."""
    in_cohort = sessions.Location.isin(cohort["locations"]) & sessions.ChargerType.eq(cohort["charger_type"])
    in_window = sessions.session_start.ge(start) & sessions.session_start.lt(stop)
    eligible = eligible_sessions(sessions.loc[in_cohort & in_window])
    if eligible.source_row_id.duplicated().any() or not eligible.session_start.is_monotonic_increasing:
        raise ValueError("Expected ordered unique session audit rows.")
    completed = eligible.loc[eligible.session_end.lt(label_cutoff)].reset_index(drop=True)
    return completed, len(eligible) - len(completed)


def demand_rows(grid, start, stop, forecast, config):
    """Construct one-step histories and the fixed +15 through +120 A2 grid."""
    clock = grid["timestamp"]
    interval = config["interval_minutes"]
    steps = config["future_horizon_minutes"] // interval
    features = grid.join(calendar_features(clock))
    lag = observed_history(clock, grid[COUNT_TARGET], forecast, config["historical_windows_intervals"],
                           config["ewm_span_intervals"])
    in_window = clock.ge(start) & clock.lt(stop)
    history_ready = lag.notna().all(axis=1)
    a1 = features.join(lag).loc[in_window & history_ready].assign(issue_time=clock, lead_minutes=0)
    a2 = full_a2_blocks(features.join(demand_horizons(clock, steps=steps, interval=interval)).loc[in_window],
                       start, stop, steps=steps, interval=interval)
    rows = {"demand_lag": a1.reset_index(drop=True), "demand_calendar": a2.reset_index(drop=True)}
    return rows, features, {task: int(in_window.sum()) - len(part) for task, part in rows.items()}


def prepare_development(root, original, data, config):
    bounds = original["boundaries"]
    start, stop = (pd.Timestamp(bounds[key]) for key in ("train_start", "calibration_start"))
    grid, sessions = develop_rows(root, original, config)
    return prepare_population(grid, sessions, start, stop, stop, data, config)


def prepare_population(grid, sessions, start, stop, label_cutoff, data, config):
    rows, enriched, excluded = demand_rows(grid, start, stop, data["forecast"], config)
    completed, late = complete_session_rows(sessions, data["cohort"], start, stop, label_cutoff)
    rows.update(energy=completed, duration=completed)
    excluded.update(energy=late, duration=late)
    counts = {task: {"eligible_rows": len(frame), "excluded_from_valid_window": excluded[task],
                     "start_inclusive": str(start.date()), "stop_exclusive": str(stop.date()),
                     "label_cutoff_exclusive": str(label_cutoff.date()) if task in ("energy", "duration") else None}
              for task, frame in rows.items()}
    return Population(rows, enriched, counts)


def prepare_historical(root, original, data, config):
    """Called only after the selection and eight refits pass the historical gate."""
    bounds = original["boundaries"]
    start, stop, label_cutoff = (pd.Timestamp(bounds[key]) for key in ("test_start", "test_stop", "test_label_cutoff"))
    if not pd.Timestamp(bounds["calibration_start"]) < start < stop <= label_cutoff:
        raise ValueError("Historical and calibration cutoffs are out of order.")
    source = root / "data/processed"
    clock = pd.date_range(bounds["train_start"], stop, freq=f"{config['interval_minutes']}min", inclusive="left")
    grid = pd.read_csv(source / "demand_forecasting.csv", usecols=["timestamp", COUNT_TARGET],
                       nrows=len(clock), parse_dates=["timestamp"])
    if not pd.DatetimeIndex(grid.timestamp).equals(clock):
        raise ValueError("The historical demand grid is incomplete or out of order.")
    fields = ["source_row_id", "session_start", "session_end", *SESSION_CATEGORIES,
              DURATION_TARGET, ENERGY_TARGET, "invalid_delivered_energy"]
    # Session labels are evaluated only for recorded starts in the historical window.
    sessions = pd.read_csv(source / "cleaned_sessions.csv", usecols=fields, parse_dates=["session_start", "session_end"])
    sessions = sessions.loc[sessions.session_start.ge(start) & sessions.session_start.lt(stop)]
    return prepare_population(grid, sessions, start, stop, label_cutoff, data, config)


def rows_fingerprint(frame):
    """Include row order, column roles and values in a reproducible fingerprint."""
    packed = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="<u8")
    return sha256(",".join(frame.columns).encode() + packed.tobytes()).hexdigest()
