"""Audit the July residual exports and build empirical uncertainty pools."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml_data import timestamps
from src.ml_evaluation import pair_session_residuals


JULY_START = pd.Timestamp("2022-07-01")
JULY_STOP = pd.Timestamp("2022-08-01")


def read_calibration(path: Path, timestamp: str, task: str) -> pd.DataFrame:
    """Require the frozen task's July rows and verify the recorded residual sign."""
    frame = pd.read_csv(path)
    frame[timestamp] = timestamps(frame[timestamp], timestamp)
    if (frame.empty or not frame[timestamp].ge(JULY_START).all() or not frame[timestamp].lt(JULY_STOP).all()
            or not frame["evaluation_split"].eq("calibration").all() or not frame["task"].eq(task).all()
            or not frame["selected"].eq(True).all()):
        raise ValueError(f"{path.name} must contain only selected-model July calibration observations for {task}.")
    values = frame[["actual", "predicted", "residual", "absolute_error"]].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values[:, :2] < 0).any()
            or not np.allclose(values[:, 0] - values[:, 1], values[:, 2], atol=1e-10, rtol=1e-12)
            or not np.allclose(np.abs(values[:, 2]), values[:, 3], atol=1e-10, rtol=1e-12)):
        raise ValueError(f"{path.name} has inconsistent observed-minus-predicted errors.")
    return frame.sort_values(timestamp, kind="stable").reset_index(drop=True)


def read_session_pairs(directory: Path, audit_path: Path) -> pd.DataFrame:
    """Verify the saved pairing against the separate residual files and session audit."""
    energy = read_calibration(directory / "calibration_energy.csv", "session_start", "energy")
    duration = read_calibration(directory / "calibration_duration.csv", "session_start", "duration")
    expected = pair_session_residuals(energy, duration, {"calibration_start": JULY_START, "test_start": JULY_STOP})
    saved = pd.read_csv(directory / "calibration_session_pairs.csv")
    saved["session_start"] = timestamps(saved["session_start"], "paired session start")
    if len(expected) != len(energy) or len(expected) != len(duration) or set(saved.columns) != set(expected.columns):
        raise ValueError("The July energy and duration files do not describe the same paired sessions.")
    key = "source_row_id"
    left = saved.sort_values(key).reset_index(drop=True)
    right = expected.sort_values(key).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(left[list(right.columns)], right, rtol=1e-12, atol=1e-10)
    except AssertionError as error:
        raise ValueError("Saved July pairs disagree with the energy and duration residual files.") from error

    audit = pd.read_csv(audit_path, usecols=[key, "session_start", "session_end", "delivered_energy_kwh",
                                           "elapsed_duration_minutes"]).set_index(key)
    if audit.index.hasnans or not audit.index.is_unique:
        raise ValueError("Cleaned audit source row IDs must be unique and present.")
    matched = audit.reindex(saved[key].to_numpy()).reset_index(drop=True)
    start = timestamps(matched["session_start"], "audited session start")
    end = timestamps(matched["session_end"], "audited session end")
    if (not start.eq(saved["session_start"]).all() or not end.gt(start).all() or not end.lt(JULY_STOP).all()
            or not np.allclose(matched["delivered_energy_kwh"], saved["actual_energy"], atol=1e-10, rtol=1e-12)
            or not np.allclose(matched["elapsed_duration_minutes"], saved["actual_duration"], atol=1e-10, rtol=1e-12)):
        raise ValueError("July paired source observations or availability disagree with the cleaned audit.")
    return saved.assign(session_end=end)


def interval_slots(stamp: pd.DatetimeIndex, interval_minutes: int) -> np.ndarray:
    return (stamp.hour.to_numpy() * 60 + stamp.minute.to_numpy()) // interval_minutes


@dataclass(frozen=True)
class DemandResidualPool:
    days: pd.DatetimeIndex
    values: np.ndarray
    interval_minutes: int
    minimum_matching_days: int

    @classmethod
    def from_frame(cls, rows: pd.DataFrame, interval_minutes: int, minimum_matching_days: int):
        """Require complete days so a draw yields every required clock slot."""
        if interval_minutes <= 0 or 1440 % interval_minutes or minimum_matching_days <= 0:
            raise ValueError("Demand residual pools require a whole-day interval grid and positive matching minimum.")
        ordered = rows.sort_values("timestamp")
        stamp = pd.DatetimeIndex(timestamps(ordered["timestamp"], "demand residual timestamp"))
        days = stamp.normalize().unique()
        size = 1440 // interval_minutes
        expected = pd.DatetimeIndex([day + pd.Timedelta(minutes=slot * interval_minutes)
                                     for day in days for slot in range(size)])
        residuals = ordered["residual"].to_numpy(dtype=float)
        if not len(days) or len(stamp) != len(expected) or not (stamp == expected).all() or not np.isfinite(residuals).all():
            raise ValueError("Demand residuals must contain finite values for every interval of each calibration day.")
        return cls(days, residuals.reshape(-1, size), interval_minutes, minimum_matching_days)

    def candidate_days(self, time: pd.Timestamp) -> tuple[np.ndarray, str]:
        weekday = time.weekday()
        exact = np.flatnonzero(self.days.day_of_week == weekday)
        if len(exact) >= self.minimum_matching_days:
            return exact, "day_of_week"
        weekpart = np.flatnonzero((self.days.day_of_week >= 5) == (weekday >= 5))
        if len(weekpart) >= self.minimum_matching_days:
            return weekpart, "weekday_or_weekend"
        return np.arange(len(self.days)), "all_days"

    def sample_blocks(self, arrivals: pd.DatetimeIndex, rng: np.random.Generator):
        """Sample one analogue day per forecast date and extract ordered slots."""
        slots = interval_slots(arrivals, self.interval_minutes)
        dates = arrivals.normalize()
        residuals = np.empty(len(arrivals), dtype=float)
        source_days, groups = [None] * len(arrivals), [None] * len(arrivals)
        for date in dates.unique():
            candidate, group = self.candidate_days(date)
            row = int(rng.choice(candidate))
            indices = np.flatnonzero(dates == date)
            residuals[indices] = self.values[row, slots[indices]]
            for index in indices:
                source_days[index], groups[index] = self.days[row], group
        return residuals, source_days, groups

    def draws_at(self, time: pd.Timestamp) -> np.ndarray:
        candidate, _ = self.candidate_days(time)
        slot = (time.hour * 60 + time.minute) // self.interval_minutes
        return self.values[candidate, slot]


def session_residual_group(pairs: pd.DataFrame, hour: int, minimum: int, method: str):
    """Use a six-hour band if it has enough whole pairs, otherwise use all pairs."""
    if method == "paired_time_of_day":
        band = hour // 6
        group = pairs.loc[pairs["hour"].floordiv(6).eq(band)]
        if len(group) >= minimum:
            return group, f"hours_{band * 6:02}_{band * 6 + 5:02}"
    elif method != "paired_full_pool":
        raise ValueError(f"Unsupported paired residual method: {method}.")
    return pairs, "all_pairs"


def add_residual(point, residual, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Apply observed-minus-predicted residuals and identify lower-bound clips."""
    adjusted = np.asarray(point, dtype=float) + np.asarray(residual, dtype=float)
    if not np.isfinite(adjusted).all() or not np.isfinite(floor):
        raise ValueError("Point predictions, residuals and the lower bound must be finite.")
    return np.maximum(adjusted, floor), adjusted < floor


def integer_counts(expected: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Use unbiased stochastic rounding or deterministic cumulative half-up rounding."""
    expected = np.asarray(expected, dtype=float)
    if expected.ndim != 1 or not np.isfinite(expected).all() or (expected < 0).any():
        raise ValueError("Expected arrival counts must be a finite nonnegative vector.")
    if rng is None:
        return np.diff(np.floor(np.r_[0.0, expected.cumsum()] + 0.5).astype(int))
    base = np.floor(expected).astype(int)
    return base + (rng.random(len(expected)) < expected - base)


def empirical_interval(values, coverage: float, *, axis=None):
    tail = (1 - coverage) / 2
    return np.quantile(values, [tail, 1 - tail], axis=axis, method="inverted_cdf")


def heldout_interval_diagnostics(demand, pairs, *, cutoff, interval_minutes, minimum_days, minimum_pairs,
                                 session_method, energy_floor, duration_floor, coverage) -> pd.DataFrame:
    """Construct nominal intervals from early July and evaluate disjoint late July rows."""
    cutoff = pd.Timestamp(cutoff)
    if not JULY_START < cutoff < JULY_STOP or cutoff != cutoff.normalize():
        raise ValueError("The diagnostic cutoff must be at midnight within July.")
    demand_pool = DemandResidualPool.from_frame(demand.loc[demand["timestamp"].lt(cutoff)], interval_minutes, minimum_days)
    # Label availability is stricter than the forecast-issue date for these historical sessions.
    session_pool = pairs.loc[pairs["session_start"].lt(cutoff) & pairs["session_end"].lt(cutoff)]
    late_pairs = pairs.loc[pairs["session_start"].ge(cutoff)]
    if session_pool.empty or late_pairs.empty:
        raise ValueError("Both historical diagnostic session groups must be nonempty.")
    rows = []

    def record(target, stamp, row_id, actual, point, residuals, floor, group):
        draws, clipped = add_residual(point, residuals, floor)
        low, high = empirical_interval(draws, coverage)
        rows.append({"target": target, "timestamp": stamp, "source_row_id": row_id, "actual": actual,
                     "pool_group": group, "pool_observations": len(draws), "lower": low, "upper": high,
                     "width": high - low, "covered": low <= actual <= high, "pool_clipped_share": clipped.mean()})

    for row in demand.loc[demand["timestamp"].ge(cutoff)].itertuples(index=False):
        _, group = demand_pool.candidate_days(row.timestamp)
        record("pooled_session_count", row.timestamp, None, row.actual, row.predicted,
               demand_pool.draws_at(row.timestamp), 0.0, group)
    for row in late_pairs.itertuples(index=False):
        pool, group = session_residual_group(session_pool, row.hour, minimum_pairs, session_method)
        record("delivered_energy_kwh", row.session_start, row.source_row_id, row.actual_energy,
               row.predicted_energy, pool["residual_energy"], energy_floor, group)
        record("elapsed_duration_minutes", row.session_start, row.source_row_id, row.actual_duration,
               row.predicted_duration, pool["residual_duration"], duration_floor, group)
    return pd.DataFrame(rows)
