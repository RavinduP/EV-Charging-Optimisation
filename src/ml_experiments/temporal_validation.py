"""Create expanding windows with a strict label-availability cutoff."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fold:
    name: str
    train_start: pd.Timestamp
    origin: pd.Timestamp
    stop: pd.Timestamp


def make_folds(original, experiment):
    """Use complete months entirely before the July calibration window."""
    start = pd.Timestamp(original["train_start"])
    calibration = pd.Timestamp(original["calibration_start"])
    edges = [pd.Timestamp(value) for value in experiment["validation_month_edges"]]
    if (len(edges) < 2 or edges[-1] != calibration or start >= edges[0]
            or any(edge != edge.normalize() or edge.day != 1 or edge.tz is not None for edge in [start, *edges])
            or any(right != left + pd.offsets.MonthBegin() for left, right in zip(edges, edges[1:]))):
        raise ValueError("Validation months must be consecutive, start after training begins and end at calibration.")
    return [Fold(left.strftime("%Y-%m"), start, left, right) for left, right in zip(edges, edges[1:])]


def split_fold(frame, time_column, fold, *, label_end=None, eligible=None):
    """Filter by event time, then remove outcomes unavailable at each cutoff."""
    time = frame[time_column]
    if not time.is_monotonic_increasing or time.isna().any() or time.dt.tz is not None or not frame.index.is_unique:
        raise ValueError("Feature rows must be ordered by valid unique-index local times.")
    if label_end is not None:
        end = frame[label_end]
        if not end.gt(time).all():
            raise ValueError("Session label availability must follow the recorded start.")
    if eligible is not None and (not eligible.index.equals(frame.index) or eligible.isna().any()):
        raise ValueError("The eligibility mask must align with the feature rows.")
    partitions, counts = {}, []
    for role, left, right in (("train", fold.train_start, fold.origin), ("validation", fold.origin, fold.stop)):
        selected = frame.loc[time.ge(left) & time.lt(right)]
        available = selected if label_end is None else selected.loc[selected[label_end].lt(right)]
        result = available if eligible is None else available.loc[eligible.loc[available.index]]
        partitions[role] = result.copy()
        counts.append(dict(fold=fold.name, partition=role, start_inclusive=left, stop_exclusive=right,
                           label_cutoff_exclusive=right if label_end else None, input_rows=len(selected),
                           late_label_excluded=len(selected) - len(available),
                           history_excluded=len(available) - len(result), eligible_rows=len(result)))
    return partitions, counts


def demand_horizons(timestamps, *, steps, interval=15):
    """Assign clock-aligned issue blocks with targets at issue +15 through +120 min."""
    width = pd.Timedelta(minutes=interval)
    if (steps < 1 or timestamps.empty or 1440 % (steps * interval)
            or not timestamps.diff().iloc[1:].eq(width).all()
            or not timestamps.eq(timestamps.dt.floor(width)).all()):
        raise ValueError("Expected a continuous aligned grid and an issue cadence that divides a day.")
    slot = (timestamps.dt.hour * 60 + timestamps.dt.minute) // interval
    lead = ((slot - 1) % steps + 1) * interval
    return pd.DataFrame({"issue_time": timestamps - pd.to_timedelta(lead, unit="min"), "lead_minutes": lead})


def full_a2_blocks(frame, start, stop, *, steps, interval):
    """Drop edge blocks whose issue or final target falls outside the window."""
    return frame.loc[frame.issue_time.ge(start) & (frame.issue_time + pd.Timedelta(minutes=steps * interval)).lt(stop)].copy()
