"""Recreate comparable July residual tables and the fixed Phase 6 diagnostic."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.ml_evaluation import pair_session_residuals, regression_metrics
from src.ml_prediction import predict_delivered_energy, predict_demand_calendar, predict_elapsed_duration
from src.preprocessing import COUNT_TARGET, DURATION_TARGET, ENERGY_TARGET, SESSION_CATEGORIES, select_cohort
from src.uncertainty import (
    JULY_START, JULY_STOP, DemandResidualPool, add_residual, heldout_interval_diagnostics, session_residual_group,
)
from src.ml_experiments.forecast_provider import CLEANED, DEFAULT, DEMAND_GRID, RESIDUAL_FILES, TASKS, read_pools
from src.ml_experiments.prediction_adapter import predict_calendar_demand as experimental_calendar
from src.ml_experiments.prediction_adapter import predict_delivered_energy as experimental_energy
from src.ml_experiments.prediction_adapter import predict_elapsed_duration as experimental_duration
from src.ml_experiments.refit_data import complete_session_rows, rows_fingerprint
from src.ml_experiments.temporal_validation import demand_horizons, full_a2_blocks


UNIT = {"pooled_session_count": "starts / 15 min", ENERGY_TARGET: "kWh", DURATION_TARGET: "min"}
TARGET = {"demand_calendar": "pooled_session_count", "energy": ENERGY_TARGET, "duration": DURATION_TARGET}


@dataclass
class JulyPopulation:
    demand: pd.DataFrame
    sessions: pd.DataFrame
    history: pd.DataFrame
    training_sessions: dict
    late_july_labels_excluded: int

    @property
    def fingerprint(self):
        return {"demand": rows_fingerprint(self.demand), "sessions": rows_fingerprint(self.sessions)}


@dataclass
class Calibration:
    version: str
    demand: pd.DataFrame
    pairs: pd.DataFrame
    operational: pd.DataFrame
    residual_files: dict


def read_july_population(root, boundaries, cohort, config):
    """Rebuild demand and session eligibility from the unchanged cohort exports."""
    start = pd.Timestamp(boundaries["train_start"])
    original_cutoff = pd.Timestamp(boundaries["selection_start"])
    if (pd.Timestamp(boundaries["calibration_start"]) != JULY_START
            or pd.Timestamp(boundaries["test_start"]) != JULY_STOP or not start < original_cutoff < JULY_START):
        raise ValueError("Phase 12A requires the original July and development cutoffs.")
    step = pd.Timedelta(minutes=config.interval_minutes)
    grid = pd.date_range(start, JULY_STOP, freq=step, inclusive="left")
    history = pd.read_csv(root / DEMAND_GRID, usecols=["timestamp", COUNT_TARGET], parse_dates=["timestamp"], nrows=len(grid))
    count = history[COUNT_TARGET]
    if (not pd.DatetimeIndex(history.timestamp).equals(grid) or not np.isfinite(count).all()
            or not count.ge(0).all() or not count.mod(1).eq(0).all()):
        raise ValueError("Expected the original continuous October-through-July pooled count grid.")
    fields = ["source_row_id", "session_start", "session_end", *SESSION_CATEGORIES, DURATION_TARGET, ENERGY_TARGET,
              "duration_agrees_within_tolerance", "invalid_delivered_energy"]
    pieces = []
    with pd.read_csv(root / CLEANED, usecols=fields, parse_dates=["session_start", "session_end"], chunksize=2048) as source:
        for block in source:
            pieces.append(block.loc[block.session_start.ge(start) & block.session_start.lt(JULY_STOP)])
            if block.session_start.ge(JULY_STOP).any():
                break
    cohort_rows = select_cohort(pd.concat(pieces, ignore_index=True), cohort)
    expected = cohort_rows.session_start.dt.floor(step).value_counts().reindex(grid, fill_value=0)
    np.testing.assert_array_equal(count.to_numpy(), expected.to_numpy())
    sessions, late = complete_session_rows(cohort_rows, cohort, JULY_START, JULY_STOP, JULY_STOP)
    agreement = cohort_rows.set_index("source_row_id")["duration_agrees_within_tolerance"]
    sessions["duration_agrees_within_tolerance"] = sessions.source_row_id.map(agreement)
    columns = ["source_row_id", "session_start", "session_end", *SESSION_CATEGORIES,
               ENERGY_TARGET, DURATION_TARGET, "duration_agrees_within_tolerance"]
    training = {cutoff.date().isoformat(): len(complete_session_rows(cohort_rows, cohort, start, cutoff, cutoff)[0])
                for cutoff in (original_cutoff, JULY_START)}
    july = history.loc[history.timestamp.ge(JULY_START)].reset_index(drop=True)
    return JulyPopulation(july, sessions[columns], history.loc[history.timestamp.lt(JULY_START)].copy(), training, late)


def verify_training_boundaries(models, descriptors, population, version):
    for task in TASKS:
        info = models[task].metadata
        cutoff = descriptors[task]["training_cutoff_exclusive"]
        if cutoff not in population.training_sessions or pd.Timestamp(cutoff) > JULY_START:
            raise ValueError(f"{version}/{task} training extends into calibration.")
        if task == "demand_calendar":
            before = population.history.loc[population.history.timestamp.lt(pd.Timestamp(cutoff))]
            n = len(before) if version == DEFAULT else len(before) - 8
        else:
            n = population.training_sessions[cutoff]
        if version == DEFAULT:
            claimed = next(row["eligible_rows"] for row in info["partition_counts"] if row["partition"] == "train")
        else:
            claimed = info["training_rows"]
            if task != "demand_calendar" and info["training_population"]["label_cutoff_exclusive"] != cutoff:
                raise ValueError(f"{version}/{task} session labels lack a strict cutoff.")
        if claimed != n:
            raise ValueError(f"{version}/{task} development population disagrees with its frozen training metadata.")


def residual_records(frame, actual, predicted, *, task, model_id):
    """Store observed minus predicted with only known feature and alignment metadata."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if (actual.shape != (len(frame),) or predicted.shape != actual.shape or not np.isfinite(actual).all()
            or not np.isfinite(predicted).all() or (actual < 0).any() or (predicted < 0).any()):
        raise ValueError("Calibration requires aligned, finite, nonnegative outcomes and predictions.")
    residual = actual - predicted
    time = frame.timestamp if task == "demand_calendar" else frame.session_start
    return frame.assign(hour=time.dt.hour, day_of_week=time.dt.day_of_week, task=task, model_id=model_id,
                        evaluation_split="calibration", selected=True, is_reference=False,
                        actual=actual, predicted=predicted, residual=residual, absolute_error=np.abs(residual))


def operational_rows(demand, cutoff, config):
    """Exclude pre-fit issues and incomplete blocks, while retaining complete pointwise days."""
    step = config.interval_minutes
    horizon = config.forecast_horizon_minutes
    frame = demand.join(demand_horizons(demand.timestamp, steps=horizon // step, interval=step))
    start = max(pd.Timestamp(cutoff), JULY_START)
    eligible = full_a2_blocks(frame, start, JULY_STOP, steps=horizon // step, interval=step)
    if not eligible.timestamp.is_unique or not eligible.groupby("issue_time").size().eq(horizon // step).all():
        raise ValueError("Operational July targets must be unique and form complete issue blocks.")
    return eligible


def calibrate_points(root, version, models, descriptors, population, config):
    verify_training_boundaries(models, descriptors, population, version)
    cutoff = descriptors["demand_calendar"]["training_cutoff_exclusive"]
    clock = population.demand[["timestamp"]]
    points = predict_demand_calendar(models["demand_calendar"], clock.timestamp)
    frame = residual_records(clock, population.demand[COUNT_TARGET], points,
                             task="demand_calendar", model_id=descriptors["demand_calendar"]["model_id"])
    frame = frame.assign(calibration_scope="pointwise_calendar",
                         target_at_training_cutoff=clock.timestamp.eq(pd.Timestamp(cutoff)))
    sessions = population.sessions
    context = sessions.loc[:, ["session_start", *SESSION_CATEGORIES]]
    common = ["session_start", "source_row_id", *SESSION_CATEGORIES]
    session_frames = {}
    for task, estimate in (("energy", predict_delivered_energy), ("duration", predict_elapsed_duration)):
        columns = common + (["duration_agrees_within_tolerance"] if task == "duration" else [])
        predicted = estimate(models[task], context)
        session_frames[task] = residual_records(sessions[columns], sessions[TARGET[task]], predicted,
                                               task=task, model_id=descriptors[task]["model_id"])
    paired = pair_session_residuals(session_frames["energy"], session_frames["duration"],
                                   dict(calibration_start=JULY_START, test_start=JULY_STOP))
    if not paired.source_row_id.equals(sessions.source_row_id):
        raise ValueError("Energy and duration must share exactly the same ordered July rows.")
    data = dict(zip(RESIDUAL_FILES, (frame, session_frames["energy"], session_frames["duration"], paired), strict=True))
    if version == DEFAULT:
        archived_demand, archived_pairs = read_pools(root, version, models, descriptors, config)
        for archived, rebuilt, columns in ((archived_demand, frame, ["timestamp", "actual", "predicted", "residual"]),
                                           (archived_pairs, paired, ["source_row_id", "session_start", "actual_energy",
                                                                     "actual_duration", "residual_energy", "residual_duration"])):
            pd.testing.assert_frame_equal(archived[columns], rebuilt[columns], check_dtype=False, atol=1e-10, rtol=1e-12)
        demand, pairs = archived_demand, archived_pairs
    else:
        demand, pairs = frame, paired.assign(session_end=sessions.session_end)
        calendar = getattr(models["demand_calendar"], "model", models["demand_calendar"])
        np.testing.assert_allclose(points, experimental_calendar(calendar, clock.timestamp), atol=1e-10, rtol=1e-12)
        for task, estimate in (("energy", experimental_energy), ("duration", experimental_duration)):
            np.testing.assert_allclose(session_frames[task].predicted, estimate(models[task], context), atol=1e-10, rtol=1e-12)
    operational = operational_rows(demand, cutoff, config)
    np.testing.assert_allclose(operational.predicted, predict_demand_calendar(models["demand_calendar"], operational.timestamp),
                               atol=1e-10, rtol=1e-12)
    return Calibration(version, demand, pairs, operational, data)


def describe_residuals(calibration):
    inputs = [(TARGET["demand_calendar"], calibration.demand)]
    for task in ("energy", "duration"):
        pairs = calibration.pairs
        inputs.append((TARGET[task], pairs.assign(actual=pairs[f"actual_{task}"], predicted=pairs[f"predicted_{task}"],
                                                  residual=pairs[f"residual_{task}"])))
    rows = []
    for target, table in inputs:
        slices = [("all", "all", table)]
        if target == TARGET["demand_calendar"]:
            slices += [("weekday", day, group) for day, group in table.groupby("day_of_week")]
            slices += [("hour", hour, group) for hour, group in table.groupby("hour")]
        for group, level, part in slices:
            p05, median, p95 = part.residual.quantile([.05, .5, .95])
            rows.append(dict(version=calibration.version, target=target, unit=UNIT[target], group=group, level=level,
                             residual_mean=part.residual.mean(), residual_sd=part.residual.std(),
                             residual_p05=p05, residual_median=median, residual_p95=p95,
                             **regression_metrics(part.actual, part.predicted)))
    return rows


def _calibrated_late_points(calibration, config):
    """Calculate point means from the same eligible early pools used for intervals."""
    cutoff = pd.Timestamp(config.diagnostic_cutoff)
    early = calibration.demand.loc[calibration.demand.timestamp.lt(cutoff)]
    pool = DemandResidualPool.from_frame(early, config.interval_minutes, config.minimum_matching_days)
    sessions = calibration.pairs
    early_pairs = sessions.loc[sessions.session_start.lt(cutoff) & sessions.session_end.lt(cutoff)]
    points = []
    for row in calibration.demand.loc[calibration.demand.timestamp.ge(cutoff)].itertuples(index=False):
        draws, _ = add_residual(row.predicted, pool.draws_at(row.timestamp), 0)
        points.append((TARGET["demand_calendar"], row.timestamp, -1, row.predicted, draws.mean()))
    for row in sessions.loc[sessions.session_start.ge(cutoff)].itertuples(index=False):
        pairs, _ = session_residual_group(early_pairs, row.hour, config.minimum_residual_subgroup_size,
                                          config.energy_residual_sampling)
        for task, floor in (("energy", config.minimum_energy_kwh), ("duration", config.minimum_duration_minutes)):
            raw = getattr(row, f"predicted_{task}")
            adjusted, _ = add_residual(raw, pairs[f"residual_{task}"], floor)
            points.append((TARGET[task], row.session_start, row.source_row_id, raw, adjusted.mean()))
    return pd.DataFrame(points, columns=["target", "timestamp", "source_row_id", "raw_prediction", "calibrated_prediction"])


def july_diagnostics(calibration, config):
    """Derive interval and point metrics on common, strictly held-out late-July rows."""
    cutoff = pd.Timestamp(config.diagnostic_cutoff)
    base = heldout_interval_diagnostics(
        calibration.demand, calibration.pairs, cutoff=cutoff, interval_minutes=config.interval_minutes,
        minimum_days=config.minimum_matching_days, minimum_pairs=config.minimum_residual_subgroup_size,
        session_method=config.energy_residual_sampling, energy_floor=config.minimum_energy_kwh,
        duration_floor=config.minimum_duration_minutes, coverage=config.nominal_interval_coverage,
    )
    base["source_row_id"] = base.source_row_id.fillna(-1).astype(int)
    base = base.merge(_calibrated_late_points(calibration, config),
                      on=["target", "timestamp", "source_row_id"], how="left", validate="one_to_one")
    if base[["raw_prediction", "calibrated_prediction"]].isna().any().any():
        raise ValueError("Late-July point and interval comparison rows differ.")
    issued_late = calibration.operational.loc[calibration.operational.issue_time.ge(cutoff),
                                               ["timestamp", "issue_time", "lead_minutes"]]
    operational = base.loc[base.target.eq(TARGET["demand_calendar"])].merge(issued_late, on="timestamp", validate="one_to_one")
    data = pd.concat([base.assign(scope="phase6_pointwise"), operational.assign(scope="operational_horizon")],
                     ignore_index=True).assign(version=calibration.version)
    alpha = 1 - config.nominal_interval_coverage
    data["interval_score"] = (data.width + 2 / alpha * (data.lower - data.actual).clip(lower=0)
                              + 2 / alpha * (data.actual - data.upper).clip(lower=0))
    intervals, bias = [], []
    summary_keys = [("scope_all", key, group) for key, group in data.groupby(["scope", "target"], sort=False)]
    summary_keys += [(str(int(lead)), ("operational_horizon", TARGET["demand_calendar"]), group)
                     for lead, group in data.loc[data.scope.eq("operational_horizon")].groupby("lead_minutes")]
    for lead, (scope, target), group in summary_keys:
        key = dict(version=calibration.version, scope=scope, target=target, lead_minutes=lead, unit=UNIT[target])
        intervals.append(dict(**key, nominal_coverage=config.nominal_interval_coverage, observations=len(group),
                              covered=int(group.covered.sum()), coverage=group.covered.mean(),
                              coverage_gap=group.covered.mean() - config.nominal_interval_coverage,
                              mean_width=group.width.mean(), median_width=group.width.median(),
                              mean_interval_score=group.interval_score.mean(), mean_pool_clip_share=group.pool_clipped_share.mean()))
        for prediction in ("raw", "calibrated"):
            bias.append(dict(**key, mode=prediction, **regression_metrics(group.actual, group[f"{prediction}_prediction"])))
    return data, intervals, bias
