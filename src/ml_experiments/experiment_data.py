"""Verify Phase 11A fold populations and build observable inference context."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml_data import TASKS
from src.preprocessing import COUNT_TARGET, DURATION_TARGET, ENERGY_TARGET, SESSION_CATEGORIES
from src.ml_experiments.feature_engineering import (
    GROUP_FEATURES, PROFILE_KEYS, calendar_features, session_context,
)
from src.ml_experiments.feature_registry import ALL_TASKS, CATEGORIES, check_feature_schema, feature_blocks
from src.ml_experiments.preparation import eligible_sessions, prepare_tables
from src.ml_experiments.temporal_validation import make_folds


PHASE_A = Path("outputs/results/ml_experiments")
FEATURES = Path("data/processed/ml_experiments")


@dataclass
class Study:
    folds: dict
    tables: dict
    demand: pd.DataFrame
    station_context: dict


def develop_rows(root, original, config):
    """Read the development grid and the corresponding eligible session source."""
    boundaries = original["boundaries"]
    cutoff = pd.Timestamp(boundaries["calibration_start"])
    start = pd.Timestamp(boundaries["train_start"])
    grid = pd.date_range(start, cutoff, freq=f"{config['interval_minutes']}min", inclusive="left")
    processed = root / "data/processed"
    demand = pd.read_csv(processed / "demand_forecasting.csv", nrows=len(grid),
                         usecols=["timestamp", COUNT_TARGET], parse_dates=["timestamp"])
    if not pd.DatetimeIndex(demand.timestamp).equals(grid):
        raise ValueError("The demand history must contain the complete October–June grid.")
    fields = ["source_row_id", "session_start", "session_end", *SESSION_CATEGORIES,
              DURATION_TARGET, ENERGY_TARGET, "invalid_delivered_energy"]
    pieces = []
    with pd.read_csv(processed / "cleaned_sessions.csv", usecols=fields, chunksize=2048,
                     parse_dates=["session_start", "session_end"]) as source:
        for chunk in source:
            window = chunk.session_start.ge(start) & chunk.session_start.lt(cutoff)
            pieces.append(chunk.loc[window])
            if chunk.session_start.ge(cutoff).any():
                break
    return demand, pd.concat(pieces, ignore_index=True)


def development_station_context(root, station):
    """Reuse the original hypothetical-station metadata policy without July inputs."""
    fields = ["split", *SESSION_CATEGORIES]
    table = pd.read_csv(root / "data/processed/simulation_calibration_train.csv", usecols=fields)
    if not table["split"].eq("train").all():
        raise ValueError("The station context requires training-only calibration rows.")
    venue, charger = station["station_venue"], station["station_charger_type"]
    operator = table.loc[table.Location.eq(venue) & table.ChargerType.eq(charger), "ChargerCompany"].mode()
    if operator.empty:
        raise ValueError("No original operator context for the configured virtual venue and charger class.")
    return dict(Location=venue, ChargerType=str(charger), ChargerCompany=str(operator.iloc[0]))


def load_study(root, original, data_config, experiment, uncertainty):
    """Independently reconstruct Phase 11A outputs and reject altered fold inputs."""
    demand, sessions = develop_rows(root, original, experiment)
    cohort = data_config["cohort"]
    sessions = sessions.loc[sessions.Location.isin(cohort["locations"]) & sessions.ChargerType.eq(cohort["charger_type"])]
    eligible = eligible_sessions(sessions)
    forecast = data_config["forecast"]
    rebuilt, counts, _ = prepare_tables(demand, eligible, forecast, original, experiment)
    source_counts = pd.read_csv(root / PHASE_A / "data_split_summary.csv")
    counts_by_key = source_counts.loc[source_counts.fold.ne("phase_5")].set_index(["fold", "task", "partition"])
    blocks = feature_blocks(forecast, experiment)
    tables = {}
    for (fold, task), portions in rebuilt.items():
        tables[fold, task] = {}
        time = TASKS[task][2]
        times = [time, "issue_time"] if task.startswith("demand_") else [time]
        for role, rebuilt_rows in portions.items():
            path = root / FEATURES / fold / task / f"{role}.csv.gz"
            categorical = {name: "string" for name in CATEGORIES if name in rebuilt_rows}
            prepared = pd.read_csv(path, dtype=categorical, parse_dates=times)
            check_feature_schema(task, prepared, blocks)
            for name in categorical:
                rebuilt_rows[name] = rebuilt_rows[name].astype("string")
            pd.testing.assert_frame_equal(prepared, rebuilt_rows.reset_index(drop=True), check_dtype=False,
                                          rtol=1e-10, atol=1e-11, check_exact=False)
            if len(prepared) != counts_by_key.loc[(fold, task, role), "eligible_rows"]:
                raise ValueError(f"Saved Phase 11A counts disagree for {task}, {fold}, {role}.")
            tables[fold, task][role] = prepared
    for row in counts.itertuples(index=False):
        saved = counts_by_key.loc[(row.fold, row.task, row.partition), ["late_label_excluded", "history_excluded"]]
        if tuple(saved) != (row.late_label_excluded, row.history_excluded):
            raise ValueError("Saved label or warm-up exclusions differ from Phase 11A reconstruction.")
    folds = {fold.name: fold for fold in make_folds(original["boundaries"], experiment)}
    return Study(folds, tables, demand, development_station_context(root, uncertainty))


def row_signature(task, frame):
    """Bind every score to the same ordered targets and forecast issues."""
    _, target, clock = TASKS[task]
    fields = [clock, target, "issue_time", "lead_minutes"] if task.startswith("demand_") else [clock, target]
    keys = pd.util.hash_pandas_object(frame[fields], index=True).to_numpy(dtype="<u8")
    return sha256(keys.tobytes()).hexdigest()


def demand_context(timestamps, training, fields):
    """Build the A2 serving features with clock data and pre-origin counts only."""
    context = calendar_features(timestamps)
    for name in fields:
        if name in PROFILE_KEYS:
            keys = PROFILE_KEYS[name]
            fitted = training.groupby(keys)[COUNT_TARGET].mean()
            lookup = context[keys[0]] if len(keys) == 1 else pd.MultiIndex.from_frame(context[keys])
            context[name] = fitted.reindex(lookup).fillna(training[COUNT_TARGET].mean()).to_numpy()
    return context.loc[:, list(fields)]


def session_inference_context(raw_context, training, target, fields, minimum_group_rows):
    """Rebuild frozen session features from known metadata without validation labels."""
    context = session_context(raw_context)
    if set(fields).intersection(GROUP_FEATURES):
        keys = ["Location", "time_of_day"]
        observed = training.groupby(keys)[target].agg(["mean", "median", "count"])
        observed["sd"] = training.groupby(keys)[target].std(ddof=0)
        lookup = observed.reindex(pd.MultiIndex.from_frame(context[keys])).set_axis(context.index)
        count = lookup["count"].fillna(0)
        supported = count.ge(minimum_group_rows)
        global_values = {"mean": training[target].mean(), "median": training[target].median(),
                         "sd": training[target].std(ddof=0)}
        for name, fallback in global_values.items():
            context[f"history_group_{name}"] = lookup[name].where(supported, fallback)
        context["history_group_count"] = count
        context["history_global_count"] = len(training)
    return context.loc[:, list(fields)]


def verify_inference(candidate, validation, training, full_history, station, minimum_group_rows):
    """Exercise operational inference inputs and compare to the eligible held-out feature rows."""
    fields = candidate.features
    if candidate.task == "demand_lag":
        return
    if candidate.task == "demand_calendar":
        computed = demand_context(validation.timestamp, full_history, fields)
    else:
        if not fields:
            return
        target = TASKS[candidate.task][1]
        context = validation[["session_start", *SESSION_CATEGORIES]]
        synthetic = pd.DataFrame({"session_start": validation.session_start.iloc[:1], **station})
        sample = session_inference_context(synthetic, training, target, fields, minimum_group_rows)
        if sample.isna().any().any():
            raise ValueError("Original virtual station context cannot produce all session predictors.")
        computed = session_inference_context(context, training, target, fields, minimum_group_rows)
    for field in fields:
        observed = validation[field]
        if field in CATEGORIES:
            equal = computed[field].astype("string").eq(observed.astype("string")).all()
        else:
            equal = np.allclose(computed[field], observed, rtol=1e-9, atol=1e-10)
        if not equal:
            raise ValueError(f"Inference-only construction disagrees on {candidate.candidate_id} feature {field}.")
