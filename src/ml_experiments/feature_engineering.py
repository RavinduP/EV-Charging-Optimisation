"""Generate calendar, observed-history and fold-fitted aggregate features."""

import numpy as np
import pandas as pd

from src.ml_data import historical_count_features
from src.preprocessing import CALENDAR_FEATURES, SESSION_CATEGORIES, add_calendar_features


CALENDAR_EXTRAS = (
    "iso_week", "day_of_month", "time_slot", "time_of_day", "is_morning", "is_afternoon", "is_evening",
    "month_sin", "month_cos", "slot_sin", "slot_cos", "hour_weekday", "hour_weekend", "slot_weekday", "month_hour",
)
SESSION_INTERACTIONS = ("charger_time_of_day", "location_time_of_day")
PROFILE_KEYS = {
    "profile_slot_mean": ["time_slot"],
    "profile_weekday_mean": ["day_of_week"],
    "profile_weekday_hour_mean": ["day_of_week", "hour"],
    "profile_weekday_slot_mean": ["day_of_week", "time_slot"],
}
GROUP_FEATURES = ("history_group_mean", "history_group_median", "history_group_sd",
                  "history_group_count", "history_global_count")
MISSING_CATEGORY = "(missing)"


def calendar_features(time):
    """Deterministic wall-clock features, usable for unseen future timestamps."""
    if time.isna().any() or time.dt.tz is not None:
        raise ValueError("Calendar features require valid local timestamps.")
    features = add_calendar_features(time)
    features["iso_week"] = time.dt.isocalendar().week.astype(int)
    features["day_of_month"] = time.dt.day
    features["time_slot"] = (features["hour"] * 60 + features["minute"]) // 15
    band = pd.cut(features["hour"], bins=[0, 6, 12, 18, 24], right=False,
                  labels=["night", "morning", "afternoon", "evening"]).astype("string")
    features["time_of_day"] = band
    for label in ("morning", "afternoon", "evening"):
        features[f"is_{label}"] = band.eq(label).astype(int)
    for prefix, angle in (("month", 2 * np.pi * (features["month"] - 1) / 12),
                          ("slot", 2 * np.pi * features["time_slot"] / 96)):
        features[f"{prefix}_sin"], features[f"{prefix}_cos"] = np.sin(angle), np.cos(angle)
    for name, left, right in (("hour_weekday", "hour", "day_of_week"), ("hour_weekend", "hour", "is_weekend"),
                              ("slot_weekday", "time_slot", "day_of_week"), ("month_hour", "month", "hour")):
        features[name] = features[left].astype("string") + "|" + features[right].astype("string")
    return features.loc[:, [*CALENDAR_FEATURES, *CALENDAR_EXTRAS]]


def observed_history(time, counts, forecast, windows, span):
    """One-step A1 only. Each source bin ends by the target interval start."""
    interval = pd.Timedelta(minutes=forecast["interval_minutes"])
    values = counts.to_numpy(dtype=float)
    if (not time.index.equals(counts.index) or time.isna().any() or time.dt.tz is not None
            or not time.diff().iloc[1:].eq(interval).all() or not time.eq(time.dt.floor(interval)).all()
            or not np.isfinite(values).all() or (values < 0).any() or not np.equal(values, np.floor(values)).all()):
        raise ValueError("Observed counts require a continuous aligned grid of nonnegative integer counts.")
    history = historical_count_features(counts, forecast)
    earlier = counts.shift(1)
    for width in windows:
        roll = earlier.rolling(width)
        history[f"count_previous_sum_{width}"] = roll.sum()
        history[f"count_previous_sd_{width}"] = roll.std(ddof=0)
        history[f"count_previous_zero_share_{width}"] = earlier.eq(0).where(earlier.notna()).rolling(width).mean()
    history[f"count_ewm_{span}"] = earlier.ewm(span=span, adjust=False, min_periods=span).mean()
    history["count_recent_trend"] = earlier.rolling(4).mean() - earlier.shift(4).rolling(4).mean()
    return history


def session_context(sessions):
    """Keep only observable start-time context. Missing categories are explicit."""
    calendar = calendar_features(sessions["session_start"])
    categories = sessions[list(SESSION_CATEGORIES)].astype("string").fillna(MISSING_CATEGORY)
    features = calendar.join(categories)
    features["charger_time_of_day"] = features["ChargerType"] + "|" + features["time_of_day"]
    features["location_time_of_day"] = features["Location"] + "|" + features["time_of_day"]
    return features


def _past_daily_mean(data, query_day, target, keys):
    daily = data.groupby([*keys, "_observed_day"])[target].agg(["sum", "count"]).reset_index()
    daily = daily.sort_values("_observed_day", kind="stable")
    totals = daily.groupby(keys)[["sum", "count"]].cumsum() if keys else daily[["sum", "count"]].cumsum()
    daily["value"] = totals["sum"].div(totals["count"])
    queries = data.loc[:, keys].assign(_as_of=query_day, _row=np.arange(len(data))).sort_values("_as_of", kind="stable")
    matched = pd.merge_asof(queries, daily[[*keys, "_observed_day", "value"]], left_on="_as_of",
                            right_on="_observed_day", by=keys or None, allow_exact_matches=False)
    return matched.sort_values("_row")["value"].set_axis(data.index)


def demand_profiles(train, validation, target):
    """Use complete days before each training issue and freeze lookups at validation origin."""
    if (train.empty or validation.empty or train["timestamp"].max() >= validation["issue_time"].min()
            or train["issue_time"].gt(train["timestamp"]).any()):
        raise ValueError("Demand profiles require historical training rows and later validation issues.")
    data = train.assign(_observed_day=train["timestamp"].dt.normalize())
    query_day = train["issue_time"].dt.normalize()
    fallback = _past_daily_mean(data, query_day, target, []).fillna(0)
    training, future = pd.DataFrame(index=train.index), pd.DataFrame(index=validation.index)
    for name, keys in PROFILE_KEYS.items():
        training[name] = _past_daily_mean(data, query_day, target, keys).fillna(fallback)
        fitted = data.groupby(keys)[target].mean()
        lookup = validation[keys[0]] if len(keys) == 1 else pd.MultiIndex.from_frame(validation[keys])
        future[name] = fitted.reindex(lookup).fillna(data[target].mean()).to_numpy()
    return training, future


def _completed_statistics(observations, query_times, target):
    earlier = observations.sort_values("session_end", kind="stable")
    values = earlier[target].expanding()
    statistics = earlier[["session_end"]].assign(
        mean=values.mean(), median=values.median(), sd=values.std(ddof=0), count=np.arange(1, len(earlier) + 1),
    )
    queries = pd.DataFrame({"as_of": query_times})
    matched = pd.merge_asof(queries, statistics, left_on="as_of", right_on="session_end", allow_exact_matches=False)
    return matched[["mean", "median", "sd", "count"]].set_axis(query_times.index)


def session_group_statistics(training, query, target, *, cutoff, minimum_group_rows, past_only):
    """Compute prefix statistics for training or freeze them at the fold origin."""
    if (not training["session_end"].lt(cutoff).all()
            or not training["session_end"].gt(training["session_start"]).all()
            or not query["session_start"].is_monotonic_increasing or minimum_group_rows < 1
            or not query["session_start"].lt(cutoff).eq(past_only).all()):
        raise ValueError("Session histories must use eligible outcomes and the correct fold side.")
    as_of = query["session_start"] if past_only else pd.Series(cutoff, index=query.index)
    global_stats = _completed_statistics(training, as_of, target).fillna(0)
    result = global_stats.rename(columns={name: f"history_group_{name}" for name in global_stats})
    result["history_global_count"] = result["history_group_count"]
    result["history_group_count"] = 0.0
    keys = ["Location", "time_of_day"]
    groups = {key: rows for key, rows in training.groupby(keys, sort=False)}
    for key, rows in query.groupby(keys, sort=False):
        observations = groups.get(key)
        if observations is None:
            continue
        statistics = _completed_statistics(observations, as_of.loc[rows.index], target)
        result.loc[rows.index, "history_group_count"] = statistics["count"].fillna(0)
        supported = statistics["count"].ge(minimum_group_rows)
        for name in ("mean", "median", "sd"):
            result.loc[statistics.index[supported], f"history_group_{name}"] = statistics.loc[supported, name]
    return result.loc[:, GROUP_FEATURES]


def transform_target(values, *, inverse=False):
    """Map log1p predictions back to nonnegative original physical units."""
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all() or (not inverse and (array < 0).any()):
        raise ValueError("Target values must be finite and observed targets must be nonnegative.")
    with np.errstate(over="ignore"):
        result = np.expm1(np.maximum(array, 0)) if inverse else np.log1p(array)
    if not np.isfinite(result).all():
        raise ValueError("Inverse target transformation overflowed.")
    return result
