"""Development-only EDA, residual diagnostics and simple demand references."""

import numpy as np
import pandas as pd

from src.ml_evaluation import regression_metrics
from src.preprocessing import COUNT_TARGET, DURATION_TARGET, ENERGY_TARGET, SESSION_CATEGORIES


def distribution(values):
    values = pd.Series(values).dropna()
    quantiles = values.quantile([0, .01, .05, .25, .5, .75, .9, .95, .99, 1])
    names = ("minimum", "p01", "p05", "p25", "median", "p75", "p90", "p95", "p99", "maximum")
    if len(values):
        fence = 1.5 * (quantiles.loc[.75] - quantiles.loc[.25])
        outliers = int((values.lt(quantiles.loc[.25] - fence) | values.gt(quantiles.loc[.75] + fence)).sum())
    else:
        outliers = 0
    return dict(n=len(values), mean=values.mean(), sd=values.std(), skewness=values.skew(),
                iqr_outliers=outliers, **dict(zip(names, quantiles, strict=True)))


def demand_diagnostics(demand):
    counts = demand.set_index("timestamp")[COUNT_TARGET]
    statistics, profile, sizes = [], [], {}
    for resolution in ("15min", "30min", "1h", "1D"):
        aggregate = counts.resample(resolution).sum()
        sizes[resolution] = aggregate
        statistics.append(dict(target=COUNT_TARGET, group="resolution", level=resolution,
                               zero_percentage=100 * aggregate.eq(0).mean(), **distribution(aggregate)))
        for group, key in (("hour", aggregate.index.hour), ("weekday", aggregate.index.day_of_week),
                           ("weekend", aggregate.index.day_of_week >= 5),
                           ("month", aggregate.index.to_period("M").astype(str))):
            if group == "hour" and resolution == "1D":
                continue
            for level, values in aggregate.groupby(key):
                profile.append(dict(resolution=resolution, group=group, level=level, n=len(values),
                                    mean=values.mean(), total=values.sum(), maximum=values.max(),
                                    zero_percentage=100 * values.eq(0).mean()))
    for (day, hour), values in sizes["1h"].groupby([sizes["1h"].index.day_of_week, sizes["1h"].index.hour]):
        profile.append(dict(resolution="1h", group="weekday_hour", level=f"{day}|{hour}", n=len(values),
                            mean=values.mean(), total=values.sum(), maximum=values.max(),
                            zero_percentage=100 * values.eq(0).mean()))
    for step in (1, 2, 4, 8, 12, 24, 48, 96, 192, 288, 384, 480, 576, 672):
        profile.append(dict(resolution="15min", group="autocorrelation", level=step, n=len(counts) - step,
                            mean=counts.autocorr(step)))
    return pd.DataFrame(statistics), pd.DataFrame(profile), sizes


def session_diagnostics(context, minimum_rows):
    statistics, correlations = [], []
    data = context.assign(month_key=context.session_start.dt.strftime("%Y-%m"))
    for group in ("all", *SESSION_CATEGORIES, "hour", "day_of_week", "is_weekend", "time_of_day", "month_key"):
        levels = [("all", data)] if group == "all" else data.groupby(group, dropna=False)
        for level, frame in levels:
            for target in (ENERGY_TARGET, DURATION_TARGET):
                statistics.append(dict(target=target, group=group, level=level, **distribution(frame[target])))
            if len(frame) >= minimum_rows and group in ("all", *SESSION_CATEGORIES, "time_of_day"):
                raw = frame[[ENERGY_TARGET, DURATION_TARGET]]
                logged = np.log1p(raw)
                correlations.append(dict(group=group, level=level, n=len(frame),
                                         pearson=raw.corr().iloc[0, 1], spearman=raw.rank().corr().iloc[0, 1],
                                         log1p_pearson=logged.corr().iloc[0, 1]))
    for target in (ENERGY_TARGET, DURATION_TARGET):
        statistics.append(dict(target=target, group="target_scale", level="log1p", **distribution(np.log1p(data[target]))))
    return pd.DataFrame(statistics), pd.DataFrame(correlations)


def residual_diagnostics(records, high_quantile):
    results, extremes = [], []
    for task, partitions in records.items():
        training = partitions["train"]
        demand = task.startswith("demand_")
        high_source = training.loc[training.actual.gt(0), "actual"] if demand else training["actual"]
        threshold = high_source.quantile(high_quantile)
        for partition, frame in partitions.items():
            subsets = [("all", frame), ("high_training_threshold", frame.loc[frame.actual.ge(threshold)])]
            if demand:
                subsets += [("zero", frame.loc[frame.actual.eq(0)]), ("positive", frame.loc[frame.actual.gt(0)])]
                peak_hours = training.groupby("hour").actual.mean().nlargest(4).index
                subsets.append(("peak_hours_training_top_four", frame.loc[frame.hour.isin(peak_hours)]))
            subsets += [(f"hour={key}", rows) for key, rows in frame.groupby("hour")]
            for subset, part in subsets:
                scores = regression_metrics(part.actual, part.predicted)
                stats = distribution(part.residual)
                row = dict(task=task, partition=partition, subset=subset, high_target_threshold=threshold,
                           **scores, median_absolute_error=part.residual.abs().median(),
                           **{f"residual_{key}": value for key, value in stats.items() if key != "n"})
                if demand and subset == "all":
                    daily = part.groupby(part.time.dt.normalize())[["actual", "predicted"]].sum()
                    row["daily_mae"] = (daily.predicted - daily.actual).abs().mean()
                results.append(row)
            largest = frame.loc[frame.residual.abs().nlargest(5).index]
            for rank, row in enumerate(largest.itertuples(index=False), start=1):
                extremes.append(dict(task=task, partition=partition, rank=rank, date=row.time.date(), hour=row.hour,
                                     actual=row.actual, predicted=row.predicted, residual=row.residual))
    return pd.DataFrame(results), pd.DataFrame(extremes)


def hourly_to_slots(train, validation):
    """Hourly training reference with pooled intrahour shares learned from train."""
    source = train.assign(quarter=train["minute"] // 15, day=train["timestamp"].dt.normalize())
    hourly = source.groupby(["day", "day_of_week", "hour"])[COUNT_TARGET].sum()
    expected = hourly.groupby(level=["day_of_week", "hour"]).mean()
    hours = pd.MultiIndex.from_frame(validation[["day_of_week", "hour"]])
    hourly_point = expected.reindex(hours).fillna(hourly.mean()).to_numpy()
    slot_volume = source.groupby(["hour", "quarter"])[COUNT_TARGET].sum()
    shares = slot_volume.div(slot_volume.groupby(level="hour").transform("sum").replace(0, np.nan)).fillna(.25)
    slots = pd.MultiIndex.from_arrays([validation["hour"], validation["minute"] // 15])
    return hourly_point * shares.reindex(slots).fillna(.25).to_numpy()


def demand_sanity(fold, train, validation, task, high_quantile):
    """Compare low-cost references on identical target rows within each task."""
    actual = validation[COUNT_TARGET]
    predictions = {"training_mean": np.repeat(train[COUNT_TARGET].mean(), len(validation))}
    if task == "demand_lag":
        keys = ["day_of_week", "time_slot"]
        lookup = train.groupby(keys)[COUNT_TARGET].mean()
        predictions["weekday_slot_mean"] = lookup.reindex(pd.MultiIndex.from_frame(validation[keys])).fillna(
            train[COUNT_TARGET].mean()).to_numpy()
        predictions["previous_week_naive"] = validation["count_lag_672"].to_numpy()
    else:
        predictions["weekday_slot_mean"] = validation["profile_weekday_slot_mean"].to_numpy()
        predictions["hourly_weekday_hour_then_pooled_shares"] = hourly_to_slots(train, validation)
    peak = train.groupby("hour")[COUNT_TARGET].mean().nlargest(4).index
    cutoff = train.loc[train[COUNT_TARGET].gt(0), COUNT_TARGET].quantile(high_quantile)
    rows = []
    for method, prediction in predictions.items():
        dates = validation.timestamp.dt.normalize()
        groups = validation.assign(prediction=prediction).groupby(dates)
        daily = groups[[COUNT_TARGET, "prediction"]].sum().loc[groups.size().eq(96)]
        for label, keep in (("all", np.ones(len(actual), dtype=bool)), ("zero", actual.eq(0)), ("positive", actual.gt(0)),
                            ("peak", validation.hour.isin(peak)), ("high", actual.ge(cutoff))):
            scores = regression_metrics(actual.loc[keep], prediction[np.asarray(keep)])
            rows.append(dict(fold=fold, task=task, method=method, subset=label,
                             horizon="1 interval" if task == "demand_lag" else "8 intervals on disjoint blocks",
                             daily_mae=(daily.prediction - daily[COUNT_TARGET]).abs().mean() if label == "all" else np.nan,
                             **scores))
    return rows
