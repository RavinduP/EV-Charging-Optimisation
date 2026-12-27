"""Create the fixed-window forecast and held-out regression diagnostics."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LABELS = {"demand_lag": "A1 historical lag", "demand_calendar": "A2 calendar only",
          "energy": "B delivered energy", "duration": "C elapsed session duration"}
COLORS = {"demand_lag": "#21647b", "demand_calendar": "#d47632", "energy": "#21647b", "duration": "#487453"}


def _save(figure, path: Path) -> None:
    figure.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(figure)


def _compare_candidates(comparison, tasks, metric, path):
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 5), layout="constrained")
    overall = comparison.loc[comparison["subset"].eq("all")]
    for ax, task in zip(axes, tasks, strict=True):
        rows = overall.loc[overall["task"].eq(task)].sort_values(metric, ascending=False)
        colors = [COLORS[task] if selected else "#b7c6ce" for selected in rows["selected"]]
        labels = [item.replace("_", " ") + (" (selected)" if selected else "")
                  for item, selected in zip(rows["model_id"], rows["selected"], strict=True)]
        ax.barh(labels, rows[metric], color=colors)
        units = {"demand_lag": "starts per interval", "demand_calendar": "starts per interval", "energy": "kWh", "duration": "min"}
        ax.set(xlabel=f"June selection {metric.upper()} ({units[task]})", title=LABELS[task])
        ax.grid(axis="x", alpha=0.23)
        ax.set_axisbelow(True)
    _save(figure, path)


def _selected(table):
    return table.loc[table["selected"]]


def write_figures(test, calibration, comparison, config, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    figure, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
    first = pd.Timestamp(config["demand_display_start"])
    stop = first + pd.Timedelta(days=config["demand_display_days"])
    for task in ("demand_lag", "demand_calendar"):
        selected = _selected(test[task])
        window = selected.loc[selected["timestamp"].ge(first) & selected["timestamp"].lt(stop)]
        if task == "demand_lag":
            ax.step(window["timestamp"], window["actual"], where="post", color="#697783", alpha=0.70,
                    linewidth=0.8, label="Observed")
        ax.plot(window["timestamp"], window["predicted"], color=COLORS[task], linewidth=1.0, label=LABELS[task])
    ax.set(title=f"Final test forecast, {first.date()} to {(stop - pd.Timedelta(days=1)).date()}",
           ylabel="Recorded starts per 15 min", xlabel="Recorded wall-clock time")
    ax.legend(ncols=3, frameon=False)
    _save(figure, directory / "01_demand_fixed_test_week.png")

    figure, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
    for task in ("demand_lag", "demand_calendar"):
        selected = _selected(test[task])
        daily = selected.groupby(selected["timestamp"].dt.normalize())[["actual", "predicted"]].sum()
        if task == "demand_lag":
            ax.plot(daily.index, daily["actual"], color="#697783", label="Observed")
        ax.plot(daily.index, daily["predicted"], color=COLORS[task], label=LABELS[task])
    ax.set(title="Daily totals across the final test period", ylabel="Recorded starts per day", xlabel="Recorded date")
    ax.legend(ncols=3, frameon=False)
    _save(figure, directory / "02_demand_daily_test_totals.png")
    _compare_candidates(comparison, ("demand_lag", "demand_calendar"), "rmse", directory / "03_demand_june_comparison.png")

    for task, unit, prefix in (("energy", "kWh", 4), ("duration", "min", 6)):
        data = _selected(test[task])
        figure, ax = plt.subplots(figsize=(6.5, 5.3), layout="constrained")
        high = max(data["actual"].max(), data["predicted"].max())
        ax.scatter(data["actual"], data["predicted"], s=10, alpha=0.33, color=COLORS[task])
        ax.plot([0, high], [0, high], linestyle="--", color="#697783", linewidth=0.85)
        ax.set(title=f"{LABELS[task]} on the final test period", xlabel=f"Observed ({unit})", ylabel=f"Predicted ({unit})")
        _save(figure, directory / f"{prefix:02}_{task}_test_actual_predicted.png")

        figure, ax = plt.subplots(figsize=(7.0, 4.3), layout="constrained")
        ax.hist(data["residual"], bins=35, color=COLORS[task])
        ax.axvline(0, linestyle="--", color="#353f45")
        ax.set(title=f"{LABELS[task]} test residuals", xlabel=f"Observed minus predicted ({unit})", ylabel="Sessions")
        _save(figure, directory / f"{prefix + 1:02}_{task}_test_residuals.png")

    _compare_candidates(comparison, ("energy", "duration"), "mae", directory / "08_session_june_comparison.png")
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, task in zip(axes.flat, LABELS, strict=True):
        values = calibration[task]["residual"]
        unit = {"energy": "kWh", "duration": "min"}.get(task, "starts per interval")
        ax.hist(values, bins=np.linspace(values.min(), values.max(), 32) if values.min() < values.max() else 1,
                color=COLORS[task])
        ax.axvline(0, linestyle="--", color="#353f45")
        ax.set(title=LABELS[task], xlabel=f"Observed minus predicted ({unit})", ylabel="Observations")
    figure.suptitle("July calibration residuals from the frozen models")
    _save(figure, directory / "09_july_calibration_residuals.png")
