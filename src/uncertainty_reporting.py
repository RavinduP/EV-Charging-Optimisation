"""Plot scenario trajectories, empirical bands and historical diagnostics."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from src.forecast_scenarios import ForecastMode


def _save(figure, path: Path) -> None:
    figure.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(figure)


def _clock_axis(ax) -> None:
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlabel("Synthetic wall-clock arrival boundary")
    ax.grid(axis="y", alpha=0.22)


def write_figures(profiles: pd.DataFrame, requests: pd.DataFrame, bands: pd.DataFrame, coverage: pd.DataFrame,
                  pairs: pd.DataFrame, issue: pd.Timestamp, nominal: float, nominal_coverage: float,
                  diagnostic_cutoff: pd.Timestamp, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    example = profiles.loc[profiles["issue_time"].eq(issue) & profiles["nominal_daily_arrivals"].eq(nominal)]
    raw = example.loc[example["mode"].eq(ForecastMode.RAW_POINT)]
    calibrated = example.loc[example["mode"].eq(ForecastMode.CALIBRATED_POINT)]
    uncertain = example.loc[example["mode"].eq(ForecastMode.UNCERTAINTY_AWARE)]
    label = f"{issue:%H:%M} issue, {nominal:g} nominal arrivals/day"

    figure, ax = plt.subplots(figsize=(8.6, 4.0), layout="constrained")
    ax.plot(raw["arrival_time"], raw["point_pooled_count"], marker="o", color="#176783")
    ax.set(title=f"Frozen calendar-only A2 forecast\n{label}", ylabel="Expected pooled session starts per interval", ylim=(0, None))
    _clock_axis(ax)
    _save(figure, directory / "01_calendar_point.png")

    figure, ax = plt.subplots(figsize=(8.6, 4.0), layout="constrained")
    ax.plot(raw["arrival_time"], raw["virtual_expected_count"], marker="o", label="Raw A2 × scale", color="#176783")
    ax.plot(calibrated["arrival_time"], calibrated["virtual_expected_count"], marker="o", label="Calibrated A2 × scale", color="#d27a35")
    ax.set(title=f"Pooled forecasts mapped to a virtual station\n{label}", ylabel="Expected synthetic arrivals per interval", ylim=(0, None))
    _clock_axis(ax)
    ax.legend(frameon=False)
    _save(figure, directory / "02_raw_calibrated_demand.png")

    figure, ax = plt.subplots(figsize=(8.6, 4.0), layout="constrained")
    for _, trajectory in uncertain.groupby("scenario_id", sort=False):
        ax.plot(trajectory["arrival_time"], trajectory["arrivals"], color="#176783", alpha=0.30, marker=".", linewidth=0.9)
    ax.set(title=f"Synthetic arrival trajectories\n{label}", ylabel="Generated arrivals per interval", ylim=(0, None))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _clock_axis(ax)
    _save(figure, directory / "03_demand_trajectories.png")

    figure, ax = plt.subplots(figsize=(8.6, 4.0), layout="constrained")
    interval = bands.loc[bands["issue_time"].eq(issue) & bands["nominal_daily_arrivals"].eq(nominal)]
    ax.fill_between(interval["arrival_time"], interval["lower"], interval["upper"], step="mid", alpha=0.23,
                    color="#176783", label=f"Nominal {nominal_coverage:.0%} bank quantile band")
    ax.plot(interval["arrival_time"], interval["mean_arrivals"], marker="o", color="#176783", label="Scenario mean")
    ax.plot(calibrated["arrival_time"], calibrated["virtual_expected_count"], linestyle="--", color="#d27a35",
            label="Calibrated expectation before rounding")
    ax.set(title=f"Empirical interval-by-interval scenario band\n{label}", ylabel="Synthetic arrivals per interval", ylim=(0, None))
    _clock_axis(ax)
    ax.legend(frameon=False)
    _save(figure, directory / "04_scenario_interval.png")

    figure, ax = plt.subplots(figsize=(6.9, 5), layout="constrained")
    correlation = pairs["residual_energy"].corr(pairs["residual_duration"])
    ax.scatter(pairs["residual_energy"], pairs["residual_duration"], s=13, alpha=0.38, color="#286a80")
    ax.axhline(0, color="#7d888e", linewidth=0.8)
    ax.axvline(0, color="#7d888e", linewidth=0.8)
    ax.set(title=f"July matched session errors (Pearson r = {correlation:.3f})",
           xlabel="Delivered-energy residual (kWh)", ylabel="Elapsed-duration residual (min)")
    _save(figure, directory / "05_paired_residuals.png")

    samples = requests.loc[requests["mode"].eq(ForecastMode.UNCERTAINTY_AWARE)]
    for column, xlabel, filename in (
        ("requested_energy_kwh", "Synthetic requested-energy proxy (kWh)", "06_synthetic_request_energy.png"),
        ("duration_proxy_minutes", "Elapsed-duration proxy (min)", "07_synthetic_duration_proxy.png"),
    ):
        figure, ax = plt.subplots(figsize=(7.8, 4.2), layout="constrained")
        ax.hist(samples[column], bins=32, color="#28716a")
        ax.set(title="Generated vehicles across the uncertainty-aware demonstration banks",
               xlabel=xlabel, ylabel="Synthetic vehicles")
        _save(figure, directory / filename)

    figure, ax = plt.subplots(figsize=(7.7, 4.3), layout="constrained")
    ax.bar(["Pooled starts", "Delivered energy", "Elapsed duration"], 100 * coverage["coverage"], color="#28716a")
    ax.axhline(100 * nominal_coverage, color="#b35339", linestyle="--", label=f"Nominal {nominal_coverage:.0%}")
    ax.set(title=f"Empirical interval coverage on historical July {diagnostic_cutoff.day}–31 observations",
           ylabel="Observed coverage (%)", ylim=(0, 105))
    ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=-14, color="white")
    ax.legend(frameon=False, loc="lower right", labelcolor="#252d31")
    _save(figure, directory / "08_july_heldout_coverage.png")
