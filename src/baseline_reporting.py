"""Generate plots from matched baseline experiments and a fixed stress trace."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baselines import BASELINES


BASELINE_IDS = [baseline.baseline_id for baseline in BASELINES]
SHORT_IDS = [baseline_id.split("_", 1)[0] for baseline_id in BASELINE_IDS]
COLORS = ["#24698a", "#2c8267", "#8f59a3", "#d57432", "#bf5465", "#717c27"]


def _save(figure, path: Path) -> None:
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _bar_comparison(summary: pd.DataFrame, metric: str, ylabel: str, path: Path) -> None:
    data = summary.loc[summary["metric"].eq(metric)].set_index(["scenario", "baseline_id"])
    scenarios = data.index.get_level_values("scenario").unique()
    positions = np.arange(len(scenarios))
    width = 0.13
    figure, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    for index, (baseline, label, color) in enumerate(zip(BASELINE_IDS, SHORT_IDS, COLORS, strict=True)):
        values = data.xs(baseline, level="baseline_id").reindex(scenarios)
        ax.bar(positions + (index - 2.5) * width, values["mean"], width, label=label,
               color=color, yerr=values["std"].fillna(0), capsize=2, error_kw={"elinewidth": 0.9})
    ax.set_xticks(positions, labels=[scenario.title() for scenario in scenarios])
    ax.set(xlabel="Demand scenario", ylabel=ylabel)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False, title="Baseline")
    figure.text(0.03, 0.01, "Error bars show one sample standard deviation across pilot seeds.", fontsize=8)
    _save(figure, path)


def _seed_variability(runs: pd.DataFrame, metric: str, ylabel: str, path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, (scenario, group) in zip(axes.flat, runs.groupby("scenario", sort=False)):
        arrays = [group.loc[group["baseline_id"].eq(baseline), metric].to_numpy() for baseline in BASELINE_IDS]
        boxes = ax.boxplot(arrays, patch_artist=True, widths=0.62, medianprops={"color": "#172431"})
        for box, color in zip(boxes["boxes"], COLORS, strict=True):
            box.set_facecolor(color)
            box.set_alpha(0.65)
        ax.set_xticks(range(1, 7), labels=SHORT_IDS)
        ax.set(title=scenario.title(), ylabel=ylabel, xlabel="Baseline")
        ax.grid(axis="y", alpha=0.22)
    for ax in list(axes.flat)[runs["scenario"].nunique():]:
        ax.set_visible(False)
    _save(figure, path)


def _trade_off(runs: pd.DataFrame, path: Path) -> None:
    metrics = ["average_wait_all_minutes", "total_unmet_energy_kwh"]
    means = runs.groupby(["scenario", "baseline_id"], sort=False, as_index=False)[metrics].mean()
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, (scenario, group) in zip(axes.flat, means.groupby("scenario", sort=False)):
        coordinates = group[metrics].round(6)
        vertical_span = coordinates[metrics[1]].max() - coordinates[metrics[1]].min()
        for _, matching in group.assign(x=coordinates[metrics[0]], y=coordinates[metrics[1]]).groupby(["x", "y"], sort=False):
            row = matching.iloc[0]
            names = matching["baseline_id"].str.split("_", n=1).str[0].tolist()
            color = COLORS[SHORT_IDS.index(names[0])] if len(names) == 1 else "#4e5961"
            nearby_above = (coordinates[metrics[0]].eq(row["x"]) & coordinates[metrics[1]].gt(row["y"])
                            & coordinates[metrics[1]].lt(row["y"] + vertical_span * 0.12)).any()
            ax.scatter(row[metrics[0]], row[metrics[1]], color=color, s=42, clip_on=False)
            ax.annotate("/".join(names), (row[metrics[0]], row[metrics[1]]), xytext=(5, -11 if nearby_above else 6),
                        textcoords="offset points", fontsize=8)
        ax.margins(0.20, 0.24)
        ax.set_xlim(left=max(0, ax.get_xlim()[0]), right=max(0.25, ax.get_xlim()[1]))
        ax.set_ylim(bottom=max(0, ax.get_ylim()[0]), top=max(0.25, ax.get_ylim()[1]))
        ax.set(title=scenario.title(), xlabel="Mean wait, all arrivals (min)", ylabel="Mean unmet energy (kWh)")
        ax.grid(alpha=0.20)
    for ax in list(axes.flat)[runs["scenario"].nunique():]:
        ax.set_visible(False)
    _save(figure, path)


def write_pilot_figures(runs: pd.DataFrame, summary: pd.DataFrame, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _bar_comparison(summary, "average_wait_all_minutes", "Mean wait, all arrivals (min)", directory / "01_mean_wait.png")
    _bar_comparison(summary, "fully_satisfied_percentage", "Fully satisfied arrivals (%)", directory / "02_satisfaction.png")
    _bar_comparison(summary, "total_unmet_energy_kwh", "Mean unmet energy (kWh)", directory / "03_mean_unmet_energy.png")
    _seed_variability(runs, "average_wait_all_minutes", "Run mean wait (min)", directory / "04_wait_variability.png")
    _seed_variability(runs, "total_unmet_energy_kwh", "Run unmet energy (kWh)", directory / "05_unmet_energy_variability.png")
    _trade_off(runs, directory / "06_wait_energy_tradeoff.png")


def write_stress_trajectory(intervals: pd.DataFrame, capacity_kw: float, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 3, figsize=(12, 5.8), sharex=True, sharey="row")
    figure.subplots_adjust(left=0.09, right=0.98, bottom=0.13, top=0.83, hspace=0.12, wspace=0.09)
    for index, baseline in enumerate(BASELINE_IDS):
        rows = intervals.loc[intervals["baseline_id"].eq(baseline)]
        start = rows["interval_start"].iloc[0]
        edges = (pd.concat([rows["interval_start"], rows["interval_end"].iloc[-1:]]) - start).dt.total_seconds() / 3600
        column = index % 3
        label, color, style = ("Equal share", COLORS[0], "-") if index < 3 else ("Deadline-aware", COLORS[3], "--")
        axes[0, column].stairs(rows["allocated_power_kw"], edges, baseline=None, label=label, color=color, linestyle=style)
        axes[1, column].stairs(rows["waiting_vehicle_count"], edges, baseline=None, color=color, linestyle=style)
    for column, name in enumerate(("FCFS (B1, B4)", "EDF (B2, B5)", "LSTF (B3, B6)")):
        axes[0, column].axhline(capacity_kw, color="#3d454b", linestyle=":", label="Station limit")
        axes[0, column].set_title(name)
    axes[0, 0].set_ylabel("Station power (kW)")
    axes[1, 0].set_ylabel("Waiting vehicles after admissions")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.suptitle("Matched stress scenario, seed 42", y=0.99)
    figure.supxlabel("Hours since simulation start", y=0.025)
    figure.legend(handles, labels, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.945))
    for ax in axes.flat:
        ax.grid(alpha=0.20)
    _save(figure, directory / "07_stress_seed42_trajectories.png")
