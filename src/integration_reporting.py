"""Plot realised development outcomes and the decision-context budget benchmark."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.ga_policies import GENE_NAMES


PALETTE = {"B": "#49657a", "G": "#297d77", "G5": "#b35824", "R": "#795fac"}
LEVELS = ("low", "normal", "high", "stress")


def _short(frame):
    return frame.assign(method=frame["method"].str.split("_").str[0])


def _save(figure, destination, name):
    figure.savefig(destination / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _outcome_plots(runs, destination):
    plots = (
        ("01_satisfaction", "fully_satisfied_percentage", "Customer satisfaction", "Fully satisfied (%)"),
        ("02_mean_wait", "average_wait_all_minutes", "Mean waiting time", "Mean wait (minutes)"),
        ("03_p95_wait", "p95_wait_all_minutes", "95th-percentile waiting time", "P95 wait (minutes)"),
        ("04_unmet_energy", "total_unmet_energy_kwh", "Unmet requested energy", "Unmet energy (kWh)"),
        ("05_realised_cost", "realized_service_cost", "Realised composite service cost", "Weighted cost"),
    )
    for name, metric, title, label in plots:
        levels = [level for level in LEVELS if level in runs["scenario"].unique()]
        rows = (len(levels) + 1) // 2
        figure, axes = plt.subplots(rows, 2, figsize=(12, 3.3 * rows), sharey=True, squeeze=False, layout="constrained")
        for level, ax in zip(levels, axes.flat):
            data = runs[runs["scenario"].eq(level)]
            colors = [PALETTE[method] if method in PALETTE else PALETTE[method[0]] for method in data["method"]]
            ax.bar(data["method"], data[metric], color=colors, width=0.75)
            ax.set(title=f"{level.title()} demand", ylabel=label, xlabel="Method")
            if data[metric].nunique() == 1 and metric != "fully_satisfied_percentage":
                ax.text(0.5, 0.88, f"All methods {data[metric].iloc[0]:.4g}",
                        transform=ax.transAxes, ha="center", va="center", color="#363f47")
        for ax in list(axes.flat)[len(levels):]:
            ax.set_visible(False)
        if metric == "fully_satisfied_percentage":
            axes.flat[0].set_ylim(0, 105)
        figure.suptitle(f"{title} | development seed {runs['seed'].iloc[0]}")
        methods = set(runs["method"])
        legend = (("B", "Conventional baseline", any(method.startswith("B") for method in methods)),
                  ("G", "GA ablation", any(method.startswith("G") and method != "G5" for method in methods)),
                  ("G5", "Proposed GA", "G5" in methods), ("R", "Random search", "R5" in methods))
        handles = [Patch(color=PALETTE[key], label=caption) for key, caption, present in legend if present]
        figure.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)
        _save(figure, destination, name)


def _stress_plots(trace, destination, capacity):
    groups = (("Conventional baselines", ("B1", "B2", "B5")),
              ("Integrated controllers", ("G0", "G3", "G4", "G5", "R5")))
    line_styles = ("-", "--", "-.", ":", "--")
    colors = ("#365b7b", "#7560a7", "#218779", "#b35824", "#6a516d")
    start = pd.to_datetime(trace["interval_start"]).min()
    elapsed = (pd.to_datetime(trace["interval_start"]) - start).dt.total_seconds() / 3600
    for name, metric, title, unit in (
        ("06_stress_power", "allocated_power_kw", "Station charging power", "Allocated grid power (kW)"),
        ("07_stress_queue", "waiting_vehicle_count", "Waiting queue", "Vehicles waiting after admissions"),
    ):
        figure, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, sharey=True, layout="constrained")
        for ax, (label, methods) in zip(axes, groups, strict=True):
            for index, method in enumerate(methods):
                selected = trace["method"].eq(method)
                if selected.any():
                    ax.step(elapsed[selected], trace.loc[selected, metric], where="post", label=method,
                            color=colors[index], linestyle=line_styles[index], linewidth=1.6)
            if metric == "allocated_power_kw":
                ax.axhline(capacity, color="#707070", linewidth=0.9, label=f"{capacity:g} kW capacity")
            ax.set(title=label, ylabel=unit)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="upper right", ncol=4)
        axes[-1].set_xlabel("Hours since start of the arrival day")
        figure.suptitle(f"{title} | matched stress-demand day")
        _save(figure, destination, name)


def _trigger_and_runtime(runs, destination):
    levels = [level for level in LEVELS if level in runs["scenario"].unique()]
    for name, series, title, units in (
        ("08_optimisation_triggers", ("queue_triggers", "power_triggers", "optimizations_skipped"),
         "Optimisation trigger frequency", "Decision boundaries"),
        ("09_optimiser_runtime", ("mean_optimizer_seconds", "max_optimizer_seconds"),
         "Per-search optimiser runtime", "Wall time per search (seconds)"),
    ):
        figure, axes = plt.subplots(1, len(levels), figsize=(3.7 * len(levels), 4.4), sharey=True,
                                    squeeze=False, layout="constrained")
        labels = {"queue_triggers": "Queue competition", "power_triggers": "Power competition",
                  "optimizations_skipped": "Skipped", "mean_optimizer_seconds": "Mean", "max_optimizer_seconds": "Maximum"}
        for ax, level in zip(axes.flat, levels, strict=True):
            day = runs[runs["scenario"].eq(level)]
            x = np.arange(len(day))
            bottom = np.zeros(len(day))
            for index, item in enumerate(series):
                if len(series) == 3:
                    ax.bar(x, day[item], bottom=bottom, color=("#b35824", "#297d77", "#c9d6df")[index], label=labels[item])
                    bottom += day[item].to_numpy()
                else:
                    ax.bar(x + (index - 0.5) * 0.38, day[item], width=0.38,
                           color=("#297d77", "#b35824")[index], label=labels[item])
            ax.set(title=level.title(), xticks=x, xticklabels=day["method"], xlabel="Method")
        axes.flat[0].set_ylabel(units)
        axes.flat[-1].legend()
        figure.suptitle(title)
        _save(figure, destination, name)


def _gene_plot(decisions, destination):
    choices = decisions[decisions["triggered"]]
    if choices.empty:
        return
    preferred = choices[choices["scenario"].eq("stress") & choices["method"].eq("G5")]
    if preferred.empty:
        first = choices.iloc[0]
        preferred = choices[choices["scenario"].eq(first["scenario"]) & choices["method"].eq(first["method"])]
    times = pd.to_datetime(preferred["issue_time"])
    x = ((times - times.min().normalize()).dt.total_seconds() / 3600).to_numpy()
    weights = preferred[[f"gene_{i}" for i in range(1, 7)]].to_numpy()
    figure, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, sharey=True, layout="constrained")
    for group, ax in enumerate(axes):
        for index in range(3 * group, 3 * group + 3):
            ax.plot(x, weights[:, index], linestyle="", marker="o", markersize=4, label=GENE_NAMES[index].replace("_", " "))
        ax.set(ylim=(-0.04, 1.04), ylabel="Gene weight (0 to 1)")
        ax.legend(ncol=3, loc="lower right")
    axes[-1].set_xlabel("Hours since start of the arrival day")
    figure.suptitle(f"Selected policy weights | {preferred['method'].iloc[0]} on {preferred['scenario'].iloc[0]} demand")
    _save(figure, destination, "10_selected_weights")


def _budget_plot(path, destination):
    benchmark = pd.read_csv(path)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for (label, data), color in zip(benchmark.groupby("context", sort=False), ("#297d77", "#b35824"), strict=True):
        for ax, x, metric in ((axes[0], "runtime_seconds", "reference_fitness"),
                              (axes[1], "rollouts", "reference_fitness")):
            ax.plot(data[x], data[metric], marker="o", color=color, label=label.title())
            for row in data.to_dict("records"):
                offset = (4, -3 if label == "morning" else 7)
                ax.annotate(f"{row['budget']} ({row['search_scenarios']})", (row[x], row[metric]),
                            xytext=offset, textcoords="offset points", fontsize=8)
    for ax, label in zip(axes, ("Search wall time (seconds)", "Scenario rollouts"), strict=True):
        ax.set(xscale="log", xlabel=label, ylabel="Cost on the common 20-scenario bank")
        ax.margins(x=0.19, y=0.23)
    axes[0].legend(loc="lower left")
    figure.suptitle("Search budget trade-off | labels show forecast scenarios used")
    _save(figure, destination, "11_budget_tradeoff")


def export_figures(tables: dict[str, pd.DataFrame], destination: Path, benchmark: Path, station_capacity_kw: float = 50):
    destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 10, "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.27,
                         "axes.spines.top": False, "axes.spines.right": False}):
        runs = _short(tables["integrated_run_metrics"])
        _outcome_plots(runs, destination)
        if "stress_intervals" in tables:
            _stress_plots(_short(tables["stress_intervals"]), destination, station_capacity_kw)
        decisions = tables["decision_log"]
        if not decisions.empty:
            _trigger_and_runtime(runs[runs["method"].str.startswith(("G", "R"))], destination)
            _gene_plot(_short(decisions), destination)
        if benchmark.exists():
            _budget_plot(benchmark, destination)
