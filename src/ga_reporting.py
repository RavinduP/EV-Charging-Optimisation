"""Render the six diagnostics for a single fixed-bank optimisation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.ga_policies import GENE_NAMES, INITIAL_CHROMOSOME


def _save(figure, directory: Path, name: str) -> None:
    figure.savefig(directory / name, dpi=155, bbox_inches="tight")
    plt.close(figure)


def write_figures(directory: Path, ga, random, comparison, first, costs, capacity):
    directory.mkdir(parents=True, exist_ok=True)
    blue, green, orange = "#176b87", "#41836f", "#b86135"

    figure, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    for key, label in (("best_fitness", "Best in generation"), ("mean_fitness", "Population mean")):
        ax.plot([row.generation for row in ga.history], [getattr(row, key) for row in ga.history], marker="o", label=label)
    ax.set(title="Genetic Algorithm on the fixed forecast bank", xlabel="Generation", ylabel="Risk-weighted fitness (lower is better)")
    ax.legend(frameon=False)
    _save(figure, directory, "01_generation_fitness.png")

    figure, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    for result, label, color in ((ga, "GA", blue), (random, "Matched random search", orange)):
        ax.step([row.unique_evaluations for row in result.evaluations], [row.best_so_far for row in result.evaluations],
                where="post", label=label, color=color, linewidth=1.5)
    ax.axvline(ga.history[0].unique_evaluations, linestyle=":", color="#697783", label="Shared initial population")
    ax.set(title="Best-so-far fitness at the same evaluation budget", xlabel="Unique chromosomes evaluated",
           ylabel="Best risk-weighted fitness")
    ax.legend(frameon=False)
    _save(figure, directory, "02_matched_search_convergence.png")

    figure, ax = plt.subplots(figsize=(9.7, 4.4), layout="constrained")
    x = np.arange(len(GENE_NAMES))
    ax.bar(x - .18, INITIAL_CHROMOSOME, width=.36, label="Initial balanced weights", color="#b4c3ca")
    ax.bar(x + .18, ga.chromosome, width=.36, label="GA winner", color=blue)
    ax.set_xticks(x, labels=[label.replace("_", "\n", 1).replace("_", " ") for label in GENE_NAMES])
    ax.set(title="Raw six-gene policy weights", ylim=(0, 1.05), ylabel="Gene value")
    ax.legend(frameon=False)
    _save(figure, directory, "03_chromosome_weights.png")

    figure, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    bars = ax.barh(comparison["method"], comparison["fitness"], color=[blue if x == "GA" else "#91adb9" for x in comparison["method"]])
    ax.bar_label(bars, fmt="%.4f", padding=4)
    ax.invert_yaxis()
    ax.margins(x=.14)
    ax.set(title="Identical snapshot and forecast bank for every method", xlabel="Risk-weighted fitness (lower is better)")
    _save(figure, directory, "04_fitness_comparison.png")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained", gridspec_kw={"width_ratios": [3, 1]})
    ga_power = first.loc[first["method"].eq("GA") & first["decision"].eq("power")]
    axes[0].barh(ga_power["vehicle_id"], ga_power["power_kw"], color=blue)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Grid allocation (kW)", title="By vehicle")
    axes[1].bar(["Total"], [ga_power["power_kw"].sum()], color=green)
    axes[1].axhline(capacity, linestyle="--", color=orange, label="Site limit")
    axes[1].set(ylabel="Grid power (kW)", title="Station")
    axes[1].legend(frameon=False)
    figure.suptitle("Decoded GA power after the first admission")
    _save(figure, directory, "05_first_interval_power.png")

    figure, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    methods = comparison["method"].tolist()
    groups = [costs.loc[costs["method"].eq(method), "cost"].to_numpy() for method in methods]
    ax.boxplot(groups, tick_labels=methods)
    for index, group in enumerate(groups, start=1):
        ax.scatter(np.linspace(index - .13, index + .13, len(group)), group, s=11, alpha=.62, color=blue)
    ax.set(title="Distribution across the matched forecast scenarios", ylabel="Single-scenario base cost")
    _save(figure, directory, "06_scenario_costs.png")
