"""Create report-ready Phase 9 plots from the validated seed-level tables."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


LEVELS = ("low", "normal", "high", "stress")
METHODS = tuple([f"B{i}" for i in range(1, 7)] + [f"G{i}" for i in range(6)])
METHOD_COLORS = dict(zip(METHODS, (
    "#244965", "#506f91", "#786b92", "#9a6273", "#50726e", "#557aab",
    "#116c6a", "#258c76", "#427a53", "#586c3b", "#795092", "#b64f1d",
), strict=True))
LEVEL_COLORS = dict(zip(LEVELS, ("#62748a", "#489686", "#686399", "#b64f1d"), strict=True))


def _short(frame):
    return frame.assign(method=frame["method"].str.split("_").str[0])


def _save(figure, directory, name):
    for extension in ("png", "svg"):
        figure.savefig(directory / f"{name}.{extension}", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _method_color(method):
    return "#316a83" if method.startswith("B") else "#277b67" if method != "G5" else "#b64f1d"


def _mean_panels(summary, metric, title, xlabel, destination, file):
    data = summary[summary["metric"].eq(metric)]
    figure, axes = plt.subplots(2, 2, figsize=(10.4, 8.5), layout="constrained", sharex=True, sharey=True)
    for ax, level in zip(axes.flat, LEVELS, strict=True):
        group = data[data["scenario"].eq(level)].set_index("method").loc[list(METHODS)]
        positions = np.arange(len(group))
        ax.hlines(positions, group["ci_low"], group["ci_high"], color="#64727d", linewidth=1.5)
        ax.scatter(group["mean"], positions, c=[_method_color(method) for method in group.index], s=28, zorder=3)
        ax.set(title=level.title(), yticks=positions, yticklabels=group.index, ylim=(len(group) - 0.5, -0.5))
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    sample_count = data["n_runs"].iloc[0]
    figure.suptitle(f"{title}\nMean and 95% seed bootstrap interval · {sample_count} days per method and demand level")
    _save(figure, destination, file)


def _paired_plot(paired, destination):
    chosen = paired[paired["question"].eq("RQ7") & paired["metric"].eq("realized_service_cost")]
    figure, axes = plt.subplots(2, 2, figsize=(10.0, 6.8), layout="constrained", sharex=True, sharey=True)
    for ax, level in zip(axes.flat, LEVELS, strict=True):
        group = chosen[chosen["scenario"].eq(level)].set_index("reference").loc[list(METHODS[:6])]
        positions = np.arange(len(group))
        ax.axvline(0, color="#5a6570", linewidth=0.8)
        ax.hlines(positions, group["ci_low"], group["ci_high"], color="#64727d", linewidth=1.5)
        ax.scatter(group["mean_difference"], positions, c=["#b64f1d" if flag else "#277b67" for flag in group["is_primary"]],
                   s=30, zorder=3)
        ax.set(title=level.title(), yticks=positions, yticklabels=group.index, ylim=(len(group) - 0.5, -0.5))
    for ax in axes[-1]:
        ax.set_xlabel("G5 minus baseline composite cost (negative favours G5)")
    figure.suptitle("Proposed method versus conventional policies\n95% paired bootstrap intervals · orange marks the primary comparison")
    _save(figure, destination, "06_paired_improvement")


def _boxplot(runs, destination):
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharey=True)
    for ax, level in zip(axes.flat, LEVELS, strict=True):
        group = runs[runs["scenario"].eq(level)]
        values = [group.loc[group["method"].eq(method), "realized_service_cost"].to_numpy() for method in METHODS]
        boxes = ax.boxplot(values, tick_labels=METHODS, whis=1.5, patch_artist=True,
                           medianprops={"color": "#151c25", "linewidth": 1.3},
                           flierprops={"marker": "o", "markersize": 3, "markeredgecolor": "#657381"})
        for method, patch in zip(METHODS, boxes["boxes"], strict=True):
            patch.set_facecolor(_method_color(method))
            patch.set_alpha(0.55)
        ax.set(title=level.title(), ylabel="Realised composite service cost")
    sample_count = runs.groupby(["scenario", "method"]).size().iloc[0]
    figure.suptitle(f"Cross-seed variation in realised cost\nBoxes show the interquartile range from {sample_count} seed draws per level")
    _save(figure, destination, "07_cross_seed_cost")


def _ablations(paired, destination):
    data = paired[(paired["question"].isin(("RQ2", "RQ3", "RQ4", "RQ5", "RQ6")))
                  & paired["metric"].eq("realized_service_cost")]
    labels = ("G2 − G0  |  ML forecast", "G2 − G1  |  ML vs statistical",
              "G3 − G2  |  Calibration", "G4 − G3  |  Stochastic scenarios", "G5 − G4  |  Tail risk")
    positions = np.arange(len(labels))
    figure, ax = plt.subplots(figsize=(9.5, 4.9), layout="constrained")
    ax.axvline(0, color="#596771", linewidth=0.8)
    for index, level in enumerate(LEVELS):
        group = data[data["scenario"].eq(level)].sort_values("question")
        y = positions + (index - 1.5) * 0.16
        color = LEVEL_COLORS[level]
        ax.hlines(y, group["ci_low"], group["ci_high"], color=color, linewidth=1.3)
        ax.scatter(group["mean_difference"], y, color=color, s=20, label=level.title(), zorder=3)
    ax.set(yticks=positions, yticklabels=labels, ylim=(len(labels) - 0.5, -0.5),
           xlabel="Mean paired difference in realised cost (negative favours the first method)")
    ax.legend(loc="upper right", ncols=2)
    figure.suptitle("Forecasting and uncertainty ablations\n95% seed bootstrap intervals by demand level")
    _save(figure, destination, "08_forecast_ablations")


def _tradeoff(runs, destination, file, x, y, xlabel, ylabel, title, *, log=False):
    stress = runs[runs["scenario"].eq("stress")]
    figure, ax = plt.subplots(figsize=(8.0, 5.2), layout="constrained")
    handles = []
    for method, group in stress.groupby("method", sort=False):
        color = METHOD_COLORS[method]
        if log:
            group = group[group[x].gt(0)]
        ax.scatter(group[x], group[y], color=color, alpha=0.17, s=13)
        marker = "*" if method == "G5" else "s" if method.startswith("B") else "o"
        ax.scatter(group[x].mean(), group[y].mean(), color=color, marker=marker, s=170 if method == "G5" else 53,
                   edgecolors="white", linewidths=0.6, zorder=3)
        handles.append(Line2D([], [], color=color, marker=marker, linestyle="", label=method, markersize=6))
    if log:
        ax.set_xscale("log")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    figure.legend(handles=handles, loc="outside lower center", ncols=6, frameon=False)
    figure.suptitle(f"{title}\nStress demand · faded points show individual seed outcomes")
    _save(figure, destination, file)


def _trace_plots(trace, capacity, destination):
    timestamps = pd.to_datetime(trace["interval_start"])
    start = timestamps.min()
    elapsed = (timestamps - start).dt.total_seconds() / 3600
    groups = (("Conventional baselines", ("B1", "B2", "B5")),
              ("Rolling GA controllers", ("G0", "G3", "G4", "G5")))
    styles = ("-", "--", "-.", ":")
    for file, metric, units, title in (
        ("11_stress_power", "allocated_power_kw", "Allocated grid power (kW)", "Station power"),
        ("12_stress_queue", "waiting_vehicle_count", "Vehicles waiting after admissions", "Queue length"),
    ):
        figure, axes = plt.subplots(2, 1, figsize=(10.0, 6.2), sharex=True, sharey=True, layout="constrained")
        for ax, (group, methods) in zip(axes, groups, strict=True):
            for method, style in zip(methods, styles):
                mask = trace["method"].eq(method)
                if not mask.any():
                    continue
                values = trace.loc[mask, metric].to_numpy()
                end = (pd.to_datetime(trace.loc[mask, "interval_end"]).max() - start).total_seconds() / 3600
                ax.step(np.r_[elapsed[mask], end], np.r_[values, values[-1]], where="post",
                        label=method, color=METHOD_COLORS[method], linestyle=style, linewidth=1.65)
            ax.axvline(24, color="#65727d", linewidth=0.9, linestyle="--", label="Arrival cutoff")
            if metric == "allocated_power_kw":
                ax.axhline(capacity, color="#586571", linewidth=0.9, label=f"{capacity:g} kW cap")
            ax.set(title=group, ylabel=units)
            ax.legend(loc="upper right", ncols=3, fontsize=8)
        axes[-1].set_xlabel("Hours since start of the arrival day")
        figure.suptitle(f"{title} | representative stress case, seed {trace['seed'].iloc[0]}")
        _save(figure, destination, file)


def export_figures(runs, summary, comparisons, trace, capacity, destination):
    destination.mkdir(parents=True, exist_ok=True)
    runs, summary, trace = map(_short, (runs, summary, trace))
    with plt.rc_context({"font.size": 9, "axes.grid": True, "grid.alpha": 0.20, "axes.axisbelow": True,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"}):
        for file, metric, title, units in (
            ("01_satisfaction", "fully_satisfied_percentage", "Customer satisfaction", "Fully satisfied (%)"),
            ("02_mean_wait", "average_wait_all_minutes", "Mean waiting time", "Minutes"),
            ("03_p95_wait", "p95_wait_all_minutes", "95th-percentile waiting time", "Minutes"),
            ("04_unmet_energy", "total_unmet_energy_kwh", "Unmet requested energy", "Unmet energy (kWh)"),
            ("05_realised_cost", "realized_service_cost", "Realised composite service cost", "Weighted cost"),
        ):
            _mean_panels(summary, metric, title, units, destination, file)
        _paired_plot(comparisons, destination)
        _boxplot(runs, destination)
        _ablations(comparisons, destination)
        _tradeoff(runs, destination, "09_wait_vs_satisfaction", "average_wait_all_minutes", "fully_satisfied_percentage",
                  "Mean waiting time (minutes)", "Fully satisfied (%)", "Waiting and charging satisfaction")
        _tradeoff(runs, destination, "10_runtime_vs_cost", "total_simulation_seconds", "realized_service_cost",
                  "Simulation wall time (seconds, log scale)", "Realised composite service cost",
                  "Computation and service cost", log=True)
        _trace_plots(trace, capacity, destination)


def _table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def _estimate(row, digits=6):
    return f"{row['mean_difference']:+.{digits}f} [{row['ci_low']:+.{digits}f}, {row['ci_high']:+.{digits}f}]"


def _direction(row):
    if row["ci_high"] < 0:
        return "The paired interval lies below zero, favouring the first method for this endpoint."
    if row["ci_low"] > 0:
        return "The paired interval lies above zero, favouring the reference for this endpoint."
    return "The paired interval includes zero, leaving the direction of the average effect uncertain."


def _random_section(random):
    if random["completed"] < random["expected"]:
        return (f"The separate random-search comparison is incomplete with {random['completed']} of "
                f"{random['expected']} stress days complete. The primary 960-run evaluation excludes R5.")
    pair = random["comparisons"].set_index("metric")
    cost = pair.loc["realized_service_cost"]
    satisfaction = pair.loc["fully_satisfied_percentage"]
    return (
        f"Across 20 stress days, R5 averaged {cost['candidate_mean']:.6f} realised cost and G5 averaged "
        f"{cost['reference_mean']:.6f}. R5 minus G5 was {_estimate(cost)} with a 95% paired interval. "
        f"{_direction(cost)} "
        f"R5's mean satisfaction difference was {_estimate(satisfaction, 2)} percentage points. "
        f"On R5's {random['contexts']:,} actual decision contexts, random search and its shadow GA each evaluated "
        f"{random['evaluations']:,} distinct candidates across {random['rollouts']:,} scenario rollouts. "
        f"Random search had lower, tied and higher forecast fitness at {random['wins']}, {random['ties']} and "
        f"{random['losses']} contexts respectively. The random optimiser took {random['optimizer_seconds']:.1f} "
        f"s summed over runs, with {random['shadow_seconds']:.1f} s of separate shadow computation. "
        "The full-day comparison is paired on actual requests. Both controllers follow their own realised trajectory, "
        "so the exact budget match applies to R5's shadow contexts. "
        "[Random-search results](../outputs/results/final/random_comparator/)."
    )


def render_report(runs, summary, paired, rankings, runtime, random, shared_banks, wall, progress):
    """Write the prespecified report with measured values from the exported tables."""
    primary = paired.loc[paired["is_primary"]].iloc[0]
    candidates = _short(runs)
    means = candidates.groupby(["scenario", "method"]).mean(numeric_only=True)
    score_table = _table(["Method", "Low", "Normal", "High", "Stress"], [
        [method, *(f"{means.loc[(level, method), 'realized_service_cost']:.6f}" for level in LEVELS)] for method in METHODS
    ])
    service_metrics = ("fully_satisfied_percentage", "average_wait_all_minutes", "p95_wait_all_minutes",
                       "total_unmet_energy_kwh", "energy_fulfilment_percentage", "left_without_admission")
    stress_table = _table(["Method", "Satisfied (%)", "Mean wait (min)", "P95 wait (min)", "Unmet (kWh)",
                           "Energy fulfilment (%)", "Left without port"], [
        [method, *(f"{means.loc[('stress', method), key]:.2f}" for key in service_metrics)] for method in METHODS
    ])
    comparison_rows = paired[paired["metric"].eq("realized_service_cost") & paired["scenario"].eq("stress")]
    ablation_table = _table(["Question", "Comparison", "Mean difference [95% interval]", "Wins / ties / losses"], [
        [row["question"], f"{row['method']} vs {row['reference']}", _estimate(row),
         f"{row['wins']} / {row['ties']} / {row['losses']}"] for row in comparison_rows.to_dict("records")
    ])
    rqs = {
        "RQ1": "Search without forecasting", "RQ2": "Adding raw ML forecasts", "RQ3": "ML versus a statistical forecast",
        "RQ4": "Calibrating the point forecast", "RQ5": "Modelling multiple possible futures", "RQ6": "Adding tail risk",
    }
    secondary = []
    for question, title in rqs.items():
        rows = comparison_rows[comparison_rows["question"].eq(question)]
        if len(rows) > 1:
            contrasts = ", ".join(f"{row['reference']} {_estimate(row)}" for row in rows.to_dict("records"))
            secondary.append(f"- **{question}, {title}.** G0's stress cost differences by reference were {contrasts}.")
        else:
            row = rows.iloc[0]
            secondary.append(f"- **{question}, {title}.** {row['method']} minus {row['reference']} was {_estimate(row)} on stress. {_direction(row)}")
    robustness = _short(rankings)
    observed = _table(["Demand", "Method", "Mean cost", "Worst observed cost", "Mean of worst two"], [
        [level.title(), method, f"{row['mean_cost']:.6f}", f"{row['worst_cost']:.6f}", f"{row['worst_decile_mean']:.6f}"]
        for level in LEVELS for method in ("B1", "G4", "G5")
        for row in [robustness[robustness["scenario"].eq(level) & robustness["method"].eq(method)].iloc[0]]
    ])
    stress_primary = paired[paired["scenario"].eq("stress") & paired["method"].eq("G5") & paired["reference"].eq("B1")].set_index("metric")
    primary_by_demand = paired[paired["method"].eq("G5") & paired["reference"].eq("B1")
                               & paired["metric"].eq("realized_service_cost")].set_index("scenario")
    demand_contrasts = _table(["Demand", "G5 minus B1 [95% paired interval]", "Wins / ties / losses"], [
        [level.title(), _estimate(row), f"{row['wins']} / {row['ties']} / {row['losses']}"]
        for level in LEVELS for row in [primary_by_demand.loc[level]]
    ])
    satisfaction = stress_primary.loc["fully_satisfied_percentage"]
    mean_wait = stress_primary.loc["average_wait_all_minutes"]
    p95_wait = stress_primary.loc["p95_wait_all_minutes"]
    unmet = stress_primary.loc["total_unmet_energy_kwh"]
    short_runtime = _short(runtime)
    stress_runtime = short_runtime[short_runtime["scenario"].eq("stress")].set_index("method")
    median_stress_run = candidates[candidates["scenario"].eq("stress")].groupby("method")["total_simulation_seconds"].median()
    timings = _table(["Method", "Mean run (s)", "Median run (s)", "Mean per search (s)", "Max per search (s)",
                      "Mean triggered (%)", "Rollouts over 20 days"], [
        (method, f"{row['mean_run_seconds']:.3f}", f"{median_stress_run[method]:.3f}",
         f"{row['mean_optimization_seconds_per_search']:.3f}",
         f"{row['max_optimization_seconds_per_search']:.3f}", f"{row['mean_trigger_percentage']:.1f}",
         f"{row['total_scenario_rollouts']:,}") for method, row in stress_runtime.iterrows()
    ])
    search = short_runtime[short_runtime["method"].eq("G5")].set_index("scenario")
    stress_cost = summary[(summary["scenario"].eq("stress")) & summary["metric"].eq("realized_service_cost")].sort_values("mean")
    best = stress_cost.iloc[0]
    high_cost = summary[(summary["scenario"].eq("high")) & summary["metric"].eq("realized_service_cost")].sort_values("mean")
    best_high = high_cost.iloc[0]
    return "\n\n".join([
        "# Phase 9 final comparative evaluation",
        f"The primary analysis used all **{len(runs)} runs**. Across the 20 stress pairs, the proposed G5 method averaged "
        f"**{primary['candidate_mean']:.6f}**, and FCFS with capped equal share (B1) averaged **{primary['reference_mean']:.6f}**. "
        f"G5 minus B1 was **{_estimate(primary)}** with a 95% paired bootstrap interval. {_direction(primary)}",
        "## Research objectives and final design",
        "The study tests whether evolutionary search, machine learning forecasts, forecast calibration, stochastic scenarios "
        "and worst-tail risk weighting improve realised service under constrained charging. Seeds 1000–1019 were used once "
        "for each of four demand levels and every method received the same 15, 25, 40 or 60 actual requests for a given seed "
        "and level. All cases use 1 January 2025 as a synthetic calendar date. The arrival day ends at midnight and "
        "charging continues through the latest deadline. Each method starts "
        "from a fresh empty station. The frozen protocol specifies G5 versus B1 on stress composite cost as the sole primary "
        "comparison. [Protocol](final_evaluation_protocol.md) · [Checksums and settings](../outputs/results/final/experiment_metadata.json).",
        "## Dataset, forecasting and simulator assumptions",
        "The South Korean data contain historical charging sessions. Recorded starts, delivered energy and elapsed "
        "duration inform synthetic inputs. The data contain no observed real-world waiting queues or driver departure "
        "deadlines. The study evaluates a historically informed virtual station with eight 11 kW ports, 50 kW grid supply, "
        "15-minute intervals and non-preemptive sessions. Vehicle caps are 3.7, 7 or 11 kW, efficiency is 1.0 and the "
        "deadline calculation adds a 30-minute buffer to the greater of the duration proxy and feasible solo charging time.",
        "The Phase 5 held-out historical test MAE/RMSE were 0.4067/0.6073 starts per interval for calendar A2, "
        "9.831/13.643 kWh for delivered energy, and 104.489/149.339 minutes for elapsed duration. The weekday-slot "
        "reference reached A2's target with MAE 0.4108 and RMSE 0.6008. The historical-lag A1 model achieved "
        "MAE 0.4084 and RMSE 0.6045. Rolling demand forecasts use A2. The learned models "
        "underpredicted high targets. July residuals supplied forecast calibration, with 989 paired energy-duration rows. "
        "These forecast scores describe recorded sessions. [Historical ML results](ml_model_evaluation.md) · "
        "[Uncertainty calibration](uncertainty_evaluation.md).",
        "## Genetic Algorithm and information boundaries",
        "B1, B2 and B3 pair first-come, first-served, earliest deadline and least slack, respectively, with capped equal "
        "share. B4, B5 and B6 use the same three queue rules with deadline-aware power. G0 runs with observed requests only. "
        "G1 uses statistical arrivals, G2 raw point forecasts, G3 calibrated point forecasts, and G4 and G5 stochastic forecasts.",
        "The GA uses six continuous policy weights, eight individuals, three generations, two elites and tournament size "
        "three. Crossover, mutation and per-gene mutation probabilities are 0.8, 0.2 and 0.2, with Gaussian sigma "
        "0.15 and the existing bounded repair. G0–G3 use one forecast case. G4 and G5 use ten stochastic cases while "
        f"future arrivals remain possible. They used the same bank at all {shared_banks:,} jointly searched issue times. "
        "Only the first decoded queue and power action reaches the actual station. Trigger checks skip search whenever "
        "there is no choice over queue slots or capped grid power. Actual demand uses its own seed, bank construction "
        "and evolution have separate streams, and the models stay frozen.",
        "The realised base cost uses weights 0.25 for mean wait divided by 120, 0.15 for P95 wait divided by 120, "
        "0.40 for unmet energy fraction and 0.20 for unsatisfied fraction. G4 minimises mean forecast cost. G5 assigns "
        "25% to the worst forecast tail and 75% to the mean. The worst 10% of a ten-case bank contains a single draw. "
        "This makes the risk contribution sensitive to an individual simulated future.",
        "## Final comparative results",
        "Mean realised composite cost by demand follows. Lower values correspond to better service under the frozen weights.",
        score_table,
        f"The lowest observed mean costs were {best_high['mean']:.6f} for {best_high['method'].split('_', 1)[0]} at high demand "
        f"and {best['mean']:.6f} for {best['method'].split('_', 1)[0]} at stress. "
        "The ordering is descriptive and uses the sample means. Satisfaction and fulfilment percentages use the original "
        "vehicle and energy denominators within each day.",
        stress_table,
        "## Paired statistical analysis",
        f"The primary comparison had {primary['wins']} wins, {primary['ties']} ties and {primary['losses']} losses "
        f"for G5 across {primary['n_pairs']} stress seeds. Its median paired difference was {primary['median_difference']:+.6f}. "
        f"Mean signed relative improvement was {primary['relative_improvement_percent']:+.2f}% against mean B1 cost. "
        f"Compared with B1, G5's stress differences were {_estimate(satisfaction, 2)} percentage points in satisfaction, "
        f"{_estimate(mean_wait, 2)} minutes in mean wait, {_estimate(p95_wait, 2)} minutes in P95 wait and "
        f"{_estimate(unmet, 2)} kWh of unmet energy, all with 95% paired intervals. Waiting includes customers who leave "
        "unserved, for whom the measured wait extends to the deadline.",
        "The intervals use 10,000 percentile resamples of seed outcomes or paired seed differences. Secondary intervals "
        "are exploratory and lack multiplicity adjustment. The repeated unit is a simulated day within one demand level. "
        "Vehicle records and quarter-hour intervals are dependent observations inside those days. The four demand levels "
        "use common seed labels and are reported separately. "
        "[Paired comparisons](../outputs/results/final/paired_comparisons.csv) · [Confidence intervals](../outputs/results/final/confidence_intervals.csv).",
        "## Ablations and comparisons with conventional methods",
        ablation_table,
        "\n".join(secondary),
        "RQ7 includes all six baselines. Its comparisons contextualise the primary result and show which service "
        "metrics drive a cost difference. In RQ5 the forecast distribution and number of rollouts both change. "
        "RQ6 changes the risk objective under common banks at matching issue times. Later realised decisions can send "
        "the methods along different trajectories.",
        "## Robustness and waiting tails",
        observed,
        demand_contrasts,
        "The mean of the worst two realised days is a descriptive worst-decile estimate. It uses only two observations "
        "per method and demand level and has considerable sampling uncertainty. The long-wait tail and unsatisfied "
        "requests jointly inform the service-cost ordering. On stress demand, G5 had a higher realised worst-decile "
        "cost than both B1 and G4. This observed tail gives no indication that risk weighting improved the worst realised days. "
        "Relative improvements on near-zero low-demand reference costs are sensitive to floating-point roundoff. "
        "[All method rankings and worst deciles](../outputs/results/final/algorithm_rankings.csv) · "
        "[Cross-seed distributions](../outputs/figures/final/07_cross_seed_cost.png).",
        "## Computational efficiency",
        f"The primary run span was {wall / 60:.1f} minutes from the first to the last persisted attempt. "
        "Per-run wall time includes simulation and forecast/search work on the chosen worker pool. Summed run times "
        "over concurrent workers can exceed elapsed time. Mean per-search cost pools searches within a demand level and "
        "method. Baseline search columns are zero because baselines use direct policies.",
        timings,
        f"On average, G5 searched at {search.loc['low', 'mean_trigger_percentage']:.1f}%, "
        f"{search.loc['normal', 'mean_trigger_percentage']:.1f}%, {search.loc['high', 'mean_trigger_percentage']:.1f}% and "
        f"{search.loc['stress', 'mean_trigger_percentage']:.1f}% of boundaries from low to stress. Stochastic rollouts "
        "cover several futures per unique candidate. Recorded search costs also depend on how many boundaries trigger "
        "and when the arrival window closes. [Runtime analysis](../outputs/results/final/runtime_analysis.csv).",
        "The timing series contains large concurrent wall-clock spikes. G0 recorded about 238 seconds for a search "
        "on each of stress seeds 1002, 1003 and 1004, despite a median stress run of about seven seconds. These values "
        "are included in the summary. The logs do not separate operating-system delays from search work, so rollouts "
        "and median run time better characterise the usual computational load than the maximum wall time alone.",
        "### Optional random-search comparison",
        _random_section(random),
        "## Constraints and software verification",
        f"All 121 preflight tests passed. After a Windows checkpoint sharing fix, all 122 tests passed before resuming. "
        f"The final 123-test suite also covers the older reference simulator's held-out seed guard. "
        f"Serial and spawned workers agreed on development traces and outcomes. "
        f"All {len(runs)} final runs passed checks for matching requests and windows, deadlines, occupancy, individual "
        "and station power, and energy accounting. "
        f"The manifest records {len(progress['failed_attempts'])} failed and "
        f"{len(progress['interrupted_attempts'])} interrupted primary attempts. "
        "A Windows file-sharing conflict stopped the first coordinator after 125 completed checkpoints. Their checksums "
        "were verified, and the resumed run used the same scientific protocol after introducing bounded file-access retries. "
        "All vehicle outcomes and representative stress seed-1000 traces are available for inspection. "
        "[Infrastructure incident](../outputs/results/final/infrastructure/windows_sharing_incident.json) · "
        "[Audits](../outputs/results/final/constraint_audit.csv) · [Progress](../outputs/results/final/progress_manifest.json) · "
        "[Power trace](../outputs/figures/final/11_stress_power.png) · [Queue trace](../outputs/figures/final/12_stress_queue.png).",
        "## Discussion, limitations and supported conclusions",
        "The primary contrast isolates realised service under the fixed cost weights for the chosen virtual station and "
        "stress distribution. Effects on satisfaction, fairness to customers with long waits and net energy delivered can "
        "differ, so a lower composite mean alone cannot establish uniform benefit. The forecasting ablations measure "
        "the downstream effect of each forecast choice on simulated service.",
        "The simulation models one station with fixed capacity, one historically informed request generator, assumed driver "
        "deadlines, and a fixed date for calendar features. The forecast bank is calibrated with one month of residuals "
        "and the full results use 20 repetitions per demand level. The charging allocation and queue state are simulated. "
        "The outcomes therefore support conclusions about the tested virtual setting and provide no field deployment evidence.",
        "## Reproduction in Windows CMD",
        "\n".join([chr(96)*3 + "cmd", r"cd /d C:\EV_Charging_Optimisation",
                   r".venv\Scripts\python.exe -W error -m unittest discover -s tests -v",
                   r".venv\Scripts\python.exe -m scripts.run_final_evaluation --preflight",
                   r".venv\Scripts\python.exe -m scripts.run_final_evaluation --resume",
                   r".venv\Scripts\python.exe -m scripts.run_final_evaluation --resume --random-comparator",
                   r".venv\Scripts\python.exe -m scripts.analyse_final_results", chr(96)*3]),
        "Add --workers 8 to use the parallel mode validated in development, or --batch 1 through --batch 4 to run a "
        "predetermined five-seed batch. Resuming requires matching checksums. "
        "[Metrics and request sets](../outputs/results/final/) · [PNG and SVG figures](../outputs/figures/final/).",
    ]) + "\n"
