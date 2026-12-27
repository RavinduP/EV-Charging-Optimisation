"""Produce the Phase 12C technical report and PNG/SVG figures from verified results."""

import numpy as np
import pandas as pd

from src.ml_experiments.ga_integration import POLICIES
from src.ml_experiments.integration_reporting import COLOURS
from src.ml_experiments.reporting import _save, markdown_table, plt


METHODS = list(POLICIES)
LEVELS = ("high", "stress")
DIR = "../outputs/results/ml_experiments/phase12c"


def _means(ax, summary, level, metric, ylabel, *, limits=None, maximum=False):
    rows = summary.loc[summary.scenario.eq(level) & summary.metric.eq(metric)].set_index("method").loc[METHODS]
    x = np.arange(len(rows))
    if maximum:
        ax.bar(x, rows.maximum, color=COLOURS, width=.65)
        ax.axhline(50, color="#a3393b", linestyle="--", linewidth=1.2, label="Site limit 50 kW")
        ax.legend(fontsize=8)
    else:
        ax.bar(x, rows["mean"], color=COLOURS, width=.65)
        lower = np.maximum(0, rows["mean"] - rows.ci_low)
        upper = np.maximum(0, rows.ci_high - rows["mean"])
        ax.errorbar(x, rows["mean"], yerr=[lower, upper], fmt="none", capsize=3, color="#28323b", linewidth=1)
    ax.set(xticks=x, xticklabels=METHODS, title=f"{level.capitalize()} demand", ylabel=ylabel)
    if limits is not None:
        ax.set_ylim(*limits)
    ax.grid(axis="y", alpha=.24)
    ax.set_axisbelow(True)


def _difference(ax, data, labels, title):
    positions = np.arange(len(data))
    ax.hlines(positions, data.ci_low, data.ci_high, color="#527d87", linewidth=2)
    ax.plot(data.mean_difference, positions, "o", color="#0c615e")
    ax.axvline(0, color="#66727a", linestyle="--", linewidth=1)
    ax.set(yticks=positions, yticklabels=labels, xlabel="Mean paired realised cost difference", title=title)
    ax.invert_yaxis()


def write_figures(folder, results):
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.hashsalt"] = "cm4607-phase12c"
    summary, intervals, primary = (results[name] for name in ("summary", "intervals", "primary"))
    for name, metric, label, limits, maximum in (
        ("01_realised_cost", "realized_service_cost", "Mean realised service cost", None, False),
        ("02_satisfaction", "fully_satisfied_percentage", "Mean fully satisfied vehicles (%)", (0, 105), False),
        ("04_unmet_energy", "total_unmet_energy_kwh", "Mean unmet energy (kWh)", None, False),
        ("11_peak_power", "peak_charging_power_kw", "Maximum allocated power (kW)", (0, 56), True),
        ("12_runtime", "total_simulation_seconds", "Mean simulation wall time (s)", None, False),
        ("13_rollouts", "scenario_rollouts", "Mean forecast rollouts per run", None, False),
    ):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4))
        for ax, level in zip(axes, LEVELS, strict=True):
            _means(ax, summary, level, metric, label, limits=limits, maximum=maximum)
        _save(fig, folder, name)

    fig, axes = plt.subplots(2, 2, sharey="row", figsize=(10, 7))
    for row, (metric, label) in zip(axes, (("average_wait_all_minutes", "Mean of run mean waits (min)"),
                                          ("p95_wait_all_minutes", "Mean of run P95 waits (min)")), strict=True):
        for ax, level in zip(row, LEVELS, strict=True):
            _means(ax, summary, level, metric, label)
    _save(fig, folder, "03_waiting_time")

    frame = pd.DataFrame(primary["paired_seed_effects"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axhline(0, color="#4f6068", linewidth=1)
    for sign, colour in ((-1, "#08776f"), (0, "#8b969b"), (1, "#a6693e")):
        rows = frame.loc[np.sign(frame.difference).eq(sign)]
        ax.vlines(rows.seed, 0, rows.difference, color=colour, linewidth=1.4)
        ax.scatter(rows.seed, rows.difference, color=colour, s=22)
    ax.set(xticks=frame.seed, xlabel="Matched stress-demand seed", ylabel="G5-E minus G5-R realised cost")
    ax.tick_params(axis="x", labelrotation=45)
    _save(fig, folder, "05_primary_seed_differences")

    fig, ax = plt.subplots(figsize=(7, 2.6))
    _difference(ax, pd.DataFrame([primary]), ["G5-E minus G5-R"], "Stress demand · 95% paired bootstrap interval")
    _save(fig, folder, "06_primary_confidence_interval")

    cost = intervals.loc[intervals.metric.eq("realized_service_cost")]
    for name, selection, label in (
        ("07_model_version_comparison", (("G5-R", "G5-O"), ("G5-E", "G5-O"), ("G5-E", "G5-R")), "Version comparison"),
        ("08_risk_aware_minus_neutral", (("G5-O", "G4-O"), ("G5-R", "G4-R"), ("G5-E", "G4-E")), "Risk comparison"),
    ):
        fig, axes = plt.subplots(1, 2, sharex=True, figsize=(10, 3.6))
        for ax, level in zip(axes, LEVELS, strict=True):
            matched = cost.loc[cost.scenario.eq(level)].set_index(["method", "reference"]).loc[list(selection)]
            labels = [f"{left} − {right}" for left, right in selection]
            _difference(ax, matched, labels, f"{level.capitalize()} · {label}")
        _save(fig, folder, name)

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4))
    for ax, level in zip(axes, LEVELS, strict=True):
        rows = results["runs"].loc[results["runs"].scenario.eq(level)].groupby("method")
        data = [rows.get_group(name).realized_service_cost for name in METHODS]
        plot = ax.boxplot(data, tick_labels=METHODS, patch_artist=True, medianprops={"color": "#26343a"})
        for box, colour in zip(plot["boxes"], COLOURS, strict=True):
            box.set_facecolor(colour)
            box.set_alpha(.55)
        ax.set(title=f"{level.capitalize()} demand", ylabel="Realised service cost")
        ax.grid(axis="y", alpha=.23)
    _save(fig, folder, "09_realised_cost_distribution")

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4))
    for ax, level in zip(axes, LEVELS, strict=True):
        tail = results["risk"].loc[results["risk"].scenario.eq(level)].set_index("method").loc[METHODS]
        ax.bar(METHODS, tail.worst_tail_mean_cost, color=COLOURS)
        ax.set(title=f"{level.capitalize()} demand", ylabel="Mean of two highest realised costs")
        ax.grid(axis="y", alpha=.23)
        ax.set_axisbelow(True)
    _save(fig, folder, "10_realised_worst_tail")


def _fmt(value, decimals=4):
    return f"{value:+.{decimals}f}"


def _interval(row):
    return f"[{_fmt(row['ci_low'], 6)}, {_fmt(row['ci_high'], 6)}]"


def _risk_rows(risk):
    rows = []
    for level in LEVELS:
        group = risk.loc[risk.scenario.eq(level)].set_index("method")
        for name in ("O", "R", "E"):
            neutral = group.at[f"G4-{name}", "worst_tail_mean_cost"]
            aware = group.at[f"G5-{name}", "worst_tail_mean_cost"]
            rows.append((level, name, neutral, aware, aware - neutral))
    return rows


def write_report_and_figures(path, folder, results, execution, protected, audits, banks):
    write_figures(folder, results)
    runs, primary, intervals, risk = (results[key] for key in ("runs", "primary", "intervals", "risk"))
    metrics = runs.groupby(["scenario", "method"], sort=False).mean(numeric_only=True)
    peer_count = sum(row["equivalent_peer_checked"] for row in banks) // 2
    risk_rows = _risk_rows(risk)
    lower_tails = sum(delta < -1e-9 for _, _, _, _, delta in risk_rows)
    higher_tails = sum(delta > 1e-9 for _, _, _, _, delta in risk_rows)
    primary_conclusion = (
        "The interval crosses or touches zero. The study does not establish a reliable difference in mean realised cost."
        if primary["includes_zero"] else
        f"The interval lies {'below' if primary['mean_difference'] < 0 else 'above'} zero. "
        f"It favours {'G5-E' if primary['mean_difference'] < 0 else 'G5-R'} for mean realised cost in this synthetic stress scenario."
    )
    relative = primary["relative_improvement_percent"]
    relative_label = "undefined because the reference mean was zero" if relative is None else f"{relative:+.2f}%"
    lines = [
        "# Phase 12C · Independent comparison of versioned ML–GA systems", "",
        f"The evaluation completed all **{execution['completed_runs']}** policy runs across **{execution['scenarios']}** synthetic "
        "realised request sets. The primary comparison is G5-E minus G5-R for stress-demand realised weighted cost.", "",
        f"The mean paired difference was **{_fmt(primary['mean_difference'], 6)}** with a 95% interval "
        f"of **{_interval(primary)}**. {primary_conclusion}", "",
        "## Research question and frozen design", "",
        "Phase 11 compared feasible prediction features and configurations. Their historical accuracy differences were small "
        "and varied by target. Phase 12A recalibrated the forecast residual pools of the refitted models. This experiment "
        "tests if those changes affect realised station service under fresh simulation seeds. The earlier pilot uses seed "
        "42 and remains separate. [Historical refits](ml_final_model_evaluation.md) · [Calibration](ml_uncertainty_comparison.md) "
        "· [Pilot](ml_ga_integration_report.md)", "",
        markdown_table(["Version", "Demand A2", "Energy B", "Duration C", "Residual pool"], [
            ("O · original_phase9", "Archived calendar forest", "Archived boosting", "Archived boosting", "Phase 6 July"),
            ("R · refitted_control", "A2-03", "B-02", "C-02", "Phase 12A July, original configurations refitted through June"),
            ("E · experimental_ml", "A2-11", "B-07", "C-07", "Phase 12A July, experimental configurations refitted through June"),
        ]), "",
        "B1 is first-come, first-served with capped equal-share power. G4-O, G4-R and G4-E minimise mean forecast "
        "rollout cost. G5-O, G5-R and G5-E use the same GA with 75% mean forecast cost and 25% upper-tail forecast cost. "
        "The forecast tail averages the worst ceil(0.10 × N) scenarios, one for a ten-scenario bank.", "",
        "Seeds 2000–2019 were used for high (40 arrivals) and stress (60 arrivals) demand. Each matched group "
        "shared one fingerprinted realised request set, generated on the synthetic date 1 January 2025 from the "
        "original training-only calibration. Every policy started from an empty station, with a 24-hour admission "
        "window and an observation window through the last deadline. Generating the forecast and evolving the GA "
        "uses distinct deterministic namespaces. Bank generation receives the public issue context. Known requests "
        "stay in the observed snapshot, and future actual requests enter the station only at arrival.", "",
        "The fixed station has eight 11 kW ports, a 50 kW site limit, 15-minute intervals, 100% charging efficiency "
        "and vehicle limits of 3.7, 7 and 11 kW. The GA uses six weights, eight candidates, three generations, "
        "two elites and a tournament of three. Forecast banks have up to 120 minutes of future arrivals and ten "
        "stochastic scenarios while arrivals remain possible. The existing contention rule controls search frequency.", "",
        "Realised cost is 0.25 × mean wait / 120 + 0.15 × P95 wait / 120 + 0.40 × unmet energy fraction "
        "+ 0.20 × unsatisfied vehicle fraction. The realised cost scores the executed day. Forecast fitness scores "
        "candidate actions on synthetic rollouts. Historical accuracy and forecast interval coverage measure separate targets.", "",
        f"[Frozen protocol and fingerprints]({DIR}/experiment_protocol.json) · "
        f"[Scenario fingerprints and windows]({DIR}/scenario_fingerprints.csv)", "",
        "## Realised operational outcomes", "",
        "Each table entry is the mean across 20 runs at its demand level. Full means, medians, sample SDs, "
        "ranges and intervals are available for all operational and workload metrics.", "",
        markdown_table(["Demand", "Policy", "Cost", "Mean wait (min)", "P95 wait (min)", "Satisfied (%)",
                        "Unmet (kWh)", "Port use (%)", "Peak (kW)"], [
            (level, method, f"{row.realized_service_cost:.5f}", f"{row.average_wait_all_minutes:.2f}",
             f"{row.p95_wait_all_minutes:.2f}", f"{row.fully_satisfied_percentage:.2f}",
             f"{row.total_unmet_energy_kwh:.2f}", f"{row.charging_point_utilization_percentage:.2f}",
             f"{row.peak_charging_power_kw:.2f}") for (level, method), row in metrics.iterrows()]), "",
        f"[Run metrics]({DIR}/final_run_metrics.csv) · [Full summary]({DIR}/final_summary.csv) · "
        "[Figures](../outputs/figures/ml_experiments/phase12c/)", "",
        "## Primary matched stress contrast", "",
        markdown_table(["Pairs", "G5-E mean", "G5-R mean", "Mean difference", "Median difference", "Difference SD",
                        "95% interval", "Wins / ties / losses", "Relative cost reduction"], [
            (primary["n_pairs"], f"{primary['candidate_mean']:.6f}", f"{primary['reference_mean']:.6f}",
             _fmt(primary["mean_difference"], 6), _fmt(primary["median_difference"], 6),
             f"{primary['sample_sd_difference']:.6f}", _interval(primary),
             f"{primary['wins']} / {primary['ties']} / {primary['losses']}", relative_label)]), "",
        "Differences are candidate minus reference. Negative realised cost differences favour the candidate. The percentile "
        "interval uses 10,000 resamples of paired scenario seeds, with bootstrap seed 4607. The relative reduction uses "
        "the reference mean as denominator. Whole seed pairs are the units of inference. Individual EVs and forecast "
        "rollouts do not supply extra independent observations.", "",
        f"[Primary statistics and the 20 differences]({DIR}/primary_comparison.json)", "",
        "## Secondary comparisons and realised risk", "",
        "These cost intervals and the additional operational comparisons are exploratory. Satisfaction differences "
        "use percentage points. A positive cost difference favours the reference.", "",
        markdown_table(["Demand", "Policy", "Reference", "Mean cost difference", "95% interval"], [
            (row["scenario"], row["method"], row["reference"], _fmt(row["mean_difference"], 6), _interval(row))
            for row in intervals.loc[intervals.metric.eq("realized_service_cost") & ~intervals.is_primary].to_dict("records")]), "",
        markdown_table(["Demand", "Version", "G4 worst two mean", "G5 worst two mean", "G5 minus G4"], [
            (level, name, f"{g4:.5f}", f"{g5:.5f}", _fmt(g5 - g4, 5))
            for level, name, g4, g5, _ in risk_rows
        ]), "",
        f"G5 had a lower realised tail mean in {lower_tails} of the six comparisons and a higher mean in {higher_tails}, "
        f"with {len(risk_rows) - lower_tails - higher_tails} ties at the recorded tolerance. "
        "The realised tail contains only two seeds per condition and method. The identities of those seeds may differ "
        "between policies. The P90, maximum, and worst seed’s waiting time, satisfaction and unmet energy are reported "
        "separately. This empirical tail describes realised outcomes. The forecast upper tail is used inside each decision.", "",
        f"[Paired seed differences]({DIR}/paired_comparisons.csv) · [All effect estimates]({DIR}/confidence_intervals.csv) "
        f"· [Realised tails and worst cases]({DIR}/risk_tail_analysis.csv)", "",
        "## Matched decisions, constraints and runtime", "",
        f"The forecast audit verified {peer_count:,} equivalent G4/G5 contexts with identical banks within a version. "
        f"All {len(audits)} completed runs had a per-run audit and recorded {sum(row['constraint_violations'] for row in audits)} "
        "physical violations. Site and port limits, vehicle rates, occupancy, request and energy accounting, "
        "admission windows, deadlines and final outcomes were checked. Earlier results and models remained within the "
        f"protected snapshot covering {protected['file_count']:,} files.", "",
        markdown_table(["Demand", "Policy", "Searches", "Unique candidates", "Forecast rollouts",
                        "Forecast time (s)", "GA time (s)", "Mean simulation time (s)"], [
            (row.scenario, row.method, row.total_optimizations_triggered, row.total_unique_evaluations,
             row.total_scenario_rollouts, f"{row.total_forecast_seconds:.2f}", f"{row.total_optimizer_seconds:.2f}",
             f"{row.mean_run_seconds:.2f}") for row in results["runtime"].itertuples(index=False)]), "",
        f"Summed simulation wall time across worker processes was {execution['run_wall_seconds_sum']:.2f} s. "
        f"This execution session reached export in {execution['wall_seconds_this_session']:.2f} s. "
        "Parallel timings include CPU contention. Bank-generation time is charged to the policy that builds it. "
        "Cache reuse and search triggers affect the workload even under the same nominal GA budget.", "",
        f"[Constraint audit]({DIR}/constraint_audit.csv) · [Forecast bank audit]({DIR}/forecast_bank_audit.csv) "
        f"· [Runtime analysis]({DIR}/runtime_analysis.csv) · [Execution summary]({DIR}/execution_summary.json) "
        f"· [Run completeness]({DIR}/run_completeness.json) · [Protected artifacts]({DIR}/artifact_integrity.json)", "",
        "## Interpretation and limits", "",
    ]
    for level in LEVELS:
        selected = metrics.loc[level]
        trial, original, control, baseline = (selected.loc[method] for method in ("G5-E", "G5-O", "G5-R", "B1"))
        lines.append(
            f"For {level} demand, G5-E minus G5-O averaged {_fmt(trial.realized_service_cost - original.realized_service_cost, 5)} "
            f"in cost, {_fmt(trial.p95_wait_all_minutes - original.p95_wait_all_minutes, 2)} min in P95 wait, "
            f"{_fmt(trial.fully_satisfied_percentage - original.fully_satisfied_percentage, 2)} pp in satisfaction and "
            f"{_fmt(trial.total_unmet_energy_kwh - original.total_unmet_energy_kwh, 2)} kWh in unmet energy. "
            f"G5-E cost differences against G5-R and B1 were {_fmt(trial.realized_service_cost - control.realized_service_cost, 5)} "
            f"and {_fmt(trial.realized_service_cost - baseline.realized_service_cost, 5)}. "
            f"Against B1, G5-E had {_fmt(trial.p95_wait_all_minutes - baseline.p95_wait_all_minutes, 2)} min P95 wait "
            f"and {_fmt(trial.total_unmet_energy_kwh - baseline.total_unmet_energy_kwh, 2)} kWh unmet energy."
        )
    lines += [
        "", "The held-out seeds are independent synthetic realisations from the same generator and calibration. Recorded "
        "delivered energy and elapsed duration act as inputs to synthetic request and deadline construction. The data "
        "contain no observed station queue or declared driver deadline. The station represents one capacity, date and "
        "admission regime, with forecast uncertainty calibrated from one historical month. The 20 paired seeds per "
        "level limit precision, especially for worst-case estimates.", "",
        "Use the matched-control comparison to assess the selected model package and the archived comparison to assess "
        "the combined change in training period and recalibration. Keep B1 as the service and runtime benchmark, and "
        "retain the risk-neutral methods for any larger tail study. Both waiting time and energy shortfall matter to the "
        "interpretation of realised cost.", "",
        ("Retain the original provider as the operational default while the stress-cost comparison remains uncertain."
         if primary["includes_zero"] else
         "Check whether the stress-cost difference holds under other station configurations before any operational change."), "",
        "## Reproduce in Windows CMD", "", "~~~cmd", r"cd /d C:\EV_Charging_Optimisation",
        r".venv\Scripts\python.exe -W error -m scripts.run_ml_ga_final_evaluation --smoke",
        r".venv\Scripts\python.exe -W error -m scripts.run_ml_ga_final_evaluation --workers 8",
        r".venv\Scripts\python.exe -W error -m unittest discover -s tests", "~~~", "",
        "The runner resumes verified checkpoints and records failed attempts. Use `--retry-failed` only for a "
        "transient failure under the same protocol. The primary and secondary settings were frozen before reserved seed execution.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
