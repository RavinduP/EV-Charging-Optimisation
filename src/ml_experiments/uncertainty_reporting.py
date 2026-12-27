"""Summarise historical intervals separately from synthetic forecast banks."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.ml_experiments.forecast_provider import VERSIONS
from src.ml_experiments.july_calibration import TARGET, UNIT
from src.ml_experiments.reporting import _save, markdown_table


LABEL = dict(zip(VERSIONS, ("Original Phase 9", "Refitted control", "Experimental ML"), strict=True))
COLOUR = dict(zip(VERSIONS, ("#4c6b88", "#7464a4", "#087d77"), strict=True))
TARGET_LABEL = {"pooled_session_count": "Pooled starts", "delivered_energy_kwh": "Delivered energy",
                "elapsed_duration_minutes": "Elapsed duration"}


def _residual_values(calibration, target):
    if target == TARGET["demand_calendar"]:
        return calibration.demand.residual
    return calibration.pairs[f"residual_{target}"]


def write_figures(folder, outputs, calibrations):
    folder.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["svg.hashsalt"] = "cm4607-phase-12a"
    for number, task in enumerate(TARGET, start=1):
        # Session file fields retain the short energy and duration task names.
        residual_task = TARGET[task] if task == "demand_calendar" else task
        values = [_residual_values(calibrations[version], residual_task) for version in VERSIONS]
        bins = np.linspace(min(series.min() for series in values), max(series.max() for series in values), 36)
        fig, ax = plt.subplots(figsize=(8, 4))
        for version, series in zip(VERSIONS, values, strict=True):
            ax.hist(series, bins=bins, histtype="step", linewidth=1.6, density=True, color=COLOUR[version], label=LABEL[version])
        ax.axvline(0, linestyle="--", color="#6a7780", linewidth=.9)
        ax.set(title=f"July {TARGET_LABEL[TARGET[task]].lower()} residuals",
               xlabel=f"Observed minus predicted ({UNIT[TARGET[task]]})", ylabel="Density")
        ax.legend()
        _save(fig, folder, f"{number:02}_{task}_residuals")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    for ax, version in zip(axes, VERSIONS, strict=True):
        pairs = calibrations[version].pairs
        ax.scatter(pairs.residual_energy, pairs.residual_duration, s=8, alpha=.26, color=COLOUR[version], rasterized=True)
        ax.axhline(0, color="#81909b", linewidth=.6)
        ax.axvline(0, color="#81909b", linewidth=.6)
        ax.set(title=LABEL[version], xlabel="Energy residual (kWh)")
    axes[0].set_ylabel("Duration residual (min)")
    _save(fig, folder, "04_paired_session_residuals")

    coverage = outputs["july_interval_coverage"].query("scope == 'phase6_pointwise'")
    for number, attribute, title in (("05", "coverage", "Late-July coverage (%)"), ("06", "mean_width", "Mean interval width")):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, target in zip(axes, TARGET.values(), strict=True):
            part = coverage.loc[coverage.target.eq(target)].set_index("version").loc[list(VERSIONS)]
            y = part[attribute] * 100 if attribute == "coverage" else part[attribute]
            ax.bar(range(len(part)), y, color=[COLOUR[version] for version in part.index])
            if attribute == "coverage":
                ax.axhline(part.nominal_coverage.iloc[0] * 100, linestyle="--", color="#435462")
                ax.set_ylim(0, 100)
            ax.set(title=TARGET_LABEL[target], ylabel=title if attribute == "coverage" else f"{title} ({UNIT[target]})",
                   xticks=range(len(part)), xticklabels=["Original", "Control", "Experimental"])
        _save(fig, folder, f"{number}_{attribute}")

    profiles = outputs["forecast_arrival_profiles"]
    profiles = profiles.loc[profiles.demand_level.eq("stress") & profiles["mode"].isin(("RAW_POINT", "CALIBRATED_POINT"))
                            & ~profiles.crosses_midnight]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    issues = sorted(profiles.issue_time.unique())
    for i, issue in enumerate(issues):
        for j, version in enumerate(VERSIONS):
            ax = axes[i, j]
            frame = profiles.loc[profiles.version.eq(version) & profiles.issue_time.eq(issue)]
            for mode, group in frame.groupby("mode"):
                ax.plot(group.lead_minutes, group.expected_arrivals_mean, marker="o",
                        label="Calibrated" if mode == "CALIBRATED_POINT" else "Raw")
            ax.set(title=f"{LABEL[version]} · {issue:%H:%M}", xlabel="Lead (min)", ylabel="Expected virtual arrivals / bin")
            ax.legend()
    _save(fig, folder, "07_raw_calibrated_arrival_profiles")

    stochastic = outputs["forecast_bank_comparison"].query("mode == 'UNCERTAINTY_AWARE'").copy()
    stochastic["condition"] = stochastic.issue_time.dt.strftime("%H:%M") + " " + stochastic.demand_level
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for version in VERSIONS:
        part = stochastic.loc[stochastic.version.eq(version)]
        axes[0].plot(part.condition, part.actual_mean_arrivals, "o-", color=COLOUR[version], label=LABEL[version])
        axes[1].plot(part.condition, part.scenario_total_kwh_mean, "o-", color=COLOUR[version])
    axes[0].set(ylabel="Mean requests per scenario")
    axes[0].legend()
    axes[1].set(ylabel="Mean total requested energy (kWh)")
    axes[1].tick_params(axis="x", labelrotation=25)
    _save(fig, folder, "08_synthetic_bank_comparison")


def write_report(path, outputs, station, config, context, integrity, elapsed):
    results_link = "../outputs/results/ml_experiments/phase12a"
    population = outputs["calibration_population_summary"]
    base = population.iloc[0]
    expanded = population.iloc[1]
    residuals = outputs["residual_summary"].query("group == 'all'")
    coverage = outputs["july_interval_coverage"].query("scope == 'phase6_pointwise'")
    leads = outputs["july_interval_coverage"].query("scope == 'operational_horizon' and lead_minutes == 'scope_all'")
    bias = outputs["raw_vs_calibrated_bias"].query("scope == 'phase6_pointwise'").pivot(
        index=["version", "target"], columns="mode", values=["bias", "rmse"])
    banks = outputs["forecast_bank_comparison"]
    stochastic = banks.loc[banks["mode"].eq("UNCERTAINTY_AWARE")]
    runtime = outputs["scenario_generation_runtime"]
    simulations = outputs["simulator_compatibility"]
    audit = outputs["constraint_audit"]
    lines = [
        "# Phase 12A · Forecast uncertainty calibration across frozen model versions", "",
        "Residuals depend on the fitted point predictions. Phase 12A recalibrates the two through-June model versions "
        "using their own errors, while the original Phase 9 provider continues to use the exact archived Phase 6 pools. "
        "The comparison holds the empirical method, station, scaling and seeds fixed. Historical calibration assesses "
        "pooled observations. Forecast banks and compatibility runs describe synthetic inputs.", "",
        "## Versions and calibration population", "",
        "| Version | Pooled demand | Delivered energy | Elapsed duration | Point fit cutoff |",
        "| --- | --- | --- | --- | --- |",
        "| Original Phase 9 | Archived calendar forest | Archived absolute-loss boosting | Archived absolute-loss boosting | 1 June 2022 |",
        "| Refitted control | A2-03 | B-02 | C-02 | 1 July 2022 |",
        "| Experimental ML | A2-11 | B-07 | C-07 | 1 July 2022 |", "",
        f"Each version has {base.calendar_only_demand_rows:,} July 15-minute bins, including zeros, and {base.paired_july_sessions:,} "
        "eligible energy–duration pairs from the unchanged public slow-charging cohort. Pairs share the recorded start and source-row "
        "ID. The ID is alignment metadata. Point models were loaded for inference and the training-population cutoffs were verified. "
        "B-07 and C-07 return physical-unit predictions from their saved inverse transformers. A1 is outside the future forecast interface.", "",
        f"The complete day-block calibration grid has {base.calendar_only_demand_rows:,} targets and the separate operational export "
        f"has {base.operational_demand_rows:,} targets at leads +15 through +120 minutes. The first midnight target is a "
        "calendar-only calibration value. The through-June versions never issue a forecast before their training cutoff. "
        "Point forecasts agree on all shared targets and no demand bin is duplicated in a daily block. "
        "[Version registry](../models/experiments/uncertainty/version_registry.json)", "",
        f"The original reference had {base.pooled_training_starts:,} starts across {base.pooled_training_days} days "
        f"({base.pooled_training_daily_mean:.4f} per day). The expanded point-model period had {expanded.pooled_training_starts:,} "
        f"across {expanded.pooled_training_days} days ({expanded.pooled_training_daily_mean:.4f} per day). All three providers scale "
        "from the original daily mean and retain the original weekday-slot statistical reference.", "",
        "## Residuals and held-out July diagnostic", "",
        markdown_table(["Version", "Target", "Residual mean", "SD", "P05", "Median", "P95", "Raw MAE", "Raw RMSE"], [
            (LABEL[row.version], TARGET_LABEL[row.target], *[f"{value:.3f}" for value in (
                row.residual_mean, row.residual_sd, row.residual_p05, row.residual_median, row.residual_p95, row.mae, row.rmse)])
            for row in residuals.itertuples(index=False)]), "",
        "Residuals are observed minus predicted. Positive mean residuals indicate average underprediction. The paired error dependence "
        "was retained in stochastic sampling.", "",
        markdown_table(["Version", "Pairs", "Pearson", "Spearman"], [
            (LABEL[row.version], row.paired_sessions, f"{row.pearson:.4f}", f"{row.spearman:.4f}")
            for row in outputs["paired_residual_correlation"].itertuples(index=False)]), "",
        f"The historical holdout pools used July 1–21, with {base.early_demand_rows:,} bins and {base.early_completed_pairs:,} "
        f"session pairs completed strictly before July 22. {base.early_crossing_pairs} early starts with later completions were excluded. "
        f"The evaluation used {base.late_demand_rows:,} later bins and {base.late_completed_pairs:,} later pairs completed before August 1. "
        "Coverage uses inclusive empirical inverse-CDF 5th and 95th quantiles of the adjusted, floored draws. Demand is evaluated "
        "on pooled historical counts. The original version reproduces Phase 6's archived coverage and interval widths.", "",
        markdown_table(["Version", "Target", "Covered / n", "Coverage", "Gap vs 90%", "Mean width", "Median width", "Mean interval score"], [
            (LABEL[row.version], TARGET_LABEL[row.target], f"{row.covered}/{row.observations}", f"{row.coverage:.2%}",
             f"{row.coverage_gap * 100:+.2f} pp", f"{row.mean_width:.3f}", f"{row.median_width:.3f}",
             f"{row.mean_interval_score:.3f}") for row in coverage.itertuples(index=False)]), "",
        "The interval score adds the width to a penalty of 2 divided by the nominal miss probability times the distance "
        "outside the bounds. Lower scores are preferable within a target. Interpret coverage with width and target units.", "",
        markdown_table(["Version", "Operational late targets", "Coverage", "Mean width (starts)"], [
            (LABEL[row.version], row.observations, f"{row.coverage:.2%}", f"{row.mean_width:.3f}")
            for row in leads.itertuples(index=False)]), "",
        "The operational diagnostic scores only complete A2 blocks issued on or after July 22. Lead-specific results are in "
        "the coverage table. The first and last partial blocks are absent from that comparison.", "",
        markdown_table(["Version", "Target", "Raw bias", "Calibrated bias", "Raw RMSE", "Calibrated RMSE"], [
            (LABEL[version], TARGET_LABEL[target], f"{row[('bias','raw')]:+.3f}", f"{row[('bias','calibrated')]:+.3f}",
             f"{row[('rmse','raw')]:.3f}", f"{row[('rmse','calibrated')]:.3f}") for (version, target), row in bias.iterrows()]), "",
        "Bias is predicted minus observed. Calibrated points average floored draws from the early July pools only. "
        "The final forecast banks use all eligible July observations.", "",
        f"[Coverage]({results_link}/july_interval_coverage.csv) · [Late point bias]({results_link}/raw_vs_calibrated_bias.csv) · "
        f"[Demand autocorrelation]({results_link}/demand_residual_autocorrelation.csv)", "",
        "## Bounded synthetic forecast demonstration", "",
        f"Each version generated {config.scenario_count} stochastic cases at 07:00 and 17:00 on 6 January 2025 for each "
        "of low, normal, high and stress demand, plus a stress case issued at 23:30 crossing midnight. The four existing "
        "forecast modes were exercised. Corresponding banks share forecast seeds, so day-block and count-rounding variates are "
        "matched where the execution paths permit. Different request totals can consume different numbers of vehicle draws. "
        "The independently seeded realised generator reproduced exactly the same requests before and after the demonstration.", "",
        markdown_table(["Version", "Cases", "Requests", "Zero cases", "Mean arrivals per case", "Total requested kWh",
                        "Demand clips", "Energy floors", "Duration floors"], [
            (LABEL[version], group.scenarios.sum(), group.generated_requests.sum(), group.zero_arrival_scenarios.sum(),
             f"{group.actual_mean_arrivals.mean():.2f}", f"{(group.scenario_total_kwh_mean * group.scenarios).sum():.1f}",
             group.demand_intervals_affected.sum(), group.energy_floor_count.sum(), group.duration_floor_count.sum())
            for version, group in stochastic.groupby("version", sort=False)]), "",
        "Demand uses complete July day blocks with same-weekday preference, weekday/weekend fallback and a global fallback. "
        "A midnight crossing draws one block for each forecast date. The original zero clipping and stochastic or cumulative "
        "integer conversion are preserved. Session pairs use the original six-hour support rule, then the full paired pool. "
        f"The minimums are {config.minimum_matching_days} demand days and {config.minimum_residual_subgroup_size} session pairs. "
        f"Energy and duration floors are {config.minimum_energy_kwh:g} kWh and {config.minimum_duration_minutes:g} minute.", "",
        f"The site has {station.charging_points} ports, a {station.station_power_capacity_kw:g} kW site limit, a "
        f"{station.max_charging_point_power_kw:g} kW point limit and efficiency {station.charging_efficiency:g}. Vehicle power options "
        f"are {', '.join(f'{kw:g}' for kw in station.vehicle_power_options_kw)} kW. The original deadline calculation uses feasible "
        f"solo power, the predicted duration proxy and a {station.departure_buffer_minutes}-minute buffer. "
        f"The existing virtual metadata is {context['Location']}, charger class {context['ChargerType']}, operator {context['ChargerCompany']}.", "",
        f"The recorded audits cover {int(audit.check.eq('synthetic_requests').sum())} synthetic cases and {len(simulations)} B1/B2 "
        f"compatibility runs, with {int(audit.violations.sum())} violations. B1 and B2 consume the same first stochastic draw "
        "within each version and condition. These are implementation checks. The outcome differences do not rank realised policies.", "",
        markdown_table(["Version", "Generation calls", "Total generation time (s)", "Median call (s)"], [
            (LABEL[version], len(group), f"{group.generation_seconds.sum():.4f}", f"{group.generation_seconds.median():.4f}")
            for version, group in runtime.groupby("version", sort=False)]), "",
        f"[Forecast banks]({results_link}/forecast_bank_comparison.csv) · [Audit]({results_link}/constraint_audit.csv) · "
        "[PNG and SVG figures](../outputs/figures/ml_experiments/phase12a/)", "",
        "## Limits and controlled integration", "",
        "The July diagnostic is an internal chronological check on a previously studied month. Shared day blocks, adjacent "
        "observations and repeated residual draws limit effective independent evidence. Wide session intervals can achieve high "
        "coverage with limited decision value. Delivered energy and elapsed duration are proxies for synthetic demand and deadlines. "
        "Pointwise historical coverage does not establish joint horizon coverage or an improvement in realised charging control.", "",
        "For Phase 12B, freeze the provider versions, station settings, fitness and forecast seed protocol. Compare versions on "
        "identical realised demand cases and report realised policy metrics separately from interval diagnostics and scenario diversity. "
        "Keep the original Phase 9 provider as the default comparator.", "",
        f"The run took {elapsed:.2f} s through figure export. SHA-256 fingerprints matched for {integrity['file_count']:,} protected "
        f"original and earlier-phase artifacts. [Integrity record]({results_link}/artifact_integrity.json)", "",
        "## Reproduce in Windows CMD", "", "~~~cmd",
        r"cd /d C:\EV_Charging_Optimisation",
        r".venv\Scripts\python.exe -W error -m scripts.calibrate_ml_experiments",
        r'.venv\Scripts\python.exe -W error -m unittest discover -s tests -p "test_ml_experiment_uncertainty.py" -v',
        r".venv\Scripts\python.exe -W error -m unittest discover -s tests", "~~~",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
