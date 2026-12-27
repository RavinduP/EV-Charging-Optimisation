"""Export paired pilot results, explanatory examples and reproducible figures."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.final_evaluation import atomic_write
from src.ga_policies import GENE_NAMES
from src.integration_experiments import OUTCOMES, RUNTIME_COLS
from src.ml_experiments.ga_integration import POLICIES
from src.ml_experiments.pilot_evidence import decision_differences
from src.ml_experiments.reporting import _save, markdown_table


KEYS = ["scenario", "seed", "scenario_id", "method", "model_version", "request_sha256"]
RISK_PAIRS = [(f"G5-{version}", f"G4-{version}") for version in ("O", "R", "E")]
PAIRS = [("G5-E", "G5-O"), ("G5-E", "G5-R"), ("G5-R", "G5-O"), *RISK_PAIRS,
         *((label, "B1") for label in POLICIES if label != "B1")]
COMPARE = tuple(name for name in OUTCOMES if name not in ("arrivals", "constraint_violations", "total_requested_energy_kwh"))
COLOURS = ("#738597", "#4e679c", "#26417c", "#a77048", "#87502d", "#54a294", "#08776f")


def paired_comparisons(runs):
    """Compare matched cases in native units and use percentage points for rates."""
    rows = []
    percentage_points = {"fully_satisfied_percentage", "charging_point_utilization_percentage"}
    for (level, seed), group in runs.groupby(["scenario", "seed"], sort=False):
        by_policy = group.set_index("method")
        if not by_policy.index.is_unique:
            raise ValueError("Expected one result per policy for each paired case.")
        for trial, control in PAIRS:
            a, b = by_policy.loc[trial], by_policy.loc[control]
            if a.request_sha256 != b.request_sha256:
                raise ValueError("Paired comparisons require identical realised requests.")
            for metric in COMPARE:
                left, right = a[metric], b[metric]
                delta = left - right
                unit = "percentage_points" if metric in percentage_points else "native_metric_unit"
                pct = None if unit == "percentage_points" or right == 0 else delta / right * 100
                rows.append(dict(scenario=level, seed=seed, method=trial, reference=control,
                                 request_sha256=a.request_sha256, metric=metric, method_value=left,
                                 reference_value=right, absolute_difference=delta, difference_unit=unit,
                                 percent_difference=pct))
    return pd.DataFrame(rows)


def _write_table(path, table):
    if not isinstance(table, pd.DataFrame):
        records = [{key: json.dumps(value, sort_keys=True) if isinstance(value, (list, tuple, dict)) else value
                    for key, value in row.items()} for row in table]
        table = pd.DataFrame(records)
    atomic_write(path, table.to_csv(index=False, lineterminator="\n").encode("utf-8"))


def write_figures(folder, runs, pairs, station):
    folder.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["svg.hashsalt"] = "cm4607-phase12b"
    charts = (
        ("01_realised_cost", "realized_service_cost", "Realised weighted cost", None),
        ("02_waiting_time", "p95_wait_all_minutes", "P95 waiting time (min)", None),
        ("03_satisfaction", "fully_satisfied_percentage", "Fully satisfied vehicles (%)", 100),
        ("04_unmet_energy", "total_unmet_energy_kwh", "Unmet energy at departure (kWh)", None),
        ("06_peak_power", "peak_charging_power_kw", "Peak allocated power (kW)", station.station_power_capacity_kw),
        ("07_runtime", "total_simulation_seconds", "Simulation wall time (s)", None),
    )
    for name, metric, label, maximum in charts:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
        for ax, (scenario, group) in zip(axes, runs.groupby("scenario", sort=False), strict=True):
            values = group.set_index("method").loc[list(POLICIES), metric]
            ax.bar(values.index, values, color=COLOURS)
            ax.set(title=f"{scenario.capitalize()} demand", ylabel=label)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
            if name == "02_waiting_time":
                mean_wait = group.set_index("method").loc[list(POLICIES), "average_wait_all_minutes"]
                ax.plot(range(len(values)), mean_wait, "o", color="#1c3440", label="Mean wait")
                ax.legend()
            if name == "06_peak_power":
                ax.axhline(maximum, linestyle="--", linewidth=1.3, color="#ab3538", label=f"{maximum:g} kW cap")
                ax.legend()
            if maximum is not None:
                ax.set_ylim(0, maximum * 1.11)
        _save(fig, folder, name)

    risk = pairs.loc[pairs.metric.eq("realized_service_cost") & pairs.method.str.startswith("G5-")
                     & pairs.reference.str.startswith("G4-")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, (scenario, group) in zip(axes, risk.groupby("scenario", sort=False), strict=True):
        ax.bar(["Original", "Control", "Experimental"], group.absolute_difference, color=COLOURS[2::2])
        ax.axhline(0, color="#263e49", linewidth=.9)
        ax.set(title=f"{scenario.capitalize()} demand", ylabel="Realised cost difference (G5 minus G4)")
    _save(fig, folder, "05_risk_aware_minus_neutral")


def _report(path, runs, pairs, request_rows, comparisons, audit, banks, examples, settings, reservation, integrity):
    results_dir = "../outputs/results/ml_experiments/phase12b"
    budget = settings.budget
    station = settings.station
    objective = settings.base.objective
    paired_costs = pairs.loc[pairs.metric.eq("realized_service_cost")]
    peer_count = sum(row["equivalent_peer_checked"] for row in banks) // 2
    lines = [
        "# Phase 12B · Versioned rolling ML–GA pilot", "",
        "This implementation pilot used seed 42 on the two original development demand levels. "
        "Each level reused one saved synthetic realised request set across the seven policies and scheduled every interval "
        "through the final deadline. The three model versions change the forecasts and calibrated residual pools. "
        "Known requests, remaining demand and declared deadlines enter the optimiser through the existing detached station snapshot.", "",
        "## Methods and shared protocol", "",
        markdown_table(["Pilot ID", "Original controller ID", "Model version"], [
            (label, name, version or "Baseline") for label, (name, version) in POLICIES.items()]), "",
        f"B1 uses FCFS with capped equal share. All GA variants reuse the same six DEAP genes in this order "
        f"`{', '.join(GENE_NAMES)}`. Bounds, repair, normalisation, tournament selection, crossover, mutation, elites, "
        "policy decoding and tie-breaking come from the frozen implementation. The forecast cache injects the versioned provider "
        "without a change to the original controller or simulator.", "",
        f"The station uses {station.charging_points} ports, {station.station_power_capacity_kw:g} kW site capacity, "
        f"{station.max_charging_point_power_kw:g} kW point capacity, {station.interval_minutes} min intervals, "
        f"{station.charging_efficiency:g} charging efficiency and vehicle limits {', '.join(str(kw) for kw in station.vehicle_power_options_kw)} kW. "
        f"The search uses population {budget.population_size}, {budget.generations} generations after initialisation, "
        f"{budget.elite_count} elites, tournaments of {budget.tournament_size}, {budget.scenario_count} stochastic cases "
        f"and a maximum arrival horizon of {settings.horizon} minutes. The existing admission cutoff shortens that horizon "
        "and produces an observed-only bank after arrivals are closed. Searches still require contention.", "",
        f"Realised cost is {objective.mean_wait_weight:.2f} × mean wait / {objective.waiting_scale_minutes:g} "
        f"+ {objective.tail_wait_weight:.2f} × P95 wait / {objective.tail_wait_scale_minutes:g} "
        f"+ {objective.unmet_energy_weight:.2f} × unmet energy fraction "
        f"+ {objective.unsatisfied_weight:.2f} × unsatisfied vehicle fraction. G4 minimises mean forecast rollout cost. "
        f"G5 minimises {1 - settings.risk:.2f} × mean + {settings.risk:.2f} × tail, where the tail averages the worst "
        f"ceil({objective.tail_fraction:.2f} × N) rollout costs. With ten scenarios the tail uses the single worst case. "
        "Forecast objectives are conditional search scores. The realised cost uses the actual synthetic day.", "",
        markdown_table(["Demand", "Requests", "Admission closes", "Simulation closes", "Tail (min)"], [
            (row["scenario"], row["requests"], row["admission_stop_exclusive"], row["simulation_end"], f"{row['tail_minutes']:.0f}")
            for row in request_rows]), "",
        f"[Matched request fingerprints]({results_dir}/scenario_fingerprints.csv)", "",
        "## Realised results", "",
        markdown_table(["Demand", "Policy", "Cost", "Mean / P95 / max wait (min)", "Satisfied", "Incomplete / unadmitted",
                        "Requested / delivered / unmet (kWh)", "Port use", "Peak kW / queue"], [
            (row.scenario, row.method, f"{row.realized_service_cost:.5f}",
             f"{row.average_wait_all_minutes:.1f} / {row.p95_wait_all_minutes:.1f} / {row.maximum_wait_minutes:.1f}",
             f"{row.fully_satisfied_vehicles} ({row.fully_satisfied_percentage:.1f}%)",
             f"{row.incomplete_charging_departures} / {row.left_without_admission}",
             f"{row.total_requested_energy_kwh:.1f} / {row.total_delivered_energy_kwh:.1f} / {row.total_unmet_energy_kwh:.1f}",
             f"{row.charging_point_utilization_percentage:.1f}%", f"{row.peak_charging_power_kw:.1f} / {row.peak_waiting_queue_length}")
            for row in runs.itertuples(index=False)]), "",
        markdown_table(["Demand", "Policy", "Reference", "Cost difference", "Relative difference"], [
            (row.scenario, row.method, row.reference, f"{row.absolute_difference:+.6f}",
             "—" if pd.isna(row.percent_difference) else f"{row.percent_difference:+.2f}%")
            for row in paired_costs.itertuples(index=False)]), "",
    ]
    for level in settings.protocol["demand_levels"]:
        row = lambda metric: pairs.loc[pairs.scenario.eq(level) & pairs.method.eq("G5-E")
                                       & pairs.reference.eq("G5-R") & pairs.metric.eq(metric), "absolute_difference"].item()
        lines.append(f"For {level} demand, G5-E minus G5-R had cost {row('realized_service_cost'):+.5f}, "
                     f"P95 wait {row('p95_wait_all_minutes'):+.2f} min, satisfaction {row('fully_satisfied_percentage'):+.2f} pp "
                     f"and unmet energy {row('total_unmet_energy_kwh'):+.2f} kWh.")
    lines += [
        "", "This is one synthetic realisation per level. Differences are descriptive and may change with other request sets. "
        "The expanded fit and recalibration both differ between the refitted and archived versions.", "",
        f"[Run metrics]({results_dir}/pilot_run_metrics.csv) · [All paired effects]({results_dir}/paired_policy_comparisons.csv) "
        "· [Figures](../outputs/figures/ml_experiments/phase12b/)", "",
        "## Decisions, rollout work and verification", "",
        f"Across the pilot, {len(banks)} searches used verified banks. {peer_count} shared G4/G5 contexts agreed on the "
        "bank fingerprint within a model version. Forecast and evolution seeds came from the existing separate namespaces. "
        "Only the chosen first-step admissions and power were applied. Each trace records the controller's power map and the "
        "validated map applied by the simulator.", "",
        markdown_table(["Demand", "Policy", "Searches", "Unique candidates", "Rollouts", "Forecast (s)", "GA (s)", "Simulation (s)"], [
            (row.scenario, row.method, row.optimizations_triggered, row.unique_evaluations, row.scenario_rollouts,
             f"{row.forecast_seconds:.2f}", f"{row.optimizer_seconds:.2f}", f"{row.total_simulation_seconds:.2f}")
            for row in runs.itertuples(index=False)]), "",
        "Forecast time is charged to the policy that builds a bank. Later uses can reuse that bank, so a lower forecast time "
        "alone does not imply faster inference. Total simulation time excludes archive preparation and figure export. "
        "Unique chromosome counts vary because the authoritative GA caches exact repeated candidates.", "",
        f"There are {len(examples)} changed G5 actions in comparisons that share the same observed-state fingerprint. "
        "Only exact matches at the pre-admission boundary were eligible for these examples.", "",
    ]
    for example in sorted(examples, key=lambda row: (-int(row["admissions_changed"]), -row["max_vehicle_power_difference_kw"]))[:4]:
        delta = example["applied_power_difference_kw"]
        largest = max(delta, key=lambda vehicle: abs(delta[vehicle]), default=None)
        detail = f" The largest power change was {delta[largest]:+.3f} kW for `{largest}`." if largest else ""
        lines.append(f"- At {example['issue_time']} under {example['scenario']} demand, {example['method']} versus "
                     f"{example['reference']} selected admissions `{example['admissions']}` versus "
                     f"`{example['reference_admissions']}`.{detail}")
    lines += [
        "", f"The {len(audit)} run audits recorded {sum(row['constraint_violations'] for row in audit)} violations. "
        f"Original-version checks compared {sum(row['decisions_checked'] for row in comparisons):,} decision rows and "
        f"{sum(row['bank_uses_checked'] for row in comparisons)} bank uses across {len(comparisons)} regression records. "
        "The checks include B1, G4-O and G5-O on both archived development days and an independent high-demand "
        "production-default G5 replay. Timing and cache hit order are excluded from equality checks.", "",
        f"[Decision trace]({results_dir}/ga_decision_trace.csv) · [Forecast audit]({results_dir}/forecast_bank_audit.csv) · "
        f"[Constraint audit]({results_dir}/constraint_audit.csv) · [Original behaviour checks]({results_dir}/original_regression_check.csv)", "",
        "## Proposed independent evaluation", "",
        f"The local reservation audit inspected {reservation['scanned']['json']:,} JSON files and "
        f"{reservation['scanned']['csv']:,} CSV files with seed columns. It found {len(reservation['matches'])} prior record files "
        "containing reserved seeds in the inspected scope. The primary Phase 12C contrast is G5-E minus G5-R for realised cost "
        "under stress, with paired bootstrapping over seeds. The proposed study has 280 runs. "
        "[Independent protocol](../docs/ml_ga_independent_protocol.md).", "",
        f"The protected artifact snapshot covers {integrity['file_count']:,} files. "
        f"[Integrity record]({results_dir}/artifact_integrity.json) · [Reservation audit]({results_dir}/reserved_seed_audit.json)", "",
        "## Reproduce in Windows CMD", "", "~~~cmd", r"cd /d C:\EV_Charging_Optimisation",
        r".venv\Scripts\python.exe -W error -m scripts.run_ml_ga_pilot --smoke",
        r".venv\Scripts\python.exe -W error -m scripts.run_ml_ga_pilot",
        r".venv\Scripts\python.exe -W error -m unittest discover -s tests", "~~~", "",
        "Completed policy runs are checksum-verified on resumption. Per-policy attempts record failures and interrupted runs. "
        "Use `--retry-failed` for a retry under the identical saved protocol.",
    ]
    atomic_write(path, ("\n".join(lines) + "\n").encode("utf-8"))


def export_pilot(output, figures, report, settings, payloads, requests, comparisons, banks, reservation, integrity):
    runs = pd.DataFrame(record["metrics"] for record in payloads)
    if len(runs) != 14 or runs.groupby("scenario").request_sha256.nunique().ne(1).any():
        raise ValueError("Expected exactly 14 runs and one shared realised request set per demand level.")
    audit = [record["audit"] for record in payloads]
    decisions = [row for record in payloads for row in record["decisions"]]
    examples = decision_differences(decisions)
    pairs = paired_comparisons(runs)
    outcomes = [*KEYS, *OUTCOMES]
    summary = runs[outcomes].copy()
    summary["n_runs"] = 1
    for name, table in {
        "pilot_run_metrics": runs, "pilot_summary": summary, "paired_policy_comparisons": pairs,
        "constraint_audit": audit, "ga_decision_trace": decisions, "forecast_bank_audit": banks,
        "runtime_summary": runs[[*KEYS, *RUNTIME_COLS, "total_simulation_seconds"]],
        "scenario_fingerprints": requests, "original_regression_check": comparisons, "decision_examples": examples,
    }.items():
        _write_table(output / f"{name}.csv", table)
    write_figures(figures, runs, pairs, settings.station)
    _report(report, runs, pairs, requests, comparisons, audit, banks, examples, settings, reservation, integrity)
