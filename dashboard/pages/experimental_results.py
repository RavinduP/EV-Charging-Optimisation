"""Explore final seed-level results and the precomputed statistical comparisons."""

import streamlit as st

from dashboard.components import charts
from dashboard.components.layout import demand_selector, evidence_cards, method_label
from dashboard.components.research_evidence import primary_comparison, risk_comparison
from dashboard.services.research import SUITE_LABELS, load_suite
from dashboard.services.results import DataError, METRICS, short_name


CORE_METRICS = ("realized_service_cost", "fully_satisfied_percentage", "average_wait_all_minutes",
                "p95_wait_all_minutes", "total_unmet_energy_kwh", "total_simulation_seconds")


def _outcomes(experiment, scenario, methods, metric_key):
    metric = METRICS[metric_key]
    frame = experiment.means(scenario, metric_key, methods)
    st.subheader(metric.label)
    st.caption(f"{metric.preferred} is preferred. Points are means across {len(experiment.seeds)} "
               "held-out seeds with 95% bootstrap intervals.")
    charts.render(charts.mean_chart(frame, metric_key), "result_means")
    table = experiment.summary[experiment.summary["scenario"].eq(scenario)
                               & experiment.summary["metric"].isin(CORE_METRICS)]
    columns = {key: METRICS[key].axis_label for key in CORE_METRICS}
    display = table.pivot(index="method", columns="metric", values="mean").loc[methods, list(CORE_METRICS)].rename(columns=columns)
    display.index = display.index.map(method_label)
    display.index.name = "Method"
    st.dataframe(display.reset_index(), hide_index=True, width="stretch", column_config={
        columns[key]: st.column_config.NumberColumn(format=f"%.{METRICS[key].digits}f") for key in CORE_METRICS
    })


def _seed_outcomes(experiment, scenario, methods, metric_key):
    frame = experiment.runs[experiment.runs["scenario"].eq(scenario) & experiment.runs["method"].isin(methods)]
    metric = METRICS[metric_key]
    st.subheader("Outcomes by simulation seed")
    st.caption(f"{metric.preferred} is preferred. Each seed identifies a matched synthetic charging day.")
    charts.render(charts.seed_chart(frame, metric_key), "result_seeds")
    wide = frame.pivot(index="seed", columns="method", values=metric_key).loc[:, methods].rename(columns=short_name)
    st.dataframe(wide, width="stretch", height=270)


def _paired(experiment, scenario, methods, metric_key):
    source = st.selectbox("Saved comparison set", ("All prespecified comparisons", "Forecasting and search ablations"),
                          key="paired_source")
    rows = experiment.paired if source == "All prespecified comparisons" else experiment.ablations
    codes = {short_name(method) for method in methods}
    paired = rows[rows["scenario"].eq(scenario) & rows["metric"].eq(metric_key)
                  & rows["method"].isin(codes) & rows["reference"].isin(codes)]
    if paired.empty:
        st.info("There is no archived comparison for this selection. Choose a service metric and include both methods in a saved pair.")
        return
    metric = METRICS[metric_key]
    sign = "Above" if metric.preferred == "Higher" else "Below"
    st.subheader("Paired differences across matched seeds")
    st.caption(f"{sign} zero favours the first method. Intervals are 95% paired bootstrap intervals. "
               "Secondary comparisons are exploratory.")
    charts.render(charts.paired_chart(paired, metric_key), "result_pairs")
    table = paired[["method", "reference", "n_pairs", "mean_difference", "ci_low", "ci_high", "wins", "ties", "losses"]]
    table = table.rename(columns={"method": "Method", "reference": "Reference", "n_pairs": "Paired seeds",
                                  "mean_difference": f"Mean difference ({paired['units'].iloc[0]})",
                                  "ci_low": "95% lower", "ci_high": "95% upper", "wins": "Wins", "ties": "Ties", "losses": "Losses"})
    st.dataframe(table, hide_index=True, width="stretch")


def _runtime_and_audit(experiment, scenario, methods):
    st.subheader("Simulation runtime")
    st.caption("Lower is preferred. These wall-clock measurements include forecast and optimisation work. "
               "The recorded maximum can include host delays.")
    log = st.checkbox("Use a logarithmic time axis", value=True, key="runtime_log")
    runtime = experiment.runtime[experiment.runtime["scenario"].eq(scenario)].set_index("method").loc[methods].reset_index()
    charts.render(charts.runtime_chart(runtime, log=log), "result_runtime")
    runtime_table = runtime[["method", "mean_run_seconds", "max_run_seconds", "mean_trigger_percentage",
                             "total_unique_evaluations", "total_scenario_rollouts"]].copy()
    runtime_table["method"] = runtime_table["method"].map(method_label)
    st.dataframe(runtime_table.rename(columns={"method": "Method", "mean_run_seconds": "Mean wall time (s)",
                 "max_run_seconds": "Maximum wall time (s)", "mean_trigger_percentage": "Boundaries searched (%)",
                 "total_unique_evaluations": "Unique evaluations", "total_scenario_rollouts": "Forecast rollouts"}),
                 hide_index=True, width="stretch")
    st.subheader("Physical constraint audit")
    audit = experiment.audit[experiment.audit["scenario"].eq(scenario) & experiment.audit["method"].isin(methods)]
    passed = int(audit["passed"].sum())
    evidence_cards([
        ("Runs audited", f"{len(audit):,}", f"{len(methods)} selected methods"),
        ("Runs passed", f"{passed:,}", "Deadline, occupancy, power and energy checks"),
        ("Violations", f"{audit['constraint_violations'].sum():,}", "Across the selected runs"),
    ])
    checks = [
        ("Departure deadlines", "deadlines_ok"), ("Charging-port occupancy", "occupancy_ok"),
        ("Vehicle and port power", "point_vehicle_power_ok"), ("Station power", "station_power_ok"),
        ("Energy accounting", "energy_accounting_ok"), ("Shared requests", "requests_match"),
        ("Matched time windows", "observation_window_matches"), ("Simulator audit", "simulator_audit_ok"),
    ]
    with st.expander("Audit breakdown"):
        st.dataframe([{"Check": label, "Passed": int(audit[column].sum()), "Audited": len(audit)}
                      for label, column in checks], hide_index=True, width="stretch")


def _original(experiment):
    st.write("Compare realised charging outcomes on the saved, held-out simulation days.")
    scenario_col, metric_col, method_col = st.columns([1, 1.3, 1.65])
    with scenario_col:
        scenario = demand_selector(experiment, "results_demand")
    with metric_col:
        metric_key = st.selectbox("Metric", list(METRICS), format_func=lambda key: METRICS[key].label, key="results_metric")
    with method_col:
        defaults = [method for method in experiment.methods if short_name(method) in ("B1", "G4", "G5")]
        methods = st.multiselect("Algorithms", experiment.methods, default=defaults or experiment.methods[:3],
                                 format_func=short_name, key="results_methods",
                                 help="Full policy names are shown in the outcomes table and on Research Overview.")
    if not methods:
        st.info("Select one or more algorithms to display results.")
        return
    means, seeds, pairs, runtime = st.tabs(["Outcomes", "Seed-level comparison", "Paired differences", "Runtime & audit"])
    with means:
        _outcomes(experiment, scenario, methods, metric_key)
    with seeds:
        _seed_outcomes(experiment, scenario, methods, metric_key)
    with pairs:
        _paired(experiment, scenario, methods, metric_key)
    with runtime:
        _runtime_and_audit(experiment, scenario, methods)
    _downloads(experiment, "phase9", scenario, methods)


def _filter(table, scenario, policies):
    return table[table["scenario"].eq(scenario) & table["method"].isin(policies)]


def _downloads(suite, key, scenario, methods):
    with st.container(horizontal=True):
        for description, source in (("summary", suite.summary), ("run-level results", suite.runs)):
            filtered = _filter(source, scenario, methods)
            name = description.replace(" ", "_")
            st.download_button(f"Download filtered {description}", filtered.to_csv(index=False), mime="text/csv",
                               file_name=f"{key}_{scenario}_{name}.csv", key=f"{key}_{name}_download", on_click="ignore")


def _versioned(suite):
    pilot = suite.key == "phase12b"
    if pilot:
        st.caption("Development pilot · seed 42 · one realised day per demand level. Results are descriptive.")
    else:
        st.caption(f"Independent simulation evaluation · {len(suite.seeds)} reserved seeds per level. "
                   "Pairs always use the same realised requests within this study.")
    with st.expander("Policy legend"):
        st.write("B1 is first-come, first-served with capped equal-share charging. G4 is risk-neutral and G5 is risk-aware. "
                 "O uses original ML, R uses the matched refitted controls, and E uses the selected experimental ML.")
    left, middle, right = st.columns([1, 1.3, 1.55])
    with left:
        scenario = demand_selector(suite, f"{suite.key}_demand")
    with middle:
        metric = st.selectbox("Metric", list(METRICS), format_func=lambda name: METRICS[name].label, key=f"{suite.key}_metric")
    with right:
        methods = st.multiselect("Policies", suite.methods, default=suite.methods, key=f"{suite.key}_methods")
    if not methods:
        st.info("Select one or more policies to display filtered results.")
    labels = ["Outcomes", "Seed-level results", "Paired differences", "Runtime & audit"]
    if not pilot:
        labels.append("Primary comparison & risk")
    tabs = st.tabs(labels)
    if not pilot:
        with tabs[-1]:
            primary_comparison(suite)
            risk_comparison(suite, scenario)
    if not methods:
        return
    measure = METRICS[metric]
    selected = _filter(suite.runs, scenario, methods)
    with tabs[0]:
        frame = suite.means(scenario, metric, methods)
        st.subheader(measure.label)
        st.caption("One value per policy from the development seed." if pilot else
                   "Saved means and 95% seed-bootstrap intervals. Paired effects are shown separately.")
        figure = (charts.points(frame, "method", "mean", measure.axis_label) if pilot else charts.mean_chart(frame, metric))
        if metric == "peak_charging_power_kw":
            figure.update_xaxes(rangemode="tozero")
        charts.render(figure, f"{suite.key}_means", alt=f"Saved {measure.label.lower()} for selected {scenario}-demand policies.")
        table = _filter(suite.summary, scenario, methods)
        outcomes = table.pivot(index="method", columns="metric", values="mean").loc[list(methods), list(METRICS)]
        st.dataframe(outcomes.rename(columns={name: item.axis_label for name, item in METRICS.items()}),
                     alt="Saved outcome means by policy, including service, power utilisation and runtime.")
        _downloads(suite, suite.key, scenario, methods)
    with tabs[1]:
        st.subheader("Outcomes by simulation seed")
        if not pilot:
            charts.render(charts.seed_chart(selected, metric), f"{suite.key}_seed_chart",
                          alt=f"{measure.label} for each matched simulation seed and selected policy.")
        st.dataframe(selected[["seed", "method", *METRICS]], hide_index=True,
                     alt="Run-level outcome metrics for the selected demand and policies.")
    with tabs[2]:
        pairs = _filter(suite.paired, scenario, methods)
        pairs = pairs[pairs.metric.eq(metric) & pairs.reference.isin(methods)]
        if pairs.empty:
            st.info("No saved comparison for this metric and policy selection. Select both policies from a saved contrast.")
        else:
            st.caption(("One matched development case per difference." if pilot else "Exploratory 95% paired bootstrap intervals.")
                       + f" {'Positive' if measure.preferred == 'Higher' else 'Negative'} differences favour the first policy.")
            if not pilot:
                charts.render(charts.paired_chart(pairs, metric), f"{suite.key}_pairs",
                              alt="Saved within-study differences and paired intervals with zero marked.")
            columns = ["method", "reference", "mean_difference", "units"]
            if not pilot:
                columns += ["ci_low", "ci_high", "n_pairs", "wins", "ties", "losses"]
            st.dataframe(pairs[columns], hide_index=True, alt="Saved within-study matched policy effects for the selected metric.")
    with tabs[3]:
        st.subheader("Simulation runtime and physical audit")
        runtime = _filter(suite.runtime, scenario, methods)
        if not pilot:
            charts.render(charts.runtime_chart(runtime, log=True), f"{suite.key}_runtime",
                          alt="Mean and maximum saved simulation wall time by policy on a logarithmic scale.")
        st.dataframe(runtime, hide_index=True, alt="Saved simulation timings, optimisation workload and forecast rollouts.")
        audit = _filter(suite.audit, scenario, methods)
        evidence_cards([("Runs audited", f"{len(audit):,}", "Selected policies"),
                        ("Passed", f"{audit.passed.sum():,}", "Saved physical checks"),
                        ("Violations", f"{audit.constraint_violations.sum():,}", "Across the selection")])


def show(experiment):
    st.title("Experimental results")
    key = st.selectbox("Evaluation suite", list(SUITE_LABELS), format_func=SUITE_LABELS.__getitem__, key="result_suite")
    try:
        suite = load_suite(key, original=experiment)
    except (DataError, OSError) as error:
        st.error(str(error), title=f"{SUITE_LABELS[key]} unavailable")
        return
    if key == "phase9":
        _original(suite)
    else:
        _versioned(suite)
