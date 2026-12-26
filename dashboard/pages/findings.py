"""Explain the evidence and limits of the frozen research evaluation."""

import streamlit as st

from dashboard.components import charts
from dashboard.components.layout import evidence_cards
from dashboard.services.results import METRICS, short_name


COST = "realized_service_cost"
HISTORICAL_TASKS = {
    "demand_lag": ("A1 · Session starts with lags", "starts / 15 min"),
    "demand_calendar": ("A2 · Calendar session starts", "starts / 15 min"),
    "energy": ("B · Delivered energy", "kWh"),
    "duration": ("C · Elapsed session duration", "min"),
}


def _effect(row, digits):
    return f"{row['mean_difference']:+.{digits}f} [{row['ci_low']:+.{digits}f}, {row['ci_high']:+.{digits}f}]"


def _interval_statement(row, metric_key):
    if row["ci_low"] <= 0 <= row["ci_high"]:
        return "The 95% paired interval includes zero, so the direction of the average difference is uncertain."
    prefers_positive = METRICS[metric_key].preferred == "Higher"
    favoured = row["method"] if (row["ci_low"] > 0) == prefers_positive else row["reference"]
    return f"The 95% paired interval favours {favoured} for this endpoint."


def _primary(experiment):
    design = experiment.primary
    scenario, candidate, reference, metric_key = (design[key] for key in ("scenario", "method", "reference", "metric"))
    row = experiment.pair(scenario, candidate, reference, metric_key)
    if row is None:
        st.info("The registered primary contrast is unavailable in this archive.")
        return
    metric = METRICS[metric_key]
    st.subheader(f"Primary comparison · {candidate} versus {reference} under {scenario} demand")
    evidence_cards([
        (f"{candidate} mean", f"{row['candidate_mean']:.6f}", metric.label),
        (f"{reference} mean", f"{row['reference_mean']:.6f}", "FCFS with capped equal share" if reference == "B1" else metric.label),
        ("Paired mean difference", f"{row['mean_difference']:+.6f}", f"{candidate} minus {reference} · {int(row['n_pairs'])} matched days"),
    ])
    st.info(f"Paired effect {_effect(row, 6)}. {_interval_statement(row, metric_key)}")
    st.markdown(f"**{candidate} wins on {int(row['wins'])} of {int(row['n_pairs'])} matched days.** "
                f"The comparison records {int(row['ties'])} ties and {int(row['losses'])} losses.")
    details = []
    for key, label, unit in (
        ("fully_satisfied_percentage", "Fully satisfied", "percentage points"),
        ("average_wait_all_minutes", "Mean wait", "min"),
        ("p95_wait_all_minutes", "P95 wait", "min"),
        ("total_unmet_energy_kwh", "Unmet energy", "kWh"),
    ):
        comparison = experiment.pair(scenario, candidate, reference, key)
        if comparison is not None:
            details.append({"Service outcome": label, "Unit": unit, "Mean difference": comparison["mean_difference"],
                            "95% lower": comparison["ci_low"], "95% upper": comparison["ci_high"]})
    if details:
        st.markdown("**Service trade-offs**")
        st.caption(f"Each difference is {candidate} minus {reference}. Shorter mean waits and longer tail waits can occur together.")
        st.dataframe(details, hide_index=True, width="stretch", column_config={
            key: st.column_config.NumberColumn(format="%+.2f") for key in ("Mean difference", "95% lower", "95% upper")
        })


def _forecasting(experiment):
    st.header("Forecast quality and downstream impact")
    historical = experiment.historical
    selected = historical[historical["selected"] & historical["partition"].eq("test") & historical["subset"].eq("all")]
    rows = []
    for row in selected.itertuples(index=False):
        label, unit = HISTORICAL_TASKS.get(row.task, (row.task, "model units"))
        rows.append({"Prediction target": label, "Units": unit, "Test rows": row.n, "MAE": row.mae, "RMSE": row.rmse,
                     "R²": row.r2})
    st.dataframe(rows, hide_index=True, width="stretch", column_config={
        "MAE": st.column_config.NumberColumn(format="%.4f"), "RMSE": st.column_config.NumberColumn(format="%.4f"),
        "R²": st.column_config.NumberColumn(format="%.4f"),
    })
    st.caption("Historical test-set scores. R² describes explained variance. MAE and RMSE are in the units of each target.")
    baseline = historical[historical["task"].eq("demand_calendar") & historical["model_id"].eq("weekday_slot_mean")
                           & historical["partition"].eq("test") & historical["subset"].eq("all")]
    calendar = selected[selected["task"].eq("demand_calendar")]
    if len(baseline) == len(calendar) == 1:
        ref, ml = baseline.iloc[0], calendar.iloc[0]
        st.write(f"The calendar model's historical test R² was {ml['r2']:.3f}. "
                 f"Its RMSE was {ml['rmse']:.4f} starts per interval, compared with {ref['rmse']:.4f} "
                 "for the weekday-slot statistical reference.")
        if selected["r2"].max() < 0.1:
            st.write("The selected models explained little variation in their historical test targets.")
    ablations = experiment.ablations
    subset = ablations[ablations["scenario"].eq("stress") & ablations["metric"].eq(COST)
                       & ablations["question"].isin(["RQ2", "RQ3", "RQ4", "RQ5", "RQ6"])]
    if not subset.empty:
        st.subheader("Stress-day forecast and risk ablations")
        st.caption("Realised service costs. Each 95% interval uses paired seeds. Negative values favour the first method.")
        charts.render(charts.paired_chart(subset, COST), "finding_ablations")
    raw = experiment.pair("stress", "G2", "G0", COST, source="ablations")
    statistical = experiment.pair("stress", "G2", "G1", COST, source="ablations")
    if raw is not None and statistical is not None:
        st.write(f"Adding raw ML forecasts changed mean stress cost by {_effect(raw, 6)} versus G0 "
                 f"and {_effect(statistical, 6)} versus G1.")
        if all(row["ci_low"] <= 0 <= row["ci_high"] for row in (raw, statistical)):
            st.write("Both intervals include zero. These comparisons provide limited evidence that the ML forecasts improved realised service.")
    risk = experiment.pair("stress", "G5", "G4", COST, source="ablations")
    if risk is not None:
        st.write(f"Risk-neutral G4 averaged **{risk['reference_mean']:.6f}** stress cost, and risk-aware G5 averaged "
                 f"**{risk['candidate_mean']:.6f}**. The exploratory paired G5 − G4 effect was {_effect(risk, 6)}. "
                 "These estimates come from one station design and a finite forecast bank.")


def _compute(experiment):
    st.header("Computational cost")
    summary = experiment.summary
    typical = summary[summary["scenario"].eq("stress") & summary["metric"].eq("total_simulation_seconds")].copy()
    typical["code"] = typical["method"].map(short_name)
    medians = typical.set_index("code")["median"]
    if {"B1", "G0", "G5"} <= set(medians.index):
        st.write(f"Median stress-run wall time was **{medians['B1']:.3f} s** for B1, **{medians['G0']:.2f} s** for the "
                 f"observed-only GA and **{medians['G5']:.2f} s** for the uncertainty-aware GA. "
                 "The stochastic policies evaluate several plausible futures at each search. "
                 "Wall-clock measurements include host delays.")
    comparator = experiment.pair("stress", "R5", "G5", COST, source="random")
    if comparator is not None:
        st.subheader("Separate rolling random-search comparison")
        st.write(f"Across {int(comparator['n_pairs'])} matched stress days, the archived mean cost difference "
                 f"R5 − G5 was {_effect(comparator, 6)}. {_interval_statement(comparator, COST)} "
                 "Unique evaluation budgets were matched against a shadow GA at each random-search decision context.")


def show(experiment):
    st.title("Research findings")
    st.write("What the held-out simulations show about service, forecasting and computational effort.")
    _primary(experiment)
    _forecasting(experiment)
    _compute(experiment)
    st.header("Scope and limitations")
    st.markdown(
        "- The historical dataset records charging sessions. Waiting queues and departure deadlines are synthetic.\n"
        "- Results describe one virtual station with fixed limits and a calibrated request generator. "
        "The evaluation provides evidence for that simulation setting.\n"
        "- Each demand level has a finite set of held-out days. Forecast residuals come from July, and "
        "the rolling stochastic tail can be driven by a single forecast case.\n"
        "- Customer satisfaction, long waits, energy shortfall and computation can favour different methods."
    )
