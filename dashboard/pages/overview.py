"""Present the project design and an interactive overview of final service costs."""

import streamlit as st

from dashboard.components import charts
from dashboard.components.layout import demand_selector, evidence_cards, method_steps, research_hero
from dashboard.components.research_evidence import independent_counts
from dashboard.services.research import MODEL_LABELS, load_suite, primary_interpretation
from dashboard.services.results import DataError, short_name


COST = "realized_service_cost"


def show(experiment, results_page):
    research_hero(experiment.station)
    cohort = " and ".join(experiment.cohort)
    cohort_label = "public slow-charging sessions" if experiment.charger_type == 0 else "sessions in the selected cohort"
    violations = int(experiment.audit["constraint_violations"].sum())
    passed = int(experiment.audit["passed"].sum())
    evidence_cards([
        ("Historical sessions", f"{experiment.historical_count:,}",
         f"{experiment.cohort_count:,} {cohort_label}"),
        ("Frozen ML models", str(len(experiment.version.model_ids)), "Historical prediction pipelines"),
        ("Final simulations", f"{len(experiment.runs):,}", f"{len(experiment.methods)} methods · {len(experiment.seeds)} seeds per demand level"),
        ("Constraint violations", f"{violations:,}", f"{passed:,} of {len(experiment.audit):,} runs passed the audit"),
    ])

    st.header("Independent ML–GA evaluation")
    try:
        independent = load_suite("phase12c")
        independent_counts(independent)
        primary = independent.primary
        st.caption(f"Stress-demand G5-E minus G5-R · {primary['mean_difference']:+.6f} realised cost. "
                   f"{primary_interpretation(primary)}")
    except (DataError, OSError) as error:
        st.warning(str(error), title="Independent evaluation unavailable")

    st.header("Original Phase 9 performance by demand")
    controls, details = st.columns([1, 2])
    with controls:
        scenario = demand_selector(experiment, "overview_demand")
    with details:
        st.caption(f"The selected level represents {experiment.demand[scenario]} vehicles per synthetic arrival day. "
                   f"Each method faced the same requests on {len(experiment.seeds)} paired days.")
    figure_column, comparison_column = st.columns([1.7, 1], gap="medium")
    with figure_column, st.container(border=True, key="overview_plot_card"):
        st.subheader("Realised composite service cost")
        st.caption("Mean and 95% seed bootstrap interval · lower is preferred")
        charts.render(charts.mean_chart(experiment.means(scenario, COST, experiment.methods), COST), "overview_cost")
    with comparison_column, st.container(border=True, key="overview_pair_card"):
        method, reference = experiment.primary["method"], experiment.primary["reference"]
        cost = experiment.pair(scenario, method, reference, COST)
        st.subheader(f"{method} vs {reference}")
        if cost is not None:
            crosses_zero = cost["ci_low"] <= 0 <= cost["ci_high"]
            st.metric("Mean service cost", f"{cost['candidate_mean']:.6f}", delta=f"{cost['mean_difference']:+.6f} vs {reference}",
                      delta_color="off" if crosses_zero else "inverse")
            st.caption(f"{reference} mean {cost['reference_mean']:.6f}. Paired 95% interval "
                       f"[{cost['ci_low']:+.6f}, {cost['ci_high']:+.6f}].")
            if cost["ties"] == cost["n_pairs"]:
                st.write("The recorded costs tied on every matched day at this demand level.")
            elif crosses_zero:
                st.write("The interval includes zero, so the direction of the cost difference is uncertain.")
        satisfaction = experiment.pair(scenario, method, reference, "fully_satisfied_percentage")
        if satisfaction is not None:
            st.metric("Fully satisfied", f"{satisfaction['candidate_mean']:.2f}%",
                      delta=f"{satisfaction['mean_difference']:+.2f} percentage points vs {reference}")
        st.page_link(results_page, label="Explore experimental results", icon=":material/arrow_forward:")

    st.header("How the system works")
    method_steps()
    st.caption("Recorded sessions → calendar and session models → uncertainty scenarios → rolling GA → "
               "queue admission and power allocation → realised service evaluation. The simulator supplies the next observed state. "
               "Future actual arrivals come from a separate synthetic request generator.")
    st.write("Forecast providers: " + ", ".join(MODEL_LABELS.values()) + ". The original provider is the operational default.")
    st.caption("The counts above describe simulation evidence. Software verification is reported separately.")
    st.caption(f"Historical cohort · charger class {experiment.charger_type}, {cohort}. "
               "Observed charging sessions inform the simulator's arrival and charging assumptions.")
    with st.expander("Method IDs"):
        st.dataframe([{"ID": short_name(method), "Method": method} for method in experiment.methods],
                     hide_index=True, width="stretch")
