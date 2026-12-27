"""Shared displays for independent results, primary inference and study workload."""

import pandas as pd
import streamlit as st

from dashboard.components import charts
from dashboard.components.layout import evidence_cards
from dashboard.services.research import COST, primary_interpretation


def independent_counts(suite):
    evidence_cards([
        ("Completed simulations", f"{len(suite.runs):,}", f"{len(suite.seeds)} reserved seeds per demand level"),
        ("Matched scenario groups", f"{len(suite.scenarios):,}", "Shared realised request sets"),
        ("Policies", str(len(suite.methods)), "One FCFS and six GA variants"),
        ("Optimisation searches", f"{suite.runs.optimizations_triggered.sum():,}", "Rolling decisions with contention"),
        ("Candidate evaluations", f"{suite.runs.unique_evaluations.sum():,}", "Unique within each search"),
        ("Forecast scenario rollouts", f"{suite.runs.scenario_rollouts.sum():,}", "Simulated futures during search"),
        ("Physical violations", f"{suite.audit.constraint_violations.sum():,}", f"{suite.audit.passed.sum():,} runs passed"),
    ])


def primary_comparison(suite):
    result = suite.primary
    st.subheader("Primary comparison · G5-E vs G5-R under stress")
    relative = result["relative_improvement_percent"]
    evidence_cards([
        ("Experimental mean cost", f"{result['candidate_mean']:.6f}", "G5-E"),
        ("Refitted control mean cost", f"{result['reference_mean']:.6f}", "G5-R"),
        ("Mean paired difference", f"{result['mean_difference']:+.6f}", "Experimental minus control"),
        ("Median paired difference", f"{result['median_difference']:+.6f}", "Across the matched seeds"),
        ("95% paired interval", f"[{result['ci_low']:+.6f}, {result['ci_high']:+.6f}]", "Seed-level bootstrap"),
        ("Matched pairs", str(result["n_pairs"]), "Same realised requests within each seed"),
        ("Wins / ties / losses", f"{result['wins']} / {result['ties']} / {result['losses']}", "Experimental versus control"),
        ("Relative cost reduction", f"{relative:+.3f}%" if relative is not None else "Unavailable", "Relative to control mean"),
    ])
    st.info(primary_interpretation(result))
    st.caption("Negative differences favour G5-E. This preregistered comparison uses the stress-demand seed pairs.")
    charts.render(charts.paired_chart(pd.DataFrame([result]), COST), "independent_primary_ci",
                  alt="Primary paired cost interval for G5-E minus G5-R with zero marked.")
    chosen = suite.seed_pairs[suite.seed_pairs["is_primary"]]
    charts.render(charts.primary_seed_chart(chosen), "independent_primary_seeds",
                  alt="Realised cost difference for each of the twenty matched stress-demand seeds.")


def risk_comparison(suite, level):
    st.subheader("Risk and operational trade-offs")
    table = suite.risk.loc[suite.risk.scenario.eq(level) & suite.risk.method.ne("B1")]
    st.caption("G5's forecast objective includes the mean of the worst 10% of its forecast rollouts. "
               "The realised worst-decile estimate below averages the two highest-cost completed runs for each policy.")
    fields = {"method": "Policy", "mean_cost": "Mean cost", "worst_tail_mean_cost": "Worst-two mean",
              "max_cost": "Maximum cost", "p90_cost": "P90 cost", "tail_n": "Tail runs"}
    st.dataframe(table[list(fields)].rename(columns=fields), hide_index=True,
                 alt="Realised cost tails for corresponding original, refitted and experimental G4 and G5 policies.")
    intervals = suite.paired
    same_version = intervals["method"].str.startswith("G5-") & intervals["reference"].eq(
        intervals["method"].str.replace("G5-", "G4-", regex=False))
    metrics = {"realized_service_cost": "Cost", "average_wait_all_minutes": "Mean wait (min)",
               "p95_wait_all_minutes": "P95 wait (min)", "fully_satisfied_percentage": "Fully satisfied (pp)",
               "total_unmet_energy_kwh": "Unmet energy (kWh)"}
    filtered = intervals[intervals.scenario.eq(level) & same_version & intervals.metric.isin(metrics)]
    labels = {"method": "G5 policy", "reference": "G4 reference", "mean_difference": "Mean difference",
              "ci_low": "95% lower", "ci_high": "95% upper", "metric": "Measure"}
    st.dataframe(filtered[list(labels)].replace({"metric": metrics}).rename(columns=labels),
                 hide_index=True, alt="Exploratory matched G5 minus G4 cost, wait, satisfaction and unmet-energy differences.")
