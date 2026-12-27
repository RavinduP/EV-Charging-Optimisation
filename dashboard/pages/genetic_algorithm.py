"""Show the saved DEAP demonstration and an optional bounded rerun."""

import plotly.graph_objects as go
import streamlit as st

from dashboard.components import charts
from dashboard.components.layout import evidence_cards
from dashboard.services.demonstrations import (
    GA_ARCHIVE, archived_ga, frozen_forecaster, quick_ga_demo, uses_original_models, validate_development_seed,
)
from dashboard.services.results import ROOT, _json
from src.entities import StationConfig
from src.ga_policies import GENE_NAMES


@st.cache_data(max_entries=3, show_spinner=False)
def _saved_ga(directory, signature):
    return archived_ga(directory)


def _weights(result):
    st.subheader("Six policy-weight genes")
    st.caption("Each real-valued gene is bounded between 0 and 1. The policy normalises queue and power weights separately.")
    queue, power = st.columns(2)
    for column, category, indices in ((queue, "Queue priorities", range(3)), (power, "Power allocation", range(3, 6))):
        labels = [GENE_NAMES[index].split("_", 1)[1].replace("_", " ").capitalize() for index in indices]
        figure = charts.light_figure()
        for label, values, color in (("Initial", result.initial, "#7795ab"), ("Best GA", result.best, charts.TEAL)):
            figure.add_bar(y=labels, x=[values[index] for index in indices], name=label, marker_color=color, orientation="h")
        figure.update_layout(height=238, barmode="group", xaxis=dict(title="Raw gene weight", range=[0, 1], automargin=True),
                             margin=dict(l=16, r=8, t=37, b=36), legend=dict(orientation="h", y=1.14),
                             yaxis=dict(autorange="reversed", automargin=True))
        with column:
            st.markdown(f"**{category}**")
            charts.render(figure, f"ga_weights_{indices.start}", alt=f"Initial and best chromosome weights for {category.lower()}.")


def _convergence(result):
    st.subheader("Convergence")
    st.caption("Generation zero is the initial population. Fitness is minimised over a fixed forecast bank.")
    history = result.history
    charts.render(charts.lines(history["generation"], {
        "Population mean": (history["mean_fitness"], charts.BLUE),
        "Best so far": (history["best_so_far"], charts.TEAL),
    }, "Generation", "Forecast-bank fitness"), "ga_convergence",
        alt="Population mean fitness and best-so-far fitness by generation.")


def _decisions(result):
    st.subheader("First-step decisions")
    admissions = result.decisions[result.decisions["decision"].eq("admit")].sort_values("queue_rank")
    power = result.decisions[result.decisions["decision"].eq("power")]
    if admissions.empty:
        st.caption("The best chromosome proposed no new admissions at this boundary.")
    else:
        st.markdown("**Queue admissions in order**")
        st.dataframe(admissions[["queue_rank", "vehicle_id"]].rename(columns={
            "queue_rank": "Order", "vehicle_id": "Vehicle"}), hide_index=True, alt="Ordered first-step admissions.")
    figure = charts.light_figure(go.Bar(x=power["vehicle_id"].tolist(), y=power["power_kw"].tolist(), marker_color=charts.TEAL))
    figure.update_layout(height=265, margin=dict(l=57, r=8, t=10, b=42),
                         yaxis=dict(title="Allocated power (kW)", automargin=True),
                         xaxis=dict(title="Vehicle", automargin=True))
    st.caption(f"Total first-step charging allocation {power['power_kw'].sum():.2f} kW.")
    charts.render(figure, "ga_first_power", alt="Charging power allocated to each vehicle at the first decision boundary.")


def _operators(config):
    with st.expander("Selection, crossover, mutation, elitism and repair"):
        st.markdown(
            f"- **Selection.** A tournament of {config['tournament_size']} favours lower-fitness candidates.\n"
            f"- **Crossover.** Arithmetic crossover mixes each pair of real-valued genes using a random coefficient. "
            f"Probability {config['crossover_probability']:.0%} per pair.\n"
            f"- **Mutation.** Gaussian perturbation has standard deviation {config['mutation_sigma']:g}. "
            f"The mutation probability is {config['mutation_probability']:.0%} per individual and "
            f"{config['gene_mutation_probability']:.0%} per gene within a selected individual.\n"
            f"- **Elitism.** The best {config['elite_count']} candidates carry forward to the next generation.\n"
            "- **Repair.** Each gene is clipped to its legal range after crossover or mutation. "
            "The existing simulator enforces the physical constraints when evaluating decoded decisions."
        )
        objective = config["objective"]
        st.caption(f"The objective puts {objective['risk_weight']:.0%} weight on the mean of the worst "
                   f"{objective['tail_fraction']:.0%} of scenario costs, rounding the tail count up.")


def _report(result):
    top = result.scores[result.scores["method"].eq("GA")].iloc[0]
    config = result.config
    st.caption(f"Forecast issue {result.issue} · seed {config['random_seed']} · population {config['population_size']} · "
               f"{config['generations']} generations")
    evidence_cards([
        ("Best fitness", f"{top['fitness']:.6f}", "Lower is preferred"),
        ("Worst-tail cost", f"{top['tail_cost']:.6f}", f"From {result.scenarios} forecast cases"),
        ("Unique evaluations", f"{result.evaluations:,}", "DEAP chromosome evaluations"),
        ("Optimiser wall time", f"{result.seconds:.2f} s", "Measured during the GA search"),
    ])
    _weights(result)
    _convergence(result)
    st.subheader("Forecast-bank fitness comparisons")
    st.caption("The scores describe this decision context and its forecast cases.")
    st.dataframe(result.scores.rename(columns={"method": "Policy", "fitness": "Fitness", "mean_cost": "Mean scenario cost",
                 "tail_cost": "Worst-tail cost"}), hide_index=True,
                 alt="Forecast fitness, mean scenario cost and worst-tail cost for each comparison policy.")
    _decisions(result)
    _operators(config)


def _quick(experiment):
    st.caption("Uses the Phase 7 quick preset and the same congested station fixture. Results stay in this session.")
    with st.form("ga_quick_form"):
        seed = st.number_input("Development seed", min_value=0, value=42, step=1, required=True, key="ga_demo_seed",
                               help="Seeds 1000–1019 and 2000–2019 are reserved for evaluation.")
        run = st.form_submit_button("Run quick GA demonstration", type="primary", icon=":material/play_arrow:", key="ga_demo_run")
    state_key = f"{experiment.version.key}_quick_ga"
    if run:
        progress = st.progress(0.05, text="Preparing the quick benchmark")
        try:
            validate_development_seed(seed)
            station = StationConfig.from_json(experiment.version.station_config)
            generator = frozen_forecaster(experiment.version, station)
            st.session_state[state_key] = quick_ga_demo(
                station, generator, seed, progress=lambda value, label: progress.progress(value, text=label))
        except (OSError, ValueError, RuntimeError) as error:
            st.error(str(error), title="Quick demonstration could not finish")
        finally:
            progress.empty()
    result = st.session_state.get(state_key)
    if result is not None:
        _report(result)


def show(experiment):
    st.title("Genetic algorithm")
    st.write("Inspect how DEAP evolved queue and charging weights for an observable station state.")
    with st.expander("Rolling G4 and G5 fitness"):
        rolling = _json(ROOT / "config/rolling_config.json")
        budget = rolling["budgets"]["rolling"]
        objective = _json(ROOT / "config/ga_config.json")["objective"]
        risk = rolling["risk_weight"]
        st.write(f"The frozen rolling budget uses {budget['population_size']} candidates, {budget['generations']} generations "
                 f"and {budget['scenario_count']} forecast scenarios while new arrivals are possible.")
        st.write("**G4 risk-neutral.** Fitness is the mean service cost across the forecast scenarios.")
        st.write(f"**G5 risk-aware.** Fitness combines {1-risk:.0%} mean cost and {risk:.0%} upper-tail cost. "
                 f"The tail averages the worst {objective['tail_fraction']:.0%} of forecast cases, rounding up.")
        st.caption("The controller searches at a contention boundary and applies only the first admission and allocation decision. "
                   "Forecast fitness scores synthetic futures. Realised service cost scores the completed simulation. "
                   "The simulator checks port availability, power limits, energy and deadlines.")
    if not uses_original_models(experiment.version):
        st.info("This demonstration is registered with the original Phase 7 models and calibration artifacts.")
        return
    view = st.radio("GA demonstration", ["Saved Phase 7 comparison", "New quick demonstration"],
                    horizontal=True, key="ga_view")
    if view == "New quick demonstration":
        _quick(experiment)
        return
    folder = st.selectbox("Saved budget", [GA_ARCHIVE, GA_ARCHIVE / "quick"],
                          format_func=lambda value: "Quick" if value.name == "quick" else "Full", key="ga_archive_budget")
    try:
        stamp = tuple(sorted((path.name, path.stat().st_mtime_ns) for path in folder.glob("*") if path.is_file()))
        _report(_saved_ga(folder, stamp))
    except (OSError, ValueError, KeyError, IndexError) as error:
        st.error(str(error), title="Phase 7 results unavailable")
