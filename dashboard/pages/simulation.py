"""Explore station timelines or run a separate synthetic development case."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.components import charts
from dashboard.components.layout import demand_selector, evidence_cards, method_label
from dashboard.services.demonstrations import frozen_forecaster
from dashboard.services.research import MODEL_LABELS
from dashboard.services.results import ROOT
from dashboard.services.station import (
    ORIGINAL_PROVIDER, TRACE_NAMES, VERSIONED_METHODS, archive_keys, frame_at, read_archive, run_development, saved_run,
)
from src.entities import StationConfig
from src.integration_experiments import DEFAULT_METHODS


@st.cache_data(show_spinner=False, max_entries=4)
def _archive(directory, signature):
    return read_archive(directory)


def timeline(run, timestamp):
    intervals = run.intervals
    origin = list(intervals["interval_start"]) + [intervals["interval_end"].iloc[-1]]
    end = [origin[0], *intervals["interval_end"].tolist()]
    figure = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.14, figure=charts.light_figure(),
                           subplot_titles=("Station power", "Vehicles at each boundary", "Cumulative energy delivered"))
    for label, data, color, row in (
        ("Allocated", list(intervals["allocated_power_kw"]) + [0], charts.TEAL, 1),
        ("Waiting", list(intervals["waiting_vehicle_count"]) + [0], "#9b5328", 2),
        ("Occupied ports", list(intervals["connected_vehicle_count"]) + [0], charts.BLUE, 2),
    ):
        figure.add_scatter(x=origin, y=data, name=label, line=dict(color=color, shape="hv"), row=row, col=1)
    figure.add_scatter(x=origin, y=[run.station.station_power_capacity_kw] * len(origin), name="Station capacity",
                       line=dict(color="#617484", dash="dash"), row=1, col=1)
    figure.add_scatter(x=end, y=[0, *intervals["cumulative_energy_kwh"]], name="Delivered",
                       line=dict(color=charts.TEAL), row=3, col=1)
    figure.add_vline(x=timestamp, line_color="#394b59", line_dash="dot", line_width=1)
    figure.update_yaxes(title_text="kW", automargin=True, row=1, col=1)
    figure.update_yaxes(title_text="Count", automargin=True, row=2, col=1)
    figure.update_yaxes(title_text="kWh", automargin=True, row=3, col=1)
    figure.update_layout(height=550, margin=dict(l=54, r=12, t=50, b=28),
                         legend=dict(orientation="h", y=1.09), hovermode="x unified")
    return figure


def _seek(key, delta):
    st.session_state[key] += delta


def replay(run, identity, key):
    boundaries = run.boundaries
    seek_key = f"{key}_time"
    if st.session_state.get(f"{key}_identity") != identity or seek_key not in st.session_state:
        occupied = run.intervals.index[run.intervals["waiting_vehicle_count"].gt(0)]
        st.session_state[seek_key] = int(occupied[0]) if len(occupied) else 0
        st.session_state[f"{key}_identity"] = identity
    earlier, slider, later = st.columns([1, 5, 1], vertical_alignment="bottom")
    with earlier:
        st.button("Previous", key=f"{key}_previous", disabled=st.session_state[seek_key] == 0,
                  on_click=_seek, args=(seek_key, -1), width="stretch")
    with slider:
        step = st.select_slider("Simulated time", options=list(range(len(boundaries))),
                                format_func=lambda index: boundaries[index].strftime("%d %b %H:%M"), key=seek_key)
    with later:
        st.button("Next", key=f"{key}_next", disabled=step == len(boundaries) - 1,
                  on_click=_seek, args=(seek_key, 1), width="stretch")
    state = frame_at(run, step)
    st.subheader(state["timestamp"].strftime("%d %B %Y · %H:%M"))
    st.caption("Port and queue states follow admissions at this boundary. Cumulative energy includes previous intervals.")
    evidence_cards([
        ("Connected", str(state["connected"]), f"{run.station.charging_points - state['connected']} ports available"),
        ("Waiting", str(len(state["waiting"])), "Vehicles in the queue"),
        ("Completed sessions", str(state["completed"]), "By this boundary"),
    ])
    evidence_cards([
        ("Allocated power", f"{state['power']:.2f} kW", f"{run.station.station_power_capacity_kw:g} kW station limit"),
        ("Active energy remaining", f"{state['remaining']:.2f} kWh", "Connected and waiting vehicles"),
        ("Total energy delivered", f"{state['delivered']:.2f} kWh", "From the start of the run"),
    ])
    st.subheader("Charging ports")
    grid = st.grid(columns="auto", min_column_width=190, gap="small")
    for port, status, vehicle, power, remaining in state["ports"]:
        icon = {"Available": ":material/ev_station:", "Charging": ":material/bolt:",
                "Occupied · no power": ":material/pause_circle:"}[status]
        with grid.cell(), st.card(port, icon=icon, caption=status):
            if vehicle is not None:
                st.text(str(vehicle))
                st.caption(f"{power:.2f} kW · {remaining:.2f} kWh remaining")
            else:
                st.caption("Ready for admission")
    if not state["waiting"].empty:
        with st.expander("Vehicles waiting at this boundary"):
            waiting = state["waiting"][["vehicle_id", "arrival_time", "departure_deadline", "requested_energy_kwh"]]
            st.dataframe(waiting.rename(columns={"vehicle_id": "Vehicle", "arrival_time": "Arrived",
                         "departure_deadline": "Deadline", "requested_energy_kwh": "Requested (kWh)"}),
                         hide_index=True, alt="Waiting vehicle IDs, arrival times, deadlines and requested energy.")
    st.subheader("Station timeline")
    st.caption("The dotted line marks the selected boundary. The power trace represents each interval's allocation.")
    charts.render(timeline(run, state["timestamp"]), f"{key}_timeline",
                  alt="Station power and capacity, waiting and connected vehicles, and cumulative delivered energy.")
    st.subheader("Vehicle session outcomes")
    st.caption("These summaries cover the completed run. Wait for a vehicle that left the queue is measured until its departure.")
    outcomes = run.vehicles
    histogram = charts.light_figure(go.Histogram(x=outcomes["waiting_time_minutes"].tolist(), marker_color=charts.TEAL))
    histogram.update_layout(height=240, margin=dict(l=52, r=12, t=14, b=42),
                            xaxis=dict(title="Waiting time (min)", automargin=True),
                            yaxis=dict(title="Vehicles", automargin=True))
    charts.render(histogram, f"{key}_waits", alt="Distribution of individual waiting times in minutes.")
    labels = {"vehicle_id": "Vehicle", "charger_id": "Port", "final_status": "Outcome",
              "waiting_time_minutes": "Wait (min)", "requested_energy_kwh": "Requested (kWh)",
              "delivered_energy_kwh": "Delivered (kWh)", "unmet_energy_kwh": "Unmet (kWh)"}
    st.dataframe(outcomes[list(labels)].rename(columns=labels), hide_index=True, height=260,
                 alt="Final vehicle outcomes with waiting time and requested, delivered and unmet energy.")


def _saved(experiment, station):
    directory = experiment.version.results_dir
    signature = tuple((directory / name).stat().st_mtime_ns for name in TRACE_NAMES)
    tables = _archive(directory, signature)
    keys = archive_keys(tables[0])
    key = st.selectbox("Saved replay", keys, key="station_archive_key",
                       format_func=lambda item: f"{item[0].title()} · seed {item[1]} · {method_label(item[2])}")
    st.caption("Replay uses exported allocations and recorded session timestamps.")
    replay(saved_run(tables, station, key), (experiment.version.key, signature, key), "archive_station")


def _development(experiment, station):
    st.caption("Quick uses the smallest rolling search budget. Rolling is slower under high or stress demand. "
               "Conventional policies use their existing rules without a search budget.")
    left, right = st.columns(2)
    with left:
        method = st.selectbox("Scheduling algorithm", DEFAULT_METHODS, format_func=method_label, key="development_method")
    provider = ORIGINAL_PROVIDER
    if method in VERSIONED_METHODS:
        with right:
            provider = st.selectbox("Forecast model version", list(MODEL_LABELS), format_func=MODEL_LABELS.__getitem__,
                                    key="development_provider")
    st.caption(f"{station.charging_points} ports · {station.max_charging_point_power_kw:g} kW per port · "
               f"{station.station_power_capacity_kw:g} kW site limit · {station.interval_minutes} min decisions.")
    with st.form("new_station_run"):
        first, second = st.columns(2)
        with first:
            scenario = demand_selector(experiment, "development_demand", default="low")
            budget = st.selectbox("GA search budget", ["quick", "rolling"], format_func=str.title, key="development_budget")
        with second:
            seed = st.number_input("Development seed", min_value=0, value=42, step=1, required=True, key="development_seed",
                                   help="Seeds 1000–1019 and 2000–2019 are reserved for evaluation.")
        submitted = st.form_submit_button("Run simulation", type="primary", icon=":material/play_arrow:", key="development_run")
    result_key = f"{experiment.version.key}_development_result"
    if submitted:
        progress = st.progress(0, text="Preparing the development case")
        try:
            result = run_development(scenario, method, seed, budget, station,
                                     lambda: frozen_forecaster(experiment.version, station),
                                     model_version=provider,
                                     progress=lambda value, label: progress.progress(value, text=label))
            st.session_state[result_key] = result
        except (OSError, ValueError, RuntimeError) as error:
            st.error(str(error), title="Simulation could not finish")
        finally:
            progress.empty()
    result = st.session_state.get(result_key)
    if result is not None:
        st.success(f"{result.scenario.title()} demand · seed {result.seed} · {method_label(result.method)} · "
                   f"{result.elapsed_seconds:.2f} s wall time")
        st.caption(f"Provider used: {MODEL_LABELS[result.model_version]}." if result.model_version else
                   "The saved development run used no ML forecast provider.")
        searches = result.metrics.get("optimizations_triggered")
        if searches is not None:
            st.caption(f"{searches} searches · {result.metrics['scenario_rollouts']:,} forecast rollouts")
        path = result.output_path
        st.caption(f"Saved to {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
        replay(result, str(result.output_path), "new_station")


def show(experiment):
    st.title("Charging station simulation")
    st.write("Step through station operation or run a new synthetic demand case.")
    mode = st.radio("Simulation mode", ["Saved simulation replay", "New development simulation"],
                    horizontal=True, key="station_mode")
    try:
        station = StationConfig.from_json(experiment.version.station_config)
        if mode == "Saved simulation replay":
            _saved(experiment, station)
        else:
            _development(experiment, station)
    except (OSError, ValueError, KeyError) as error:
        st.error(str(error), title="Station data unavailable")
