"""Inspect the frozen historical models and issue synthetic forecast scenarios."""

from datetime import datetime, timedelta
from time import perf_counter

import plotly.graph_objects as go
import streamlit as st

from dashboard.components import charts
from dashboard.components.model_evidence import show_calibration, show_models
from dashboard.components.layout import demand_selector, evidence_cards
from dashboard.services.demonstrations import (
    UNCERTAINTY, forecast_demo, frozen_forecaster, model_metadata, uses_original_models, versioned_forecaster,
)
from dashboard.services.research import MODEL_LABELS as FORECAST_MODEL_LABELS
from dashboard.services.results import ROOT
from src.entities import StationConfig
from src.forecast_scenarios import ForecastMode, UncertaintyConfig


MODEL_LABELS = {
    "demand_lag": "A1 · Historical demand Random Forest",
    "demand_calendar": "A2 · Calendar demand Random Forest",
    "energy": "B · Delivered energy Gradient Boosting",
    "duration": "C · Recorded elapsed duration Gradient Boosting",
}
FIGURES = {
    "demand_lag": ("01_demand_fixed_test_week.png", "Recorded and predicted starts over the fixed test week"),
    "demand_calendar": ("02_demand_daily_test_totals.png", "Observed and predicted daily starts in the historical test window"),
    "energy": ("04_energy_test_actual_predicted.png", "Predicted versus observed delivered energy in historical test sessions"),
    "duration": ("06_duration_test_actual_predicted.png", "Predicted versus observed elapsed duration in historical test sessions"),
}
FORECAST_LABELS = {
    ForecastMode.RAW_POINT: "Raw point prediction",
    ForecastMode.CALIBRATED_POINT: "Calibrated point prediction",
    ForecastMode.STATISTICAL_REFERENCE_POINT: "Statistical point prediction",
    ForecastMode.UNCERTAINTY_AWARE: "Uncertainty-aware forecast scenarios",
}


def _model(experiment):
    model = st.selectbox("Frozen model", experiment.version.model_ids, key="ml_selected_model",
                         format_func=lambda value: MODEL_LABELS.get(value, value))
    metadata = model_metadata(experiment.version, model)
    counts = {row["partition"]: row["eligible_rows"] for row in metadata["partition_counts"]}
    historical = experiment.historical
    scores = historical[historical["task"].eq(metadata["task"]) & historical["subset"].eq("all")
                        & historical["partition"].eq("test")]
    selected = scores[scores["model_id"].eq(metadata["model_id"])].iloc[0]
    st.caption(f"Historical prediction target · {metadata['target'].replace('_', ' ')} ({metadata['target_unit']})")
    evidence_cards([
        ("Training samples", f"{counts['train']:,}", "Eligible historical rows"),
        ("Test samples", f"{counts['test']:,}", "Chronologically held-out rows"),
        ("Test MAE", f"{selected['mae']:.4f}", metadata["target_unit"]),
        ("Test RMSE", f"{selected['rmse']:.4f}", metadata["target_unit"]),
        ("Test R²", f"{selected['r2']:.4f}", "Coefficient of determination"),
    ])
    st.subheader("Historical statistical references")
    table = scores.loc[scores["is_reference"] | scores["model_id"].eq(metadata["model_id"]),
                       ["model_id", "mae", "rmse", "r2"]]
    st.dataframe(table.rename(columns={"model_id": "Model", "mae": "MAE", "rmse": "RMSE", "r2": "R²"}),
                 hide_index=True, alt="Saved held-out errors and R-squared for the fitted model and statistical references.")
    st.caption(f"MAE and RMSE are in {metadata['target_unit']}. R² is unitless.")
    with st.expander("Algorithm configuration and input features"):
        st.write(f"{metadata['model_family'].replace('_', ' ').title()} · {metadata['model_id']}")
        st.write(metadata["prediction_assumption"])
        st.markdown("**Input features**")
        st.write(", ".join(metadata["input_features"]))
        st.markdown("**Fitted configuration**")
        st.json(metadata["hyperparameters"], expanded=True)
    if uses_original_models(experiment.version) and model in FIGURES:
        filename, alt = FIGURES[model]
        path = ROOT / "outputs/figures/ml" / filename
        if path.is_file():
            st.subheader("Saved evaluation figure")
            st.image(path, caption=alt, width="stretch", alt=alt)
        else:
            st.info(f"Saved evaluation figure unavailable. Restore {filename} in outputs/figures/ml.")


def arrival_chart(intervals):
    expected = intervals.assign(weighted=intervals["expected"] * intervals["weight"]).groupby("timestamp")["weighted"].sum()
    figure = charts.light_figure()
    for case, group in intervals.groupby("case"):
        figure.add_scatter(x=group["timestamp"].tolist(), y=group["arrivals"].tolist(), name="Generated arrivals",
                           showlegend=case == 1, legendgroup="scenarios", mode="lines",
                           line=dict(color="#587da1", shape="hv", width=1.5), opacity=0.5,
                           hovertemplate=f"%{{x|%H:%M}} · %{{y}} synthetic arrivals<extra>Case {case}</extra>")
    figure.add_scatter(x=expected.index.tolist(), y=expected.tolist(), name="Expected arrivals",
                       mode="lines+markers", line=dict(color=charts.TEAL, width=3))
    figure.update_layout(height=320, margin=dict(l=54, r=12, t=40, b=40),
                         legend=dict(orientation="h", y=1.15),
                         yaxis=dict(title="Vehicles per interval", automargin=True),
                         xaxis=dict(title="Arrival time", automargin=True))
    return figure


def _forecast(experiment):
    if not uses_original_models(experiment.version):
        st.info("The installed forecast generator is configured for the original models and their July calibration files.")
        return
    station = StationConfig.from_json(experiment.version.station_config)
    config = UncertaintyConfig.from_json(UNCERTAINTY)
    issue_default = datetime.fromisoformat(config.demonstration_issue_times[-1])
    options = [(datetime.min + timedelta(minutes=minute)).time() for minute in range(0, 24 * 60, station.interval_minutes)]
    with st.form("forecast_form"):
        first, second = st.columns(2)
        with first:
            day = st.date_input("Forecast issue date", issue_default.date(), key="forecast_day")
            time = st.selectbox("Issue time", options, index=options.index(issue_default.time()),
                                format_func=lambda value: value.strftime("%H:%M"), key="forecast_time")
        with second:
            demand = demand_selector(experiment, "forecast_demand")
            mode = st.selectbox("Forecast method", list(FORECAST_LABELS), index=3,
                                format_func=FORECAST_LABELS.__getitem__, key="forecast_method")
            provider = st.selectbox("Forecast model version", list(FORECAST_MODEL_LABELS), format_func=FORECAST_MODEL_LABELS.__getitem__,
                                    key="forecast_provider")
        submitted = st.form_submit_button("Generate forecast", type="primary", icon=":material/insights:", key="forecast_generate")
    st.caption("The forecast uses public clock time and nominal demand. Its generated vehicles are synthetic. "
               "A1 needs recent observed counts. Forecasts here use A2 with the frozen energy and duration models, "
               "or substitute a statistical point forecast for the arrival counts.")
    state_key = f"{experiment.version.key}_forecast_result"
    if submitted:
        try:
            if day is None:
                raise ValueError("Select a forecast issue date.")
            issue = datetime.combine(day, time)
            started = perf_counter()
            with st.status("Generating forecast scenarios", expanded=False) as status:
                generator = (frozen_forecaster(experiment.version, station) if provider == "original_phase9"
                             else versioned_forecaster(station, provider))
                intervals, vehicles = forecast_demo(generator, issue, experiment.demand[demand], mode)
                st.session_state[state_key] = (issue, demand, mode, intervals, vehicles, perf_counter() - started, provider)
                status.update(label="Forecast generated", state="complete")
        except (OSError, ValueError, RuntimeError) as error:
            st.error(str(error), title="Forecast could not finish")
    stored = st.session_state.get(state_key)
    if stored is None:
        return
    issue, demand, mode, intervals, vehicles, duration, *model = stored
    st.subheader(f"{FORECAST_LABELS[mode]} · {demand} demand")
    st.caption(f"Issued {issue:%d %b %Y at %H:%M} · {FORECAST_MODEL_LABELS[model[0] if model else 'original_phase9']} · "
               f"{duration:.2f} s wall time")
    evidence_cards([
        ("Expected arrivals", f"{(intervals['expected'] * intervals['weight']).sum():.2f}", "Scenario-weighted over the horizon"),
        ("Forecast cases", f"{intervals['case'].nunique():,}", "Forecasts from the selected issue time"),
        ("Synthetic requests", f"{len(vehicles):,}", "Rounded or sampled vehicles across cases"),
    ])
    charts.render(arrival_chart(intervals), "forecast_arrivals", alt="Expected arrivals and realised integer counts in generated scenarios.")
    st.subheader("Synthetic energy and duration distributions")
    if vehicles.empty:
        st.info("No requests were generated for this issue time and mode.")
        return
    for column, units, title in (
        ("energy_kwh", "Requested energy (kWh)", "Synthetic energy requests"),
        ("duration_minutes", "Duration proxy (min)", "Synthetic session-duration proxies"),
    ):
        figure = charts.light_figure(go.Histogram(x=vehicles[column].tolist(), marker_color=charts.TEAL))
        figure.update_layout(height=220, margin=dict(l=54, r=12, t=10, b=40),
                             xaxis=dict(title=units, automargin=True),
                             yaxis=dict(title="Generated vehicles", automargin=True))
        charts.render(figure, f"forecast_{column}", alt=title)
    with st.expander("Generated vehicle records"):
        st.dataframe(vehicles, hide_index=True, height=235, alt="Synthetic vehicle arrival times, energy, duration proxies and deadlines.")


def show(experiment):
    st.title("Machine learning")
    st.write("Inspect the frozen models and generate forecasts for a virtual station.")
    view = st.radio("Machine learning view", ["Historical model evaluation", "Forecast demonstration",
                                             "Model development and comparison", "Uncertainty calibration"],
                    horizontal=True, key="ml_view")
    try:
        if view == "Historical model evaluation":
            _model(experiment)
        elif view == "Forecast demonstration":
            _forecast(experiment)
        elif view == "Model development and comparison":
            show_models()
        else:
            show_calibration()
    except (OSError, ValueError, KeyError, IndexError) as error:
        st.error(str(error), title="Model data unavailable")
