"""Present archived model comparisons and July uncertainty calibration."""

import plotly.graph_objects as go
import streamlit as st

from dashboard.components import charts
from dashboard.services import model_evidence as evidence
from dashboard.services.research import MODEL_LABELS
from dashboard.services.results import DataError


ERROR_LABELS = {"mae": "MAE", "rmse": "RMSE", "r2": "R²", "bias": "Signed bias"}
COLOURS = ("#325778", "#69517f", "#08776a")


def _error_plots(rows, unit):
    mae, rmse, r2, bias = st.columns(4)
    for column, measure in zip((mae, rmse, r2, bias), ERROR_LABELS, strict=True):
        label = ERROR_LABELS[measure] if measure == "r2" else f"{ERROR_LABELS[measure]} ({unit})"
        with column:
            charts.render(charts.points(rows, "Version", measure, label, height=220), f"historical_{measure}",
                          alt=f"{label} for each model on the saved matched historical cohort.")


def _predictions(task, unit):
    choices = ("Actual vs predicted", "Residual distribution")
    view = st.selectbox("Historical prediction chart", choices, key="historical_prediction_chart")
    rows = evidence.historical_predictions(task)
    figure = charts.light_figure()
    if view == choices[0]:
        for (role, name), color in zip(evidence.ROLES.items(), COLOURS, strict=True):
            data = rows.loc[rows.role.eq(role)]
            figure.add_trace(go.Scattergl(x=data.actual.tolist(), y=data.predicted.tolist(), mode="markers",
                                         name=name, marker=dict(color=color, size=4, opacity=.35)))
        minimum, maximum = min(rows.actual.min(), rows.predicted.min()), max(rows.actual.max(), rows.predicted.max())
        figure.add_scatter(x=[minimum, maximum], y=[minimum, maximum], mode="lines", name="Perfect prediction",
                           line=dict(color="#526878", dash="dash"))
        charts._style(figure, f"Observed ({unit})", f"Predicted ({unit})", legend=True)
    else:
        for (role, name), color in zip(evidence.ROLES.items(), COLOURS, strict=True):
            data = rows.loc[rows.role.eq(role)]
            figure.add_box(x=data.residual.tolist(), name=name, marker_color=color, boxpoints=False, orientation="h")
        figure.add_vline(x=0, line_color="#526878", line_dash="dash")
        charts._style(figure, f"Observed minus predicted ({unit})")
    charts.render(figure, "historical_prediction_diagnostics", alt=f"{view} for the saved {evidence.TASKS[task]} historical rows.")


def show_models():
    task = st.selectbox("Prediction task", list(evidence.TASKS), format_func=evidence.TASKS.__getitem__, key="experimental_ml_task")
    rows, models, comparable = evidence.historical_task(task)
    st.caption("A1 uses recently observed session counts. Operational forecasts use A2 for future arrivals "
               "and B and C for session energy and duration proxies.")
    view = st.selectbox("Model evidence", ["Historical comparison", "Prediction diagnostics", "Validation rankings"],
                        key="experimental_ml_evidence")
    if not comparable:
        st.warning("The saved model rows differ in cohort, evaluation window or units. Review each model separately before comparing errors.")
    rows["Version"] = rows.role.map(evidence.ROLES)
    unit = rows.unit.iloc[0]
    if view == "Historical comparison":
        fields = {"Version": "Version", "candidate_id": "Configuration", "train_start": "Train from",
                  "train_stop": "Train cutoff", "train_n": "Eligible training rows", "historical_start": "Evaluated from",
                  "historical_stop": "Evaluated to", "n": "Evaluation rows", "unit": "Units",
                  **ERROR_LABELS}
        st.dataframe(rows[list(fields)].rename(columns=fields), hide_index=True,
                     alt="Historical prediction errors, eligible row counts and recorded windows for all three versions.")
        if comparable:
            st.caption(f"The three versions share the Phase 11C historical cohort and dates. "
                       f"Errors and bias use {unit}. R² is unitless. The historical outcomes were previously inspected.")
            _error_plots(rows, unit)
        selected = st.selectbox("Model configuration", list(evidence.ROLES), format_func=evidence.ROLES.__getitem__,
                                key="experimental_ml_metadata")
        model = models[selected]
        algorithm = model.get("model_family", model.get("algorithm"))
        eligible = task != "demand_lag" and model.get("deployment_compatible", True)
        st.subheader(f"{model.get('model_id', model.get('candidate_id'))} · {algorithm.replace('_', ' ').title()}")
        st.write(f"Target {model['target'].replace('_', ' ')}. "
                 f"{'Used for operational future forecasting' if eligible else 'Historical diagnostic only'}.")
        st.caption(model.get("prediction_assumption", model.get("compatibility", "")))
        st.write("Features · " + ", ".join(model["input_features"]))
        with st.expander("Saved hyperparameters"):
            st.json(model["hyperparameters"])
    elif view == "Prediction diagnostics":
        if not comparable:
            return
        _predictions(task, unit)
        if task == "demand_calendar":
            horizon = evidence.horizon_errors()
            horizon = horizon[horizon.task.eq(task) & horizon.role.isin(evidence.ROLES)]
            figure = charts.light_figure()
            for (role, name), color in zip(evidence.ROLES.items(), COLOURS, strict=True):
                subset = horizon.loc[horizon.role.eq(role)].sort_values("lead_minutes")
                figure.add_scatter(x=subset.lead_minutes.tolist(), y=subset.rmse.tolist(), name=name,
                                   mode="lines+markers", line=dict(color=color))
            charts._style(figure, "Lead time (min)", f"Historical RMSE ({unit})", legend=True)
            charts.render(figure, "historical_forecast_horizon", alt="Saved A2 historical RMSE by forecast lead and model version.")
        else:
            st.caption("Multi-horizon rolling arrival errors are available under A2.")
    else:
        ranks, folds, matched = evidence.model_development(task)
        st.subheader("Development validation")
        fields = ("rank", "candidate_id", "algorithm", "role", "primary_metric", "mean_mae", "mean_rmse",
                  "completed_folds", "planned_folds", "improvement_vs_control_pct")
        st.dataframe(ranks[list(fields)].sort_values("rank", na_position="last"), hide_index=True,
                     alt="Phase 11B chronological validation ranking and improvement versus matched controls.")
        ids = rows.loc[rows.role.ne("archived_phase5"), "candidate_id"]
        fold_counts = folds[folds.candidate_id.isin(ids)]
        st.dataframe(fold_counts[["candidate_id", "fold", "training_rows", "validation_rows", "status"]],
                     hide_index=True, alt="Validation months and eligibility counts for the selected and control configurations.")
        st.subheader("Matched historical effect")
        st.dataframe(matched[["control_id", "candidate_id", "primary_metric", "primary_error_reduction_pct",
                              "mae_reduction_pct", "rmse_reduction_pct", "n"]], hide_index=True,
                     alt="Phase 11C paired-cohort prediction error changes relative to the refitted control.")
        st.caption("Selected configurations made small validation gains. Performance in the later historical window "
                   "varied across tasks and metrics.")


def show_calibration():
    saved = evidence.calibration()
    st.write("Demand uncertainty samples full historical day blocks and adjusts the expected counts before rounding. "
             "Forecast vehicle attributes use paired energy and elapsed-duration residuals, preserving their dependence.")
    field = st.selectbox("Calibration target", list(evidence.TARGETS), format_func=evidence.TARGETS.__getitem__,
                         key="calibration_target")
    mode = st.selectbox("Coverage protocol", ["phase6_pointwise", "operational_horizon"],
                        format_func={"phase6_pointwise": "Pointwise July diagnostic",
                                     "operational_horizon": "Operational forecast horizon"}.__getitem__,
                        key="calibration_scope", disabled=field != "pooled_session_count")
    if field != "pooled_session_count":
        mode = "phase6_pointwise"
    st.caption("Early-July residual pools are used for the diagnostic on later July outcomes. "
               "The nominal level is a calibration target. Coverage can vary under other conditions.")
    coverage = saved["coverage"].loc[lambda x: x.target.eq(field) & x.scope.eq(mode) & x.lead_minutes.eq("scope_all")].copy()
    bias = saved["bias"].loc[lambda x: x.target.eq(field) & x.scope.eq(mode) & x.lead_minutes.eq("scope_all")].copy()
    if set(coverage.version) != set(MODEL_LABELS) or set(zip(bias.version, bias["mode"])) != {
        (version, kind) for version in MODEL_LABELS for kind in ("raw", "calibrated")
    }:
        raise DataError("Restore the complete Phase 12A coverage and bias rows for this target and diagnostic.")
    coverage["Model"] = coverage.version.map(MODEL_LABELS)
    bias["Model"] = bias.version.map(MODEL_LABELS)
    unit = coverage.unit.iloc[0]
    coverage["Observed (%)"] = 100 * coverage.coverage
    fig = charts.points(coverage, "Model", "Observed (%)", "Observed coverage (%)", height=200)
    for nominal in coverage.nominal_coverage.unique():
        fig.add_vline(x=nominal * 100, line_color="#526878", line_dash="dash")
    fig.update_xaxes(range=[0, 100])
    left, right = st.columns(2)
    with left:
        charts.render(fig, "calibration_coverage", alt="Late-July observed interval coverage against the nominal target.")
    with right:
        charts.render(charts.points(coverage, "Model", "mean_width", f"Mean interval width ({unit})", height=200),
                      "calibration_width", alt="Mean saved interval widths on the late-July evaluation rows.")
    st.dataframe(coverage[["Model", "coverage", "nominal_coverage", "observations", "covered", "mean_width", "unit"]],
                 hide_index=True, alt="Coverage, nominal target, population counts and interval widths by model version.")
    st.subheader("Raw and calibrated prediction bias")
    fig = charts.light_figure()
    for name, colour in (("raw", charts.BLUE), ("calibrated", charts.TEAL)):
        subset = bias[bias["mode"].eq(name)]
        fig.add_bar(x=subset.Model.tolist(), y=subset.bias.tolist(), name=name.title(), marker_color=colour)
    charts._style(fig, "Version", f"Predicted minus observed ({unit})", height=245, legend=True)
    charts.render(fig, "calibration_bias", alt="Signed late-July point prediction bias before and after calibration.")
    with st.expander("Calibration populations and paired residual correlation"):
        st.dataframe(saved["population"], hide_index=True,
                     alt="Early and late July demand and completed session eligibility counts.")
        st.dataframe(saved["correlations"], hide_index=True,
                     alt="Pearson and Spearman correlations for paired July energy and duration residuals.")
    st.subheader("Variation across saved synthetic scenarios")
    rows = saved["scenarios"].loc[lambda x: x["mode"].eq("UNCERTAINTY_AWARE")]
    issues = rows[["issue_time", "demand_level"]].drop_duplicates()
    issue, demand = st.selectbox("Saved issue time and demand", list(issues.itertuples(index=False, name=None)),
                                 key="calibration_issue", format_func=lambda pair: f"{pair[0]} · {pair[1].title()}")
    rows = rows[rows.issue_time.eq(issue) & rows.demand_level.eq(demand)]
    outcome = st.selectbox("Scenario outcome", ["generated_arrivals", "requested_energy_total_kwh"],
                            format_func={"generated_arrivals": "Generated arrivals",
                                         "requested_energy_total_kwh": "Requested energy (kWh)"}.__getitem__,
                            key="calibration_scenario_outcome")
    fig = charts.light_figure()
    for (version, label), color in zip(MODEL_LABELS.items(), COLOURS, strict=True):
        group = rows[rows.version.eq(version)]
        fig.add_box(y=group[outcome].tolist(), name=label, marker_color=color, boxpoints="all", jitter=.2, pointpos=0)
    charts._style(fig, "Forecast version", "Requests" if outcome == "generated_arrivals" else "Requested energy (kWh)")
    charts.render(fig, "calibration_scenarios", alt="Variation across saved uncertainty scenarios for the selected public issue and demand.")
