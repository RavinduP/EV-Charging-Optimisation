"""Interactive figures built directly from the saved means, run rows and intervals."""

import plotly.graph_objects as go
import streamlit as st

from dashboard.services.results import METRICS, short_name


BLUE = "#426a91"
TEAL = "#077b7b"
METHOD_COLORS = {"B1": "#31587e", "B2": "#567f9e", "B3": "#608098", "B4": "#6f516d",
                 "B5": "#8c6485", "B6": "#785e88", "G0": "#466a62", "G1": "#467e62",
                 "G2": "#2c7e94", "G3": "#667837", "G4": "#815aa2", "G5": "#007b76",
                 "G4-O": "#7594b0", "G5-O": "#325778", "G4-R": "#9e85af", "G5-R": "#69517f",
                 "G4-E": "#439385", "G5-E": "#08776a"}


def light_figure(data=None):
    # A plain layout avoids loading deprecated map traces from Plotly's bundled templates.
    return go.Figure(data, layout=dict(template="none", paper_bgcolor="#fff", plot_bgcolor="#fff",
                                      font=dict(family="Segoe UI, Arial, sans-serif", color="#27465c")))


def _style(figure, x, y=None, *, height=340, legend=False):
    figure.update_layout(
        height=height, margin=dict(l=8, r=16, t=14, b=38),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Arial, sans-serif", color="#27465c", size=12),
        xaxis=dict(title=x, gridcolor="#e4edf3", zerolinecolor="#9cb0bf", automargin=True),
        yaxis=dict(title=y, gridcolor="#edf2f6", automargin=True),
        showlegend=legend, legend=dict(orientation="h", y=1.14, x=0, font=dict(size=11)),
        hoverlabel=dict(bgcolor="#f3f9fb", font_color="#17324a"),
    )
    return figure


def _interval_scatter(values, low, high, labels, colors, *, name, value_format):
    return go.Scatter(
        x=values.tolist(), y=labels, mode="markers", name=name,
        marker=dict(size=10, color=colors, line=dict(width=1, color="#fff")),
        error_x=dict(type="data", array=(high - values).clip(lower=0).tolist(),
                     arrayminus=(values - low).clip(lower=0).tolist(), symmetric=False,
                     color="#849dad", thickness=1.3, width=3),
        customdata=list(zip(low.tolist(), high.tolist(), strict=True)),
        hovertemplate=f"%{{y}}<br>{name} %{{x:{value_format}}}<br>95% CI [%{{customdata[0]:{value_format}}}, "
                      f"%{{customdata[1]:{value_format}}}]<extra></extra>",
    )


def mean_chart(frame, metric_key):
    metric = METRICS[metric_key]
    labels = frame["method"].map(short_name).tolist()
    figure = light_figure(_interval_scatter(frame["mean"], frame["ci_low"], frame["ci_high"], labels,
                                       [METHOD_COLORS.get(label, BLUE) for label in labels],
                                       name="Mean", value_format=f".{metric.digits}f"))
    _style(figure, metric.axis_label, height=max(215, 79 + 24 * len(labels)))
    figure.update_yaxes(categoryorder="array", categoryarray=list(reversed(labels)), showgrid=False)
    return figure


def seed_chart(frame, metric_key):
    metric = METRICS[metric_key]
    figure = light_figure()
    for method, group in frame.sort_values("seed").groupby("method", sort=False):
        label = short_name(method)
        figure.add_scatter(x=group["seed"].tolist(), y=group[metric_key].tolist(), mode="lines+markers",
                           marker=dict(size=6, symbol="diamond" if label.startswith("G5") else "circle"),
                           line=dict(color=METHOD_COLORS.get(label, BLUE), width=1.6,
                                     dash="dash" if label.startswith("G5") else "solid"), name=label,
                           hovertemplate=f"Seed %{{x}}<br>%{{y:.{metric.digits}f}} {metric.unit}<extra>{label}</extra>")
    _style(figure, "Simulation seed", metric.axis_label, legend=True)
    figure.update_layout(margin=dict(l=8, r=16, t=35, b=38))
    figure.update_xaxes(tickformat="d", dtick=max(1, frame["seed"].nunique() // 10))
    return figure


def paired_chart(frame, metric_key):
    metric = METRICS[metric_key]
    units = frame["units"].iloc[0]
    labels = (frame["method"] + " − " + frame["reference"]).tolist()
    colors = [TEAL if primary else BLUE for primary in frame["is_primary"]]
    figure = light_figure(_interval_scatter(frame["mean_difference"], frame["ci_low"], frame["ci_high"], labels, colors,
                                       name="Mean difference", value_format=f".{metric.digits + 1}f"))
    figure.add_vline(x=0, line_color="#536c82", line_width=1, line_dash="dash")
    _style(figure, f"Method minus reference ({units})", height=max(220, 86 + 27 * len(labels)))
    figure.update_yaxes(categoryorder="array", categoryarray=list(reversed(labels)), showgrid=False)
    return figure


def runtime_chart(frame, *, log=False):
    figure = light_figure()
    labels = frame["method"].map(short_name).tolist()
    for column, name, color in (("mean_run_seconds", "Mean", TEAL), ("max_run_seconds", "Maximum", BLUE)):
        figure.add_bar(x=labels, y=frame[column].tolist(), name=name, marker_color=color,
                       hovertemplate="%{x}<br>%{y:.3f} seconds<extra>" + name + "</extra>")
    _style(figure, "Method", "Wall time (s, log scale)" if log else "Wall time (s)", legend=True)
    figure.update_layout(barmode="group", margin=dict(l=8, r=16, t=35, b=38))
    figure.update_yaxes(type="log" if log else "linear")
    return figure


def render(figure, key, *, alt=None):
    st.plotly_chart(figure, key=key, width="stretch", theme=None, alt=alt,
                    config={"displaylogo": False, "responsive": True, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def points(frame, category, value, units, *, height=270):
    labels = frame[category].tolist()
    figure = light_figure(go.Scatter(
        x=frame[value].tolist(), y=labels, mode="markers",
        marker=dict(size=10, color=[METHOD_COLORS.get(label, TEAL) for label in labels]),
        hovertemplate="%{y}<br>%{x:.5g}<extra></extra>",
    ))
    _style(figure, units, height=height)
    figure.update_yaxes(categoryorder="array", categoryarray=list(reversed(labels)))
    return figure


def primary_seed_chart(frame):
    rows = frame.sort_values("seed")
    figure = light_figure()
    for name, color, symbol in (("win", TEAL, "triangle-down"), ("tie", "#626975", "circle"),
                                ("loss", "#9a502e", "triangle-up")):
        group = rows[rows["candidate_outcome"].eq(name)]
        if not group.empty:
            figure.add_scatter(x=group.seed.tolist(), y=group.difference.tolist(), name=name.title(), mode="markers",
                               marker=dict(color=color, size=10, symbol=symbol),
                               hovertemplate="Seed %{x}<br>Cost difference %{y:+.6f}<extra>%{fullData.name}</extra>")
    figure.add_hline(y=0, line_color="#536c82", line_width=1, line_dash="dash")
    figure.update_xaxes(tickmode="linear", dtick=2, tickformat="d")
    return _style(figure, "Matched stress-demand seed", "G5-E minus G5-R realised cost", legend=True)


def lines(x, series, xlabel, ylabel, *, height=315, step=False):
    """Use the dashboard's existing scientific chart style for a time or generation series."""
    figure = light_figure()
    for name, (values, color) in series.items():
        figure.add_scatter(x=list(x), y=list(values), name=name, mode="lines+markers",
                           line=dict(color=color, width=2, shape="hv" if step else "linear"), marker=dict(size=4))
    return _style(figure, xlabel, ylabel, height=height, legend=len(series) > 1)
