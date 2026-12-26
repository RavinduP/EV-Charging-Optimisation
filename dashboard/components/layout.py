"""Shared presentation elements and accessible layout for the research pages."""

from html import escape

import streamlit as st

from dashboard.services.results import METHOD_NAMES, short_name


def method_label(method):
    code = short_name(method)
    return f"{code} · {METHOD_NAMES[code]}" if code in METHOD_NAMES else method.replace("_", " ")


def demand_selector(experiment, key, *, default="stress"):
    return st.selectbox("Demand scenario", list(experiment.demand), index=list(experiment.demand).index(default),
                        format_func=lambda level: f"{level.title()} · {experiment.demand[level]} vehicles", key=key)


def evidence_cards(cards):
    content = "".join(
        f'<article class="evidence-card"><span class="card-label">{escape(label)}</span>'
        f'<strong class="card-value">{escape(value)}</strong><span class="card-note">{escape(note)}</span></article>'
        for label, value, note in cards
    )
    st.html(f'<div class="kpi-grid">{content}</div>')


def research_hero(station):
    specs = (("Site capacity", f"{station['station_power_capacity_kw']:g} kW"),
             ("Charging ports", f"{station['charging_points']:g}"),
             ("Decision interval", f"{station['interval_minutes']:g} min"))
    description = "".join(f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>" for label, value in specs)
    st.html(f"""
    <section class="research-hero" aria-labelledby="research-title">
      <div>
        <span class="overline">Research overview</span>
        <h1 id="research-title">EV charging optimisation</h1>
        <p>A machine learning-assisted genetic algorithm for managing charging queues
        and allocating power under uncertain demand.</p>
      </div>
      <div>
        <span class="overline">Virtual charging station</span>
        <dl class="station-specs">{description}</dl>
      </div>
    </section>
    """)


def method_steps():
    notes = (
        ("Frozen forecasts", "Models estimate recorded session starts, delivered energy and elapsed duration from historical data."),
        ("Demand scenarios", "Sampled demand and session errors generate plausible futures for the virtual station."),
        ("Rolling decisions", "The GA tests queue priorities and power allocations against the forecast bank. It applies the first decision and repeats when capacity is contested."),
    )
    st.html('<div class="method-grid">' + "".join(
        f"<article><h3>{escape(label)}</h3><p>{escape(note)}</p></article>" for label, note in notes
    ) + "</div>")
