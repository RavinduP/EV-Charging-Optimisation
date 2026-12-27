"""Write scenario logs and headless diagnostic figures for a completed run."""

import json
from dataclasses import asdict, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from src.entities import VehicleRequest
from src.metrics import VehicleResult, audit_constraints, compute_metrics, vehicle_results
from src.scenario_generator import Scenario
from src.simulation import PowerAllocation, SimulationResult, StationEvent, StationInterval


def _write_csv(path: Path, records, record_type) -> None:
    columns = [field.name for field in fields(record_type)]
    pd.DataFrame([asdict(record) for record in records], columns=columns).to_csv(path, index=False)


def _save_figure(figure, destination: Path) -> None:
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _plot_intervals(result: SimulationResult, figure_dir: Path) -> None:
    hours = result.config.interval_hours
    edges = [index * hours for index in range(len(result.intervals) + 1)]
    plots = (
        ("01_station_power", "allocated_power_kw", "Station input power (kW)", "Station power over time"),
        ("02_connected_vehicles", "connected_vehicle_count", "Connected vehicles", "Charging point occupancy over time"),
        ("03_waiting_queue", "waiting_vehicle_count", "Waiting vehicles", "Waiting queue after admissions"),
    )
    for filename, field, ylabel, title in plots:
        figure, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
        values = [getattr(interval, field) for interval in result.intervals]
        if values:
            ax.stairs(values, edges, baseline=None, label="Recorded interval value", color="#176b87", linewidth=1.6)
            ax.set_xlim(0, edges[-1])
        if field == "allocated_power_kw":
            ax.axhline(result.config.station_power_capacity_kw, color="#bc4b3e", linestyle="--", label="Station limit")
            ax.legend(loc="upper right")
        else:
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set(title=title, xlabel="Hours from simulation start", ylabel=ylabel, ylim=(0, None))
        ax.grid(axis="y", alpha=0.25)
        _save_figure(figure, figure_dir / f"{filename}.png")


def _plot_vehicles(result: SimulationResult, vehicles: list[VehicleResult], figure_dir: Path) -> None:
    figure, ax = plt.subplots(figsize=(9, max(4, 1.6 + len(vehicles) * 0.20)), layout="constrained")
    labels = [row.vehicle_id for row in vehicles]
    ax.barh(labels, [row.requested_energy_kwh for row in vehicles], color="#c7d5dd", label="Requested")
    ax.barh(labels, [row.delivered_energy_kwh for row in vehicles], height=0.52, color="#176b87", label="Delivered")
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=8)
    ax.set(title="Synthetic request and delivered energy by vehicle", xlabel="Energy (kWh)")
    ax.legend(loc="lower right")
    _save_figure(figure, figure_dir / "04_energy_by_vehicle.png")

    figure, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    waits = [row.waiting_time_minutes for row in vehicles]
    minutes = result.config.interval_minutes
    if waits:
        bin_edges = [offset - minutes / 2 for offset in range(0, int(max(waits)) + 2 * minutes, minutes)]
        ax.hist(waits, bins=bin_edges, color="#176b87", rwidth=0.84)
        ax.set_xlim(-minutes / 2, max(waits) + minutes / 2)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(title="Waiting time for all arrivals", xlabel="Minutes until admission or queue departure", ylabel="Vehicles")
    _save_figure(figure, figure_dir / "05_waiting_distribution.png")

    figure, ax = plt.subplots(figsize=(10, max(3.5, 1.2 + result.config.charging_points * 0.36)), layout="constrained")
    charger_ids = [f"CP-{index + 1:02}" for index in range(result.config.charging_points)]
    for row in vehicles:
        if row.connection_time is None:
            continue
        left = (row.connection_time - result.start_time).total_seconds() / 3600
        width = (row.departure_time - row.connection_time).total_seconds() / 3600
        color = "#176b87" if row.completion_time is not None else "#bc4b3e"
        ax.barh(charger_ids.index(row.charger_id), width, left=left, height=0.72, color=color, edgecolor="white")
    ax.set_yticks(range(len(charger_ids)), labels=charger_ids)
    ax.invert_yaxis()
    ax.set_xlim(0, (result.end_time - result.start_time).total_seconds() / 3600 or 1)
    ax.set(title="Charging point occupancy by outcome", xlabel="Hours from simulation start", ylabel="Charging point")
    ax.plot([], [], color="#176b87", linewidth=5, label="Completed")
    ax.plot([], [], color="#bc4b3e", linewidth=5, label="Incomplete")
    ax.legend(loc="upper right")
    _save_figure(figure, figure_dir / "06_charging_point_gantt.png")


def write_simulation_outputs(
    scenario: Scenario, result: SimulationResult, results_dir: Path, figure_dir: Path,
) -> dict[str, int | float]:
    """Persist a checked run, keeping synthetic inputs separate from outcomes."""
    metrics = compute_metrics(result)
    if metrics["constraint_violations"]:
        raise RuntimeError("Constraint audit failed: " + " | ".join(audit_constraints(result)))
    results_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    request_columns = ["input_type", "calibration_source_row_id", *[field.name for field in fields(VehicleRequest)]]
    source_ids = scenario.calibration_source_rows or (None,) * len(scenario.requests)
    requests = [{"input_type": scenario.input_type, "calibration_source_row_id": source_id, **asdict(request)}
                for source_id, request in zip(source_ids, scenario.requests, strict=True)]
    pd.DataFrame(requests, columns=request_columns).to_csv(results_dir / "synthetic_vehicle_requests.csv", index=False)

    vehicles = vehicle_results(result)
    _write_csv(results_dir / "vehicle_results.csv", vehicles, VehicleResult)
    _write_csv(results_dir / "station_intervals.csv", result.intervals, StationInterval)
    _write_csv(results_dir / "power_allocations.csv", result.allocations, PowerAllocation)
    _write_csv(results_dir / "events.csv", result.events, StationEvent)
    summary = {
        "scenario": scenario.name, "input_type": scenario.input_type, "seed": scenario.seed,
        "start_time_inclusive": result.start_time.isoformat(sep=" "),
        "end_time_exclusive_for_charging": result.end_time.isoformat(sep=" "),
        "queue_policy": result.queue_policy_name, "power_policy": result.power_policy_name,
        "config": asdict(result.config), "metrics": metrics,
    }
    (results_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _plot_intervals(result, figure_dir)
    _plot_vehicles(result, vehicles, figure_dir)
    return metrics
