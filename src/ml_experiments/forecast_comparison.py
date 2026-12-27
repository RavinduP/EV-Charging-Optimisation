"""Measure bounded, synthetic version comparisons using the production simulator."""

from collections import Counter
from math import ceil, floor
from time import perf_counter

import numpy as np
import pandas as pd

from src.baselines import BASELINES
from src.entities import TOLERANCE
from src.forecast_scenarios import ForecastMode
from src.metrics import audit_constraints, compute_metrics
from src.scenario_generator import DEMAND_LEVELS, generate_informed_scenario, load_training_calibration
from src.simulation import simulate
from src.ml_experiments.forecast_provider import DEFAULT, STATION_CONTEXT, VERSIONS, load_forecast_provider


def scenario_errors(scenario, station, config, horizon):
    """Independently check count conversion, request floors and feasible deadlines."""
    errors = []
    expected = tuple(scenario.issue_time + station.interval * lead
                     for lead in range(1, horizon // station.interval_minutes + 1))
    if tuple(row.arrival_time for row in scenario.intervals) != expected:
        errors.append("invalid arrival horizon")
    slots = Counter(request.arrival_time for request in scenario.requests)
    ids = {request.vehicle_id for request in scenario.requests}
    if len(ids) != len(scenario.requests) or not set(slots).issubset(expected):
        errors.append("duplicate request ID or off-horizon arrival")
    cumulative = 0.0
    converted = 0
    for row in scenario.intervals:
        amount = row.virtual_expected_count
        if not np.isfinite(amount) or amount < 0 or row.arrivals < 0 or row.arrivals != slots[row.arrival_time]:
            errors.append("invalid expected or assigned count")
            continue
        cumulative += amount
        if scenario.mode is ForecastMode.UNCERTAINTY_AWARE:
            valid = row.arrivals in (floor(amount), ceil(amount))
        else:
            valid = row.arrivals == floor(cumulative + .5) - converted
        if not valid:
            errors.append("count conversion disagrees with selected mode")
        converted += row.arrivals
    for row in scenario.vehicles:
        request = row.request
        power = request.max_charging_power_kw
        duration = row.duration_proxy_minutes
        energy = request.requested_energy_kwh
        if (power not in station.vehicle_power_options_kw or not np.isfinite(duration)
                or energy < config.minimum_energy_kwh - TOLERANCE or duration < config.minimum_duration_minutes - TOLERANCE):
            errors.append("invalid power option or energy/duration floor")
            continue
        feasible = station.maximum_feasible_power_kw(power) * station.charging_efficiency
        minimum = max(duration, 60 * energy / feasible) + station.departure_buffer_minutes
        deadline = request.arrival_time + ceil(minimum / station.interval_minutes) * station.interval
        if request.departure_deadline != deadline or request.departure_deadline > scenario.end_time:
            errors.append("deadline disagrees with station feasibility rules")
        if scenario.mode is ForecastMode.UNCERTAINTY_AWARE and (
            row.source_row_id is None or row.energy_residual is None or row.duration_residual is None
        ):
            errors.append("missing paired residual identity")
    return errors


def _moments(values, prefix):
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {f"{prefix}_{key}": np.nan for key in ("mean", "min", "p05", "median", "p95", "max")}
    q = np.quantile(array, [0, .05, .5, .95, 1])
    return {f"{prefix}_mean": array.mean(), **dict(zip(
        (f"{prefix}_{key}" for key in ("min", "p05", "median", "p95", "max")), q, strict=True))}


def _bank_summary(bank, key, config, elapsed):
    arrivals = np.array([len(case.requests) for case in bank], dtype=int)
    expected = [sum(row.virtual_expected_count for row in case.intervals) for case in bank]
    total_energy = [sum(request.requested_energy_kwh for request in case.requests) for case in bank]
    vehicles = [row for case in bank for row in case.vehicles]
    intervals = [row for case in bank for row in case.intervals]
    sessions = [row.request.requested_energy_kwh for row in vehicles]
    durations = [row.duration_proxy_minutes for row in vehicles]
    windows = [(row.request.departure_deadline - row.request.arrival_time).total_seconds() / 60 for row in vehicles]
    counts = {tuple(row.arrivals for row in case.intervals) for case in bank}
    trajectories = {tuple((r.arrival_time, r.requested_energy_kwh, r.departure_deadline, r.max_charging_power_kw)
                          for r in case.requests) for case in bank}
    return dict(
        **key, scenarios=len(bank), interval_rows=len(intervals), scaled_expected_arrivals_mean=np.mean(expected),
        actual_mean_arrivals=arrivals.mean(), actual_sd_arrivals=arrivals.std(ddof=1) if len(arrivals) > 1 else np.nan,
        actual_min_arrivals=arrivals.min(), actual_max_arrivals=arrivals.max(), zero_arrival_scenarios=int(arrivals.size - np.count_nonzero(arrivals)),
        demand_scale=bank[0].scale, generated_requests=int(arrivals.sum()),
        demand_intervals_affected=sum(row.demand_clip_share > 0 for row in intervals),
        demand_clip_equivalent_total=sum(row.demand_clip_share for row in intervals),
        mean_demand_clip_share=np.mean([row.demand_clip_share for row in intervals]),
        energy_floor_count=sum(value <= config.minimum_energy_kwh + TOLERANCE for value in sessions),
        duration_floor_count=sum(value <= config.minimum_duration_minutes + TOLERANCE for value in durations),
        energy_adjustment_clip_equivalent_total=sum(row.energy_clip_share for row in vehicles),
        duration_adjustment_clip_equivalent_total=sum(row.duration_clip_share for row in vehicles),
        deadlines_beyond_arrival_horizon=sum(row.request.departure_deadline > case.intervals[-1].arrival_time
                                              for case in bank for row in case.vehicles),
        latest_deadline=max((row.request.departure_deadline for row in vehicles), default=None),
        distinct_arrival_paths=len(counts), distinct_request_paths=len(trajectories), generation_seconds=elapsed,
        **_moments(total_energy, "scenario_total_kwh"), **_moments(sessions, "request_energy_kwh"),
        **_moments(durations, "duration_proxy_minutes"), **_moments(windows, "deadline_window_minutes"),
    )


def compare_banks(root, experiment, station):
    """Use common forecast seeds at each issue and preserve the realised generator."""
    seed = experiment["forecast_seed"]
    horizon = experiment["horizon_minutes"]
    batch = experiment["stochastic_scenarios"]
    common_training = load_training_calibration(root / STATION_CONTEXT)
    realised_before = generate_informed_scenario("stress", station, common_training, seed=seed)
    realised_ids = {request.vehicle_id for request in realised_before.requests}
    bank_rows, profiles, scenarios, audits, simulations, runtime = [], [], [], [], [], []
    for version in VERSIONS:
        provider = load_forecast_provider(root, version=version, station=station)
        config = provider.config
        standard = [(pd.Timestamp(issue), level) for issue in config.demonstration_issue_times for level in DEMAND_LEVELS]
        if any(issue.date().isoformat() != experiment["forecast_issue_date"] for issue, _ in standard):
            raise ValueError("The standard forecast issues must match the original Phase 6 date.")
        midnight = pd.Timestamp(f"{experiment['forecast_issue_date']} {experiment['midnight_issue_time']}")
        print(f"Generating {version} with {len(standard) + 1} bounded issue/demand conditions.", flush=True)
        for issue, level in [*standard, (midnight, experiment["midnight_demand_level"])]:
            for mode in ForecastMode:
                key = dict(version=version, issue_time=issue, demand_level=level, mode=mode.value,
                           forecast_seed=seed, horizon_minutes=horizon, crosses_midnight=issue == midnight)
                started = perf_counter()
                bank = provider.generate(issue.to_pydatetime(), demand_level=level, horizon_minutes=horizon,
                                         seed=seed, scenario_count=batch, mode=mode)
                elapsed = perf_counter() - started
                expected_size = batch if mode == ForecastMode.UNCERTAINTY_AWARE else 1
                if len(bank) != expected_size or not np.isclose(sum(scenario.weight for scenario in bank), 1.0):
                    raise RuntimeError(f"Invalid forecast bank size or weights for {key}.")
                if any(request.vehicle_id in realised_ids for case in bank for request in case.requests):
                    raise RuntimeError("Forecast requests share realised request identities.")
                bank_rows.append(_bank_summary(bank, key, config, elapsed))
                runtime.append(dict(**key, scenarios=len(bank), generation_seconds=elapsed, seconds_per_scenario=elapsed / len(bank)))
                for case in bank:
                    errors = scenario_errors(case, station, config, horizon)
                    audit = dict(**key, scenario_id=case.scenario_id, check="synthetic_requests", baseline_id="",
                                 requests=len(case.requests), violations=len(errors), details="; ".join(errors))
                    audits.append(audit)
                    scenarios.append(dict(**key, scenario_id=case.scenario_id, generated_arrivals=len(case.requests),
                                          pre_rounding_arrivals=sum(r.virtual_expected_count for r in case.intervals),
                                          requested_energy_total_kwh=sum(r.requested_energy_kwh for r in case.requests),
                                          mean_demand_clip_share=np.mean([r.demand_clip_share for r in case.intervals]),
                                          last_simulation_boundary=case.end_time))
                for index, time in enumerate(bank[0].intervals, start=1):
                    series = [case.intervals[index - 1] for case in bank]
                    profiles.append(dict(**key, lead_minutes=index * config.interval_minutes, target_time=time.arrival_time,
                                         raw_pooled_point=time.point_pooled_count,
                                         expected_arrivals_mean=np.mean([row.virtual_expected_count for row in series]),
                                         rounded_arrivals_mean=np.mean([row.arrivals for row in series])))
                if mode == ForecastMode.UNCERTAINTY_AWARE:
                    case = bank[0]
                    for policy in BASELINES[:2]:
                        result = simulate(case.requests, station, start_time=case.issue_time, end_time=case.end_time,
                                          queue_policy=policy.queue_policy, power_policy=policy.power_policy)
                        checks = audit_constraints(result)
                        metrics = compute_metrics(result)
                        if metrics["arrivals"] != len(case.requests):
                            checks.append("simulator changed the request population")
                        row = dict(**key, scenario_id=case.scenario_id, baseline_id=policy.baseline_id)
                        simulations.append(dict(**row, simulation_end=case.end_time, **metrics))
                        audits.append(dict(**row, check="simulator_compatibility", requests=len(case.requests),
                                           violations=len(checks), details="; ".join(checks)))
    realised_after = generate_informed_scenario("stress", station, common_training, seed=seed)
    if realised_before != realised_after:
        raise RuntimeError("The forecast comparisons altered the independently seeded realised request set.")
    rows = pd.DataFrame(scenarios)
    _check_phase6_parity(root, rows)
    return {"forecast_bank_comparison": pd.DataFrame(bank_rows), "forecast_arrival_profiles": pd.DataFrame(profiles),
            "forecast_scenario_metrics": rows, "scenario_generation_runtime": pd.DataFrame(runtime),
            "simulator_compatibility": pd.DataFrame(simulations), "constraint_audit": pd.DataFrame(audits)}


def _check_phase6_parity(root, scenarios):
    """Match original-version seed 42 demonstrations against the archived Phase 6 output."""
    original = scenarios.loc[scenarios.version.eq(DEFAULT) & ~scenarios.crosses_midnight]
    archived = pd.read_csv(root / "outputs/results/uncertainty/scenario_metrics.csv", parse_dates=["last_simulation_boundary"])
    columns = ["scenario_id", "generated_arrivals", "pre_rounding_arrivals", "requested_energy_total_kwh",
               "mean_demand_clip_share", "last_simulation_boundary"]
    pd.testing.assert_frame_equal(original[columns].sort_values("scenario_id").reset_index(drop=True),
                                  archived[columns].sort_values("scenario_id").reset_index(drop=True),
                                  check_dtype=False, rtol=1e-12, atol=1e-10)
