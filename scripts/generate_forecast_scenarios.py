"""Generate the Phase 6 forecast demonstrations and held-out July diagnostics."""

import argparse
import hashlib
import json
from dataclasses import asdict, fields
from pathlib import Path

import pandas as pd

from src.baselines import BASELINES
from src.entities import StationConfig, VehicleRequest
from src.forecast_scenarios import ForecastMode, ScenarioVehicle, UncertaintyConfig, load_forecast_generator, validate_forecast_seed
from src.metrics import compute_metrics
from src.scenario_generator import DEMAND_LEVELS
from src.simulation import simulate
from src.uncertainty import empirical_interval, heldout_interval_diagnostics
from src.uncertainty_reporting import write_figures


ROOT = Path(__file__).resolve().parents[1]


def model_hashes(directory: Path) -> dict[str, str]:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(directory.iterdir())
            if path.is_file() and path.suffix in {".joblib", ".json"}}


def _scenario_records(bank, level):
    profile_rows, vehicle_rows, summary_rows = [], [], []
    for scenario in bank:
        identifier = {"scenario_id": scenario.scenario_id, "mode": str(scenario.mode), "demand_level": level,
                      "nominal_daily_arrivals": scenario.nominal_daily_arrivals, "issue_time": scenario.issue_time,
                      "seed": scenario.seed, "weight": scenario.weight, "demand_scale": scenario.scale}
        expected = sum(row.virtual_expected_count for row in scenario.intervals)
        profile_rows.extend({**identifier, **asdict(interval)} for interval in scenario.intervals)
        for vehicle in scenario.vehicles:
            attributes = asdict(vehicle)
            vehicle_rows.append({**identifier, "input_type": "synthetic_forecast", **attributes.pop("request"), **attributes})
        summary_rows.append({**identifier, "forecast_arrivals_through": scenario.intervals[-1].arrival_time,
                             "last_simulation_boundary": scenario.end_time, "generated_arrivals": len(scenario.requests),
                             "pre_rounding_arrivals": expected, "integer_conversion_delta": len(scenario.requests) - expected,
                             "mean_demand_clip_share": sum(r.demand_clip_share for r in scenario.intervals) / len(scenario.intervals),
                             "requested_energy_total_kwh": sum(r.requested_energy_kwh for r in scenario.requests)})
    return profile_rows, vehicle_rows, summary_rows


def _compatibility(scenario, station, level):
    """Smoke-test B1 and B2 against exactly the same generated future requests."""
    requests = scenario.requests
    output = []
    for baseline in BASELINES[:2]:
        result = simulate(requests, station, start_time=scenario.issue_time, end_time=scenario.end_time,
                          queue_policy=baseline.queue_policy, power_policy=baseline.power_policy)
        metrics = compute_metrics(result)
        if metrics["constraint_violations"] or metrics["arrivals"] != len(requests):
            raise RuntimeError(f"Compatibility audit failed for {scenario.scenario_id} and {baseline.baseline_id}.")
        output.append({"scenario_id": scenario.scenario_id, "demand_level": level, "issue_time": scenario.issue_time,
                       "baseline_id": baseline.baseline_id, "seed": scenario.seed, "simulation_end": scenario.end_time, **metrics})
    return output


def _bank_bands(profiles, coverage, interval_keys):
    rows = []
    uncertain = profiles.loc[profiles["mode"].eq(ForecastMode.UNCERTAINTY_AWARE)]
    for key, group in uncertain.groupby(interval_keys, sort=False):
        low, high = empirical_interval(group["arrivals"], coverage)
        rows.append({**dict(zip(interval_keys, key, strict=True)), "lower": low, "upper": high,
                     "mean_arrivals": group["arrivals"].mean(), "scenarios": len(group)})
    return pd.DataFrame(rows)


def run_demonstrations(root: Path, seed: int | None = None) -> None:
    config = UncertaintyConfig.from_json(root / "config/uncertainty_config.json")
    station = StationConfig.from_json(root / "config/station_config.json")
    seed = config.random_seed if seed is None else seed
    validate_forecast_seed(seed)
    before = model_hashes(root / "models")
    generator = load_forecast_generator(root, config, station)
    profiles, requests, summaries, checks = [], [], [], []
    for issue_text in config.demonstration_issue_times:
        issue = pd.Timestamp(issue_text)
        for level in DEMAND_LEVELS:
            nominal = getattr(station, f"{level}_daily_arrivals")
            for mode in ForecastMode:
                bank = generator.generate(issue.to_pydatetime(), nominal, seed=seed, mode=mode)
                profile_rows, request_rows, summary_rows = _scenario_records(bank, level)
                profiles.extend(profile_rows)
                requests.extend(request_rows)
                summaries.extend(summary_rows)
                if mode is ForecastMode.UNCERTAINTY_AWARE:
                    checks.extend(_compatibility(bank[0], station, level))

    profile_table = pd.DataFrame(profiles)
    request_columns = ["scenario_id", "mode", "demand_level", "nominal_daily_arrivals", "issue_time", "seed", "weight",
                       "demand_scale", "input_type", *(item.name for item in fields(VehicleRequest)),
                       *(item.name for item in fields(ScenarioVehicle) if item.name not in {"scenario_id", "request"})]
    request_table = pd.DataFrame(requests, columns=request_columns)
    summary = pd.DataFrame(summaries)
    bank_summary = (summary.groupby(["issue_time", "demand_level", "mode"], sort=False)["generated_arrivals"]
                    .agg(scenarios="count", mean_arrivals="mean", std_arrivals="std", min_arrivals="min", max_arrivals="max")
                    .reset_index())
    bands = _bank_bands(profile_table, config.nominal_interval_coverage,
                        ["issue_time", "demand_level", "nominal_daily_arrivals", "arrival_time"])
    diagnostic = heldout_interval_diagnostics(
        generator.demand_residuals, generator.session_pairs, cutoff=config.diagnostic_cutoff,
        interval_minutes=config.interval_minutes, minimum_days=config.minimum_matching_days,
        minimum_pairs=config.minimum_residual_subgroup_size, session_method=config.energy_residual_sampling,
        energy_floor=config.minimum_energy_kwh, duration_floor=config.minimum_duration_minutes,
        coverage=config.nominal_interval_coverage,
    )
    coverage = (diagnostic.groupby("target", sort=False).agg(observations=("covered", "size"), coverage=("covered", "mean"),
                 mean_width=("width", "mean"), median_width=("width", "median"), mean_pool_clip_share=("pool_clipped_share", "mean"))
                 .reset_index().assign(nominal_coverage=config.nominal_interval_coverage))
    residuals = {
        "demand_calendar": generator.demand_residuals["residual"], "demand_lag": generator.lag_residuals["residual"],
        "energy": generator.session_pairs["residual_energy"], "duration": generator.session_pairs["residual_duration"],
    }
    residual_summary = pd.DataFrame(residuals).describe(percentiles=[0.05, 0.50, 0.95]).T.rename_axis("target").reset_index()
    acf = pd.DataFrame([{"task": task, "lag_intervals": lag, "lag_minutes": lag * config.interval_minutes,
                         "autocorrelation": residuals[task].autocorr(lag=lag)}
                        for task in ("demand_calendar", "demand_lag") for lag in range(1, 97)])

    after = model_hashes(root / "models")
    if before != after:
        raise RuntimeError("Frozen model artifacts changed during the forecast demonstration.")
    destination = root / "outputs/results/uncertainty"
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in {"forecast_profiles": profile_table, "synthetic_vehicle_requests": request_table,
                        "scenario_metrics": summary, "bank_summary": bank_summary, "scenario_interval_bands": bands,
                        "heldout_july_intervals": diagnostic, "heldout_july_coverage": coverage,
                        "residual_summary": residual_summary, "demand_residual_autocorrelation": acf,
                        "simulator_compatibility": pd.DataFrame(checks)}.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    cutoff = pd.Timestamp(config.diagnostic_cutoff)
    pairs = generator.session_pairs
    provenance = {"seed": seed, "uncertainty_config": asdict(config), "station_config": asdict(station),
                  "station_operator_from_training": generator.station_operator,
                  "training_days": generator.training.days, "training_starts": generator.training.total,
                  "training_mean_daily_starts": generator.training.daily_mean,
                  "july_session_pairs": len(pairs), "paired_residual_pearson": pairs["residual_energy"].corr(pairs["residual_duration"]),
                  "diagnostic_early_session_labels": int((pairs["session_start"].lt(cutoff) & pairs["session_end"].lt(cutoff)).sum()),
                  "diagnostic_crossing_labels_excluded": int((pairs["session_start"].lt(cutoff) & pairs["session_end"].ge(cutoff)).sum()),
                  "frozen_model_sha256_before": before, "frozen_model_sha256_after": after}
    (destination / "generation_metadata.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    write_figures(profile_table, request_table, bands, coverage, pairs, pd.Timestamp(config.demonstration_issue_times[-1]),
                  station.stress_daily_arrivals, config.nominal_interval_coverage, cutoff, root / "outputs/figures/uncertainty")
    count = int(summary["mode"].eq(ForecastMode.UNCERTAINTY_AWARE).sum())
    print(f"Generated {count} stochastic and {len(summary) - count} deterministic scenarios. "
          f"Checked {len(checks)} matched simulator runs with zero constraint violations.")
    print(f"Training mean daily pooled starts: {generator.training.daily_mean:.4f}. "
          f"Frozen model checksums match for {len(before)} files.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Development seed for the isolated forecast stream.")
    args = parser.parse_args()
    try:
        run_demonstrations(ROOT, args.seed)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Scenario generation failed: {error}\n")


if __name__ == "__main__":
    main()
