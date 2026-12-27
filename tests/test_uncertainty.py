"""Checks for July calibration, scenario information isolation and simulation compatibility."""

import inspect
import json
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from scripts.generate_forecast_scenarios import model_hashes
from src.baselines import BASELINES
from src.entities import StationConfig, VehicleRequest, validate_grid_time
from src.forecast_scenarios import ForecastGenerator, ForecastMode, TrainingDemand, UncertaintyConfig, demand_scale, read_training_demand
from src.metrics import compute_metrics
from src.ml_models import make_pipeline, validated_features
from src.ml_prediction import SavedModel, load_model
from src.preprocessing import CALENDAR_FEATURES, SESSION_CATEGORIES, add_calendar_features
from src.simulation import simulate
from src.uncertainty import DemandResidualPool, add_residual, heldout_interval_diagnostics, integer_counts, read_calibration, session_residual_group


ROOT = Path(__file__).resolve().parents[1]
CONFIG = UncertaintyConfig.from_json(ROOT / "config/uncertainty_config.json")
ISSUE = datetime(2025, 1, 6, 23, 30)


def demand_rows(days, step=15):
    rows = []
    for index, day in enumerate(days):
        time = pd.date_range(day, periods=1440 // step, freq=f"{step}min")
        rows.append(pd.DataFrame({"timestamp": time, "residual": index + np.arange(len(time)) / 100}))
    return pd.concat(rows, ignore_index=True)


def sample_pairs():
    return pd.DataFrame({"source_row_id": [101, 102, 103], "hour": [23, 0, 0],
                         "residual_energy": [-2.0, 2.0, 4.0], "residual_duration": [-60.0, 30.0, 80.0]})


def constant_model(task, prediction):
    starts = pd.Series(pd.date_range("2022-01-01", periods=2, freq="15min"))
    inputs = add_calendar_features(starts)
    categories = list(SESSION_CATEGORIES) if task in ("energy", "duration") else []
    for name in categories:
        inputs[name] = "public area" if name == "Location" else 0
    features = [*CALENDAR_FEATURES, *categories]
    model = make_pipeline("reference", {"method": "training_mean"}, tuple(categories), 42)
    model.fit(validated_features(inputs, features, categories), [prediction, prediction])
    metadata = {"task": task, "input_features": features, "categorical_features": categories,
                "forecast_settings": {"interval_minutes": 15}}
    return SavedModel(model, metadata)


def fixture_generator():
    # Distinct day offsets and within-day slots detect accidental reshuffling.
    residuals = demand_rows(["2022-07-04", "2022-07-05", "2022-07-11", "2022-07-12"])
    pool = DemandResidualPool.from_frame(residuals, 15, 2)
    settings = replace(CONFIG, minimum_matching_days=2, minimum_residual_subgroup_size=2)
    slots = pd.Series([0.7], index=pd.MultiIndex.from_tuples([(0, 23, 45)]))
    return ForecastGenerator(settings, StationConfig(charging_efficiency=0.8), TrainingDemand(24, slots, 0.5, 3, 72),
                             constant_model("demand_calendar", 0.9), constant_model("energy", 1.5),
                             constant_model("duration", 20), residuals, residuals, sample_pairs(), pool, 0)


class CalibrationTests(unittest.TestCase):
    def test_training_daily_scale_uses_full_training_days_and_no_later_targets(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "demand.csv"
            pd.DataFrame({"timestamp": pd.date_range("2022-01-01", periods=49, freq="1h"),
                          "split": ["train"] * 48 + ["test"],
                          "session_start_count": [0] * 24 + [2] * 24 + [500]}).to_csv(file, index=False)
            training = read_training_demand(file, {"train_start": "2022-01-01", "selection_start": "2022-01-03"}, 60)
        self.assertEqual((training.days, training.total, training.daily_mean), (2, 48, 24))
        self.assertAlmostEqual(demand_scale(15, training.daily_mean), 0.625)
        self.assertEqual(demand_scale(0, training.daily_mean), 0)
        with self.assertRaisesRegex(ValueError, "daily mean"):
            demand_scale(15, 0)

    def test_residual_sign_and_lower_bounds(self):
        values, clipped = add_residual(2, [-3, -1, 4], 0.01)
        np.testing.assert_allclose(values, [0.01, 1, 6])
        np.testing.assert_array_equal(clipped, [True, False, False])

    def test_rejects_test_rows_and_wrong_residual_sign(self):
        base = {"timestamp": "2022-07-10 15:00", "actual": 1, "predicted": 3, "residual": -2,
                "absolute_error": 2, "evaluation_split": "calibration", "task": "demand_calendar", "selected": True}
        with TemporaryDirectory() as directory:
            file = Path(directory) / "fixture.csv"
            pd.DataFrame([base]).to_csv(file, index=False)
            self.assertEqual(read_calibration(file, "timestamp", "demand_calendar")["residual"].item(), -2)
            for update in ({"timestamp": "2022-08-01", "evaluation_split": "test"}, {"residual": 2},
                           {"timestamp": "2022-08-01"}):
                pd.DataFrame([{**base, **update}]).to_csv(file, index=False)
                with self.subTest(update=update), self.assertRaises(ValueError):
                    read_calibration(file, "timestamp", "demand_calendar")

    def test_sampled_residuals_stay_in_slot_order_across_midnight(self):
        generator = fixture_generator()
        times = pd.date_range(ISSUE + timedelta(minutes=15), periods=5, freq="15min")
        residual, source, group = generator.demand_pool.sample_blocks(times, np.random.default_rng(7))
        self.assertEqual(group, ["day_of_week"] * len(times))
        self.assertTrue(all(item == source[1] for item in source[1:]))
        self.assertNotEqual(source[0], source[1])
        np.testing.assert_allclose(np.diff(residual[1:]), [0.01, 0.01, 0.01])
        self.assertEqual(source[0].weekday(), 0)
        self.assertEqual(source[1].weekday(), 1)

    def test_block_and_session_pool_fallbacks(self):
        generator = fixture_generator()
        self.assertEqual(generator.demand_pool.candidate_days(pd.Timestamp("2025-01-08"))[1], "weekday_or_weekend")
        self.assertEqual(generator.demand_pool.candidate_days(pd.Timestamp("2025-01-11"))[1], "all_days")
        pool, group = session_residual_group(sample_pairs(), 1, 2, "paired_time_of_day")
        self.assertEqual((pool.source_row_id.tolist(), group), ([102, 103], "hours_00_05"))
        self.assertEqual(session_residual_group(sample_pairs(), 23, 2, "paired_time_of_day")[1], "all_pairs")
        with self.assertRaisesRegex(ValueError, "same supported paired"):
            replace(CONFIG, energy_residual_sampling="paired_full_pool")

    def test_integer_counts_are_nonnegative_and_preserve_fractional_expectation(self):
        fixed = integer_counts(np.array([0.2, 0.2, 0.2, 0.7, 0.7]))
        np.testing.assert_array_equal(fixed, [0, 0, 1, 0, 1])
        sampled = integer_counts(np.full(20000, 0.25), np.random.default_rng(42))
        self.assertTrue((sampled >= 0).all())
        self.assertAlmostEqual(float(sampled.mean()), 0.25, delta=0.012)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            integer_counts(np.array([-0.01]))

    def test_heldout_pool_excludes_early_sessions_with_late_labels(self):
        demand = demand_rows(["2022-07-20", "2022-07-21", "2022-07-22"], 60).assign(actual=2.0, predicted=1.0)
        pairs = pd.DataFrame({"source_row_id": [1, 2, 3], "hour": [10, 10, 10],
                              "session_start": pd.to_datetime(["2022-07-20 10:00", "2022-07-21 10:00", "2022-07-22 10:00"]),
                              "session_end": pd.to_datetime(["2022-07-20 11:00", "2022-07-22 00:00", "2022-07-22 11:00"]),
                              "actual_energy": [3.0, 102.0, 3.0], "predicted_energy": [2.0] * 3,
                              "residual_energy": [1.0, 100.0, 1.0], "actual_duration": [60.0, 165.0, 61.0],
                              "predicted_duration": [55.0] * 3, "residual_duration": [5.0, 110.0, 6.0]})
        rows = heldout_interval_diagnostics(demand, pairs, cutoff="2022-07-22", interval_minutes=60, minimum_days=1,
                                            minimum_pairs=2, session_method="paired_time_of_day", energy_floor=0.01,
                                            duration_floor=1, coverage=0.9)
        sessions = rows[rows["source_row_id"].notna()]
        self.assertEqual(sessions["source_row_id"].unique().tolist(), [3])
        self.assertTrue(sessions["pool_observations"].eq(1).all())
        self.assertEqual(sessions["covered"].tolist(), [True, False])


class ForecastTests(unittest.TestCase):
    def test_all_point_modes_are_deterministic_and_reference_uses_training_slots(self):
        generator = fixture_generator()
        for mode in (ForecastMode.RAW_POINT, ForecastMode.CALIBRATED_POINT, ForecastMode.STATISTICAL_REFERENCE_POINT):
            one = generator.generate(ISSUE, 60, seed=2, mode=mode)
            two = generator.generate(ISSUE, 60, seed=3, mode=mode)
            self.assertEqual(one, two)
            self.assertEqual(len(one), 1)
            case = one[0]
            self.assertAlmostEqual(sum(row.arrivals for row in case.intervals),
                                   sum(row.virtual_expected_count for row in case.intervals), delta=0.5 + 1e-9)
            self.assertEqual(case.requests[0].max_charging_power_kw, 3.7)
        reference = generator.generate(ISSUE, 60, mode=ForecastMode.STATISTICAL_REFERENCE_POINT)[0]
        self.assertEqual(reference.intervals[0].point_pooled_count, 0.7)
        self.assertEqual(reference.intervals[1].point_pooled_count, 0.5)

    def test_stochastic_bank_reproduces_and_keeps_pairs_together(self):
        generator = fixture_generator()
        first = generator.generate(ISSUE, 60, seed=42, scenario_count=4)
        self.assertEqual(first, generator.generate(ISSUE, 60, seed=42, scenario_count=4))
        other = generator.generate(ISSUE, 60, seed=43, scenario_count=4)
        self.assertNotEqual([case.intervals for case in first], [case.intervals for case in other])
        self.assertEqual(sum(case.weight for case in first), 1)
        pairs = generator.session_pairs.set_index("source_row_id")
        for case in first:
            for vehicle in case.vehicles:
                row = pairs.loc[vehicle.source_row_id]
                self.assertEqual((vehicle.energy_residual, vehicle.duration_residual), (row.residual_energy, row.residual_duration))
                self.assertAlmostEqual(vehicle.request.requested_energy_kwh, max(0.01, vehicle.predicted_energy_kwh + row.residual_energy))
                self.assertAlmostEqual(vehicle.duration_proxy_minutes, max(1, vehicle.predicted_duration_minutes + row.residual_duration))

    def test_grid_deadline_efficiency_and_power_limits(self):
        generator = fixture_generator()
        case = generator.generate(ISSUE, 60, mode=ForecastMode.CALIBRATED_POINT)[0]
        self.assertEqual(len({req.vehicle_id for req in case.requests}), len(case.requests))
        self.assertGreater(case.end_time, ISSUE + timedelta(minutes=120))
        for vehicle in case.vehicles:
            req = vehicle.request
            self.assertEqual(vehicle.scenario_id, case.scenario_id)
            validate_grid_time(req.arrival_time, 15, "arrival")
            validate_grid_time(req.departure_deadline, 15, "deadline")
            self.assertGreater(req.departure_deadline, req.arrival_time)
            self.assertIn(req.max_charging_power_kw, generator.station.vehicle_power_options_kw)
            solo = generator.station.maximum_feasible_power_kw(req.max_charging_power_kw) * generator.station.charging_efficiency
            self.assertGreaterEqual((req.departure_deadline - req.arrival_time).total_seconds() / 60 + 1e-9,
                                    max(60 * req.requested_energy_kwh / solo, vehicle.duration_proxy_minutes) + 30)

    def test_zero_nominal_demand_and_positive_proxy_floors(self):
        generator = fixture_generator()
        self.assertEqual(generator.generate(ISSUE, 0, scenario_count=1)[0].requests, ())
        low = replace(generator, energy_model=constant_model("energy", 0.001), duration_model=constant_model("duration", 0.5))
        case = low.generate(ISSUE, 60, mode=ForecastMode.RAW_POINT)[0]
        self.assertTrue(case.vehicles)
        self.assertTrue(all(row.request.requested_energy_kwh == 0.01 and row.duration_proxy_minutes == 1 for row in case.vehicles))

    def test_clock_only_api_and_strictly_future_arrivals(self):
        generator = fixture_generator()
        observed = VehicleRequest("already-arrived", ISSUE, 5, ISSUE + timedelta(hours=2), 7)
        self.assertNotIn("actual_requests", inspect.signature(generator.generate).parameters)
        with self.assertRaises(TypeError):
            generator.generate(ISSUE, 60, actual_requests=[observed])
        bank = generator.generate(ISSUE, 60, scenario_count=1)
        case = bank[0]
        self.assertEqual(case.intervals[0].arrival_time, ISSUE + timedelta(minutes=15))
        self.assertEqual(case.intervals[-1].arrival_time, ISSUE + timedelta(minutes=120))
        self.assertTrue(all(row.arrival_time > ISSUE for row in case.requests))
        self.assertNotIn(observed, case.requests)
        self.assertEqual(observed.requested_energy_kwh, 5)
        with self.assertRaisesRegex(ValueError, "seed"):
            generator.generate(ISSUE, 60, seed=1001)

    def test_existing_simulator_can_run_identical_generated_requests_with_b1_b2(self):
        generator = fixture_generator()
        case = generator.generate(ISSUE, 60, scenario_count=1)[0]
        for baseline in BASELINES[:2]:
            result = simulate(case.requests, generator.station, start_time=ISSUE, end_time=case.end_time,
                              queue_policy=baseline.queue_policy, power_policy=baseline.power_policy)
            metrics = compute_metrics(result)
            self.assertEqual(metrics["arrivals"], len(case.requests))
            self.assertEqual(metrics["constraint_violations"], 0)

    def test_forecasting_with_loaded_artifacts_preserves_original_bytes(self):
        generator = fixture_generator()
        with TemporaryDirectory() as directory:
            models = Path(directory)
            for key, model in (("demand_calendar", generator.calendar_model), ("energy", generator.energy_model),
                               ("duration", generator.duration_model)):
                joblib.dump(model.pipeline, models / f"{key}.joblib")
                (models / f"{key}.json").write_text(json.dumps(model.metadata), encoding="utf-8")
            before = model_hashes(models)
            loaded = replace(generator, calendar_model=load_model(models, "demand_calendar"),
                             energy_model=load_model(models, "energy"), duration_model=load_model(models, "duration"))
            loaded.generate(ISSUE, 25, scenario_count=2)
            self.assertEqual(model_hashes(models), before)


if __name__ == "__main__":
    unittest.main()
