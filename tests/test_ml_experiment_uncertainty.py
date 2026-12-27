"""Check versioned forecast inputs, July isolation and Phase 6 parity."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.forecast_scenarios import ForecastMode, UncertaintyConfig, load_forecast_generator
from src.ml_evaluation import pair_session_residuals
from src.ml_prediction import load_model
from src.scenario_generator import generate_informed_scenario, load_training_calibration
from src.uncertainty import JULY_START, JULY_STOP, DemandResidualPool, integer_counts
from src.ml_experiments.forecast_comparison import scenario_errors
from src.ml_experiments.forecast_provider import (
    DEFAULT, FIXED_CONFIG, REGISTRY_FILE, STATION_CONTEXT, TASKS, VERSIONS, load_forecast_provider,
)
from src.ml_experiments.july_calibration import Calibration, TARGET, july_diagnostics, operational_rows, residual_records
from src.ml_experiments.prediction_adapter import load_experimental_model, predict_delivered_energy, predict_elapsed_duration


ROOT = Path(__file__).resolve().parents[1]
UNCERTAINTY = UncertaintyConfig.from_json(ROOT / FIXED_CONFIG)


def _demand():
    clock = pd.date_range(JULY_START, JULY_STOP, freq="15min", inclusive="left")
    return residual_records(pd.DataFrame({"timestamp": clock}), np.ones(len(clock)), np.full(len(clock), .5),
                            task="demand_calendar", model_id="test-calendar")


class JulyMethodTests(unittest.TestCase):
    def test_residual_sign_and_nonnegative_point_guard(self):
        frame = pd.DataFrame({"timestamp": pd.date_range(JULY_START, periods=2, freq="15min")})
        saved = residual_records(frame, [1, 0], [.5, .3], task="demand_calendar", model_id="test")
        np.testing.assert_allclose(saved.residual, [.5, -.3])
        np.testing.assert_allclose(saved.absolute_error, [.5, .3])
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            residual_records(frame, [1, 0], [-1, .3], task="demand_calendar", model_id="test")

    def test_operational_rows_have_no_pre_cutoff_issues_or_duplicate_targets(self):
        demand = _demand()
        issues = operational_rows(demand, JULY_START, UNCERTAINTY)
        self.assertEqual(len(demand), 2976)
        self.assertEqual(len(issues), 2968)
        self.assertEqual(issues.issue_time.min(), JULY_START)
        self.assertEqual(issues.timestamp.min(), JULY_START + pd.Timedelta(minutes=15))
        self.assertTrue(issues.timestamp.is_unique)
        groups = issues.groupby("issue_time").lead_minutes.agg(list)
        self.assertTrue(all(leads == list(range(15, 121, 15)) for leads in groups))

    def test_day_blocks_reject_missing_slots_and_respect_fallbacks(self):
        days = pd.to_datetime(["2022-07-01", "2022-07-02", "2022-07-04", "2022-07-05", "2022-07-09"])
        stamps = [stamp for day in days for stamp in pd.date_range(day, periods=96, freq="15min")]
        rows = pd.DataFrame({"timestamp": stamps, "residual": np.arange(len(stamps))})
        with self.assertRaisesRegex(ValueError, "every interval"):
            DemandResidualPool.from_frame(rows.iloc[1:], 15, 2)
        pool = DemandResidualPool.from_frame(rows, 15, 2)
        self.assertEqual(pool.candidate_days(pd.Timestamp("2025-01-04"))[1], "day_of_week")
        self.assertEqual(pool.candidate_days(pd.Timestamp("2025-01-06"))[1], "weekday_or_weekend")
        global_pool = DemandResidualPool.from_frame(rows, 15, 4)
        self.assertEqual(global_pool.candidate_days(pd.Timestamp("2025-01-06"))[1], "all_days")
        arrivals = pd.date_range("2025-01-05 23:30", periods=5, freq="15min")
        residual, chosen, fallback = pool.sample_blocks(arrivals, np.random.default_rng(42))
        self.assertEqual(chosen[0], chosen[1])
        self.assertEqual(chosen[2], chosen[-1])
        self.assertEqual(list(residual[:2] % 96), [94, 95])
        self.assertEqual(list(residual[2:] % 96), [0, 1, 2])
        self.assertEqual(len(fallback), len(arrivals))

    def test_july_diagnostic_excludes_unfinished_early_session_labels(self):
        demand = _demand()
        starts = pd.to_datetime(["2022-07-03 10:00", "2022-07-21 23:00", "2022-07-22 01:00"], format="mixed")
        ends = pd.to_datetime(["2022-07-03 11:00", "2022-07-22 03:00", "2022-07-22 02:00"], format="mixed")
        context = pd.DataFrame({"session_start": starts, "source_row_id": [1, 2, 3], "Location": "public area",
                                "ChargerType": 0, "ChargerCompany": 1, "duration_agrees_within_tolerance": True})
        energy = residual_records(context, [10, 1000, 10], [8, 8, 8], task="energy", model_id="B")
        duration = residual_records(context, [60, 1000, 60], [50, 50, 50], task="duration", model_id="C")
        pairs = pair_session_residuals(energy, duration, dict(calibration_start=JULY_START, test_start=JULY_STOP))
        wrong = duration.assign(session_start=duration.session_start + pd.Timedelta(minutes=1))
        with self.assertRaisesRegex(ValueError, "disagree"):
            pair_session_residuals(energy, wrong, dict(calibration_start=JULY_START, test_start=JULY_STOP))
        calibration = Calibration("fixture", demand, pairs.assign(session_end=ends),
                                  operational_rows(demand, JULY_START, UNCERTAINTY), {})
        _, intervals, bias = july_diagnostics(calibration, UNCERTAINTY)
        later_energy = next(row for row in intervals if row["target"] == TARGET["energy"])
        self.assertEqual((later_energy["observations"], later_energy["covered"], later_energy["mean_width"]), (1, 1, 0))
        later_bias = next(row for row in bias if row["target"] == TARGET["energy"] and row["mode"] == "calibrated")
        self.assertEqual(later_bias["bias"], 0)
        operational = next(row for row in intervals if row["scope"] == "operational_horizon" and row["lead_minutes"] == "scope_all")
        self.assertEqual(operational["observations"], 952)

    def test_stochastic_and_cumulative_integer_conversions(self):
        fixed = integer_counts([.5, .5, .5])
        np.testing.assert_array_equal(fixed, [1, 0, 1])
        expected = np.full(50_000, 2.4)
        a = integer_counts(expected, np.random.default_rng(42))
        b = integer_counts(expected, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(set(a), {2, 3})
        self.assertLess(abs(a.mean() - 2.4), .01)

    def test_missing_experimental_registry_reports_the_remedy(self):
        with TemporaryDirectory() as folder, patch("src.ml_experiments.forecast_provider.REGISTRY_FILE", Path(folder) / "missing.json"):
            with self.assertRaisesRegex(FileNotFoundError, "Run Phase 12A"):
                load_forecast_provider(ROOT, version="experimental_ml")


@unittest.skipUnless((ROOT / REGISTRY_FILE).is_file(), "Run Phase 12A to verify the local calibrated version artifacts.")
class VersionedProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.providers = {version: load_forecast_provider(ROOT, version=version) for version in VERSIONS}
        cls.issue = pd.Timestamp("2025-01-06 23:30").to_pydatetime()

    def test_loads_separate_versions_and_requires_matching_model_and_residual_hashes(self):
        ids = {version: getattr(provider.generator.calendar_model, "metadata").get(
            "candidate_id", provider.generator.calendar_model.metadata.get("model_id")) for version, provider in self.providers.items()}
        self.assertEqual(ids, {"original_phase9": "rf_shallow", "refitted_control": "A2-03", "experimental_ml": "A2-11"})
        from src.ml_experiments.forecast_provider import hash_file

        for artifact in ("demand_calendar.joblib", "calibration_energy.csv"):
            def altered(path):
                return "corrupted" if path.name == artifact else hash_file(path)

            with self.subTest(artifact=artifact), patch("src.ml_experiments.forecast_provider.hash_file", side_effect=altered):
                with self.assertRaisesRegex(ValueError, "fingerprints differ"):
                    load_forecast_provider(ROOT, version="experimental_ml")

    def test_original_default_works_without_registry_and_never_loads_a1(self):
        with (
            TemporaryDirectory() as folder,
            patch("src.ml_experiments.forecast_provider.REGISTRY_FILE", Path(folder) / "missing.json"),
            patch("src.ml_experiments.forecast_provider.load_model", wraps=load_model) as loader,
        ):
            default = load_forecast_provider(ROOT)
            self.assertEqual([call.args[1] for call in loader.call_args_list], list(TASKS))
            legacy = load_forecast_generator(ROOT, UNCERTAINTY, default.station)
            identity = dict(seed=42, mode=ForecastMode.UNCERTAINTY_AWARE, scenario_count=3)
            self.assertEqual(default.version, DEFAULT)
            self.assertEqual(default.generate(self.issue, 60, **identity), legacy.generate(self.issue, 60, **identity))

    def test_july_units_and_source_row_alignment_match_public_adapters(self):
        original = self.providers[DEFAULT].generator.session_pairs
        for version, role in (("refitted_control", "refitted_control"), ("experimental_ml", "selected")):
            with self.subTest(version=version):
                generator = self.providers[version].generator
                pairs = generator.session_pairs
                pd.testing.assert_frame_equal(pairs[["source_row_id", "session_start", "actual_energy", "actual_duration"]],
                                              original[["source_row_id", "session_start", "actual_energy", "actual_duration"]])
                self.assertTrue(pairs.session_end.lt(JULY_STOP).all())
                context = pairs[["session_start", "Location", "ChargerType", "ChargerCompany"]].iloc[:10]
                for task, estimate, unit in (("energy", predict_delivered_energy, "kWh"),
                                              ("duration", predict_elapsed_duration, "min")):
                    model = load_experimental_model(ROOT / "models/experiments", task, role=role)
                    self.assertEqual(model.metadata["target_unit"], unit)
                    np.testing.assert_allclose(estimate(model, context), pairs[f"predicted_{task}"].iloc[:10])

    def test_midnight_bank_is_reproducible_feasible_and_independent_of_realisation(self):
        station = self.providers[DEFAULT].station
        training = load_training_calibration(ROOT / STATION_CONTEXT)
        first = generate_informed_scenario("stress", station, training, seed=42)
        compared = []
        for version, provider in self.providers.items():
            with self.subTest(version=version):
                args = {"demand_level": "stress", "seed": 42, "scenario_count": 3}
                bank = provider.generate(self.issue, **args)
                self.assertEqual(len(bank), 3)
                self.assertEqual(bank, provider.generate(self.issue, **args))
                self.assertNotEqual(bank, provider.generate(self.issue, **{**args, "seed": 43}))
                self.assertTrue(all(len(item.intervals) == 8 for item in bank))
                self.assertTrue(all(item.intervals[0].arrival_time.date() != item.intervals[-1].arrival_time.date() for item in bank))
                residuals = provider.generator.session_pairs.set_index("source_row_id")
                for item in bank:
                    self.assertEqual(scenario_errors(item, station, UNCERTAINTY, 120), [])
                    for vehicle in item.vehicles:
                        residual = residuals.loc[vehicle.source_row_id]
                        self.assertAlmostEqual(vehicle.energy_residual, residual.residual_energy)
                        self.assertAlmostEqual(vehicle.duration_residual, residual.residual_duration)
                compared.append(tuple(interval.point_pooled_count for interval in bank[0].intervals))
        self.assertGreater(len(set(compared)), 1)
        self.assertEqual(first, generate_informed_scenario("stress", station, training, seed=42))
