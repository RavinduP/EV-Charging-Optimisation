"""Check archive reconstruction and the gated development dashboard workflows."""

import atexit
from dataclasses import replace
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from dashboard.services.results import DataError, read_registry
from dashboard.services.station import TRACE_NAMES, frame_at, read_archive, run_development, saved_run
from src.entities import StationConfig
from src.forecast_scenarios import ForecastMode, UncertaintyConfig, load_forecast_generator


ROOT = Path(__file__).resolve().parents[1]
VERSION = read_registry()[0]
STATION = StationConfig.from_json(VERSION.station_config)
HAS_DEMO = find_spec("streamlit") is not None and find_spec("plotly") is not None
HAS_TRACES = all((VERSION.results_dir / file).is_file() for file in TRACE_NAMES)
HAS_ARCHIVE = not VERSION.missing_files()


@unittest.skipUnless(HAS_TRACES, "Phase 9 representative traces are required.")
class SavedReplayTest(unittest.TestCase):
    def test_replay_rejects_invalid_power_and_missing_trace_schema(self):
        key = ("stress", 1000, "G5_GA_UNCERTAINTY_AWARE")
        intervals, allocations, vehicles = read_archive(VERSION.results_dir)
        index = allocations.index[allocations["method"].eq(key[2])][0]
        for invalid in (-0.1, 51.0):
            with self.subTest(power=invalid), self.assertRaisesRegex(DataError, "charging limit"):
                changed = allocations.copy()
                changed.loc[index, "allocated_power_kw"] = invalid
                saved_run((intervals, changed, vehicles), STATION, key)
        with TemporaryDirectory() as directory:
            for file, table in zip(TRACE_NAMES, (intervals, allocations, vehicles.drop(columns=["vehicle_id"])), strict=True):
                table.to_csv(Path(directory) / file, index=False)
            with self.assertRaisesRegex(DataError, "vehicle_outcomes.csv is missing columns: vehicle_id"):
                read_archive(Path(directory))

    def test_reconstructed_port_states_and_timeline_match_archived_records(self):
        run = saved_run(read_archive(VERSION.results_dir), STATION, ("stress", 1000, "G5_GA_UNCERTAINTY_AWARE"))
        step = int(run.intervals.index[run.intervals["waiting_vehicle_count"].gt(0)][0])
        row = run.intervals.iloc[step]
        state = frame_at(run, step)
        self.assertEqual(len(state["ports"]), STATION.charging_points)
        self.assertEqual(state["connected"], row["connected_vehicle_count"])
        self.assertEqual(len(state["waiting"]), row["waiting_vehicle_count"])
        self.assertAlmostEqual(sum(port[3] or 0 for port in state["ports"]), row["allocated_power_kw"])
        self.assertAlmostEqual(state["delivered"], run.intervals["delivered_energy_kwh"].iloc[:step].sum())
        final = frame_at(run, len(run.intervals))
        self.assertEqual(final["connected"], 0)
        self.assertEqual(final["completed"], run.vehicles["completion_time"].notna().sum())
        self.assertAlmostEqual(final["delivered"], run.vehicles["delivered_energy_kwh"].sum())
        if HAS_DEMO:
            from dashboard.pages.simulation import timeline

            self.assertEqual(list(timeline(run, state["timestamp"]).data[0].y[:-1]),
                             run.intervals["allocated_power_kw"].tolist())

    def test_replay_rejects_duplicate_vehicle_assignments_and_unknown_intervals(self):
        key = ("stress", 1000, "G5_GA_UNCERTAINTY_AWARE")
        intervals, allocations, vehicles = read_archive(VERSION.results_dir)
        case = allocations[allocations["seed"].eq(key[1]) & allocations["method"].eq(key[2])]
        first, second = next(group.index[:2] for _, group in case.groupby("interval_start") if len(group) > 1)
        duplicates = allocations.copy()
        duplicates.loc[second, "vehicle_id"] = duplicates.loc[first, "vehicle_id"]
        with self.assertRaisesRegex(DataError, "duplicate ports or vehicle"):
            saved_run((intervals, duplicates, vehicles), STATION, key)
        unknown_interval = allocations.copy()
        unknown_interval.loc[first, "interval_start"] = "1999-01-01 00:00:00"
        with self.assertRaisesRegex(DataError, "unknown port or interval"):
            saved_run((intervals, unknown_interval, vehicles), STATION, key)


class DevelopmentSimulationTest(unittest.TestCase):
    def test_invalid_development_seeds_are_rejected_before_loading_inputs(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            for seed in (None, -1, 42.5, 1000, 1019):
                with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "development seed"):
                    run_development("low", "B1_FCFS_EQUAL", seed, "quick", STATION, Mock(), output_dir=output)
            self.assertFalse(list(output.iterdir()))

    @unittest.skipUnless((ROOT / "data/processed/simulation_calibration_train.csv").is_file(),
                         "The training-only simulation calibration archive is required.")
    def test_new_baseline_writes_separate_outputs_and_has_valid_totals(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            forecaster = Mock()
            progress = Mock()
            run = run_development("low", "B1_FCFS_EQUAL", 42, "quick", STATION, forecaster,
                                  output_dir=output, progress=progress)
            self.assertEqual(run.output_path.parent, output)
            self.assertEqual({file.name for file in run.output_path.iterdir()},
                             {"intervals.csv", "allocations.csv", "vehicles.csv", "run.json"})
            self.assertEqual(run.metrics["constraint_violations"], 0)
            saved = pd.read_csv(run.output_path / "intervals.csv")
            self.assertAlmostEqual(saved["delivered_energy_kwh"].sum(), run.metrics["total_delivered_energy_kwh"])
            self.assertEqual(progress.call_args.args[0], 1.0)
            forecaster.assert_not_called()


@unittest.skipUnless(HAS_DEMO and HAS_ARCHIVE, "Install the demo dependencies and restore the saved experiment.")
class ForecastAndGATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = UncertaintyConfig.from_json(ROOT / "config/uncertainty_config.json")
        cls.generator = load_forecast_generator(ROOT, cfg, STATION)

    def test_forecast_view_uses_the_original_expected_counts_and_synthetic_requests(self):
        from dashboard.pages.machine_learning import arrival_chart
        from dashboard.services.demonstrations import forecast_demo

        issue = datetime(2025, 1, 6, 17)
        for mode in ForecastMode:
            with self.subTest(mode=mode):
                intervals, vehicles = forecast_demo(self.generator, issue, 60, mode)
                original = self.generator.generate(issue, 60, mode=mode)
                self.assertEqual(intervals["arrivals"].tolist(), [row.arrivals for bank in original for row in bank.intervals])
                self.assertEqual(vehicles["energy_kwh"].tolist(), [row.request.requested_energy_kwh for bank in original for row in bank.vehicles])
                self.assertEqual(vehicles["duration_minutes"].tolist(), [row.duration_proxy_minutes for bank in original for row in bank.vehicles])
                chart = arrival_chart(intervals)
                np.testing.assert_allclose(chart.data[-1].y, np.average(
                    [[row.virtual_expected_count for row in bank.intervals] for bank in original],
                    axis=0, weights=[bank.weight for bank in original]))

    def test_quick_demo_reproduces_archived_phase7_search(self):
        from dashboard.services.demonstrations import GA_ARCHIVE, archived_ga, quick_ga_demo

        reference = archived_ga(GA_ARCHIVE / "quick")
        result = quick_ga_demo(STATION, self.generator, reference.config["random_seed"])
        self.assertEqual(result.best, reference.best)
        self.assertEqual(result.evaluations, reference.evaluations)
        self.assertEqual(result.scenarios, reference.scenarios)
        np.testing.assert_allclose(result.history["mean_fitness"], reference.history["mean_fitness"])
        np.testing.assert_allclose(result.scores["tail_cost"], reference.scores["tail_cost"])
        np.testing.assert_allclose(result.decisions["power_kw"], reference.decisions["power_kw"], equal_nan=True)

    def test_forecast_cache_tracks_calibration_changes_and_missing_inputs(self):
        from dashboard.services import demonstrations

        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            version = replace(VERSION, models_dir=root / "models")
            version.models_dir.mkdir()
            for model in ("demand_calendar", "energy", "duration"):
                for extension in ("json", "joblib"):
                    (version.models_dir / f"{model}.{extension}").touch()
            calibration = root / "calibration.csv"
            configuration = root / "uncertainty.json"
            calibration.touch()
            configuration.touch()
            with (patch.object(demonstrations, "ROOT", root),
                  patch.object(demonstrations, "UNCERTAINTY", configuration),
                  patch.object(demonstrations, "FORECAST_DATA", (calibration.name,)),
                  patch.object(demonstrations, "_cached_forecaster") as cached):
                demonstrations.frozen_forecaster(version, STATION)
                first = cached.call_args
                demonstrations.frozen_forecaster(version, STATION)
                self.assertEqual(cached.call_args, first)
                calibration.write_text("updated", encoding="utf-8")
                demonstrations.frozen_forecaster(version, STATION)
                self.assertNotEqual(cached.call_args, first)
                calibration.unlink()
                with self.assertRaisesRegex(DataError, "calibration.csv"):
                    demonstrations.frozen_forecaster(version, STATION)
                self.assertEqual(cached.call_count, 3)

    def test_empty_forecast_date_and_reserved_seeds_report_errors(self):
        from streamlit.testing.v1 import AppTest

        preamble = "from dashboard.services.results import load_experiment, read_registry\n" \
                   "data = load_experiment(read_registry()[0])\n"
        with patch("dashboard.pages.machine_learning.frozen_forecaster") as forecast:
            view = AppTest.from_string(preamble + "from dashboard.pages.machine_learning import show\nshow(data)").run()
            view.radio(key="ml_view").set_value("Forecast demonstration").run()
            view.date_input(key="forecast_day").set_value(None)
            view.button(key="forecast_generate").click().run()
            self.assertFalse(view.exception)
            self.assertEqual(view.error[0].value, "Select a forecast issue date.")
            forecast.assert_not_called()
        for page, view_key, selection, seed_key, submit_key in (
            ("simulation", "station_mode", "New development simulation", "development_seed", "development_run"),
            ("genetic_algorithm", "ga_view", "New quick demonstration", "ga_demo_seed", "ga_demo_run"),
        ):
            with self.subTest(page=page), patch(f"dashboard.pages.{page}.frozen_forecaster") as forecast:
                view = AppTest.from_string(preamble + f"from dashboard.pages.{page} import show\nshow(data)").run()
                view.radio(key=view_key).set_value(selection).run()
                view.number_input(key=seed_key).set_value(1000)
                view.button(key=submit_key).click().run()
                self.assertFalse(view.exception)
                self.assertIn("development seed outside 1000", view.error[0].value)
                forecast.assert_not_called()

    def test_browsing_controls_do_not_trigger_compute(self):
        from streamlit.testing.v1 import AppTest, app_test

        if temp := getattr(app_test, "TMP_DIR", None):
            atexit.register(temp.cleanup)
        preamble = "from dashboard.services.results import load_experiment, read_registry\n" \
                   "data = load_experiment(read_registry()[0])\n"
        with patch("dashboard.pages.simulation.run_development") as simulate:
            view = AppTest.from_string(preamble + "from dashboard.pages.simulation import show\nshow(data)").run()
            self.assertFalse(view.exception)
            self.assertFalse(view.error)
            replay = view.select_slider(key="archive_station_time")
            start = replay.value
            view.button(key="archive_station_next").click().run()
            self.assertEqual(view.select_slider(key="archive_station_time").value, start + 1)
            view.radio(key="station_mode").set_value("New development simulation").run()
            view.number_input(key="development_seed").set_value(44).run()
            simulate.assert_not_called()
        with patch("dashboard.pages.machine_learning.frozen_forecaster") as forecast:
            view = AppTest.from_string(preamble + "from dashboard.pages.machine_learning import show\nshow(data)").run()
            self.assertFalse(view.error)
            view.radio(key="ml_view").set_value("Forecast demonstration").run()
            self.assertFalse(view.exception)
            view.selectbox(key="forecast_method").select(ForecastMode.RAW_POINT).run()
            forecast.assert_not_called()
        with patch("dashboard.pages.genetic_algorithm.frozen_forecaster") as ga:
            view = AppTest.from_string(preamble + "from dashboard.pages.genetic_algorithm import show\nshow(data)").run()
            self.assertFalse(view.error)
            view.radio(key="ga_view").set_value("New quick demonstration").run()
            self.assertFalse(view.exception)
            view.number_input(key="ga_demo_seed").set_value(43).run()
            ga.assert_not_called()
