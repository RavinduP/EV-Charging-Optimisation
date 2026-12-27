"""Exercise versioned research evidence and explicit development policy selection."""

import atexit
from io import StringIO
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest import SkipTest, TestCase
from unittest.mock import Mock, patch
import json

import numpy as np
import pandas as pd

if find_spec("streamlit") is None or find_spec("plotly") is None:
    raise SkipTest("Install requirements-demo.txt to verify dashboard integration.")

from streamlit.testing.v1 import AppTest, app_test

from dashboard.services import demonstrations, model_evidence, research, station
from dashboard.services.results import ROOT, DataError
from src.entities import StationConfig


G4, G5 = station.VERSIONED_METHODS
STATION = StationConfig.from_json(ROOT / "config/station_config.json")
DATA = ROOT / research.ARCHIVES


def page(name):
    return AppTest.from_string(
        "from dashboard.services.results import load_experiment, read_registry\n"
        f"from dashboard.pages.{name} import show\n"
        "show(load_experiment(read_registry()[0]))", default_timeout=15).run()


class ResearchSuiteTests(TestCase):
    def test_three_suites_and_matched_grid(self):
        original, pilot, independent = (research.load_suite(key) for key in research.SUITE_LABELS)
        self.assertEqual((len(original.runs), len(pilot.runs), len(independent.runs)), (960, 14, 280))
        self.assertEqual(len(independent.scenarios), 40)
        self.assertEqual(tuple(independent.methods), research.POLICIES)
        self.assertEqual(independent.seeds, tuple(range(2000, 2020)))
        self.assertEqual(set(pilot.runs.seed), {42})
        self.assertFalse(independent.runs.duplicated(["scenario", "seed", "method"]).any())
        self.assertTrue(independent.runs.groupby(["scenario", "seed"]).request_sha256.nunique().eq(1).all())

    def test_primary_interpretation_and_source_values(self):
        independent = research.load_suite("phase12c")
        source = json.loads((DATA / "phase12c/primary_comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(independent.primary, source)
        self.assertEqual(source["n_pairs"], 20)
        self.assertIn("includes zero", research.primary_interpretation(source))
        self.assertIn("favours G5-E", research.primary_interpretation({**source, "ci_low": -.02, "ci_high": -.01}))
        rows = pd.read_csv(DATA / "phase12c/final_summary.csv").query(
            "scenario == 'stress' and metric == 'realized_service_cost' and method == 'G5-E'")
        observed = independent.means("stress", research.COST, ["G5-E"])
        np.testing.assert_allclose(observed["mean"], rows["mean"])
        self.assertEqual(independent.audit.constraint_violations.sum(), independent.runs.constraint_violations.sum())

    def test_missing_and_malformed_suites_have_no_fallback(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / research.ARCHIVES / "phase12c"
            archive.mkdir(parents=True)
            with self.assertRaisesRegex(DataError, "Restore the saved artifact"):
                research.load_suite("phase12c", root)
            for filename in research.FILES["phase12c"]:
                copyfile(DATA / "phase12c" / filename, archive / filename)
            self.assertEqual(len(research.load_suite("phase12c", root).runs), 280)
            bad = archive / "final_run_metrics.csv"
            run = pd.read_csv(bad)
            run.drop(columns=["realized_service_cost"]).to_csv(bad, index=False)
            with self.assertRaisesRegex(DataError, "missing columns.*realized_service_cost"):
                research.load_suite("phase12c", root)
            run.loc[0, "request_sha256"] = "wrong request"
            run.to_csv(bad, index=False)
            with self.assertRaisesRegex(DataError, "saved request_sha256"):
                research.load_suite("phase12c", root)

    def test_model_scores_align_with_historical_cohorts(self):
        for task in model_evidence.TASKS:
            with self.subTest(task=task):
                scores, model, comparable = model_evidence.historical_task(task)
                self.assertTrue(comparable)
                self.assertEqual(len(scores), 3)
                self.assertEqual(len(model), 3)
        self.assertTrue(model_evidence.historical_predictions("energy").role.nunique() == 3)
        july = model_evidence.calibration()
        self.assertEqual(set(july["coverage"].version), set(research.MODEL_LABELS))
        self.assertTrue(july["population"].early_demand_rows.gt(july["population"].late_demand_rows).all())

    def test_saved_evidence_loads_read_only(self):
        files = [ROOT / "outputs/results/final/final_run_metrics.csv", ROOT / "models/energy.joblib",
                 DATA / "phase12b/pilot_run_metrics.csv", DATA / "phase12c/primary_comparison.json"]
        before = {path: sha256(path.read_bytes()).hexdigest() for path in files}
        for key in research.SUITE_LABELS:
            research.load_suite(key)
        self.assertEqual(before, {path: sha256(path.read_bytes()).hexdigest() for path in files})


class ResearchAppTests(TestCase):
    @classmethod
    def setUpClass(cls):
        if temporary_files := getattr(app_test, "TMP_DIR", None):
            atexit.register(temporary_files.cleanup)

    def test_experimental_selector_and_primary_charts_are_bound_to_saved_rows(self):
        view = page("experimental_results")
        self.assertFalse(view.exception)
        view.selectbox(key="result_suite").select("phase12b").run()
        self.assertFalse(view.exception)
        self.assertFalse(view.error)
        self.assertTrue(any("development seed" in item.value.lower() for item in view.caption))
        view.selectbox(key="result_suite").select("phase12c").run()
        self.assertFalse(view.exception)
        self.assertFalse(view.error)
        self.assertTrue(any("Inconclusive" in info.value for info in view.info))
        self.assertTrue(any("Primary comparison" in item.value for item in view.subheader))
        dataset = research.load_suite("phase12c")
        specs = [json.loads(item.proto.spec) for item in view.get("plotly_chart")]
        primary = next(spec for spec in specs if spec["data"][0].get("y") == ["G5-E − G5-R"])
        self.assertEqual(primary["data"][0]["x"], [dataset.primary["mean_difference"]])
        self.assertTrue(any(shape["x0"] == shape["x1"] == 0 for shape in primary["layout"]["shapes"]))
        self.assertEqual(len(view.get("download_button")), 2)

    def test_downloads_follow_demand_and_policy_filters(self):
        with patch("dashboard.pages.experimental_results.st.download_button") as download:
            view = page("experimental_results")
            view.selectbox(key="result_suite").select("phase12c").run()
            download.reset_mock()
            view.selectbox(key="phase12c_demand").select("high")
            view.multiselect(key="phase12c_methods").set_value(["G5-E"]).run()
            self.assertFalse(view.exception)
            summary, runs = (pd.read_csv(StringIO(call.args[1])) for call in download.call_args_list)
            for table in (summary, runs):
                self.assertEqual(set(table["scenario"]), {"high"})
                self.assertEqual(set(table["method"]), {"G5-E"})
            self.assertEqual(set(runs["seed"]), set(range(2000, 2020)))

    def test_absent_independent_suite_does_not_display_an_original_result_in_its_place(self):
        with patch("dashboard.pages.experimental_results.load_suite", side_effect=DataError("Restore final_run_metrics.csv.")):
            view = page("experimental_results")
            view.selectbox(key="result_suite").select("phase12c").run()
            self.assertFalse(view.exception)
            self.assertTrue(any("Restore final_run_metrics.csv" in item.value for item in view.error))
            self.assertFalse(view.get("plotly_chart"))

    def test_ml_diagnostics_and_calibration_render_without_live_inference(self):
        with patch("dashboard.services.demonstrations.load_forecast_generator") as original, \
                patch("dashboard.services.demonstrations.load_forecast_provider") as experimental:
            app = page("machine_learning")
            app.radio(key="ml_view").set_value("Model development and comparison").run()
            self.assertFalse(app.error)
            app.selectbox(key="experimental_ml_task").select("demand_calendar")
            app.selectbox(key="experimental_ml_evidence").select("Prediction diagnostics").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.get("plotly_chart")), 2)
            app.radio(key="ml_view").set_value("Uncertainty calibration").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.get("plotly_chart")), 4)
            original.assert_not_called()
            experimental.assert_not_called()

    def test_provider_controls_are_idle_until_run_and_default_to_original(self):
        with patch("dashboard.pages.simulation.run_development", side_effect=DataError("Test run stopped")) as run:
            app = page("simulation")
            app.radio(key="station_mode").set_value("New development simulation").run()
            app.selectbox(key="development_method").select(G4).run()
            self.assertEqual(app.selectbox(key="development_provider").value, "original_phase9")
            app.selectbox(key="development_provider").select("experimental_ml").run()
            run.assert_not_called()
            app.button(key="development_run").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(run.call_args.args[1], G4)
            self.assertEqual(run.call_args.kwargs["model_version"], "experimental_ml")

    def test_explicit_forecast_uses_the_requested_operational_provider(self):
        with patch("dashboard.pages.machine_learning.frozen_forecaster") as default, \
                patch("dashboard.pages.machine_learning.versioned_forecaster",
                      wraps=demonstrations.versioned_forecaster) as load:
            app = page("machine_learning")
            app.radio(key="ml_view").set_value("Forecast demonstration").run()
            selector = app.selectbox(key="forecast_provider")
            self.assertEqual(selector.value, "original_phase9")
            self.assertEqual(selector.options, list(research.MODEL_LABELS.values()))
            selector.select("experimental_ml")
            load.assert_not_called()
            app.button(key="forecast_generate").click().run()
            self.assertEqual(load.call_args.args[1], "experimental_ml")
            default.assert_not_called()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.get("plotly_chart")), 3)


class ProviderWiringTests(TestCase):
    def test_each_risk_policy_receives_the_selected_provider(self):
        for method, model_version, risk in ((G4, "refitted_control", 0), (G5, "experimental_ml", .25),
                                             (G5, "original_phase9", .25)):
            with self.subTest(method=method, version=model_version):
                default, chosen = Mock(), Mock()

                def inspect(case, config, queue, power):
                    controller = queue.__self__
                    self.assertEqual(controller.method.name, method)
                    self.assertEqual(controller.ga_config.objective.risk_weight, risk)
                    self.assertIs(controller.forecasts.generator, default.return_value if model_version == "original_phase9" else chosen)
                    raise DataError("Confirmed wiring")

                with patch.object(demonstrations, "versioned_forecaster", return_value=chosen) as provider, \
                        patch.object(station, "run_realised_day", side_effect=inspect):
                    with self.assertRaisesRegex(DataError, "Confirmed wiring"):
                        station.run_development("stress", method, 42, "quick", STATION, default, model_version=model_version)
                    if model_version == "original_phase9":
                        provider.assert_not_called()
                        default.assert_called_once()
                    else:
                        provider.assert_called_once_with(STATION, model_version)
                        default.assert_not_called()

    def test_reserved_independent_seeds_and_missing_model_inputs(self):
        original = Mock()
        with self.assertRaisesRegex(ValueError, "available for G4 and G5"):
            station.run_development("stress", "B1_FCFS_EQUAL", 42, "quick", STATION, original,
                                    model_version="experimental_ml")
        original.assert_not_called()
        for seed in (2000, 2019):
            with self.assertRaisesRegex(ValueError, "2000–2019"):
                demonstrations.validate_development_seed(seed)
        with TemporaryDirectory() as temp, patch.object(demonstrations, "ROOT", Path(temp)), \
                patch.object(demonstrations, "load_forecast_provider") as loader:
            with self.assertRaisesRegex(DataError, "Phase 11C models and Phase 12A"):
                demonstrations.versioned_forecaster(STATION, "experimental_ml")
            loader.assert_not_called()
