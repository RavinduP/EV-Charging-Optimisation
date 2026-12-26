"""Check dashboard schemas, archived values and controls using the saved results."""

import atexit
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import pandas as pd

from dashboard.services.results import (
    ROOT, DataError, Schema, load_experiment, read_registry, read_table, short_name,
)


VERSION = read_registry()[0]
HAS_RESULTS = not VERSION.missing_files()
HAS_DEMO = find_spec("plotly") is not None and find_spec("streamlit") is not None
COST = "realized_service_cost"
B1 = "B1_FCFS_EQUAL"
G5 = "G5_GA_UNCERTAINTY_AWARE"


class DashboardSchemaTest(TestCase):
    def test_reads_typed_cells_and_rejects_malformed_numeric_and_boolean_data(self):
        schema = Schema(("method",), ("cost",), ("seed",), ("passed",))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.csv"
            path.write_text("method,cost,seed,passed\nB1,0.1,42,True\n", encoding="utf-8")
            row = read_table(path, schema).iloc[0]
            self.assertEqual((row["method"], row["cost"], row["seed"], bool(row["passed"])), ("B1", 0.1, 42, True))
            for cell, column in (("oops,42,True", "cost"), ("0.1,42.5,True", "seed"),
                                 ("0.1,42,maybe", "passed"), ("inf,42,True", "cost")):
                with self.subTest(cell=cell), self.assertRaisesRegex(DataError, column):
                    path.write_text(f"method,cost,seed,passed\nB1,{cell}\n", encoding="utf-8")
                    read_table(path, schema)

    def test_missing_columns_are_identified(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.csv"
            path.write_text("method\nB1\n", encoding="utf-8")
            with self.assertRaisesRegex(DataError, "missing columns: cost"):
                read_table(path, Schema(("method",), ("cost",)))

    def test_missing_version_does_not_pass_availability_check(self):
        self.assertEqual(VERSION.key, "original_phase9")
        with TemporaryDirectory() as folder:
            missing = replace(VERSION, key="future", results_dir=Path(folder))
            self.assertTrue(missing.missing_files())
            with self.assertRaisesRegex(DataError, "final_run_metrics.csv"):
                load_experiment(missing)

    @skipUnless(HAS_DEMO, "Install requirements-demo.txt to exercise Streamlit controls.")
    def test_missing_results_or_model_artifact_get_an_on_page_error(self):
        from streamlit.testing.v1 import AppTest

        with TemporaryDirectory() as folder:
            path = Path(folder)
            for version, filename in (
                (replace(VERSION, results_dir=path), "final_run_metrics.csv"),
                (replace(VERSION, models_dir=path), f"{VERSION.model_ids[0]}.joblib"),
            ):
                with self.subTest(filename=filename), patch("dashboard.services.results.read_registry",
                                                           return_value=[version]):
                    view = AppTest.from_file(str(ROOT / "dashboard/app.py")).run(timeout=15)
                    self.assertFalse(view.exception)
                    self.assertIn(filename, view.error[0].value)


@skipUnless(HAS_RESULTS, "The local frozen results and artifacts are required.")
class DashboardArchiveTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_experiment(VERSION)

    def test_reads_complete_evaluation_and_audits(self):
        self.assertEqual(len(self.data.runs), 960)
        self.assertEqual((len(self.data.methods), len(self.data.seeds)), (12, 20))
        self.assertTrue(self.data.audit["passed"].all())
        self.assertEqual(self.data.audit["constraint_violations"].sum(), 0)
        self.assertEqual((self.data.historical_count, self.data.cohort_count), (72856, 9891))
        self.assertEqual(self.data.demand, {"low": 15, "normal": 25, "high": 40, "stress": 60})

    def test_means_and_intervals_match_original_source_rows(self):
        path = VERSION.results_dir / "confidence_intervals.csv"
        source = pd.read_csv(path).query("scenario == 'stress' and metric == @COST and interval_type == 'mean'").set_index("method")
        view = self.data.means("stress", COST, [G5, B1]).set_index("method")
        self.assertEqual(view.index.tolist(), [G5, B1])
        pd.testing.assert_frame_equal(view[["mean", "ci_low", "ci_high"]],
                                     source.loc[[G5, B1], ["estimate", "ci_low", "ci_high"]].rename(columns={"estimate": "mean"}))
        contrast = self.data.pair("stress", G5, B1, COST)
        self.assertTrue(contrast["is_primary"])
        self.assertAlmostEqual(contrast["mean_difference"], view.loc[G5, "mean"] - view.loc[B1, "mean"])
        self.assertLess(contrast["ci_low"], 0)
        self.assertGreater(contrast["ci_high"], 0)

    @skipUnless(HAS_DEMO, "Install requirements-demo.txt to verify chart values.")
    def test_plotly_means_seeds_and_differences_match_the_archive(self):
        from dashboard.components import charts

        means = self.data.means("stress", COST, [B1, G5])
        chart = charts.mean_chart(means, COST).data[0]
        self.assertEqual(list(chart.x), means["mean"].tolist())
        self.assertEqual(list(chart.y), ["B1", "G5"])
        frame = self.data.runs[self.data.runs["scenario"].eq("stress") & self.data.runs["method"].isin([B1, G5])]
        series = charts.seed_chart(frame, COST).data
        for trace in series:
            rows = frame[frame["method"].map(short_name).eq(trace.name)].sort_values("seed")
            self.assertEqual(list(trace.x), rows["seed"].tolist())
            self.assertEqual(list(trace.y), rows[COST].tolist())
        paired = self.data.paired[self.data.paired["is_primary"]]
        difference = charts.paired_chart(paired, COST).data[0]
        self.assertEqual(list(difference.x), paired["mean_difference"].tolist())
        self.assertAlmostEqual(difference.customdata[0][0], paired["ci_low"].iloc[0])

    @skipUnless(HAS_DEMO, "Install requirements-demo.txt to exercise Streamlit controls.")
    def test_dashboard_routes_and_result_filters_render(self):
        from streamlit.testing.v1 import AppTest
        from streamlit.testing.v1 import app_test

        # Streamlit owns this process-wide scratch directory. Clean it before interpreter shutdown.
        temporary_files = getattr(app_test, "TMP_DIR", None)
        if temporary_files is not None:
            atexit.register(temporary_files.cleanup)

        overview = AppTest.from_file(str(ROOT / "dashboard/app.py")).run()
        self.assertFalse(overview.exception)
        self.assertFalse(overview.error)
        self.assertEqual(len(overview.get("plotly_chart")), 1)
        overview.selectbox(key="overview_demand").select("low").run()
        spec = json.loads(overview.get("plotly_chart")[0].proto.spec)
        self.assertEqual(spec["data"][0]["x"], self.data.means("low", COST, self.data.methods)["mean"].tolist())

        preamble = "from dashboard.services.results import load_experiment, read_registry\n" \
                   "data = load_experiment(read_registry()[0])\n"
        view = AppTest.from_string(preamble + "from dashboard.pages.experimental_results import show\nshow(data)").run()
        self.assertFalse(view.exception)
        self.assertEqual(len(view.tabs), 4)
        view.selectbox(key="results_demand").select("high")
        view.selectbox(key="results_metric").select("fully_satisfied_percentage")
        view.multiselect(key="results_methods").set_value([B1, G5]).run()
        self.assertFalse(view.exception)
        mean_spec = json.loads(view.get("plotly_chart")[0].proto.spec)
        expected = self.data.means("high", "fully_satisfied_percentage", [B1, G5])
        self.assertEqual(mean_spec["data"][0]["x"], expected["mean"].tolist())
        view.multiselect(key="results_methods").set_value([]).run()
        self.assertTrue(any("Select one or more algorithms" in info.value for info in view.info))

        findings = AppTest.from_string(preamble + "from dashboard.pages.findings import show\nshow(data)").run()
        self.assertFalse(findings.exception)
        self.assertIn("includes zero", findings.info[0].value)
        self.assertTrue(any("random-search" in element.value for element in findings.subheader))
