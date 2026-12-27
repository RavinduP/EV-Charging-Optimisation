"""Verify Phase 11B controls, leakage boundaries and resumable execution."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.train_ml_experiments import (
    _timed_comparison, preserve_failed_attempts, prepare_comparison_inputs, retry_paths,
)
from src.final_evaluation import write_json
from src.ml_experiments.candidate_models import ALIASES, CONTROLS, build_estimator, build_manifest, validate_manifest
from src.ml_experiments.experiment_data import demand_context, develop_rows, row_signature
from src.ml_experiments.experiment_evaluation import (
    fold_diagnostics, improvement, measures, paired_comparisons, rank_models,
)
from src.ml_experiments.experiment_integrity import protected_snapshot, verify_snapshot
from src.ml_experiments.experiment_training import (
    checkpoint_path, hourly_training, prediction_values, read_checkpoint, recover_checkpoints, run_worker, to_quarters,
)
from src.preprocessing import COUNT_TARGET


ROOT = Path(__file__).resolve().parents[1]


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.experiment = json.loads((ROOT / "config/ml_experiment_config.json").read_text())
        cls.original = json.loads((ROOT / "config/ml_config.json").read_text())
        cls.forecast = json.loads((ROOT / "config/data_config.json").read_text())["forecast"]
        snapshots = {task: json.loads((ROOT / "models" / f"{task}.json").read_text()) for task in ALIASES}
        cls.manifest = build_manifest(cls.original, snapshots, cls.forecast, cls.experiment)
        cls.by_id = {entry.candidate_id: entry for entry in cls.manifest}

    def test_manifest_original_controls_workers_and_budget(self):
        self.assertEqual(len(self.manifest), 41)
        self.assertEqual(sum(entry.fold_budget for entry in self.manifest), 164)
        self.assertEqual({entry.candidate_id for entry in self.manifest if entry.role == "control"}, set(CONTROLS.values()))
        forest = build_estimator(self.by_id["A1-04"]).named_steps["regressor"]
        self.assertEqual((forest.random_state, forest.n_jobs, forest.n_estimators, forest.max_depth), (42, 1, 100, 12))
        boosting = build_estimator(self.by_id["C-02"]).named_steps["regressor"]
        self.assertEqual((boosting.loss, boosting.n_estimators, boosting.learning_rate), ("absolute_error", 120, .04))
        budget = {**self.experiment["future_training_budget"], "max_candidate_fit_attempts": 163}
        with self.assertRaisesRegex(ValueError, "global fit"):
            validate_manifest(self.manifest, self.forecast, dict(self.experiment, future_training_budget=budget))

    def test_manifest_rejects_leaking_and_incompatible_features(self):
        for candidate_id, name in (("A2-06", "count_lag_1"), ("A2-05", COUNT_TARGET), ("C-03", "delivered_energy_kwh"),
                                   ("B-02", "session_end"), ("C-02", "predicted_energy"), ("B-04", "ChargerID")):
            with self.subTest(candidate=candidate_id, field=name), self.assertRaisesRegex(ValueError, "leaking"):
                invalid = tuple(replace(c, features=(*c.features, name)) if c.candidate_id == candidate_id else c
                                for c in self.manifest)
                validate_manifest(invalid, self.forecast, self.experiment)
        self.assertFalse(self.by_id["A1-04"].deployment_compatible)
        self.assertTrue(self.by_id["A2-10"].deployment_compatible)

    def test_linear_pipeline_fits_scaler_and_categories_on_training_only(self):
        candidate = replace(self.by_id["B-09"], features=("hour", "Location"))
        train = pd.DataFrame({"hour": [2, 4, 6, 8, 10], "Location": ["A", "A", "A", "A", "A"]})
        val = pd.DataFrame({"hour": [20], "Location": ["unseen"]})
        pipeline = build_estimator(candidate).fit(train, [4, 5, 6, 7, 9])
        enc = pipeline.named_steps["encoding"]
        self.assertEqual(enc.named_transformers_["scale"].mean_.tolist(), [6.0])
        self.assertEqual(enc.named_transformers_["categories"].categories_[0].tolist(), ["A"])
        self.assertTrue(np.isfinite(pipeline.predict(val)).all())
        self.assertEqual(enc.named_transformers_["categories"].categories_[0].tolist(), ["A"])

    def test_hourly_shares_conserve_totals_and_handle_midnight_partial_blocks(self):
        time = pd.Series(pd.date_range("2022-03-01", periods=96, freq="15min"))
        data = pd.DataFrame({"timestamp": time, COUNT_TARGET: np.tile([1, 2, 3, 4], 24)})
        hourly, shares = hourly_training(data)
        self.assertEqual(hourly[COUNT_TARGET].tolist(), [10] * 24)
        clock = pd.Series(pd.date_range("2022-06-01 23:00", periods=8, freq="15min"))
        forecast = pd.Series([20, 10], index=pd.to_datetime(["2022-06-01 23:00", "2022-06-02 00:00"]))
        expected = np.array([2, 4, 6, 8, 1, 2, 3, 4])
        np.testing.assert_allclose(to_quarters(clock, forecast, shares), expected)
        np.testing.assert_allclose(to_quarters(clock.iloc[3:6], forecast, shares), expected[3:6])
        with self.assertRaisesRegex(ValueError, "complete"):
            hourly_training(data.iloc[:-1])

    def test_predictions_are_finite_nonnegative_and_inversed_before_evaluation(self):
        np.testing.assert_allclose(prediction_values([-2, .4], target_treatment="raw"), [0, .4])
        np.testing.assert_allclose(prediction_values(np.log1p([1, 40]), target_treatment="log1p"), [1, 40])
        with self.assertRaisesRegex(ValueError, "finite"):
            prediction_values([np.nan], target_treatment="raw")

    def test_development_source_excludes_calibration_and_historical_test(self):
        settings = {"boundaries": {"train_start": "2022-06-30", "calibration_start": "2022-07-01"}}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            processed = root / "data/processed"
            processed.mkdir(parents=True)
            pd.DataFrame({"timestamp": pd.date_range("2022-06-30", periods=97, freq="15min"),
                          COUNT_TARGET: [0] * 96 + [999]}).to_csv(processed / "demand_forecasting.csv", index=False)
            pd.DataFrame({"source_row_id": [1, 2, 3], "session_start": ["2022-06-30", "2022-07-01", "2022-08-01"],
                          "session_end": ["2022-06-30 00:30:00", "2022-07-01 01:00:00", "2022-08-01 00:15:00"],
                          "Location": ["public area"] * 3, "ChargerCompany": [1] * 3, "ChargerType": [0] * 3,
                          "elapsed_duration_minutes": [30, 60, 15], "delivered_energy_kwh": [7, 3000, 8000],
                          "invalid_delivered_energy": [False] * 3}).to_csv(processed / "cleaned_sessions.csv", index=False)
            demand, sessions = develop_rows(root, settings, self.experiment)
            self.assertEqual(demand[COUNT_TARGET].sum(), 0)
            self.assertEqual(sessions.delivered_energy_kwh.tolist(), [7])

    def test_a2_full_training_grid_has_observable_profile_keys(self):
        prefix = pd.DataFrame({"timestamp": pd.date_range("2022-03-01", periods=96, freq="15min"),
                               COUNT_TARGET: np.ones(96)})
        source = SimpleNamespace(demand=prefix)
        with patch("scripts.train_ml_experiments.load_study", return_value=source):
            study = prepare_comparison_inputs(ROOT, self.original, {}, self.experiment, {})
        future = pd.Series(pd.date_range("2022-03-08", periods=8, freq="15min"))
        features = demand_context(future, study.demand, ("hour", "minute", "profile_weekday_slot_mean"))
        self.assertEqual(features.profile_weekday_slot_mean.tolist(), [1.0] * 8)
        np.testing.assert_array_equal(features.minute, [0, 15, 30, 45] * 2)

    def test_paired_comparisons_require_same_ordered_population(self):
        train, val = self._demand_fixture()
        original, alternative = self.by_id["A2-03"], self.by_id["A2-05"]
        signature = row_signature(original.task, val)
        self.assertNotEqual(signature, row_signature(original.task, val.iloc[::-1].reset_index(drop=True)))
        rows = [{"task": c.task, "fold": "f", "candidate_id": c.candidate_id, "row_signature": signature,
                 "status": "success", "rmse": error} for c, error in ((original, .5), (alternative, .4))]
        pair = paired_comparisons(pd.DataFrame(rows), [original, alternative]).iloc[0]
        self.assertAlmostEqual(pair.improvement_pct, 20)
        self.assertEqual(pair.comparison, "win")
        rows[1]["row_signature"] = "different"
        with self.assertRaisesRegex(ValueError, "different validation targets"):
            paired_comparisons(pd.DataFrame(rows), [original, alternative])

    def test_metric_signs_complete_days_and_all_a2_leads(self):
        train, val = self._demand_fixture()
        selected = self.by_id["A2-03"]
        _, scores, groups, horizons = fold_diagnostics(selected, "f", train, val, np.zeros(96), .9)
        self.assertEqual(scores["complete_days"], 1)
        self.assertEqual(scores["daily_mae"], 48)
        self.assertEqual(scores["aggregate_relative_bias_pct"], -100)
        self.assertEqual([row["lead_minutes"] for row in horizons], list(range(15, 121, 15)))
        self.assertEqual(next(row["mae"] for row in groups if row["subset"] == "zero"), 0)
        result = measures([1, 4], [2, 2])
        self.assertEqual(result["bias"], -.5)
        self.assertEqual(result["median_absolute_error"], 1.5)
        self.assertAlmostEqual(improvement(4, 5), -25)
        self.assertTrue(np.isnan(improvement(0, 1)))

    def test_ranking_preserves_controls_and_penalises_incomplete_candidates(self):
        common = dict(task="demand_calendar", planned_folds=4, primary_metric="rmse", secondary_metric="mae",
                      deployment_compatible=True)
        candidates = [
            dict(candidate_id="A2-03", role="control", completed_folds=4, mean_rmse=.5, mean_mae=.4, simplicity=2),
            dict(candidate_id="A2-02", role="reference", completed_folds=4, mean_rmse=.5, mean_mae=.4, simplicity=0),
            dict(candidate_id="A2-04", role="alternative", completed_folds=4, mean_rmse=.51, mean_mae=.35, simplicity=2),
            dict(candidate_id="A2-05", role="alternative", completed_folds=3, mean_rmse=.3, mean_mae=.2, simplicity=2),
        ]
        paired = pd.DataFrame([dict(task="demand_calendar", candidate_id="A2-04", comparison="loss")])
        ranking = rank_models(pd.DataFrame([dict(common, **row) for row in candidates]), paired).set_index("candidate_id")
        self.assertTrue(ranking.loc["A2-02", "best_overall"])
        self.assertTrue(ranking.loc["A2-04", "best_alternative"])
        self.assertTrue(ranking.loc["A2-03", "best_control"])
        self.assertAlmostEqual(ranking.loc["A2-04", "improvement_vs_control_pct"], -2)
        self.assertTrue(pd.isna(ranking.loc["A2-05", "rank"]))

    def test_checkpoint_resume_and_failure_disposition(self):
        train, val = self._demand_fixture()
        candidate = self.by_id["A2-03"]
        study = SimpleNamespace(tables={("f", candidate.task): {"train": train, "validation": val}},
                                demand=train, folds={"f": SimpleNamespace(origin=val.timestamp.min())},
                                station_context={})
        with TemporaryDirectory() as folder:
            output, jobs = Path(folder), [(candidate, "f")]
            result = {"predictions": [0] * len(val), "fit_seconds": .1, "prediction_seconds": .1}
            with patch("src.ml_experiments.experiment_training.compare_fold", return_value=result) as fit:
                run_worker(output, jobs, study, self.experiment, "same")
                run_worker(output, jobs, study, self.experiment, "same")
                self.assertEqual(fit.call_count, 1)
            path = checkpoint_path(output, candidate, "f")
            record = read_checkpoint(path, "same", candidate, "f")
            self.assertEqual(record["status"], "success")
            with self.assertRaisesRegex(ValueError, "does not belong"):
                read_checkpoint(path, "different", candidate, "f")
            write_json(path, dict(record, status="running"))
            recover_checkpoints(output, jobs, "same", timed_out=True)
            self.assertEqual(read_checkpoint(path, "same", candidate, "f")["status"], "timed_out")
            retry = retry_paths(output, jobs, "same")
            self.assertEqual(retry, [path])
            preserve_failed_attempts(output, retry)
            self.assertFalse(path.exists())
            history = list((output / "failed_attempts").glob("*.json"))
            self.assertEqual(len(history), 1)
            self.assertEqual(json.loads(history[0].read_text(encoding="utf-8"))["status"], "timed_out")

    def test_exhausted_wall_budget_does_not_spawn_more_fits(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            write_json(output / "execution.json", {"elapsed_seconds": 3600})
            with patch("scripts.train_ml_experiments.get_context") as worker:
                self.assertEqual(_timed_comparison(output, [(self.by_id["A2-03"], "f")],
                                                  None, self.experiment, "same"), 3600)
                worker.assert_not_called()

    def test_original_artifact_preservation_distinguishes_stage_outputs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            original = root / "models" / "demand_calendar.joblib"
            phase_a = root / "outputs/results/ml_experiments/baseline_sanity.csv"
            stage_b = root / "outputs/results/ml_experiments/phase11b/model_rankings.csv"
            for path in (original, phase_a, stage_b):
                path.parent.mkdir(parents=True, exist_ok=True)
            original.write_bytes(b"frozen binary")
            phase_a.write_text("audit", encoding="utf-8")
            before = protected_snapshot(root)
            stage_b.write_text("new ranks", encoding="utf-8")
            verify_snapshot(before, protected_snapshot(root))
            original.write_bytes(b"unexpected replacement")
            with self.assertRaisesRegex(RuntimeError, "protected input"):
                verify_snapshot(before, protected_snapshot(root))

    @staticmethod
    def _demand_fixture():
        time = pd.Series(pd.date_range("2022-06-04", periods=96, freq="15min"))
        lead = pd.Series(np.tile(np.arange(15, 121, 15), 12))
        frame = pd.DataFrame({"timestamp": time, "lead_minutes": lead,
                              "issue_time": time - pd.to_timedelta(lead, unit="min"), "hour": time.dt.hour,
                              COUNT_TARGET: np.tile([0, 1], 48)})
        return frame.assign(timestamp=frame.timestamp - pd.Timedelta(days=1)), frame
