"""Exercise the Phase 11C seal, cutoffs, model reload and inference roles."""

from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src.final_evaluation import atomic_write, digest, write_json
from src.ml_experiments.candidate_models import ALIASES, build_manifest
from src.ml_experiments.experiment_integrity import hash_file, protected_snapshot
from src.ml_experiments.feature_engineering import calendar_features, session_context
from src.ml_experiments.historical_evaluation import _compare, evaluate_historical
from src.ml_experiments.prediction_adapter import (
    UNITS, forecast_calendar_demand, load_experimental_model, predict_calendar_demand, predict_delivered_energy,
    predict_elapsed_duration, predict_observed_demand,
)
from src.ml_experiments.refit_data import complete_session_rows, demand_rows, prepare_development, rows_fingerprint
from src.ml_experiments.refit_selection import MODEL_VERSION, freeze_selection, verify_selection
from src.ml_experiments.refit_training import fit_estimator, verified_bundle
from src.ml_data import TASKS
from src.ml_prediction import SavedModel
from src.preprocessing import COUNT_TARGET, DURATION_TARGET, ENERGY_TARGET


ROOT = Path(__file__).resolve().parents[1]


class RefitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.experiment, cls.original, cls.data = (json.loads((ROOT / "config" / f"{file}.json").read_text())
                                                  for file in ("ml_experiment_config", "ml_config", "data_config"))
        frozen = {task: json.loads((ROOT / "models" / f"{task}.json").read_text()) for task in ALIASES}
        manifest = build_manifest(cls.original, frozen, cls.data["forecast"], cls.experiment)
        cls.candidates = {candidate.candidate_id: candidate for candidate in manifest}
        cls.settings = dict(cls.data["forecast"], history_start="2021-10-01", history_windows=[2, 4, 8, 96],
                            ewm_span=8, horizon_minutes=120)

    def _seal(self, directory, candidate, training):
        unit = UNITS[candidate.task]
        identifier = "synthetic-development"
        fingerprint = rows_fingerprint(training)
        population = {"eligible_rows": len(training), "stop_exclusive": "2022-07-01"}
        station = {"Location": "public area", "ChargerType": "0", "ChargerCompany": "1"}
        selection = dict(model_version=MODEL_VERSION, bounds={"train_start": "2021-10-01"},
                         tasks={candidate.task: {"selected": {"candidate_id": candidate.candidate_id,
                              "features": list(candidate.features), "parameters": candidate.parameters,
                              "target_treatment": candidate.target_treatment}}}, dataset_fingerprint=identifier,
                         config_fingerprint=identifier, population_fingerprints={candidate.task: fingerprint},
                         training_populations={candidate.task: population}, station_context=station)
        selection["selection_fingerprint"] = digest(selection)
        seal = freeze_selection(directory / "selected_models.json", selection)
        metadata = dict(model_version=MODEL_VERSION, task=candidate.task, role="selected", candidate_id=candidate.candidate_id,
                        input_features=list(candidate.features), categorical_features=list(candidate.categorical),
                        target=TASKS[candidate.task][1], target_unit=unit, target_treatment=candidate.target_treatment,
                        hyperparameters=candidate.parameters, selection_file_sha256=seal,
                        selection_fingerprint=selection["selection_fingerprint"], dataset_fingerprint=identifier,
                        config_fingerprint=identifier, training_fingerprint=fingerprint, training_population=population,
                        station_context=station, forecast_settings=self.settings)
        return selection, metadata, seal

    def test_seal_is_idempotent_and_refuses_post_evaluation_changes(self):
        candidate = self.candidates["A2-11"]
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            sample = pd.DataFrame({"count": [1, 2]})
            manifest, _, expected = self._seal(directory, candidate, sample)
            path = directory / "selected_models.json"
            self.assertEqual(expected, freeze_selection(path, manifest))
            with self.assertRaisesRegex(ValueError, "cannot revise"):
                freeze_selection(path, dict(manifest, dataset_fingerprint="changed"))
            self.assertEqual(verify_selection(path, expected), manifest)
            write_json(path, dict(manifest, dataset_fingerprint="changed"))
            with self.assertRaisesRegex(ValueError, "changed after"):
                verify_selection(path, expected)

    def test_incomplete_refits_block_historical_data_access(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            candidate = self.candidates["A2-11"]
            _, _, seal = self._seal(directory, candidate, pd.DataFrame({"count": [1]}))
            receipt = {"selection_file_sha256": seal, "models": []}
            with patch("src.ml_experiments.historical_evaluation.prepare_historical") as historical:
                with self.assertRaisesRegex(ValueError, "all eight"):
                    evaluate_historical(ROOT, directory, seal, receipt, None, None, None, None, None, None)
                historical.assert_not_called()
            with self.assertRaisesRegex(ValueError, "all eight"):
                verified_bundle(directory, seal, receipt)

    def test_development_cutoff_keeps_only_completed_sessions_and_shared_rows(self):
        start, stop = pd.Timestamp("2021-10-01"), pd.Timestamp("2022-07-01")
        begins = pd.to_datetime(["2022-06-29", "2022-06-30", "2022-06-30 23:00", "2022-07-01"], format="mixed")
        ends = pd.to_datetime(["2022-06-29 01:00", "2022-07-01", "2022-07-01 02:00", "2022-07-01 01:00"], format="mixed")
        sessions = pd.DataFrame({"session_start": begins, "session_end": ends, "source_row_id": [1, 2, 3, 4],
                                 "Location": ["public area"] * 4, "ChargerType": [0] * 4, "ChargerCompany": [1] * 4,
                                 ENERGY_TARGET: [5., 6., 7., 8.], DURATION_TARGET: [60., 1440., 180., 60.],
                                 "invalid_delivered_energy": [False] * 4})
        eligible, excluded = complete_session_rows(sessions, self.data["cohort"], start, stop, stop)
        self.assertEqual(eligible.source_row_id.tolist(), [1])
        self.assertEqual(excluded, 2)
        grid = pd.DataFrame({"timestamp": pd.date_range("2022-06-21", stop, freq="15min", inclusive="left"),
                             COUNT_TARGET: 0})
        original = dict(self.original, boundaries=dict(self.original["boundaries"], train_start="2022-06-21"))
        with patch("src.ml_experiments.refit_data.develop_rows", return_value=(grid, sessions)):
            development = prepare_development(ROOT, original, self.data, self.experiment)
        self.assertIs(development.rows["energy"], development.rows["duration"])
        self.assertEqual(development.counts["energy"]["label_cutoff_exclusive"], "2022-07-01")
        self.assertEqual(development.rows["demand_calendar"].issue_time.min(), grid.timestamp.iloc[0])
        self.assertTrue(development.rows["demand_calendar"].timestamp.lt(stop).all())

    def test_historical_a1_features_do_not_depend_on_current_or_later_counts(self):
        start, stop = pd.Timestamp("2022-08-01"), pd.Timestamp("2022-08-03")
        grid = pd.DataFrame({"timestamp": pd.date_range("2022-07-20", stop, freq="15min", inclusive="left")})
        grid[COUNT_TARGET] = np.arange(len(grid)) % 3
        baseline, _, excluded = demand_rows(grid, start, stop, self.data["forecast"], self.experiment)
        altered = grid.copy()
        altered.loc[altered.timestamp.ge(start), COUNT_TARGET] += 100
        observed, _, _ = demand_rows(altered, start, stop, self.data["forecast"], self.experiment)
        inputs = list(self.candidates["A1-09"].features)
        pd.testing.assert_series_equal(baseline["demand_lag"].loc[0, inputs], observed["demand_lag"].loc[0, inputs])
        self.assertEqual(excluded["demand_calendar"], 8)
        sizes = baseline["demand_calendar"].groupby("issue_time").lead_minutes.agg(list)
        self.assertTrue(all(leads == list(range(15, 121, 15)) for leads in sizes))

    def test_historical_contrast_rejects_different_aligned_rows(self):
        scores = pd.DataFrame([dict(task="demand_lag", role=role, row_signature=signature, n=4)
                               for role, signature in (("refitted_control", "first"), ("selected", "different"))])
        candidates = {"demand_lag": {"selected": self.candidates["A1-09"]}}
        with self.assertRaisesRegex(ValueError, "different test rows"):
            _compare(scores, pd.DataFrame(), candidates)

    def test_reload_energy_inverse_once_and_accept_missing_or_unknown(self):
        candidate = replace(self.candidates["B-07"],
                            parameters={"n_estimators": 4, "min_samples_leaf": 1, "loss": "absolute_error"})
        raw = pd.DataFrame({"session_start": pd.date_range("2022-06-10", periods=8, freq="h"),
                            "Location": "public area", "ChargerType": 0, "ChargerCompany": 1})
        training = session_context(raw).assign(**{ENERGY_TARGET: 20.0})
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            _, metadata, _ = self._seal(directory, candidate, training)
            pipeline = fit_estimator(candidate, training)
            binary = directory / "energy.joblib"
            buffer = io.BytesIO()
            joblib.dump(pipeline, buffer)
            atomic_write(binary, buffer.getvalue())
            info = directory / "energy.json"
            write_json(info, dict(metadata, pipeline_sha256=hash_file(binary)))
            loaded = load_experimental_model(directory, "energy")
            self.assertEqual(loaded.metadata["target_unit"], "kWh")
            self.assertAlmostEqual(predict_delivered_energy(loaded, raw.iloc[:1])[0], 20.0, places=10)
            changed = raw.assign(Location=None, ChargerCompany="unknown")
            np.testing.assert_allclose(predict_delivered_energy(loaded, changed), 20.0, atol=1e-11)
            with self.assertRaisesRegex(ValueError, "Supply recorded-start"):
                predict_delivered_energy(loaded, raw.assign(energy=20))
            write_json(info, dict(metadata, pipeline_sha256=hash_file(binary), target_unit="min"))
            with self.assertRaisesRegex(ValueError, "metadata disagrees"):
                load_experimental_model(directory, "energy")

    def test_a2_uses_exact_future_calendar_features_without_demand_lags(self):
        candidate = replace(self.candidates["A2-11"],
                            parameters={"n_estimators": 4, "min_samples_leaf": 1, "max_depth": 3})
        clock = pd.Series(pd.date_range("2022-06-01", periods=192, freq="15min"))
        training = calendar_features(clock).assign(**{COUNT_TARGET: np.arange(len(clock)) % 3})
        pipeline = fit_estimator(candidate, training)
        model = SavedModel(pipeline, dict(task="demand_calendar", model_version=MODEL_VERSION,
            input_features=list(candidate.features), categorical_features=list(candidate.categorical),
            forecast_settings=self.settings))
        scenario = forecast_calendar_demand(model, "2025-01-06 23:00")
        self.assertEqual(scenario.lead_minutes.tolist(), list(range(15, 121, 15)))
        self.assertEqual(scenario.target_time.iloc[-1], pd.Timestamp("2025-01-07 01:00"))
        np.testing.assert_allclose(scenario.expected_starts, model.predict_features(
            calendar_features(scenario.target_time).loc[:, list(candidate.features)]))
        self.assertTrue(scenario.expected_starts.ge(0).all())
        with self.assertRaisesRegex(ValueError, "align"):
            forecast_calendar_demand(model, "2025-01-06 23:01")
        with self.assertRaisesRegex(ValueError, "demand_lag"):
            predict_observed_demand(model, scenario.issue_time.iloc[0], pd.Series(dtype=float))

    def test_duration_returns_minutes_and_clips_negative_raw_predictions(self):
        candidate = replace(self.candidates["C-07"], parameters={"n_estimators": 4, "loss": "absolute_error"})
        raw = pd.DataFrame({"session_start": pd.date_range("2022-06-10", periods=5, freq="h"),
                            "Location": "public area", "ChargerType": 0, "ChargerCompany": 1})
        training = session_context(raw).assign(**{DURATION_TARGET: 80.0})
        pipeline = fit_estimator(candidate, training)
        model = SavedModel(pipeline, dict(task="duration", model_version=MODEL_VERSION, target_unit="min",
                                         input_features=list(candidate.features), categorical_features=list(candidate.categorical)))
        np.testing.assert_allclose(predict_elapsed_duration(model, raw), 80.0, atol=1e-11)
        with patch.object(pipeline, "predict", return_value=np.full(len(raw), -1.)):
            np.testing.assert_array_equal(predict_elapsed_duration(model, raw), np.zeros(len(raw)))
        with patch.object(pipeline, "predict", return_value=np.full(len(raw), np.inf)):
            with self.assertRaisesRegex(ValueError, "finite"):
                predict_elapsed_duration(model, raw)

    def test_phase11c_snapshot_preserves_phase11b_and_ignores_new_fit_artifacts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            old = root / "outputs/results/ml_experiments/phase11b" / "model_rankings.csv"
            new = root / "models/experiments" / "refitted_controls/duration.joblib"
            for path in (old, new):
                path.parent.mkdir(parents=True)
            old.write_text("original", encoding="utf-8")
            before = protected_snapshot(root, include_phase11b=True)
            phase_b_resume = protected_snapshot(root)
            new.write_bytes(b"refit")
            self.assertEqual(before, protected_snapshot(root, include_phase11b=True))
            old.write_text("different", encoding="utf-8")
            self.assertNotEqual(before, protected_snapshot(root, include_phase11b=True))
            self.assertEqual(phase_b_resume, protected_snapshot(root))
