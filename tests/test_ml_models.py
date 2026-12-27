"""Small fixtures for Phase 5 chronological selection, leakage and inference."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from src.ml_data import TaskData, historical_count_features, partition_rows, validate_demand_history, validate_feature_manifest
from src.ml_evaluation import pair_session_residuals, prediction_records, regression_metrics
from src.ml_models import make_pipeline, nonnegative_predict, validated_features
from src.ml_prediction import SavedModel, load_model, predict_delivered_energy, predict_demand_calendar, predict_demand_one_step, predict_elapsed_duration
from src.ml_training import evaluate_frozen, select_model
from src.preprocessing import CALENDAR_FEATURES, add_calendar_features


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/ml_config.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((ROOT / "reports/model_feature_definitions.json").read_text(encoding="utf-8"))
FORECAST = {"interval_minutes": 15, "lags": [1, 4], "rolling_windows": [4]}


def reference_model(task, features, categories=(), method="training_mean"):
    stamp = pd.Series(pd.date_range("2022-03-01", periods=2, freq="15min"))
    X = add_calendar_features(stamp)
    for field in features:
        if field not in X:
            X[field] = "public area" if field in categories else 1
    X = validated_features(X.loc[:, list(features)], features, categories)
    pipeline = make_pipeline("reference", {"method": method}, categories, 42).fit(X, [1, 3])
    metadata = {"task": task, "input_features": list(features), "categorical_features": list(categories),
                "forecast_settings": FORECAST}
    return SavedModel(pipeline, metadata)


def residual_fixture(task):
    duration = task == "duration"
    return pd.DataFrame({"session_start": pd.to_datetime(["2022-07-10 14:00:00", "2022-07-11 15:00:00"]),
                         "source_row_id": [101, 102], "Location": ["public area", "public parking lot"],
                         "ChargerType": [0, 0], "ChargerCompany": [1, 2], "hour": [14, 15], "day_of_week": [6, 0],
                         "task": task, "evaluation_split": "calibration", "model_id": "example",
                         "actual": [90, 105] if duration else [20, 30], "predicted": [96, 100] if duration else [19, 31],
                         "residual": [-6, 5] if duration else [1, -1], "absolute_error": [6, 5] if duration else [1, 1],
                         **({"duration_agrees_within_tolerance": [True, False]} if duration else {})})


class DataTests(unittest.TestCase):
    def test_manifest_blocks_target_and_outcome_leakage(self):
        definition = MANIFEST["model_b"]
        validate_feature_manifest(definition, "model_b", FORECAST)
        for forbidden in (definition["target"], "session_end", "elapsed_duration_minutes", "duration_agrees_within_tolerance"):
            with self.subTest(forbidden=forbidden), self.assertRaisesRegex(ValueError, "unexpected"):
                validate_feature_manifest({**definition, "input_features": [*definition["input_features"], forbidden]},
                                          "model_b", FORECAST)

    def test_split_boundaries_and_available_label_followup(self):
        time = pd.to_datetime(["2021-10-01", "2022-05-31", "2022-06-01", "2022-06-30",
                               "2022-07-01", "2022-07-31", "2022-08-01", "2022-09-29"])
        ends = pd.Series(pd.to_datetime(["2021-10-02", "2022-06-01", "2022-06-02", "2022-07-01",
                                        "2022-07-02", "2022-08-01", "2022-08-02", "2022-09-30"]))
        frame = pd.DataFrame({"session_start": time, "split": ["train"] * 2 + ["validation"] * 4 + ["test"] * 2})
        data, counts = partition_rows(frame, "session_start", CONFIG["boundaries"], label_end=ends)
        self.assertEqual([subset.index.tolist() for subset in data.values()], [[0], [2], [4], [6, 7]])
        self.assertEqual([row["late_label_excluded"] for row in counts], [1, 1, 1, 0])
        bad = frame.assign(split=["test"] * len(frame))
        with self.assertRaisesRegex(ValueError, "split labels"):
            partition_rows(bad, "session_start", CONFIG["boundaries"])

    def test_demand_history_warmup_and_leakage(self):
        times = pd.date_range("2021-10-01", periods=8, freq="15min")
        y = pd.Series([1, 0, 3, 2, 4, 0, 1, 2])
        history = historical_count_features(y, FORECAST)
        frame = history.assign(timestamp=times, has_sufficient_history=history.notna().all(axis=1),
                               split="train", session_start_count=y)
        validate_demand_history(frame, "session_start_count", FORECAST)
        filtered, counts = partition_rows(frame, "timestamp", CONFIG["boundaries"], require_history=True)
        self.assertEqual(counts[0]["history_excluded"], 4)
        self.assertEqual(filtered["train"].index.tolist(), [4, 5, 6, 7])
        self.assertEqual(history.loc[4, "count_rolling_mean_4"], 1.5)
        frame.loc[4, "count_lag_1"] = y[4]
        with self.assertRaisesRegex(ValueError, "strictly prior"):
            validate_demand_history(frame, "session_start_count", FORECAST)


class PipelineTests(unittest.TestCase):
    def test_encoding_fits_training_categories_and_accepts_unseen_venues(self):
        features = ("hour", "Location")
        train = validated_features(pd.DataFrame({"hour": [1, 2, 3, 4], "Location": ["old"] * 4}), features, ("Location",))
        june = validated_features(pd.DataFrame({"hour": [5], "Location": ["new"]}), features, ("Location",))
        pipeline = make_pipeline("random_forest", {"n_estimators": 3}, ("Location",), 42).fit(train, [1, 2, 3, 4])
        vocab = pipeline.named_steps["encoding"].named_transformers_["categories"].categories_[0]
        self.assertEqual(vocab.tolist(), ["old"])
        self.assertTrue(np.isfinite(nonnegative_predict(pipeline, june)).all())
        with self.assertRaisesRegex(ValueError, "exactly"):
            validated_features(june.assign(delivered_energy_kwh=5), features, ("Location",))

    def test_training_is_reproducible_and_finite(self):
        X = pd.DataFrame({"hour": range(15)})
        y = np.arange(len(X)) % 4
        outputs = []
        for _ in range(2):
            pipeline = make_pipeline("random_forest", {"n_estimators": 5}, (), 5).fit(X, y)
            outputs.append(nonnegative_predict(pipeline, X))
        np.testing.assert_array_equal(*outputs)
        self.assertTrue((outputs[0] >= 0).all())
        negative = make_pipeline("reference", {"method": "training_mean"}, (), 42).fit(X, -np.ones(len(X)))
        self.assertTrue((nonnegative_predict(negative, X) == 0).all())

    def test_june_selects_without_refitting_on_calibration_or_test(self):
        frames = {}
        for name, stamp, actual in (("train", "2022-05-01", [10, 10, 10, 10]),
                                    ("selection", "2022-06-01", [10, 10, 10, 10]),
                                    ("calibration", "2022-07-01", [22, 23, 24, 25]),
                                    ("test", "2022-08-01", [50, 51, 52, 53])):
            frames[name] = pd.DataFrame({"source_row_id": range(4), "session_start": pd.Timestamp(stamp),
                                         "hour": [1, 2, 3, 4], "day_of_week": 0, "Location": name,
                                         "delivered_energy_kwh": actual})
        data = TaskData("energy", "fixture", "delivered_energy_kwh", "kWh", "session_start",
                        ("hour", "Location"), ("Location",), frames, [])
        config = {**CONFIG, "session_candidates": {"small_rf": {"family": "random_forest", "n_estimators": 4}}}
        selection = select_model(data, config, 42)
        self.assertEqual(selection.selected.model_id, "training_median")
        self.assertEqual(selection.best_learned.model_id, "small_rf")
        calibration, test, _ = evaluate_frozen(data, selection)
        self.assertTrue(calibration["predicted"].eq(10).all())
        self.assertTrue(test["predicted"].eq(10).all())
        self.assertTrue(calibration["session_start"].dt.month.eq(7).all())
        self.assertTrue(test["session_start"].dt.month.eq(8).all())


class InferenceTests(unittest.TestCase):
    def test_calendar_only_predicts_without_future_counts(self):
        model = reference_model("demand_calendar", CALENDAR_FEATURES)
        expected = predict_demand_calendar(model, ["2024-01-01 13:30", "2024-01-01 13:45"])
        np.testing.assert_array_equal(expected, [2, 2])
        with self.assertRaisesRegex(ValueError, "grid"):
            predict_demand_calendar(model, ["2024-01-01 13:31"])

    def test_one_step_requires_contiguous_history_excluding_the_target(self):
        features = (*CALENDAR_FEATURES, "count_lag_1", "count_lag_4", "count_rolling_mean_4")
        model = reference_model("demand_lag", features)
        history = pd.Series([1, 2, 3, 4], index=pd.date_range("2024-01-01 13:00", periods=4, freq="15min"))
        self.assertEqual(predict_demand_one_step(model, "2024-01-01 14:00", history), 2)
        with self.assertRaisesRegex(ValueError, "one interval before"):
            predict_demand_one_step(model, "2024-01-01 13:45", history)
        with self.assertRaisesRegex(ValueError, "at least 4"):
            predict_demand_one_step(model, "2024-01-01 14:00", history.iloc[1:])

    def test_saved_model_round_trip_and_schema_validation(self):
        model = reference_model("energy", (*CALENDAR_FEATURES, "Location"), ("Location",), "training_median")
        data = pd.DataFrame({"session_start": ["2024-01-01 13:32:01"], "Location": ["new venue"]})
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            joblib.dump(model.pipeline, folder / "energy.joblib")
            (folder / "energy.json").write_text(json.dumps(model.metadata), encoding="utf-8")
            loaded = load_model(folder, "energy")
            np.testing.assert_array_equal(predict_delivered_energy(loaded, data), predict_delivered_energy(model, data))
            with self.assertRaisesRegex(ValueError, "only session_start"):
                predict_delivered_energy(loaded, data.assign(session_end="2024-01-01 14:00:00"))
            with self.assertRaisesRegex(ValueError, "duration model"):
                predict_elapsed_duration(loaded, data)
            invalid = {**model.metadata, "input_features": list(reversed(model.metadata["input_features"]))}
            (folder / "energy.json").write_text(json.dumps(invalid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "feature metadata"):
                load_model(folder, "energy")


class EvaluationTests(unittest.TestCase):
    def test_known_metric_values_and_residual_sign(self):
        metrics = regression_metrics([0, 4], [2, 3])
        self.assertAlmostEqual(metrics["mae"], 1.5)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(2.5))
        self.assertAlmostEqual(metrics["bias"], 0.5)
        self.assertAlmostEqual(metrics["r2"], 0.375)
        fixture = pd.DataFrame({"timestamp": pd.date_range("2022-07-01", periods=2, freq="15min"),
                                "hour": 0, "day_of_week": 4, "session_start_count": [0, 4]})
        data = TaskData("demand_calendar", "fixture", "session_start_count", "count", "timestamp", (), (), {}, [])
        records = prediction_records(data, fixture, np.array([2, 3]), "test", "calibration", selected=True, reference=False)
        self.assertEqual(records["residual"].tolist(), [-2, 1])
        self.assertEqual(records["absolute_error"].tolist(), [2, 1])

    def test_residual_pairing_follows_row_ids_and_rejects_mismatched_sessions(self):
        energy, duration = residual_fixture("energy"), residual_fixture("duration")
        paired = pair_session_residuals(energy, duration.iloc[::-1], CONFIG["boundaries"])
        self.assertEqual(paired["source_row_id"].tolist(), [101, 102])
        self.assertEqual(paired["residual_duration"].tolist(), [-6, 5])
        mismatch = duration.assign(session_start=duration["session_start"].iloc[::-1].to_numpy())
        with self.assertRaisesRegex(ValueError, "disagree on session_start"):
            pair_session_residuals(energy, mismatch, CONFIG["boundaries"])

    def test_test_residuals_cannot_enter_calibration(self):
        energy, duration = residual_fixture("energy"), residual_fixture("duration")
        with self.assertRaisesRegex(ValueError, "July calibration"):
            pair_session_residuals(energy.assign(evaluation_split="test"), duration, CONFIG["boundaries"])
        with self.assertRaisesRegex(ValueError, "July calibration"):
            pair_session_residuals(energy.assign(session_start=pd.Timestamp("2022-08-01")), duration, CONFIG["boundaries"])


if __name__ == "__main__":
    unittest.main()
