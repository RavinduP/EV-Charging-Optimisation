"""Regression checks for Phase 2 timestamps, labels and feature leakage."""

import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from scripts.prepare_dataset import run_preprocessing
from src import preprocessing as prep


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config/data_config.json").read_text(encoding="utf-8"))
BOUNDARIES = CONFIG["split_boundaries"]
THRESHOLDS = CONFIG["quality_thresholds"]
FORECAST = {"interval_minutes": 15, "lags": [1, 4], "rolling_windows": [4]}
SHORT_WINDOW = {
    "train_start": "2021-10-01 00:00", "validation_start": "2021-10-01 01:00",
    "test_start": "2021-10-01 01:30", "test_stop": "2021-10-01 02:00",
}


def raw_record(start, end, duration="60", demand="14.10", account="123"):
    start_day, start_time = start.split()
    end_day, end_time = end.split()
    return [account, "10", "1", "public area", "0", start_day, start_time, end_day, end_time,
            start[:-3], end[:-3], duration, demand]


def cleaned_rows(*rows):
    return prep.clean_sessions(pd.DataFrame(rows, columns=prep.RAW_COLUMNS), THRESHOLDS)


def demand_rows(*starts):
    return pd.DataFrame({"session_start": pd.to_datetime(list(starts), format=prep.TIMESTAMP_FORMAT)})


class CleaningTests(unittest.TestCase):
    def test_exact_duplicate_keeps_first_source_id_and_near_duplicate(self):
        later = raw_record("2021-10-02 12:00:00", "2021-10-02 13:00:00")
        earlier = raw_record("2021-10-01 12:00:00", "2021-10-01 13:00:00")
        alternate_text = raw_record("2021-10-02 12:00:00", "2021-10-02 13:00:00", demand="14.1")
        other_account = raw_record("2021-10-02 12:00:00", "2021-10-02 13:00:00", account="456")
        result = cleaned_rows(later, earlier, later, alternate_text, other_account)
        self.assertEqual(result["source_row_id"].tolist(), [2, 1, 4, 5])
        self.assertNotIn("UserID", result.columns)

    def test_seconds_and_original_wall_clock_are_preserved(self):
        result = cleaned_rows(raw_record("2021-10-01 8:03:04", "2021-10-01 9:03:34")).iloc[0]
        self.assertEqual(result["session_start"], pd.Timestamp("2021-10-01 08:03:04"))
        self.assertEqual(result["session_end"], pd.Timestamp("2021-10-01 09:03:34"))
        self.assertIsNone(result["session_start"].tz)
        self.assertAlmostEqual(result[prep.DURATION_TARGET], 60.5)
        self.assertAlmostEqual(result["duration_difference_minutes"], 0.5)
        self.assertTrue(result[prep.AGREEMENT_FLAG])

    def test_elapsed_across_midnight(self):
        result = cleaned_rows(raw_record("2021-10-01 23:55:00", "2021-10-02 0:05:30", duration="10")).iloc[0]
        self.assertAlmostEqual(result[prep.DURATION_TARGET], 10.5)
        self.assertEqual(result["reported_duration_minutes"], 10)
        self.assertTrue(result[prep.AGREEMENT_FLAG])

    def test_invalid_and_nonpositive_intervals_are_flagged_not_dropped(self):
        result = cleaned_rows(
            raw_record("2021-10-01 09:01:00", "2021-10-01 09:00:00", duration="-1"),
            raw_record("2021-10-01 09:02:00", "2021-10-01 09:02:00", duration="0"),
            raw_record("2021-10-01 09:03:00", "2021-10-01 27:00:00"),
            raw_record("2021-02-30 09:04:00", "2021-10-01 10:04:00"),
        ).set_index("source_row_id")
        self.assertEqual(len(result), 4)
        self.assertTrue(result.loc[1, "negative_elapsed_duration"])
        self.assertTrue(result.loc[2, "zero_elapsed_duration"])
        self.assertTrue(result.loc[[1, 2], "nonpositive_elapsed_duration"].all())
        self.assertTrue(result.loc[3, "invalid_end_timestamp"])
        self.assertTrue(result.loc[4, "invalid_start_timestamp"])
        self.assertTrue(result.loc[[3, 4], prep.DURATION_TARGET].isna().all())
        self.assertFalse(result[prep.AGREEMENT_FLAG].any())

    def test_outlier_flags_do_not_drop_positive_sessions(self):
        sessions = cleaned_rows(
            raw_record("2021-10-01 09:00:00", "2021-10-02 10:00:00", duration="60", demand="0.1"),
            raw_record("2021-10-01 10:00:00", "2021-10-01 11:00:00", duration="61", demand="55"),
        )
        self.assertTrue(sessions.loc[0, "duration_disagreement"])
        self.assertTrue(sessions.loc[0, "long_elapsed_session"])
        self.assertTrue(sessions.loc[0, "low_delivered_energy"])
        self.assertTrue(sessions.loc[1, "high_delivered_energy"])
        self.assertTrue(sessions.loc[1, prep.AGREEMENT_FLAG])
        labels = prep.assess_session_labels(sessions, BOUNDARIES, CONFIG["test_label_cutoff_exclusive"])
        self.assertTrue(labels["energy_eligible"].all())


class SplitTests(unittest.TestCase):
    def test_boundaries_are_inclusive_then_exclusive_with_equal_timestamps(self):
        starts = pd.Series(pd.to_datetime([
            "2021-09-30 23:59:59", "2021-10-01 00:00:00", "2022-05-31 23:59:59",
            "2022-06-01 00:00:00", "2022-06-01 00:00:00", "2022-08-01 00:00:00", "2022-09-30 00:00:00",
        ]))
        result = prep.assign_splits(starts, BOUNDARIES).astype("string").fillna("outside")
        self.assertEqual(result.tolist(), ["outside", "train", "train", "validation", "validation", "test", "outside"])

    def test_labels_ending_at_or_after_cutoff_are_unavailable(self):
        sessions = cleaned_rows(
            raw_record("2022-05-31 23:00:00", "2022-05-31 23:59:59"),
            raw_record("2022-05-31 23:30:00", "2022-06-01 00:00:00"),
            raw_record("2022-07-31 23:00:00", "2022-08-01 00:05:00"),
            raw_record("2022-09-29 23:00:00", "2022-09-30 01:00:00"),
            raw_record("2022-09-29 23:59:00", "2022-10-01 00:00:00"),
        )
        audit = prep.assess_session_labels(sessions, BOUNDARIES, CONFIG["test_label_cutoff_exclusive"])
        self.assertEqual(audit["split"].tolist(), ["train", "train", "validation", "test", "test"])
        self.assertEqual(audit["duration_eligible"].tolist(), [True, False, False, True, False])
        self.assertEqual(audit["energy_eligible"].tolist(), [True, False, False, True, False])

    def test_invalid_energy_only_excludes_energy_target(self):
        sessions = cleaned_rows(raw_record("2021-10-01 09:00:00", "2021-10-01 10:00:00", demand="-1"))
        audit = prep.assess_session_labels(sessions, BOUNDARIES, CONFIG["test_label_cutoff_exclusive"])
        self.assertTrue(audit.loc[0, "duration_eligible"])
        self.assertFalse(audit.loc[0, "energy_eligible"])


class ForecastTests(unittest.TestCase):
    def test_continuous_intervals_and_zero_starts(self):
        starts = demand_rows("2021-09-30 23:55:00", "2021-10-01 00:00:00", "2021-10-01 00:14:59",
                             "2021-10-01 01:59:59", "2021-10-01 02:00:00")
        result = prep.build_demand_dataset(starts, SHORT_WINDOW, FORECAST)
        self.assertEqual(result["timestamp"].tolist(), list(pd.date_range("2021-10-01", periods=8, freq="15min")))
        self.assertEqual(result[prep.COUNT_TARGET].tolist(), [2, 0, 0, 0, 0, 0, 0, 1])
        self.assertEqual(result["split"].tolist(), ["train"] * 4 + ["validation"] * 2 + ["test"] * 2)
        self.assertEqual(result["has_sufficient_history"].tolist(), [False] * 4 + [True] * 4)

    def test_lags_and_rolling_use_completed_intervals_including_earlier_split(self):
        starts = demand_rows("2021-10-01 00:00:00", "2021-10-01 00:05:00",
                             "2021-10-01 00:32:00", "2021-10-01 01:00:00")
        result = prep.build_demand_dataset(starts, SHORT_WINDOW, FORECAST)
        self.assertTrue(pd.isna(result.loc[0, "count_lag_1"]))
        self.assertTrue(pd.isna(result.loc[3, "count_rolling_mean_4"]))
        self.assertEqual(result.loc[4, "count_lag_4"], 2)
        self.assertEqual(result.loc[4, "count_lag_1"], 0)
        self.assertEqual(result.loc[4, "count_rolling_mean_4"], 0.75)
        self.assertEqual(result.loc[5, "count_lag_1"], 1)
        self.assertEqual(result.loc[5, "count_rolling_mean_4"], 0.5)

    def test_mutating_current_and_future_counts_cannot_change_earlier_features(self):
        past = demand_rows("2021-10-01 00:00:00", "2021-10-01 00:30:00")
        later = demand_rows("2021-10-01 01:00:00", "2021-10-01 01:00:01", "2021-10-01 01:15:00")
        unchanged = prep.build_demand_dataset(past, SHORT_WINDOW, FORECAST)
        changed = prep.build_demand_dataset(pd.concat([past, later]), SHORT_WINDOW, FORECAST)
        predictors = prep.model_feature_definitions(FORECAST)["model_a"]["input_features"]
        pd.testing.assert_frame_equal(unchanged.loc[:4, predictors], changed.loc[:4, predictors])
        self.assertNotEqual(unchanged.loc[4, prep.COUNT_TARGET], changed.loc[4, prep.COUNT_TARGET])

    def test_starts_with_invalid_duration_still_count(self):
        sessions = cleaned_rows(raw_record("2021-10-01 00:00:00", "2021-10-01 00:00:00", duration="0"))
        result = prep.build_demand_dataset(sessions, SHORT_WINDOW, FORECAST)
        self.assertEqual(result[prep.COUNT_TARGET].sum(), 1)


class DeliveryTests(unittest.TestCase):
    def test_feature_targets_and_metadata_are_disjoint(self):
        forbidden = {"UserID", "ChargerID", "session_end", "EndDay", "EndTime", "EndDatetime",
                     "Duration", "reported_duration_minutes", "average_power_kw", prep.ENERGY_TARGET,
                     prep.DURATION_TARGET, prep.COUNT_TARGET, *prep.QUALITY_FLAGS}
        for definition in prep.model_feature_definitions(CONFIG["forecast"]).values():
            predictors = set(definition["input_features"])
            self.assertFalse(predictors & set(definition["metadata_columns"]))
            self.assertFalse(predictors & forbidden)
            self.assertNotIn(definition["target"], definition["metadata_columns"])

    def test_pipeline_preserves_raw_bytes_and_writes_training_only_pairs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config/data_config.json"
            config_path.parent.mkdir()
            config_path.write_text(json.dumps(CONFIG), encoding="utf-8")
            raw_path = root / CONFIG["raw_dataset"]
            raw_path.parent.mkdir(parents=True)
            eligible = raw_record("2021-10-01 00:00:00", "2021-10-01 00:45:00", duration="45", demand="14.10")
            validation = raw_record("2022-06-01 00:00:00", "2022-06-01 00:50:00", duration="50", demand="18")
            with raw_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(prep.RAW_COLUMNS)
                writer.writerows([eligible, eligible, validation])
            before = raw_path.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                hashes = run_preprocessing(root)
            self.assertEqual(raw_path.read_bytes(), before)
            self.assertEqual(hashes["before"], prep.sha256_file(raw_path))
            self.assertEqual(hashes["before"], hashes["after"])
            pairs = pd.read_csv(root / "data/processed/simulation_calibration_train.csv")
            self.assertEqual(pairs["source_row_id"].tolist(), [1])
            self.assertEqual(pairs["split"].tolist(), ["train"])
            self.assertEqual(pairs[prep.ENERGY_TARGET].tolist(), [14.1])
            self.assertEqual(pairs[prep.DURATION_TARGET].tolist(), [45.0])
            self.assertNotIn("UserID", pd.read_csv(root / "data/processed/cleaned_sessions.csv").columns)


if __name__ == "__main__":
    unittest.main()
