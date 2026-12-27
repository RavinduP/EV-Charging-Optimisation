"""Small fixtures for Phase 11A feature availability and encodings."""

import unittest

import numpy as np
import pandas as pd

from src.ml_experiments.diagnostics import hourly_to_slots
from src.ml_experiments.feature_engineering import (
    calendar_features, demand_profiles, observed_history, session_context, session_group_statistics, transform_target,
)
from src.ml_experiments.temporal_validation import demand_horizons, full_a2_blocks
from src.preprocessing import COUNT_TARGET


class ExperimentalFeatureTests(unittest.TestCase):
    def test_calendar_cycles_and_missing_categoricals(self):
        clock = pd.Series(pd.to_datetime(["2022-01-01 00:00", "2022-01-01 06:00", "2022-01-01 23:45"]))
        phase = calendar_features(clock)
        np.testing.assert_allclose(phase[["hour_sin", "hour_cos"]].pow(2).sum(axis=1), 1)
        np.testing.assert_allclose(phase[["month_sin", "month_cos"]].iloc[0], [0, 1])
        self.assertAlmostEqual(phase["hour_sin"].iloc[1], 1)
        self.assertAlmostEqual(phase["slot_sin"].iloc[-1], np.sin(2 * np.pi * 95 / 96))
        self.assertEqual(phase["time_slot"].tolist(), [0, 24, 95])
        sessions = pd.DataFrame({"session_start": clock, "Location": [None, "public area", pd.NA],
                                 "ChargerType": [0, None, 0], "ChargerCompany": [1, 0, None]})
        context = session_context(sessions)
        self.assertEqual(context["Location"].iloc[0], "(missing)")
        self.assertEqual(context["charger_time_of_day"].iloc[1], "(missing)|morning")
        self.assertFalse(context.isna().any().any())

    def test_observed_history_uses_only_completed_bins(self):
        timestamps = pd.Series(pd.date_range("2022-04-01", periods=10, freq="15min"))
        counts = pd.Series([0, 2, 0, 4, 1, 2, 0, 7, 8, 9])
        settings = {"interval_minutes": 15, "lags": [1, 4], "rolling_windows": [4]}
        output = observed_history(timestamps, counts, settings, [2, 4], 3)
        self.assertEqual(output.loc[4, "count_lag_1"], 4)
        self.assertEqual(output.loc[4, "count_previous_sum_4"], 6)
        self.assertAlmostEqual(output.loc[4, "count_previous_sd_4"], np.std([0, 2, 0, 4]))
        self.assertEqual(output.loc[4, "count_previous_zero_share_4"], .5)
        modified = counts.copy()
        modified.iloc[4:] = 999
        pd.testing.assert_frame_equal(output.iloc[:5], observed_history(timestamps, modified, settings, [2, 4], 3).iloc[:5])
        with self.assertRaisesRegex(ValueError, "continuous"):
            observed_history(timestamps.iloc[1:], counts.iloc[:-1], settings, [2], 3)

    def _demand(self):
        time = pd.Series(pd.date_range("2022-03-01", periods=96 * 5, freq="15min"))
        return calendar_features(time).assign(timestamp=time, **{COUNT_TARGET: np.repeat([1, 5, 20, 7, 9], 96)}).join(
            demand_horizons(time, steps=8))

    def test_training_profiles_freeze_before_issue_day_even_at_midnight(self):
        data = self._demand()
        train, target = data.iloc[:288], data.iloc[288:]
        val = full_a2_blocks(target, pd.Timestamp("2022-03-04"), pd.Timestamp("2022-03-06"), steps=8, interval=15)
        historical, frozen = demand_profiles(train, val.drop(columns=COUNT_TARGET), COUNT_TARGET)
        self.assertEqual(historical.loc[192, "profile_slot_mean"], 1)
        self.assertEqual(historical.loc[193, "profile_slot_mean"], 3)
        self.assertAlmostEqual(frozen["profile_slot_mean"].iloc[0], 26 / 3)
        _, alternate = demand_profiles(train, val.assign(**{COUNT_TARGET: 111_111}), COUNT_TARGET)
        pd.testing.assert_frame_equal(frozen, alternate)
        altered = train.copy()
        altered.loc[96:, COUNT_TARGET] = 888
        prefix, _ = demand_profiles(altered, val, COUNT_TARGET)
        pd.testing.assert_frame_equal(historical.iloc[:193], prefix.iloc[:193])
        with self.assertRaisesRegex(ValueError, "later validation issues"):
            demand_profiles(train, val.assign(issue_time=train.timestamp.iloc[-1]), COUNT_TARGET)

    def test_hourly_reference_uses_training_shares_and_returns_15_minute_points(self):
        data = self._demand()
        train = data.iloc[:288].copy()
        train[COUNT_TARGET] = np.tile([1, 2, 3, 4], 72)
        val = data.iloc[288:292].drop(columns=COUNT_TARGET)
        np.testing.assert_allclose(hourly_to_slots(train, val), [1, 2, 3, 4])
        self.assertAlmostEqual(hourly_to_slots(train, val).sum(), 10)

    def test_group_statistics_exclude_self_equal_end_and_validation_outcomes(self):
        cutoff = pd.Timestamp("2022-04-01")
        starts = pd.to_datetime(["2022-03-27 09:00", "2022-03-28 09:00", "2022-03-29 09:00", "2022-03-30 09:00"])
        ends = pd.to_datetime(["2022-03-29 09:00", "2022-03-28 11:00", "2022-03-29 15:00", "2022-03-31 09:00"])
        train = pd.DataFrame({"session_start": starts, "session_end": ends, "Location": ["A"] * 4,
                              "time_of_day": ["morning"] * 4, "energy": [10, 2, 3, 30]})
        train_stats = session_group_statistics(train, train, "energy", cutoff=cutoff, minimum_group_rows=1, past_only=True)
        self.assertEqual(train_stats["history_group_count"].tolist(), [0, 0, 1, 3])
        self.assertEqual(train_stats["history_group_median"].tolist(), [0, 0, 2, 3])
        self.assertAlmostEqual(train_stats["history_group_sd"].iloc[-1], np.std([10, 2, 3]))
        validation = pd.DataFrame({"session_start": [cutoff, cutoff + pd.Timedelta(hours=1)],
                                   "Location": ["A", "unknown"], "time_of_day": ["morning"] * 2})
        frozen = session_group_statistics(train, validation, "energy", cutoff=cutoff, minimum_group_rows=1, past_only=False)
        self.assertEqual(frozen["history_group_count"].tolist(), [4, 0])
        self.assertEqual(frozen["history_group_mean"].tolist(), [11.25, 11.25])
        future = validation.assign(energy=[101, 202])
        pd.testing.assert_frame_equal(frozen, session_group_statistics(
            train, future, "energy", cutoff=cutoff, minimum_group_rows=1, past_only=False))
        with self.assertRaisesRegex(ValueError, "eligible outcomes"):
            session_group_statistics(train.assign(session_end=cutoff), validation, "energy", cutoff=cutoff,
                                     minimum_group_rows=1, past_only=False)

    def test_target_transform_round_trip_and_invalid_inputs(self):
        actual = np.array([0, .01, 12, 300])
        np.testing.assert_allclose(transform_target(transform_target(actual), inverse=True), actual)
        np.testing.assert_allclose(transform_target([-3, 0], inverse=True), [0, 0])
        for value, inverse in ((-1, False), (np.nan, False), (10_000, True)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                transform_target([value], inverse=inverse)
