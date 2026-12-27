"""Verify chronological fold boundaries and experimental schema contracts."""

import json
from pathlib import Path
import unittest

import pandas as pd

from src.ml_experiments.feature_registry import feature_blocks, inventory, leakage_audit, check_feature_schema
from src.ml_experiments.temporal_validation import demand_horizons, full_a2_blocks, make_folds, split_fold
from src.preprocessing import COUNT_TARGET


ROOT = Path(__file__).resolve().parents[1]


class ExperimentalValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = json.loads((ROOT / "config/ml_config.json").read_text())["boundaries"]
        cls.forecast = json.loads((ROOT / "config/data_config.json").read_text())["forecast"]
        cls.config = json.loads((ROOT / "config/ml_experiment_config.json").read_text())

    def test_fold_schedule_is_expanding_and_preserves_july(self):
        folds = make_folds(self.original, self.config)
        self.assertEqual([fold.name for fold in folds], ["2022-03", "2022-04", "2022-05", "2022-06"])
        self.assertTrue(all(fold.train_start == pd.Timestamp("2021-10-01") for fold in folds))
        self.assertEqual(folds[-1].stop, pd.Timestamp("2022-07-01"))
        altered = {**self.config, "validation_month_edges": ["2022-03-01", "2022-04-01", "2022-07-01"]}
        with self.assertRaisesRegex(ValueError, "consecutive"):
            make_folds(self.original, altered)

    def test_label_cutoff_excludes_equal_end_and_held_out_sessions(self):
        fold = make_folds(self.original, self.config)[-1]
        starts = pd.to_datetime(["2022-05-30", "2022-05-31", "2022-06-01", "2022-06-30", "2022-07-01"])
        ends = pd.to_datetime(["2022-05-31", "2022-06-01", "2022-06-02", "2022-07-01", "2022-07-02"])
        data = pd.DataFrame({"session_start": starts, "session_end": ends})
        partitions, log = split_fold(data, "session_start", fold, label_end="session_end")
        self.assertEqual(partitions["train"].index.tolist(), [0])
        self.assertEqual(partitions["validation"].index.tolist(), [2])
        self.assertEqual([row["late_label_excluded"] for row in log], [1, 1])
        with self.assertRaisesRegex(ValueError, "ordered"):
            split_fold(data.iloc[::-1], "session_start", fold, label_end="session_end")

    def test_a2_blocks_have_no_pre_fit_issue_or_outside_target(self):
        origin, stop = pd.Timestamp("2022-05-01"), pd.Timestamp("2022-05-03")
        times = pd.Series(pd.date_range(origin, stop, inclusive="left", freq="15min"))
        frame = demand_horizons(times, steps=8).assign(timestamp=times)
        scored = full_a2_blocks(frame, origin, stop, steps=8, interval=15)
        self.assertEqual(scored.timestamp.min(), origin + pd.Timedelta(minutes=15))
        self.assertEqual(scored.issue_time.min(), origin)
        self.assertTrue(scored.timestamp.lt(stop).all())
        self.assertEqual(scored.groupby("issue_time").lead_minutes.agg(list).iloc[0], list(range(15, 121, 15)))
        self.assertTrue(scored.groupby("issue_time").size().eq(8).all())
        self.assertEqual(len(frame) - len(scored), 8)

    def test_feature_allowlist_blocks_outcomes_and_a1_columns_for_a2(self):
        blocks = feature_blocks(self.forecast, self.config)
        self.assertNotIn("count_lag_1", blocks["demand_calendar"]["original"])
        names = [name for items in blocks["demand_calendar"].values() for name in items]
        table = pd.DataFrame({name: [0] for name in ("timestamp", "issue_time", "lead_minutes", COUNT_TARGET, *names)})
        self.assertEqual(check_feature_schema("demand_calendar", table, blocks), names)
        for forbidden in ("count_lag_1", "session_end", "UserID", "delivered_energy_kwh"):
            with self.subTest(forbidden=forbidden), self.assertRaisesRegex(ValueError, "Unexpected"):
                check_feature_schema("demand_calendar", table.assign(**{forbidden: 1}), blocks)
        registry = inventory(self.forecast, self.config)
        self.assertFalse(registry.duplicated(["task", "feature"]).any())
        audited = leakage_audit(registry)
        self.assertTrue(audited.loc[audited.feature.eq("ChargerID"), "gate"].eq("block").all())
        self.assertFalse(audited.loc[audited.feature.eq("predicted_energy"), "phase_11a_export"].any())
        for task, definitions in blocks.items():
            expected = set(name for features in definitions.values() for name in features)
            allowed = audited.loc[audited.task.eq(task) & audited.phase_11a_export, "feature"]
            self.assertEqual(expected, set(allowed))
