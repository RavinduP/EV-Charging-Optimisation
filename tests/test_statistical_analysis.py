"""Verify paired effects, confidence intervals and rankings with small examples."""

from unittest import TestCase

import pandas as pd

from src.statistical_analysis import Bootstrap, algorithm_rankings, paired_difference, require_matched


class StatisticalAnalysisTest(TestCase):
    def setUp(self):
        self.bootstrap = Bootstrap(10000, 4607, 0.95, 1e-9)

    def test_confidence_intervals_are_reproducible_and_resample_seeds(self):
        values = [1.0, 2.0, 3.0, 4.0]
        expected = self.bootstrap.interval(values)
        self.assertEqual(Bootstrap(10000, 4607, 0.95, 1e-9).interval(values), expected)
        self.assertEqual(self.bootstrap.interval([0.25] * 20), [0.25, 0.25])
        self.assertLess(expected[0], 2.5)
        self.assertGreater(expected[1], 2.5)

    def test_aligns_seed_differences_before_counting_lower_cost_wins(self):
        reference = pd.Series({42: 5, 43: 5, 44: 10})
        candidate = pd.Series({44: 14, 42: 3, 43: 5})
        comparison = paired_difference(candidate, reference, "realized_service_cost", self.bootstrap)
        self.assertEqual((comparison["wins"], comparison["ties"], comparison["losses"]), (1, 1, 1))
        self.assertAlmostEqual(comparison["mean_difference"], 2 / 3)
        self.assertAlmostEqual(comparison["signed_improvement"], -2 / 3)
        self.assertEqual(comparison["median_difference"], 0)
        with self.assertRaisesRegex(ValueError, "same unique"):
            paired_difference(candidate.iloc[:-1], reference, "realized_service_cost", self.bootstrap)

    def test_satisfaction_percentage_points_and_relative_improvement(self):
        comparison = paired_difference(pd.Series([88, 92]), pd.Series([80, 80]),
                                       "fully_satisfied_percentage", self.bootstrap)
        self.assertEqual(comparison["units"], "percentage points")
        self.assertEqual(comparison["mean_difference"], 10)
        self.assertEqual(comparison["relative_improvement_percent"], 12.5)

    def test_zero_reference_has_no_relative_improvement(self):
        comparison = paired_difference(pd.Series([0, 1]), pd.Series([0, 0]),
                                       "total_unmet_energy_kwh", self.bootstrap)
        self.assertIsNone(comparison["relative_improvement_percent"])
        self.assertEqual(comparison["signed_improvement"], -0.5)

    def test_ranks_cost_means_with_competition_ties(self):
        data = pd.DataFrame([{"scenario": "low", "method": name, "metric": "realized_service_cost",
                              "mean": cost, "median": cost, "maximum": cost, "n_runs": 20,
                              "worst_decile_mean": cost} for name, cost in (("A", 0.1), ("B", 0.1000000001), ("C", 0.2))])
        self.assertEqual(algorithm_rankings(data, 1e-9)["rank"].tolist(), [1, 1, 3])

    def test_key_inventory_and_request_mismatch_are_rejected(self):
        rows = pd.DataFrame([{"scenario": "stress", "seed": 42, "method": method,
                              "request_sha256": name, "simulation_start": "s", "simulation_end": "e"}
                             for method, name in (("B1", "shared"), ("G5", "shared"))])
        keys = [("stress", 42, "B1"), ("stress", 42, "G5")]
        require_matched(rows, keys)
        with self.assertRaisesRegex(ValueError, "Missing 1"):
            require_matched(rows.iloc[:1], keys)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            require_matched(pd.concat([rows, rows]), keys)
        rows.loc[1, "request_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "same request hash"):
            require_matched(rows, keys)
