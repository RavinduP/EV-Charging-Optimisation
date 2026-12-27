"""Verify the independent manifest, matched statistics and checkpoint safeguards."""

from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import pandas as pd

from src.final_evaluation import checked_record, digest, read_json, write_json
from src.scenario_generator import DEFAULT_DAY
from src.statistical_analysis import RUN_METRICS
from src.ml_experiments.ga_integration import CONFIG as PILOT_CONFIG, POLICIES
from src.ml_experiments.independent_evaluation import (
    CONFIG, OUTPUT, SEEDS, completed_keys, confirm_reservation, keys, protected_inputs, validate_protocol, validate_record,
)
from src.ml_experiments.independent_statistics import analyse, risk_tail


ROOT = Path(__file__).resolve().parents[1]
FINAL = read_json(ROOT / CONFIG)


def miniature_population():
    spec = {**FINAL, "seeds": list(SEEDS[:3])}
    records = []
    for level, seed, method in keys(spec):
        metric = 1.0 if method == "G5-R" else 1.0 + ({2000: -.5, 2001: 0, 2002: .25}[seed])
        records.append({**dict.fromkeys(RUN_METRICS, 0.0), "scenario": level, "seed": seed, "method": method,
                        "request_sha256": f"{level}-{seed}", "simulation_start": "start", "simulation_end": "end",
                        "arrival_window_stop_exclusive": "stop", "realized_service_cost": metric,
                        "fully_satisfied_percentage": 85 if method == "G5-E" else 80,
                        "optimizations_triggered": 1, "total_simulation_seconds": 3})
    return spec, records


class IndependentProtocolTests(unittest.TestCase):
    def test_registered_manifest_is_exact_and_unique(self):
        validate_protocol(FINAL, read_json(ROOT / PILOT_CONFIG))
        manifest = keys(FINAL)
        self.assertEqual(len(set(manifest)), 280)
        self.assertEqual({(level, seed) for level, seed, _ in manifest},
                         {(level, seed) for level in ("high", "stress") for seed in SEEDS})
        self.assertEqual({key[2] for key in manifest}, set(POLICIES))
        self.assertNotIn(42, {key[1] for key in manifest})
        for field, invalid in (("seeds", [42, *SEEDS[1:]]), ("methods", ["B1"] * 7),
                               ("primary", {**FINAL["primary"], "scenario": "high"})):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "registered"):
                validate_protocol({**FINAL, field: invalid}, read_json(ROOT / PILOT_CONFIG))

    def test_reservation_scan_includes_prior_pilot_runs_without_counting_the_declaration(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_json(root / CONFIG, FINAL)
            base = root / "outputs/results/ml_experiments/phase12b"
            write_json(base / "reserved_seed_audit.json", {"matches": [], "reserved_seeds": SEEDS})
            write_json(base / "samples/prior.json", {"record": {"seed": 2011, "tail_minutes": 2012}})
            write_json(root / OUTPUT / "smoke_verification.json", {"seed": 42})
            audit = confirm_reservation(root)
            self.assertEqual(len(audit["matches"]), 1)
            self.assertEqual(audit["matches"][0]["seeds"], [2011])

    def test_checkpoint_identity_checksum_and_unexpected_key(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            key = ("stress", 2000, "G5-R")
            file = root / "runs/stress/2000/G5-R.json"
            data = {"protocol_sha256": "sealed", "metrics": {"scenario": "stress", "seed": 2000, "method": "G5-R"}}
            write_json(file, {"sha256": digest(data), "payload": data})
            self.assertEqual(checked_record(file, key, "sealed"), data)
            self.assertEqual(completed_keys(root, [key]), {key})
            with self.assertRaisesRegex(ValueError, "checksum"):
                checked_record(file, key, "different")
            with self.assertRaisesRegex(ValueError, "Unexpected checkpoint"):
                completed_keys(root, [("stress", 2001, "G5-R")])
            write_json(file, {"sha256": digest(data), "payload": {**data, "invalid": True}})
            with self.assertRaisesRegex(ValueError, "checksum"):
                checked_record(file, key, "sealed")

    def test_constraint_audit_requires_matching_windows_versions_and_hashes(self):
        until = DEFAULT_DAY + timedelta(days=1)
        end = until + timedelta(hours=5)
        case = SimpleNamespace(name="high", seed=2000, requests=(1, 2), start_time=DEFAULT_DAY, end_time=end)
        identity = {"scenario": "high", "seed": 2000, "method": "G5-E", "request_sha256": "shared"}
        good = {"metrics": {**identity, "arrivals": 2, "simulation_start": str(DEFAULT_DAY), "simulation_end": str(end),
                            "arrival_window_stop_exclusive": str(until), "model_version": "experimental_ml",
                            "optimizations_triggered": 1},
                "audit": {**identity, "passed": True, "constraint_violations": 0}, "banks": [{}]}
        validate_record(good, case, "shared", "G5-E")
        for section, key, change in (("audit", "passed", False), ("audit", "constraint_violations", 1),
                                     ("metrics", "request_sha256", "different"), ("metrics", "simulation_end", str(until)),
                                     ("metrics", "model_version", "original_phase9")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Unmatched"):
                changed = deepcopy(good)
                changed[section][key] = change
                validate_record(changed, case, "shared", "G5-E")

    def test_protected_scope_includes_original_and_phases_12a_and_12b(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            older = root / "outputs/results/ml_experiments/phase12b/pilot_run_metrics.csv"
            earlier = root / "outputs/results/ml_experiments/phase12a/raw_vs_calibrated_bias.csv"
            model = root / "models/energy.json"
            for path in (older, earlier, model):
                write_json(path, {"before": "content"})
            before = protected_inputs(root)
            self.assertEqual(before["file_count"], 3)
            write_json(root / OUTPUT / "experiment_protocol.json", {"new": "analysis"})
            self.assertEqual(protected_inputs(root), before)
            write_json(older, {"after": "changed"})
            self.assertNotEqual(protected_inputs(root), before)

    def test_saved_serial_windows_spawn_evidence(self):
        evidence = ROOT / OUTPUT / "smoke_verification.json"
        if not evidence.exists():
            self.skipTest("Run the seed-42 smoke command to validate the actual local model artifacts.")
        record = read_json(evidence)
        self.assertTrue(record["passed"])
        self.assertEqual(record["seed"], 42)
        self.assertEqual(record["methods"], 7)
        self.assertEqual(len(record["scientific_sha256"]), 64)


class IndependentStatisticsTests(unittest.TestCase):
    def test_shared_plot_axis_includes_the_larger_stress_values_and_intervals(self):
        from src.ml_experiments.independent_reporting import METHODS, _means, plt

        rows = [{"scenario": level, "method": name, "metric": "realized_service_cost",
                 "mean": value, "ci_low": value - .02, "ci_high": value + .02}
                for level, value in (("high", .08), ("stress", .36)) for name in METHODS]
        figure, axes = plt.subplots(1, 2, sharey=True)
        try:
            for panel, level in zip(axes, ("high", "stress"), strict=True):
                _means(panel, pd.DataFrame(rows), level, "realized_service_cost", "Mean cost")
            self.assertEqual(axes[0].get_ylim(), axes[1].get_ylim())
            self.assertGreaterEqual(axes[1].get_ylim()[1], .38)
        finally:
            plt.close(figure)

    def test_paired_bootstrap_uses_seed_identity_and_original_units(self):
        miniature, rows = miniature_population()
        original = analyse(rows, miniature)
        shuffled = analyse(list(reversed(rows)), miniature)
        self.assertEqual(original["primary"], shuffled["primary"])
        main = original["primary"]
        self.assertEqual((main["n_pairs"], main["wins"], main["ties"], main["losses"]), (3, 1, 1, 1))
        self.assertAlmostEqual(main["mean_difference"], -.25 / 3)
        self.assertAlmostEqual(main["relative_improvement_percent"], 100 * .25 / 3)
        self.assertEqual(main["bootstrap_resamples"], 10000)
        self.assertEqual(main["median_difference"], 0)
        prop = original["intervals"].loc[
            original["intervals"].scenario.eq("stress") & original["intervals"].method.eq("G5-E")
            & original["intervals"].reference.eq("G5-R") & original["intervals"].metric.eq("fully_satisfied_percentage")
        ].iloc[0]
        self.assertEqual(prop.mean_difference, 5)
        self.assertEqual(prop.units, "percentage points")
        self.assertTrue(pd.isna(prop.relative_improvement_percent))
        self.assertEqual(len(original["summary"]), 2 * 7 * len(RUN_METRICS))

    def test_wrong_request_hash_duplicate_or_incomplete_population_are_rejected(self):
        miniature, rows = miniature_population()
        for records, detail in ((rows[:-1], "Incomplete"), ([*rows, rows[0]], "Duplicate"),
                                ([{**rows[0], "request_sha256": "wrong"}, *rows[1:]], "request hash"),
                                ([{**rows[0], "arrival_window_stop_exclusive": "wrong"}, *rows[1:]], "window")):
            with self.subTest(detail=detail), self.assertRaisesRegex(ValueError, detail):
                analyse(records, miniature)

    def test_zero_reference_cost_has_no_relative_reduction(self):
        miniature, rows = miniature_population()
        for row in rows:
            if row["method"] == "G5-R":
                row["realized_service_cost"] = 0.0
        output = analyse(rows, miniature)
        self.assertIsNone(output["primary"]["relative_improvement_percent"])

    def test_realised_tail_is_the_two_worst_scenario_costs(self):
        runs = pd.DataFrame([dict(scenario="stress", method="G5-R", seed=seed, realized_service_cost=float(index),
                                  p95_wait_all_minutes=60, fully_satisfied_percentage=85, total_unmet_energy_kwh=3)
                             for index, seed in enumerate(SEEDS)])
        result = risk_tail(runs, .1).iloc[0]
        self.assertEqual(result.tail_n, 2)
        self.assertEqual(result.worst_tail_mean_cost, 18.5)
        self.assertEqual(result.max_cost, 19.0)
        self.assertEqual(result.tail_seeds, "2019,2018")
        self.assertEqual(result.worst_seed, 2019)
