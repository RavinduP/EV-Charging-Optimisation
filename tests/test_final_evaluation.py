"""Exercise the final runner without generating held-out development inputs."""

from contextlib import redirect_stderr
from datetime import datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from src.entities import StationConfig
from src.final_evaluation import (
    FINAL_SEEDS, Evaluation, atomic_write, checked_record, checkpoint_path, digest, expected_keys, freeze_protocol, inventory,
    read_json, read_protocol, record_progress, request_file, write_json,
)
from src.forecast_scenarios import validate_forecast_seed
from src.genetic_algorithm import GAConfig
from src.integration_experiments import DEFAULT_METHODS
from src.rolling_optimizer import ForecastCache, SearchBudget
from src.scenario_generator import CalibrationSession


ROOT = Path(__file__).resolve().parents[1]
B1, B2 = DEFAULT_METHODS[:2]


def evaluation_fixture():
    evaluator = Evaluation.__new__(Evaluation)
    evaluator.protocol = read_protocol(ROOT)
    evaluator.fingerprint = "development-fingerprint"
    evaluator.station = StationConfig()
    evaluator.ga = GAConfig()
    evaluator.budget = SearchBudget(4, 1, 3, 1, 3)
    evaluator.risk = 0.25
    evaluator.horizon = 120
    evaluator.generator = None
    evaluator.calibration = (CalibrationSession(1, datetime(2021, 10, 1, 12), 3, 55),)
    return evaluator


class FinalEvaluationTest(TestCase):
    def test_reference_simulator_cli_rejects_final_seed_before_request_generation(self):
        from scripts.run_simulation import main

        with (patch("sys.argv", ["run_simulation", "--scenario", "stress", "--seed", "1000"]),
              patch("scripts.run_simulation.load_training_calibration") as calibration,
              redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit)):
            main()
        calibration.assert_not_called()
        self.assertIn("reserved", error.getvalue())

    def test_atomic_checkpoint_retries_a_temporary_windows_sharing_error(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.txt"
            original = Path.replace
            calls = []

            def blocked_once(source, target):
                calls.append(target)
                if len(calls) == 1:
                    raise PermissionError("temporary file sharing denial")
                return original(source, target)

            with patch.object(Path, "replace", blocked_once):
                atomic_write(path, b"complete")
            self.assertEqual(calls, [path, path])
            self.assertEqual(path.read_bytes(), b"complete")

    def test_frozen_seed_inventory_batches_and_development_guards(self):
        config = read_protocol(ROOT)
        keys = expected_keys(config)
        self.assertEqual(len(keys), 960)
        self.assertEqual(len(set(keys)), 960)
        self.assertEqual({key[1] for key in keys}, set(FINAL_SEEDS))
        self.assertEqual(len(expected_keys(config, random=True)), 20)
        for seed in FINAL_SEEDS:
            with self.assertRaises(ValueError):
                validate_forecast_seed(seed)
            with self.assertRaises(ValueError):
                ForecastCache(None, StationConfig(), seed, 60, datetime(2025, 1, 2), 120)

    def test_development_and_final_mode_reject_crossed_seeds_before_generation(self):
        evaluator = evaluation_fixture()
        with TemporaryDirectory() as folder, patch("src.final_evaluation.shared_requests") as generate:
            root = Path(folder)
            for seed, development in ((42, False), (1000, True), (1020, False)):
                with self.subTest(seed=seed, development=development), self.assertRaises(ValueError):
                    evaluator.run_case("low", seed, (B1,), root, root, development=development)
            generate.assert_not_called()

    def test_freeze_records_hashes_and_rejects_drift(self):
        config = read_protocol(ROOT)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch("src.final_evaluation.protocol_hashes", return_value={"settings.json": "original"}):
                original = freeze_protocol(ROOT, root, config, allow_create=True)
                self.assertEqual(freeze_protocol(ROOT, root, config, allow_create=False), original)
            with patch("src.final_evaluation.protocol_hashes", return_value={"settings.json": "changed"}):
                with self.assertRaisesRegex(ValueError, "checksums"):
                    freeze_protocol(ROOT, root, config, allow_create=True)

    def test_request_set_written_once_and_shared_across_resume(self):
        evaluator = evaluation_fixture()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            evaluator.run_case("low", 42, (B1,), root, root, development=True)
            keys = [("low", 42, method) for method in (B1, B2)]
            first_record = checkpoint_path(root, keys[0]).read_bytes()
            progress = record_progress(root, keys, evaluator.fingerprint)
            self.assertEqual(progress["missing_runs"], [list(keys[1])])
            with patch("src.final_evaluation.generate_informed_scenario") as generate:
                evaluator.run_case("low", 42, (B1, B2), root, root, development=True)
            generate.assert_not_called()
            self.assertEqual(checkpoint_path(root, keys[0]).read_bytes(), first_record)
            records = [checked_record(checkpoint_path(root, key), key, evaluator.fingerprint) for key in keys]
            self.assertEqual(len({data["metrics"]["request_sha256"] for data in records}), 1)
            self.assertEqual(records[0]["vehicle_outcomes"][0]["vehicle_id"], records[1]["vehicle_outcomes"][0]["vehicle_id"])
            for data in records:
                self.assertTrue(data["audit"]["passed"])
                self.assertEqual(data["metrics"]["arrivals"], 15)
            self.assertEqual(record_progress(root, keys, evaluator.fingerprint)["completed_runs"], 2)

    def test_duplicate_and_tampered_checkpoints_raise(self):
        evaluator = evaluation_fixture()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            evaluator.run_case("low", 42, (B1,), root, root, development=True)
            key = ("low", 42, B1)
            path = checkpoint_path(root, key)
            saved = read_json(path)
            duplicate = path.with_name("duplicate.json")
            write_json(duplicate, saved)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                inventory(root, [key], evaluator.fingerprint)
            duplicate.unlink()
            saved["payload"]["metrics"]["arrivals"] = 42
            write_json(path, saved)
            with self.assertRaisesRegex(ValueError, "checksum"):
                inventory(root, [key], evaluator.fingerprint)
            saved["sha256"] = digest(saved["payload"])
            write_json(path, saved)
            with self.assertRaisesRegex(ValueError, "checksum"):
                inventory(root, [key], "other-experiment")

    def test_failed_attempt_is_explicit_and_requires_identical_retry(self):
        evaluator = evaluation_fixture()
        key = ("low", 42, B1)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(evaluator, "_simulate", Mock(side_effect=RuntimeError("test failure"))):
                with self.assertRaisesRegex(RuntimeError, "test failure"):
                    evaluator.run_case("low", 42, (B1,), root, root, development=True)
            saved = request_file(root, "low", 42).read_bytes()
            with self.assertRaisesRegex(RuntimeError, "previously failed"):
                evaluator.run_case("low", 42, (B1,), root, root, development=True)
            evaluator.run_case("low", 42, (B1,), root, root, retry_failed=True, development=True)
            self.assertEqual(request_file(root, "low", 42).read_bytes(), saved)
            progress = record_progress(root, [key], evaluator.fingerprint)
            self.assertEqual(progress["completed_runs"], 1)
            self.assertEqual(progress["failed_attempts"][0]["message"], "test failure")
