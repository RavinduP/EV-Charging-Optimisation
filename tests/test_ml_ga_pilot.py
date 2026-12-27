"""Exercise Phase 12B integration, trace validation and checkpoint recovery."""

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from scripts.run_ml_ga_pilot import _checkpoint
from src.entities import StationConfig, VehicleRequest
from src.final_evaluation import read_json, write_json
from src.genetic_algorithm import GAConfig
from src.rolling_controller import search
from src.rolling_optimizer import GA_METHODS, SearchBudget
from src.scenario_generator import Scenario
from src.ml_experiments.forecast_provider import REGISTRY_FILE, VERSIONS
from src.ml_experiments.ga_integration import CONFIG, Pilot
from src.ml_experiments.integration_reporting import paired_comparisons
from src.ml_experiments.pilot_evidence import audit_reserved_seeds, pilot_snapshot, verify_banks


ROOT = Path(__file__).resolve().parents[1]
START = datetime(2025, 1, 1)
STOP = START + timedelta(days=1)


class TinyForecast:
    def __init__(self, energy_shift=0):
        self.calls = Counter()
        self.energy_shift = energy_shift

    def generate(self, issue, nominal, *, horizon_minutes, seed, scenario_count, mode):
        self.calls[issue, mode] += 1
        rng = Random(seed)
        arrival = issue + timedelta(minutes=15)
        deadline = arrival + timedelta(minutes=45)
        return tuple(SimpleNamespace(
            issue_time=issue, weight=1 / scenario_count, scenario_id=f"forecast-{index}", end_time=deadline,
            requests=(VehicleRequest(f"forecast-{index}", arrival, rng.uniform(1, 2) + self.energy_shift, deadline, 7),),
        ) for index in range(scenario_count))


def fixture():
    pilot = Pilot.__new__(Pilot)
    pilot.root = ROOT
    pilot.protocol = read_json(ROOT / CONFIG)
    pilot.station = StationConfig(charging_points=1, station_power_capacity_kw=5)
    pilot.base = GAConfig()
    pilot.uncertainty = None
    pilot.budget = SearchBudget(4, 1, 3, 1, 3)
    pilot.horizon = 120
    pilot.risk = .25
    pilot._providers = {version: TinyForecast(index / 5) for index, version in enumerate(VERSIONS)}
    pilot._providers[None] = TinyForecast()
    return pilot


def request(name, arrival=0, deadline=60, energy=4):
    return VehicleRequest(name, START + timedelta(minutes=arrival), energy,
                          START + timedelta(minutes=deadline), 7)


def case(*requests):
    return Scenario("high", START, START + timedelta(minutes=75), requests, 42)


class PilotIntegrationTests(TestCase):
    def test_config_uses_frozen_rolling_budget_and_original_station(self):
        pilot = Pilot(ROOT)
        self.assertEqual((pilot.budget.population_size, pilot.budget.generations, pilot.budget.scenario_count,
                          pilot.budget.elite_count, pilot.budget.tournament_size), (8, 3, 10, 2, 3))
        self.assertEqual((pilot.station.charging_points, pilot.horizon, pilot.risk), (8, 120, .25))

    def test_all_version_selectors_use_the_loader_and_inject_matching_forecasts(self):
        pilot = fixture()
        pilot._providers.clear()
        with (patch("src.ml_experiments.ga_integration.load_forecast_provider", side_effect=pilot_provider) as load,
              patch("src.ml_experiments.ga_integration.load_forecast_generator", return_value=TinyForecast()) as legacy):
            default = pilot.cache("high", STOP)
            banks = {}
            for version in VERSIONS:
                with self.subTest(version=version):
                    cache = pilot.cache("high", STOP, model_version=version)
                    bank, _, _ = cache.get(START, GA_METHODS[4].forecast_mode, 3)
                    banks[version] = bank
                    self.assertEqual(load.call_args.kwargs["version"], version)
            self.assertEqual(default.get(START, GA_METHODS[4].forecast_mode, 3)[0], banks[VERSIONS[0]])
            self.assertEqual(len({bank.bank_id for bank in banks.values()}), 3)
            self.assertEqual(len({bank.seed for bank in banks.values()}), 1)
            self.assertEqual(load.call_count, 3)
            legacy.assert_called_once()

    def test_missing_version_fails_without_falling_back(self):
        pilot = fixture()
        pilot._providers.clear()
        with (patch("src.ml_experiments.ga_integration.load_forecast_provider", side_effect=FileNotFoundError("registry")),
              patch("src.ml_experiments.ga_integration.load_forecast_generator") as legacy,
              self.assertRaisesRegex(FileNotFoundError, "registry")):
            pilot.cache("high", STOP, model_version="experimental_ml")
        legacy.assert_not_called()
        with self.assertRaisesRegex(ValueError, "Unknown forecast version"):
            pilot.cache("high", STOP, model_version="A1")

    def test_fresh_station_states_and_fixed_banks_for_neutral_and_risk_aware(self):
        pilot = fixture()
        realised = case(request("A"), request("B"), request("late", arrival=30, deadline=75))
        cache = pilot.cache("high", STOP, model_version="experimental_ml")
        with patch("src.rolling_controller.search", wraps=search) as observer:
            g4 = pilot.simulate(realised, "G4-E", cache, "same", "protocol")
            g5 = pilot.simulate(realised, "G5-E", cache, "same", "protocol")
        first, second = g4["decisions"][0], g5["decisions"][0]
        self.assertEqual(first["observed_state_sha256"], second["observed_state_sha256"])
        self.assertEqual(first["bank_id"], second["bank_id"])
        self.assertEqual(len(realised.requests), g4["metrics"]["arrivals"])
        self.assertTrue(g5["audit"]["passed"] and g4["audit"]["passed"])
        matches = verify_banks(g4["banks"] + g5["banks"])
        self.assertTrue(any(row["equivalent_peer_checked"] for row in matches))
        self.assertTrue(all(calls == 1 for calls in cache.generator.calls.values()))
        for record in (g4, g5):
            self.assertTrue(all(row["scenario_rollouts"] == row["unique_evaluations"] * row["forecast_scenarios"]
                                for row in record["decisions"]))
            self.assertEqual(sum(row["triggered"] for row in record["decisions"]), record["metrics"]["optimizations_triggered"])
        self.assertEqual(first["forecast_fitness"], first["forecast_mean_cost"])
        self.assertAlmostEqual(second["forecast_fitness"], .75 * second["forecast_mean_cost"] + .25 * second["forecast_tail_cost"])
        configs = [call.args[1] for call in observer.call_args_list]
        self.assertEqual({config.population_size for config in configs}, {4})
        self.assertEqual({config.generations for config in configs}, {1})
        for call in observer.call_args_list:
            context = call.args[0]
            for vehicle in (*context.snapshot.waiting_vehicles, *context.snapshot.connected_vehicles):
                observed = next(item for item in realised.requests if item.vehicle_id == vehicle.vehicle_id)
                self.assertEqual(vehicle.request, observed)
                self.assertLessEqual(observed.arrival_time, context.snapshot.current_time)
            self.assertTrue(all(item.vehicle_id.startswith("forecast-") for future in context.cases for item in future.requests))

    def test_default_trace_is_seeded_and_hidden_requests_do_not_change_first_decision(self):
        pilot = fixture()
        prefix = (request("A"), request("B"))
        first = case(*prefix, request("late1", arrival=30, deadline=75))
        second = case(*prefix, request("late2", arrival=30, deadline=75, energy=6))
        baseline = pilot.simulate(first, "G5-O", pilot.cache("high", STOP), "x", "p")
        changed = pilot.simulate(second, "G5-O", pilot.cache("high", STOP, model_version="original_phase9"), "y", "p")
        for key in ("observed_state_sha256", "bank_id", "forecast_seed", "evolution_seed", "forecast_fitness",
                    "admissions", "applied_power_kw"):
            self.assertEqual(baseline["decisions"][0][key], changed["decisions"][0][key])

    def test_point_modes_use_a_single_case_and_valid_realised_decisions(self):
        pilot = fixture()
        realised = case(request("A"), request("B"))
        for spec in GA_METHODS[2:4]:
            with self.subTest(mode=spec.forecast_mode):
                cache = pilot.cache("high", STOP, model_version="refitted_control")
                result = pilot.simulate(realised, "G5-R", cache, "same", "protocol", legacy_method=spec.name)
                self.assertTrue(result["audit"]["passed"])
                self.assertGreater(len(result["banks"]), 0)
                self.assertTrue(all(row["forecast_scenarios"] == 1 for row in result["banks"]))
                self.assertEqual(result["decisions"][0]["reason"], "queue_competition")
                self.assertTrue(all(row["reason"] in {"queue_competition", "power_competition"}
                                    for row in result["decisions"] if row["triggered"]))

    def test_raw_and_calibrated_points_run_with_the_saved_experimental_provider(self):
        if not (ROOT / REGISTRY_FILE).is_file():
            self.skipTest("Phase 12A calibrated artifacts are required for saved-model inference.")
        pilot = Pilot(ROOT)
        issue = START + timedelta(hours=9)
        deadline = issue + timedelta(minutes=15)
        realised = Scenario("high", START, deadline, tuple(
            VehicleRequest(f"sample-{number}", issue, 2.75, deadline, 11) for number in range(6)
        ), 42)
        cache = pilot.cache("high", STOP, model_version="experimental_ml")
        bank_ids = []
        for spec in GA_METHODS[2:4]:
            with self.subTest(mode=spec.forecast_mode):
                results = pilot.simulate(realised, "G5-E", cache, "same", "protocol", legacy_method=spec.name)
                self.assertTrue(results["audit"]["passed"])
                self.assertEqual(results["metrics"]["optimizations_triggered"], 1)
                bank, = results["banks"]
                self.assertEqual(bank["forecast_scenarios"], 1)
                self.assertEqual(bank["issue_time"], issue)
                bank_ids.append(bank["bank_id"])
        self.assertEqual(len(set(bank_ids)), 2)

    def test_forecast_audit_rejects_bank_and_stream_mismatches(self):
        row = dict(scenario="high", seed=42, issue_time=START, model_version="original_phase9", method="G4-O",
                   bank_id="a", forecast_seed=77, evolution_seed=99, horizon_minutes=120, forecast_scenarios=10)
        with self.assertRaisesRegex(RuntimeError, "different banks"):
            verify_banks([row, {**row, "method": "G5-O", "bank_id": "b"}])
        with self.assertRaisesRegex(RuntimeError, "Public seed"):
            verify_banks([row, {**row, "method": "G5-E", "model_version": "experimental_ml", "forecast_seed": 78}])

    def test_metric_differences_use_percentage_points_and_handle_zero(self):
        pilot = fixture()
        realised = case(request("A", energy=.5))
        base = pilot.simulate(realised, "B1", None, "same", "protocol")["metrics"]
        self.assertEqual(base["realized_service_cost"], 0)
        self.assertEqual(base["fully_satisfied_percentage"], 100)
        methods = ("B1", "G4-O", "G5-O", "G4-R", "G5-R", "G4-E", "G5-E")
        trial = pd.DataFrame({**base, "method": label} for label in methods)
        trial.loc[trial.method.eq("G5-E"), ["fully_satisfied_percentage", "realized_service_cost"]] = [90, .02]
        pairs = paired_comparisons(trial)
        match = pairs.loc[pairs.method.eq("G5-E") & pairs.reference.eq("B1")].set_index("metric")
        self.assertEqual(match.loc["fully_satisfied_percentage", "absolute_difference"], -10)
        self.assertEqual(match.loc["fully_satisfied_percentage", "difference_unit"], "percentage_points")
        self.assertTrue(pd.isna(match.loc["realized_service_cost", "percent_difference"]))


def pilot_provider(_root, *, version, station):
    return TinyForecast(VERSIONS.index(version) / 5)


class PilotPersistenceTests(TestCase):
    def test_constraint_failure_is_saved_and_retry_preserves_both_attempts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "G5-E.json"
            identity = dict(scenario="high", seed=42, method="G5-E", protocol_sha256="protocol")
            failed = dict(protocol_sha256="protocol", metrics=identity, audit={"passed": False, "details": ["bad power"]})
            with self.assertRaisesRegex(RuntimeError, "bad power"):
                _checkpoint(path, identity, lambda: failed, retry_failed=False)
            self.assertFalse(path.exists())
            failed_record = path.parent / "attempts/G5-E/001.json"
            self.assertEqual(read_json(failed_record)["payload"], failed)
            calculate = Mock(return_value={**failed, "audit": {"passed": True, "details": []}})
            with self.assertRaisesRegex(RuntimeError, "retry-failed"):
                _checkpoint(path, identity, calculate, retry_failed=False)
            calculate.assert_not_called()
            self.assertEqual(_checkpoint(path, identity, calculate, retry_failed=True), calculate.return_value)
            self.assertEqual(read_json(failed_record)["status"], "failed")

    def test_snapshot_includes_phase12a_and_excludes_only_new_scope(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            earlier = root / "outputs/results/ml_experiments/phase12a/artifact_integrity.json"
            current = root / "outputs/results/ml_experiments/phase12b/artifact_integrity.json"
            write_json(earlier, {"before": "old"})
            snapshot = pilot_snapshot(root)
            write_json(current, {"before": "new"})
            self.assertEqual(snapshot, pilot_snapshot(root))
            write_json(earlier, {"before": "changed"})
            self.assertNotEqual(snapshot, pilot_snapshot(root))

    def test_reservation_audit_distinguishes_seed_from_ordinary_numeric_values(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "outputs/results/metadata.json", {"runs": [{"seed": 42, "power": 2000}, {"seed": 2001}]})
            output = root / "outputs/results/runs.csv"
            output.write_text("seed,power\n2002,2010\n", encoding="utf-8")
            result = audit_reserved_seeds(root, dict(first_reserved_seed=2000, last_reserved_seed=2019))
            self.assertEqual(result["scanned"], {"json": 1, "csv": 1})
            self.assertEqual({tuple(row["seeds"]) for row in result["matches"]}, {(2001,), (2002,)})
