"""Check matched experiments, realised cost and the saved baseline regression."""

import csv
from datetime import timedelta
from pathlib import Path
from unittest import TestCase, skipUnless

import pandas as pd

from src.entities import StationConfig
from src.fitness import ObjectiveConfig
from src.genetic_algorithm import GAConfig
from src.integration_experiments import BASELINE_BY_ID, OUTCOMES, paired_outcomes, realised_metrics, run_experiments, run_realised_day
from src.rolling_optimizer import GA_METHODS, RANDOM_METHOD, RollingConfig, stream_seed
from src.scenario_generator import DEMAND_LEVELS, generate_informed_scenario, load_training_calibration
from src.simulation import simulate
from test_rolling_controller import BUDGET, START, controller, request, run


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "data/processed/simulation_calibration_train.csv"
BASELINE_REFERENCE = ROOT / "outputs/results/baselines/seed42_run_metrics.csv"
PHASE3_REFERENCE = ROOT / "outputs/results/baselines/seed42_regression.csv"


class IntegrationTest(TestCase):
    def test_realised_metrics_include_customers_who_never_connected(self):
        inputs = (request("A", end=15, energy=1), request("B", end=15, energy=2))
        result = simulate(inputs, StationConfig(charging_points=1, station_power_capacity_kw=4),
                          start_time=START, end_time=START + timedelta(minutes=15))
        numbers = realised_metrics(result, ObjectiveConfig())
        self.assertEqual(numbers["total_delivered_energy_kwh"], 1)
        self.assertEqual(numbers["total_unmet_energy_kwh"], 2)
        self.assertEqual(numbers["fully_satisfied_percentage"], 50)
        self.assertEqual(numbers["left_without_admission"], 1)
        self.assertEqual(numbers["unsatisfied_vehicles"], 1)
        self.assertEqual(numbers["average_wait_all_minutes"], 7.5)
        self.assertEqual(numbers["median_wait_all_minutes"], 7.5)
        self.assertAlmostEqual(numbers["p95_wait_all_minutes"], 14.25)
        self.assertAlmostEqual(numbers["realized_service_cost"], 0.25 * 7.5 / 120 + 0.15 * 14.25 / 120
                               + 0.40 * 2 / 3 + 0.20 * 0.5)
        self.assertEqual(numbers["constraint_violations"], 0)

    def test_full_outcomes_reproduce_with_same_seed(self):
        station = StationConfig(charging_points=2, station_power_capacity_kw=6)
        requests = (request("A"), request("B"), request("C", arrival=15, end=60, energy=3))
        first = controller(station, GA_METHODS[5])
        second = controller(station, GA_METHODS[5])
        a, b = run(first, requests), run(second, requests)
        self.assertEqual(a, b)
        self.assertEqual(realised_metrics(a, ObjectiveConfig()), realised_metrics(b, ObjectiveConfig()))
        self.assertEqual([row["bank_id"] for row in first.decisions], [row["bank_id"] for row in second.decisions])

    def test_random_search_matches_unique_budget_on_its_context(self):
        station = StationConfig(charging_points=1, station_power_capacity_kw=4)
        comparator = controller(station, RANDOM_METHOD)
        run(comparator, (request("A"), request("B")))
        decision = comparator.decisions[0]
        self.assertGreater(decision["unique_evaluations"], 0)
        self.assertEqual(decision["unique_evaluations"], decision["shadow_evaluations"])
        self.assertEqual(decision["scenario_rollouts"], decision["shadow_rollouts"])
        self.assertEqual(decision["scenario_rollouts"], decision["unique_evaluations"] * BUDGET.scenario_count)
        self.assertNotEqual(decision["random_search_seed"], decision["evolution_seed"])

    def test_risk_profiles_hold_ga_settings_fixed(self):
        base = GAConfig()
        neutral, risk_aware = GA_METHODS[-2:]
        self.assertEqual(neutral.forecast_mode, risk_aware.forecast_mode)
        self.assertFalse(neutral.risk_aware)
        self.assertTrue(risk_aware.risk_aware)
        objective = BUDGET.apply(base, risk=0).objective
        self.assertEqual(objective.tail_fraction, 0.10)
        self.assertEqual(BUDGET.apply(base, risk=0.25).objective.risk_weight, 0.25)

    def test_paired_deltas_use_matching_case_and_original_units(self):
        scenarios = [("low", 42, "B1_FCFS", 1), ("low", 42, "G5_GA", 2),
                     ("low", 43, "B1_FCFS", 4), ("low", 43, "G5_GA", 3), ("stress", 42, "G5_GA", 5)]
        metrics = ("realized_service_cost", "fully_satisfied_percentage", "average_wait_all_minutes",
                   "p95_wait_all_minutes", "total_unmet_energy_kwh", "left_without_admission")
        frame = pd.DataFrame([dict(scenario=level, seed=seed, method=method, **dict.fromkeys(metrics, value))
                              for level, seed, method, value in scenarios])
        paired = paired_outcomes(frame)
        self.assertEqual(paired["scenario"].tolist(), ["low", "low"])
        self.assertEqual(paired["delta_realized_service_cost"].tolist(), [1, -1])

    def test_reserved_seeds_are_rejected_before_inputs_are_opened(self):
        config = RollingConfig(120, 0.25, {"quick": BUDGET})
        for seed in (1000, 1019):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(ValueError, "outside 1000"):
                    run_experiments(Path("missing-inputs"), (), (), seed, config, BUDGET, Path("integration"))
                with self.assertRaisesRegex(ValueError, "outside 1000"):
                    stream_seed("forecast", seed, START, 60)

    @skipUnless(all(path.exists() for path in (CALIBRATION, BASELINE_REFERENCE, PHASE3_REFERENCE)),
                "Generated Phase 3 and Phase 4 reference files are required.")
    def test_existing_seed42_baselines_reproduce_phase3_and_phase4(self):
        station = StationConfig.from_json(ROOT / "config/station_config.json")
        calibration = load_training_calibration(CALIBRATION)
        with BASELINE_REFERENCE.open(encoding="utf-8", newline="") as file:
            saved = {(row["scenario"], row["baseline_id"]): row for row in csv.DictReader(file)}
        with PHASE3_REFERENCE.open(encoding="utf-8", newline="") as file:
            phase3 = list(csv.DictReader(file))
        for level in DEMAND_LEVELS:
            scenario = generate_informed_scenario(level, station, calibration, seed=42)
            for name, baseline in BASELINE_BY_ID.items():
                with self.subTest(level=level, method=name):
                    result = run_realised_day(scenario, station, baseline.queue_policy, baseline.power_policy)
                    self.assertCountEqual([vehicle.request for vehicle in result.vehicles], scenario.requests)
                    self.assertEqual((result.start_time, result.end_time), (scenario.start_time, scenario.end_time))
                    numbers = realised_metrics(result, ObjectiveConfig())
                    for metric in OUTCOMES:
                        if metric in saved[level, name]:
                            self.assertAlmostEqual(numbers[metric], float(saved[level, name][metric]), places=9)
                    for row in phase3:
                        if row["scenario"] == level and row["baseline_id"] == name and row["metric"] in numbers:
                            self.assertAlmostEqual(numbers[row["metric"]], float(row["phase3_value"]), places=9)
