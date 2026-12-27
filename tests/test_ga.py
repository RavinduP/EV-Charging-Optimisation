"""Real-valued policy, objective and fixed-bank DEAP regression tests."""

import random
import unittest
from dataclasses import replace
from datetime import datetime, timedelta

from src.entities import ChargingPoint, StationConfig, VehicleRequest, VehicleState, VehicleStatus
from src.fitness import ObjectiveConfig, aggregate_costs, evaluate_policies
from src.ga_policies import decode_policies, repair_chromosome, validate_chromosome
from src.genetic_algorithm import GAConfig, initial_candidates, optimise, random_search
from src.rollout import RolloutCase, RolloutContext
from src.simulation import StationSnapshot, first_interval_decisions


START = datetime(2025, 1, 6, 17)


def request(name, energy, rate=7, wait=0, until=60):
    return VehicleRequest(name, START - timedelta(minutes=wait), energy, START + timedelta(minutes=until), rate)


def fixture():
    station = StationConfig(charging_points=2, station_power_capacity_kw=7, charging_efficiency=0.8)
    connected = VehicleState(request("old", 6, wait=30), 2, START - timedelta(minutes=15), "CP-01",
                             current_status=VehicleStatus.CHARGING)
    waiting = (VehicleState(request("late", 1, wait=15, until=45), current_status=VehicleStatus.WAITING),
               VehicleState(request("early", 10, rate=11, wait=45), current_status=VehicleStatus.WAITING))
    snapshot = StationSnapshot(START, 7, 15, 0.8, (ChargingPoint("CP-01", 11, "old"), ChargingPoint("CP-02", 11)),
                               waiting, (connected,), 0)
    cases = (RolloutCase("zero-new", (), START + timedelta(hours=2)),
             RolloutCase("future", (VehicleRequest("next", START + timedelta(minutes=15), 2,
                                                  START + timedelta(minutes=75), 7),), START + timedelta(hours=2)))
    return RolloutContext(snapshot, station, cases)


class PolicyTests(unittest.TestCase):
    def test_gene_validation_and_bounded_repair(self):
        self.assertEqual(repair_chromosome([-0.1, 0.1, 0.2, 0.3, 0.9, 1.5]), (0, 0.1, 0.2, 0.3, 0.9, 1))
        for genes in ([0] * 5, [2] * 6, [float("nan")] * 6, [True] * 6):
            with self.subTest(genes=genes), self.assertRaises(ValueError):
                validate_chromosome(genes)

    def test_zero_queue_ties_and_equal_share_without_preemption(self):
        context = fixture()
        admission, power = first_interval_decisions(context.snapshot, context.station, *decode_policies([0] * 6))
        self.assertEqual(admission, ("early",))
        self.assertEqual(power, {"old": 3.5, "early": 3.5})
        self.assertIsNone(context.snapshot.charging_points[1].connected_vehicle_id)
        self.assertEqual(context.snapshot.charging_points[0].connected_vehicle_id, "old")

    def test_queue_wait_and_fast_genes_change_order_deterministically(self):
        context = fixture()
        waiting = decode_policies((1, 0, 0, 1, 0, 0))[0]
        fast = decode_policies((0, 0, 1, 1, 0, 0))[0]
        self.assertEqual(waiting(context.snapshot), ["early"])
        self.assertEqual(fast(context.snapshot), ["late"])
        tied = replace(context.snapshot.waiting_vehicles[0], request=request("a", 10, wait=45))
        snapshot = replace(context.snapshot, waiting_vehicles=(context.snapshot.waiting_vehicles[1], tied))
        self.assertEqual(waiting(snapshot), ["a"])

    def test_power_caps_redistribution_remaining_energy_and_efficiency(self):
        context = fixture()
        policy = decode_policies((0, 0, 1, 0, 0, 0))
        admission, power = first_interval_decisions(context.snapshot, context.station, *policy)
        self.assertEqual(admission, ("late",))
        self.assertEqual(sum(power.values()), 7)
        limiting = VehicleState(request("small", 0.2), current_status=VehicleStatus.WAITING)
        snapshot = replace(context.snapshot, waiting_vehicles=(limiting,))
        _, power = first_interval_decisions(snapshot, context.station, *policy)
        self.assertAlmostEqual(power["small"], 1.0)
        self.assertAlmostEqual(power["old"], 6.0)
        result = replace(context, snapshot=snapshot).run(context.cases[0], *policy)
        self.assertAlmostEqual(next(row.delivered_energy_kwh for row in result.allocations if row.vehicle_id == "small"), .2)

    def test_policy_excludes_expired_vehicles(self):
        context = fixture()
        queue, power = decode_policies((1, 1, 1, 1, 1, 1))
        snapshot = replace(context.snapshot, current_time=START + timedelta(minutes=60))
        self.assertEqual(queue(snapshot), [])
        self.assertEqual(power(snapshot), {})


class FitnessTests(unittest.TestCase):
    def test_objective_known_value_and_waiting_above_normaliser(self):
        objective = ObjectiveConfig()
        self.assertAlmostEqual(objective.cost(240, 480, 0.25, 0.5), 1.3)

    def test_worst_tail_and_single_scenario(self):
        objective = ObjectiveConfig(tail_fraction=.25)
        score, average, tail = aggregate_costs([.1, .2, .3, .4], objective)
        self.assertEqual((average, tail), (.25, .4))
        self.assertAlmostEqual(score, .2875)
        self.assertEqual(aggregate_costs([.8], objective), (.8, .8, .8))
        self.assertEqual(aggregate_costs([.25, .75], replace(objective, risk_weight=0)), (.5, .5, .75))
        self.assertEqual(aggregate_costs(range(11), ObjectiveConfig())[2], 9.5)

    def test_empty_case_and_preserved_observed_wait(self):
        context = fixture()
        empty = replace(context.snapshot, connected_vehicles=(), waiting_vehicles=(),
                        charging_points=(ChargingPoint("CP-01", 11), ChargingPoint("CP-02", 11)))
        empty_context = RolloutContext(empty, context.station, (context.cases[0],))
        self.assertEqual(evaluate_policies(empty_context, *decode_policies([0] * 6), ObjectiveConfig()).fitness, 0)
        original = evaluate_policies(context, *decode_policies([0] * 6), ObjectiveConfig()).scenarios[0]
        self.assertEqual(original.requested_kwh, 17)
        self.assertEqual(original.vehicles, 3)
        self.assertGreaterEqual(original.mean_wait_minutes, (15 + 15 + 45) / 3)


class SearchTests(unittest.TestCase):
    def test_seed_reproducibility_elitism_and_no_global_random_interference(self):
        context = fixture()
        config = GAConfig(population_size=6, generations=3, random_seed=10)
        before = random.getstate()
        a, b = optimise(context, config), optimise(context, config)
        self.assertEqual(random.getstate(), before)
        self.assertEqual((a.chromosome, a.history, a.evaluations), (b.chromosome, b.history, b.evaluations))
        self.assertEqual(len(a.history), config.generations + 1)
        self.assertTrue(all(right.best_fitness <= left.best_fitness for left, right in zip(a.history, a.history[1:])))
        self.assertEqual(a.first_admissions, first_interval_decisions(context.snapshot, context.station,
                                                                     *decode_policies(a.chromosome))[0])
        self.assertEqual(a.first_power_kw, first_interval_decisions(context.snapshot, context.station,
                                                                   *decode_policies(a.chromosome))[1])

    def test_duplicate_cache_and_matched_random_search_budget(self):
        context = fixture()
        config = GAConfig(population_size=5, generations=3, crossover_probability=0, mutation_probability=0)
        ga = optimise(context, config)
        sampled = random_search(context, config, ga.unique_evaluations)
        self.assertEqual(ga.unique_evaluations, len(initial_candidates(config)))
        self.assertGreater(ga.cache_hits, 0)
        self.assertEqual(sampled.unique_evaluations, ga.unique_evaluations)
        self.assertEqual(sampled.scenario_rollouts, ga.scenario_rollouts)
        self.assertEqual(sampled.evaluations, ga.evaluations)

    def test_reserved_final_seeds_are_rejected(self):
        for seed in (1000, 1019):
            with self.assertRaisesRegex(ValueError, "development seed"):
                GAConfig(random_seed=seed)


if __name__ == "__main__":
    unittest.main()
