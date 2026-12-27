"""Check policy priorities, power math and the matched experiment contract."""

import contextlib
import io
import json
import unittest
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from scripts.run_baselines import CALIBRATION, run_experiments, validate_experiment
from src.baselines import (
    BASELINES, B1, RUN_METRICS, baseline_metrics, compare_phase3_metrics, paired_comparisons,
    run_baseline_suite, summarize_runs,
)
from src.entities import ChargingPoint, StationConfig, VehicleRequest, VehicleState, VehicleStatus
from src.metrics import compute_metrics
from src.policies import (
    deadline_aware_power_allocation, earliest_deadline_first, least_slack_time_first,
    minimum_charging_minutes, required_average_power_kw,
)
from src.scenario_generator import Scenario, generate_informed_scenario
from src.simulation import StationSnapshot, simulate


START = datetime(2025, 1, 1)
CONFIG = StationConfig()


def at(minutes: int) -> datetime:
    return START + timedelta(minutes=minutes)


def vehicle(vehicle_id, *, arrival=0, deadline=60, energy=4, power=11, status=VehicleStatus.WAITING):
    return VehicleState(VehicleRequest(vehicle_id, at(arrival), energy, at(deadline), power), current_status=status)


def snapshot(*, waiting=(), connected=(), points=2, now=0, capacity=50, point_power=11, efficiency=1):
    chargers = tuple(ChargingPoint(f"CP-{i + 1:02}", point_power,
                                   connected[i].vehicle_id if i < len(connected) else None)
                     for i in range(points))
    return StationSnapshot(at(now), capacity, 15, efficiency, chargers, waiting, connected, 0)


class QueuePolicyTests(unittest.TestCase):
    def test_edf_orders_deadlines_with_deterministic_arrival_and_id_ties(self):
        waiting = (vehicle("z", deadline=30), vehicle("earlier", arrival=-15, deadline=30),
                   vehicle("a", deadline=30), vehicle("urgent", deadline=15), vehicle("later", deadline=60))
        state = snapshot(waiting=waiting, points=3)
        expected = ["urgent", "earlier", "a"]
        self.assertEqual(earliest_deadline_first(state), expected)
        self.assertEqual(earliest_deadline_first(replace(state, waiting_vehicles=tuple(reversed(waiting)))), expected)

    def test_lowest_slack_can_have_a_later_deadline_and_ties_are_deterministic(self):
        waiting = (vehicle("z", deadline=90, energy=5, power=5), vehicle("a", deadline=90, energy=5, power=5),
                   vehicle("early-arrival", arrival=-15, deadline=90, energy=5, power=5),
                   vehicle("early-deadline", deadline=45, energy=1, power=6))
        state = snapshot(waiting=waiting, points=3)
        self.assertEqual(least_slack_time_first(state), ["early-arrival", "a", "z"])
        self.assertEqual(least_slack_time_first(replace(state, waiting_vehicles=tuple(reversed(waiting)))),
                         ["early-arrival", "a", "z"])
        self.assertEqual(earliest_deadline_first(state)[0], "early-deadline")

    def test_minimum_time_respects_remaining_energy_limits_and_efficiency(self):
        waiting = vehicle("test", energy=7, power=7)
        waiting.delivered_energy_kwh = 2
        self.assertEqual(minimum_charging_minutes(waiting, 6, 5, 0.8), 75)
        self.assertEqual(minimum_charging_minutes(waiting, 4, 10, 0.75), 100)
        self.assertAlmostEqual(minimum_charging_minutes(waiting, 11, 50, 1), 300 / 7)
        self.assertTrue(minimum_charging_minutes(waiting, 11, 0, 1) == float("inf"))

    def test_negative_slack_is_prioritized_without_preemption(self):
        infeasible = vehicle("negative", deadline=60, energy=8, power=4)
        feasible = vehicle("positive", deadline=45, energy=1, power=4)
        connected = vehicle("already-connected", status=VehicleStatus.CHARGING)
        state = snapshot(waiting=(feasible, infeasible), connected=(connected,), points=2, now=15)
        self.assertEqual(least_slack_time_first(state), ["negative"])
        full = replace(state, charging_points=state.charging_points[:1])
        self.assertEqual(least_slack_time_first(full), [])
        self.assertEqual(earliest_deadline_first(full), [])


class PowerPolicyTests(unittest.TestCase):
    def test_required_average_power_uses_time_left_energy_left_and_efficiency(self):
        connected = vehicle("a", energy=5, deadline=60, status=VehicleStatus.CHARGING)
        connected.delivered_energy_kwh = 2
        self.assertAlmostEqual(required_average_power_kw(connected, at(30), 0.75), 8)
        self.assertEqual(required_average_power_kw(connected, at(60), 0.75), 0)

    def test_spare_budget_is_shared_after_deadline_needs(self):
        connected = (vehicle("a", energy=2, deadline=30, status=VehicleStatus.CHARGING),
                     vehicle("b", energy=4, deadline=60, status=VehicleStatus.CHARGING))
        state = snapshot(connected=connected, capacity=12)
        self.assertEqual(deadline_aware_power_allocation(state), {"a": 6, "b": 6})

    def test_redistribution_respects_remaining_energy_cap(self):
        connected = (vehicle("small", energy=1, status=VehicleStatus.CHARGING),
                     vehicle("large", energy=5, status=VehicleStatus.CHARGING))
        state = snapshot(connected=connected, capacity=14)
        self.assertEqual(deadline_aware_power_allocation(state), {"small": 4, "large": 10})

    def test_proportional_scaling_when_requested_power_exceeds_capacity(self):
        connected = (vehicle("a", energy=2, deadline=15, status=VehicleStatus.CHARGING),
                     vehicle("b", energy=4, deadline=30, power=4, status=VehicleStatus.CHARGING))
        state = snapshot(connected=connected, capacity=9)
        self.assertEqual(deadline_aware_power_allocation(state), {"a": 6, "b": 3})

    def test_cap_by_vehicle_and_charger_and_never_redistribute_to_expired_vehicles(self):
        connected = (vehicle("slow", energy=10, power=3, status=VehicleStatus.CHARGING),
                     vehicle("fast", energy=10, power=11, status=VehicleStatus.CHARGING),
                     vehicle("expired", deadline=15, status=VehicleStatus.CHARGING),
                     vehicle("done", status=VehicleStatus.COMPLETED))
        connected[-1].delivered_energy_kwh = connected[-1].request.requested_energy_kwh
        state = snapshot(connected=connected, points=4, now=15, capacity=50, point_power=5)
        self.assertEqual(deadline_aware_power_allocation(state), {"slow": 3, "fast": 5, "expired": 0, "done": 0})
        self.assertEqual(deadline_aware_power_allocation(replace(state, station_power_capacity_kw=0)),
                         {"slow": 0, "fast": 0, "expired": 0, "done": 0})
        self.assertEqual(deadline_aware_power_allocation(snapshot()), {})

    def test_deadline_power_uses_only_visible_requests_and_respects_departure(self):
        observed = []

        def inspect(state):
            observed.append((state.current_time, [item.vehicle_id for item in state.connected_vehicles]))
            self.assertFalse(hasattr(state, "requests"))
            return deadline_aware_power_allocation(state)

        requests = [vehicle("a", deadline=15, energy=20).request, vehicle("later", arrival=30).request]
        result = simulate(requests, CONFIG, start_time=START, queue_policy=earliest_deadline_first, power_policy=inspect)
        self.assertEqual(observed[:3], [(START, ["a"]), (at(15), []), (at(30), ["later"])])
        self.assertEqual([row.interval_start for row in result.allocations if row.vehicle_id == "a"], [START])
        self.assertEqual(compute_metrics(result)["constraint_violations"], 0)


class ExperimentTests(unittest.TestCase):
    def test_suite_reuses_requests_and_window_with_independent_states(self):
        requests = tuple(vehicle(str(i), deadline=45, energy=4).request for i in range(4))
        scenario = Scenario("low", START, at(60), requests, 100)
        config = replace(CONFIG, charging_points=2)
        with patch("src.baselines.simulate", wraps=simulate) as wrapped:
            outcomes = list(run_baseline_suite(scenario, config))
        self.assertEqual([row["baseline_id"] for row, _ in outcomes], [baseline.baseline_id for baseline in BASELINES])
        self.assertEqual(len(wrapped.call_args_list), 6)
        for call in wrapped.call_args_list:
            self.assertIs(call.args[0], requests)
            self.assertIs(call.args[1], config)
            self.assertEqual((call.kwargs["start_time"], call.kwargs["end_time"]), (START, at(60)))
        state_a, state_b = outcomes[0][1].vehicles[0], outcomes[1][1].vehicles[0]
        delivered = state_b.delivered_energy_kwh
        state_a.delivered_energy_kwh = 0
        self.assertIsNot(state_a, state_b)
        self.assertEqual(state_b.delivered_energy_kwh, delivered)
        self.assertEqual(requests[0].requested_energy_kwh, 4)

    def test_experiment_generates_one_case_per_scenario_and_seed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            settings = root / "config/station_config.json"
            settings.parent.mkdir()
            settings.write_text(json.dumps(asdict(replace(CONFIG, low_daily_arrivals=2, normal_daily_arrivals=3))), encoding="utf-8")
            training = root / CALIBRATION
            training.parent.mkdir(parents=True)
            training.write_text("source_row_id,session_start,split,delivered_energy_kwh,elapsed_duration_minutes\n"
                                "1,2021-10-01 09:00:00,train,10,60\n", encoding="utf-8")
            with (patch("scripts.run_baselines.generate_informed_scenario", wraps=generate_informed_scenario) as generator,
                  patch("scripts.run_baselines.write_pilot_figures"), contextlib.redirect_stdout(io.StringIO())):
                runs = run_experiments(root, ["low", "normal"], range(100, 102))
            self.assertEqual(generator.call_count, 4)
            self.assertEqual(len(runs), 24)
            self.assertTrue(runs.groupby(["scenario", "seed"])["end_time"].nunique().eq(1).all())
            requests = pd.read_csv(root / "outputs/results/baselines/pilot_scenario_requests.csv")
            self.assertEqual(len(requests), 10)
            self.assertFalse(requests.duplicated(["scenario", "seed", "vehicle_id"]).any())

    def test_b1_matches_phase3_simulation_defaults(self):
        requests = (vehicle("a", energy=5).request, vehicle("b", energy=12).request)
        scenario = Scenario("normal", START, at(60), requests, 42)
        phase3 = simulate(requests, CONFIG, start_time=START, end_time=at(60))
        row, phase4 = next(run_baseline_suite(scenario, CONFIG))
        self.assertEqual(row["baseline_id"], B1)
        self.assertEqual(phase4, phase3)
        checks = compare_phase3_metrics(row, compute_metrics(phase3))
        self.assertTrue(all(check["passed"] and check["difference"] == 0 for check in checks))

    def test_statistics_and_pairing_use_matching_seed_and_scenario(self):
        def record(name, seed, baseline, wait):
            return {**dict.fromkeys(RUN_METRICS, 0), "scenario": name, "seed": seed,
                    "baseline_id": baseline, "average_wait_all_minutes": wait}

        challenger = BASELINES[1].baseline_id
        runs = pd.DataFrame([record("low", 101, challenger, 17), record("high", 100, B1, 30),
                             record("low", 100, B1, 0), record("low", 100, challenger, 8),
                             record("low", 101, B1, 20), record("high", 100, challenger, 26)])
        differences = paired_comparisons(runs).set_index(["scenario", "seed"])
        self.assertEqual(differences["delta_average_wait_all_minutes"].to_dict(), {
            ("low", 101): -3, ("low", 100): 8, ("high", 100): -4,
        })
        self.assertTrue(differences["delta_unmet_energy_proportion"].eq(0).all())
        summary = summarize_runs(runs).set_index(["scenario", "baseline_id", "metric"])
        stats = summary.loc[("low", B1, "average_wait_all_minutes")]
        self.assertEqual((stats["mean"], stats["median"], stats["minimum"], stats["maximum"]), (10, 10, 0, 20))
        self.assertAlmostEqual(stats["std"], 2 ** 0.5 * 10)
        with self.assertRaisesRegex(ValueError, "same scenario and seed"):
            paired_comparisons(runs.drop(index=4))

    def test_wait_and_energy_metrics_include_unadmitted_vehicles(self):
        requests = (vehicle("a", deadline=30, energy=2, power=4).request,
                    vehicle("b", deadline=15, energy=1).request)
        result = simulate(requests, replace(CONFIG, charging_points=1), start_time=START)
        metrics = baseline_metrics(result)
        self.assertEqual(metrics["left_without_admission"], 1)
        self.assertEqual(metrics["average_wait_all_minutes"], 7.5)
        self.assertEqual(metrics["p95_wait_all_minutes"], 14.25)
        self.assertAlmostEqual(metrics["unmet_energy_proportion"], 1 / 3)
        empty = baseline_metrics(simulate([], CONFIG, start_time=START))
        self.assertEqual(empty["p95_wait_all_minutes"], 0)
        self.assertEqual(empty["unmet_energy_proportion"], 0)

    def test_reserved_final_seeds_cannot_run_in_phase4(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            validate_experiment(["low"], range(999, 1002))


if __name__ == "__main__":
    unittest.main()
