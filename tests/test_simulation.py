"""Hand-calculated charging examples and simulation boundary tests."""

import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from src.entities import StationConfig, VehicleRequest, VehicleStatus
from src.metrics import audit_constraints, compute_metrics, vehicle_results
from src.policies import capped_equal_share, first_come_first_served
from src.scenario_generator import CalibrationSession, generate_informed_scenario, load_training_calibration, make_demo
from src.simulation import PolicyDecisionError, simulate


START = datetime(2025, 1, 1)
DEFAULT = StationConfig()


def at(minutes: int) -> datetime:
    return START + timedelta(minutes=minutes)


def request(vehicle_id: str, *, arrival=0, energy=3, deadline=60, power=7) -> VehicleRequest:
    return VehicleRequest(vehicle_id, at(arrival), energy, at(deadline), power)


def run(vehicles, config=DEFAULT, **kwargs):
    return simulate(vehicles, config, start_time=START, **kwargs)


class ValidationTests(unittest.TestCase):
    def test_invalid_settings_are_reported(self):
        examples = {
            "charging_points": 0, "station_power_capacity_kw": float("nan"), "max_charging_point_power_kw": 0,
            "interval_minutes": 17, "normal_daily_arrivals": -1, "low_daily_arrivals": -1,
            "high_daily_arrivals": -1, "stress_daily_arrivals": -1, "random_seed": True,
            "charging_efficiency": 1.01, "vehicle_power_options_kw": [0, 7],
            "departure_buffer_minutes": -1, "release_on_completion": "true",
        }
        for field, value in examples.items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                replace(DEFAULT, **{field: value})

    def test_invalid_request_and_duplicate_id(self):
        invalid = ({"energy": 0}, {"power": -1}, {"deadline": 0}, {"arrival": 30, "deadline": 15})
        for arguments in invalid:
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                request("invalid", **arguments)
        with self.assertRaisesRegex(ValueError, "Duplicate vehicle ID: same"):
            run([request("same"), request("same", arrival=15)])

    def test_rejects_off_grid_requests_and_observation_bounds(self):
        for arguments in ({"arrival": 1}, {"deadline": 16}):
            with self.subTest(arguments=arguments), self.assertRaisesRegex(ValueError, "15-minute simulation grid"):
                run([request("off-grid", **arguments)])
        with self.assertRaisesRegex(ValueError, "end_time.*grid"):
            run([], end_time=at(1))

    def test_horizon_cannot_drop_pending_or_connected_vehicles(self):
        with self.assertRaisesRegex(ValueError, "unresolved requests.*future"):
            run([request("future", arrival=30)], end_time=at(15))
        with self.assertRaisesRegex(ValueError, "unresolved requests.*charging"):
            run([request("charging", energy=10)], end_time=at(15))
        self.assertEqual(run([request("done", energy=1)], end_time=at(15)).vehicles[0].completion_time, at(15))

    def test_invalid_queue_decisions_fail_before_admission(self):
        config = replace(DEFAULT, charging_points=1)
        vehicles = [request("a"), request("b")]
        for decision, message in ((["a", "a"], "duplicate"), (["ghost"], "waiting vehicles"),
                                  (["a", "b"], "free points"), (None, "sequence")):
            with self.subTest(decision=decision), self.assertRaisesRegex(PolicyDecisionError, message):
                run(vehicles, config, queue_policy=lambda _: decision)

    def test_invalid_power_decisions_fail_before_energy_is_delivered(self):
        vehicles = [request("a", energy=20, power=11), request("b", energy=20, power=11)]
        config = replace(DEFAULT, charging_points=2, station_power_capacity_kw=12)
        proposals = (({"unknown": 1}, "not connected"), ({"a": -1}, "invalid power"),
                     ({"a": float("inf")}, "invalid power"), ({"a": 12}, "invalid power"),
                     ({"a": 8, "b": 8}, "above the station limit"))
        for proposal, message in proposals:
            with self.subTest(proposal=proposal), self.assertRaisesRegex(PolicyDecisionError, message):
                run(vehicles, config, power_policy=lambda _: proposal)
        with self.assertRaisesRegex(PolicyDecisionError, "not connected"):
            run(vehicles, replace(config, charging_points=1), power_policy=lambda _: {"b": 1})
        with self.assertRaisesRegex(PolicyDecisionError, "invalid power"):
            run([request("a", energy=0.5)], power_policy=lambda _: {"a": 3})


class ChargingTests(unittest.TestCase):
    def test_empty_station_draws_no_power(self):
        result = run([], end_time=at(30))
        self.assertEqual(len(result.intervals), 2)
        self.assertEqual(len(result.allocations), 0)
        self.assertEqual(len(result.events), 0)
        self.assertTrue(all(row.allocated_power_kw == 0 and row.connected_vehicle_count == 0 for row in result.intervals))
        self.assertEqual(compute_metrics(result)["charging_point_utilization_percentage"], 0)
        self.assertEqual(compute_metrics(run([]))["average_charging_power_kw"], 0)

    def test_no_vehicle_can_charge_before_arrival(self):
        result = run([request("late", arrival=30)])
        self.assertEqual([row.allocated_power_kw for row in result.intervals[:2]], [0, 0])
        self.assertEqual(result.allocations[0].interval_start, at(30))
        self.assertEqual(result.vehicles[0].connection_time, at(30))

    def test_single_vehicle_final_interval_is_capped_by_remaining_energy(self):
        result = run([request("solo", energy=3, power=7)])
        self.assertEqual([row.allocated_power_kw for row in result.allocations], [7, 5])
        self.assertEqual([row.delivered_energy_kwh for row in result.allocations], [1.75, 1.25])
        self.assertEqual(result.vehicles[0].delivered_energy_kwh, 3)
        self.assertEqual(result.vehicles[0].remaining_energy_kwh, 0)
        self.assertEqual(result.vehicles[0].completion_time, at(30))
        self.assertEqual(result.vehicles[0].departure_time, at(30))
        self.assertEqual(audit_constraints(result), [])

    def test_vehicle_and_charger_power_limits_and_efficiency(self):
        config = replace(DEFAULT, charging_points=2, max_charging_point_power_kw=5, charging_efficiency=0.8)
        result = run([request("slow", power=3), request("fast", power=11)], config)
        by_id = {row.vehicle_id: row for row in result.allocations if row.interval_start == START}
        self.assertEqual(by_id["slow"].allocated_power_kw, 3)
        self.assertEqual(by_id["fast"].allocated_power_kw, 5)
        self.assertAlmostEqual(by_id["slow"].delivered_energy_kwh, 0.6)
        self.assertAlmostEqual(by_id["fast"].delivered_energy_kwh, 1)
        self.assertEqual(audit_constraints(result), [])

    def test_capacity_limits_and_excess_arrivals(self):
        vehicles = [request(f"{index:02}", energy=20, power=11) for index in reversed(range(10))]
        result = run(vehicles)
        first = result.intervals[0]
        self.assertEqual(first.allocated_power_kw, 50)
        self.assertEqual(first.connected_vehicle_count, 8)
        self.assertEqual(first.waiting_vehicle_count, 2)
        self.assertEqual([row.vehicle_id for row in result.allocations[:8]], [f"{index:02}" for index in range(8)])
        self.assertTrue(all(row.allocated_power_kw == 6.25 for row in result.allocations[:8]))
        self.assertTrue(all(row.connected_vehicle_count <= 8 and row.allocated_power_kw <= 50 for row in result.intervals))
        self.assertEqual(audit_constraints(result), [])

    def test_equal_share_redistributes_power_after_rate_and_energy_caps(self):
        config = replace(DEFAULT, charging_points=3, station_power_capacity_kw=12)
        vehicles = [request("low-energy", energy=0.25), request("low-rate", power=2), request("fast", power=11)]
        result = run(vehicles, config)
        first = {row.vehicle_id: row.allocated_power_kw for row in result.allocations if row.interval_start == START}
        self.assertEqual(first, {"low-energy": 1, "low-rate": 2, "fast": 9})
        self.assertEqual(result.intervals[0].delivered_energy_kwh, 3)

    def test_fcfs_breaks_ties_and_never_preempts_connected_vehicle(self):
        config = replace(DEFAULT, charging_points=1)
        vehicles = [request("z", energy=1), request("b", arrival=15, energy=1), request("a", energy=3)]
        result = run(vehicles, config)
        order = [(event.vehicle_id, event.timestamp) for event in result.events if event.event == "admitted"]
        self.assertEqual(order, [("a", START), ("z", at(30)), ("b", at(45))])
        self.assertEqual(result.intervals[1].waiting_vehicle_count, 2)
        self.assertEqual(result.allocations[1].vehicle_id, "a")

    def test_completion_at_deadline_has_priority_and_releases_charger(self):
        config = replace(DEFAULT, charging_points=1)
        vehicles = [request("first", energy=1, deadline=15, power=4), request("second", arrival=15, energy=1)]
        result = run(vehicles, config)
        self.assertEqual(result.vehicles[0].current_status, VehicleStatus.COMPLETED)
        self.assertEqual(result.vehicles[0].completion_time, at(15))
        events = [event.event for event in result.events if event.timestamp == at(15)]
        self.assertEqual(events, ["completed", "departed_completed", "charger_released", "arrived", "admitted"])
        self.assertEqual(result.vehicles[1].connection_time, at(15))

    def test_completed_vehicle_can_hold_point_at_zero_power_until_deadline(self):
        config = replace(DEFAULT, charging_points=1, release_on_completion=False)
        result = run([request("a", energy=1, deadline=30), request("b", energy=1)], config)
        first, second = result.vehicles
        self.assertEqual(first.completion_time, at(15))
        self.assertEqual(first.departure_time, at(30))
        self.assertEqual(second.connection_time, at(30))
        self.assertEqual(result.allocations[1].allocated_power_kw, 0)
        self.assertEqual(result.intervals[1].connected_vehicle_count, 1)

    def test_deadline_and_unserved_vehicles_enter_wait_and_energy_metrics(self):
        config = replace(DEFAULT, charging_points=1)
        result = run([request("a", energy=10, deadline=30, power=4), request("b", energy=1, deadline=15)], config)
        a, b = result.vehicles
        self.assertEqual(a.current_status, VehicleStatus.DEPARTED_INCOMPLETE)
        self.assertEqual(a.departure_time, at(30))
        self.assertEqual(b.current_status, VehicleStatus.LEFT_QUEUE)
        self.assertIsNone(b.connection_time)
        self.assertEqual(b.departure_time, at(15))
        self.assertEqual([row.vehicle_id for row in result.allocations], ["a", "a"])
        metrics = compute_metrics(result)
        expected = {"arrivals": 2, "admitted_vehicles": 1, "left_without_admission": 1,
                    "incomplete_charging_departures": 1, "average_wait_all_minutes": 7.5,
                    "average_wait_admitted_minutes": 0, "maximum_wait_minutes": 15,
                    "total_requested_energy_kwh": 11, "total_delivered_energy_kwh": 2,
                    "total_unmet_energy_kwh": 9, "individually_infeasible_requests": 1,
                    "charging_point_utilization_percentage": 100, "constraint_violations": 0}
        for key, value in expected.items():
            with self.subTest(metric=key):
                self.assertEqual(metrics[key], value)

    def test_snapshot_hides_future_requests_and_detaches_nested_state(self):
        observations = []
        power_observations = []

        def queue(snapshot):
            observations.append((snapshot.current_time, tuple(v.vehicle_id for v in snapshot.waiting_vehicles)))
            self.assertFalse(hasattr(snapshot, "requests"))
            self.assertFalse(hasattr(snapshot, "config"))
            chosen = first_come_first_served(snapshot)
            if snapshot.waiting_vehicles:
                snapshot.charging_points[0].connected_vehicle_id = "ghost"
                snapshot.waiting_vehicles[0].delivered_energy_kwh = 100
            return chosen

        def power(snapshot):
            power_observations.append((snapshot.current_time, tuple(v.vehicle_id for v in snapshot.connected_vehicles)))
            self.assertFalse(hasattr(snapshot, "requests"))
            return capped_equal_share(snapshot)

        result = run([request("a", energy=1), request("future", arrival=30, energy=1)],
                     queue_policy=queue, power_policy=power)
        self.assertEqual(observations[:3], [(START, ("a",)), (at(15), ()), (at(30), ("future",))])
        self.assertEqual(power_observations[:3], observations[:3])
        self.assertEqual([vehicle.delivered_energy_kwh for vehicle in result.vehicles], [1, 1])

    def test_energy_accounting_and_audit_detect_corrupt_record(self):
        result = run([request("a", energy=2.35), request("b", energy=4.1)])
        metrics = compute_metrics(result)
        self.assertAlmostEqual(metrics["total_delivered_energy_kwh"], sum(row.delivered_energy_kwh for row in result.intervals))
        self.assertAlmostEqual(metrics["total_requested_energy_kwh"], metrics["total_delivered_energy_kwh"] + metrics["total_unmet_energy_kwh"])
        bad = replace(result.allocations[0], delivered_energy_kwh=50)
        corrupt = replace(result, allocations=(bad, *result.allocations[1:]))
        self.assertTrue(audit_constraints(corrupt))


class ScenarioTests(unittest.TestCase):
    def test_seed_reproducibility_paired_observations_and_rounding(self):
        calibration = (CalibrationSession(1, at(0).replace(hour=23, minute=59, second=59), 10, 60),
                       CalibrationSession(2, at(29), 35, 80))
        observations = {row.source_row_id: row for row in calibration}
        normal = generate_informed_scenario("normal", DEFAULT, calibration, seed=42)
        self.assertEqual(normal, generate_informed_scenario("normal", DEFAULT, calibration, seed=42))
        self.assertNotEqual(normal.requests, generate_informed_scenario("normal", DEFAULT, calibration, seed=43).requests)
        self.assertEqual(len({request.vehicle_id for request in normal.requests}), 25)
        for vehicle, source_id in zip(normal.requests, normal.calibration_source_rows, strict=True):
            row = observations[source_id]
            self.assertEqual(vehicle.requested_energy_kwh, row.delivered_energy_kwh)
            self.assertEqual(vehicle.arrival_time.minute, 45 if source_id == 1 else 15)
            window_minutes = (vehicle.departure_deadline - vehicle.arrival_time).total_seconds() / 60
            minimum = 60 * vehicle.requested_energy_kwh / DEFAULT.maximum_feasible_power_kw(vehicle.max_charging_power_kw)
            required = max(row.elapsed_duration_minutes, minimum) + DEFAULT.departure_buffer_minutes
            self.assertGreaterEqual(window_minutes, required)
            self.assertLess(window_minutes - required, DEFAULT.interval_minutes)
        completed = run(normal.requests, end_time=normal.end_time)
        self.assertFalse(any(row.individually_infeasible for row in vehicle_results(completed)))

    def test_configured_demand_levels_and_repeat_runs_do_not_mutate_requests(self):
        source = (CalibrationSession(1, at(0), 8, 50),)
        for level, expected in {"low": 15, "normal": 25, "high": 40, "stress": 60}.items():
            with self.subTest(level=level):
                self.assertEqual(len(generate_informed_scenario(level, DEFAULT, source).requests), expected)
        demo = make_demo(DEFAULT)
        original = tuple(replace(request) for request in demo.requests)
        first = run(demo.requests, end_time=demo.end_time)
        self.assertEqual(first, run(demo.requests, end_time=demo.end_time))
        self.assertEqual(demo.requests, original)
        self.assertEqual(compute_metrics(first)["individually_infeasible_requests"], 1)

    def test_calibration_rejects_validation_rows(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.csv"
            path.write_text("source_row_id,session_start,split,delivered_energy_kwh,elapsed_duration_minutes\n"
                            "1,2021-10-01 09:00:00,validation,10,60\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "outside the training split"):
                load_training_calibration(path)


if __name__ == "__main__":
    unittest.main()
