"""Regression checks for continuing the live station event loop from a snapshot."""

import unittest
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta

from src.entities import StationConfig, VehicleRequest, VehicleStatus
from src.metrics import audit_constraints, vehicle_results
from src.policies import capped_equal_share, earliest_deadline_first, first_come_first_served
from src.rollout import RolloutCase, RolloutContext
from src.simulation import resume_simulation, simulate


START = datetime(2025, 1, 6, 12)


def at(minute: int):
    return START + timedelta(minutes=minute)


def request(vehicle_id, arrival, energy, deadline, rate=7):
    return VehicleRequest(vehicle_id, at(arrival), energy, at(deadline), rate)


class RolloutTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_simulation_after_issue_time_events(self):
        config = StationConfig(charging_points=1, charging_efficiency=0.8)
        vehicles = (request("A", 0, 6.0, 60), request("B", 0, 2.5, 90),
                    request("C", 30, 2.0, 105), request("D", 45, 1.5, 150))
        captured = []

        def capture(snapshot):
            if snapshot.current_time == at(30):
                captured.append(snapshot)
            return earliest_deadline_first(snapshot)

        full = simulate(vehicles, config, start_time=START, queue_policy=capture)
        snapshot = captured[0]
        original = deepcopy(snapshot)
        self.assertEqual([vehicle.vehicle_id for vehicle in snapshot.waiting_vehicles], ["B", "C"])
        self.assertAlmostEqual(snapshot.connected_vehicles[0].delivered_energy_kwh, 2.8)
        resumed = resume_simulation(snapshot, (vehicles[-1],), config, queue_policy=earliest_deadline_first)
        self.assertEqual(resumed.allocations, tuple(row for row in full.allocations if row.interval_start >= at(30)))
        self.assertEqual(resumed.intervals, tuple(row for row in full.intervals if row.interval_start >= at(30)))
        self.assertEqual(resumed.events, tuple(event for event in full.events if event.timestamp > at(30)))
        self.assertEqual({row.vehicle_id: row for row in vehicle_results(resumed)},
                         {row.vehicle_id: row for row in vehicle_results(full)})
        self.assertEqual(audit_constraints(resumed), [])
        self.assertEqual(snapshot, original)

    def test_resume_retains_completed_but_occupied_charger(self):
        config = StationConfig(charging_points=1, release_on_completion=False)
        captured = []

        def capture(snapshot):
            if snapshot.current_time == at(15):
                captured.append(snapshot)
            return first_come_first_served(snapshot)

        full = simulate((request("A", 0, 1, 45), request("B", 15, 1, 90)), config,
                        start_time=START, queue_policy=capture)
        snap = captured[0]
        self.assertEqual(snap.connected_vehicles[0].current_status, VehicleStatus.COMPLETED)
        resumed = resume_simulation(snap, (), config)
        self.assertEqual(resumed.allocations, tuple(row for row in full.allocations if row.interval_start >= at(15)))
        self.assertEqual(audit_constraints(resumed), [])
        context = RolloutContext(snap, config, (RolloutCase("empty-forecast", (), at(30)),))
        self.assertEqual(context.already_completed, {"A"})
        self.assertEqual(context.cases[0].end_time, at(90))

    def test_duplicate_and_already_observed_requests_are_rejected(self):
        config = StationConfig(charging_points=1)
        captured = []
        simulate((request("A", 0, 1, 45),), config, start_time=START,
                 queue_policy=lambda snapshot: (captured.append(snapshot), first_come_first_served(snapshot))[1])
        snapshot = captured[0]
        for arrivals in ((request("A", 15, 1, 45),), (request("B", 0, 1, 45),),
                         (request("B", 15, 1, 45), request("B", 30, 2, 90))):
            with self.subTest(arrivals=arrivals), self.assertRaisesRegex(ValueError, "[Dd]uplicate|strictly after"):
                RolloutContext(snapshot, config, (RolloutCase("same", arrivals, at(90)),))
            with self.assertRaisesRegex(ValueError, "[Dd]uplicate|strictly after"):
                resume_simulation(snapshot, arrivals, config)

    def test_only_visible_vehicles_passed_to_queue_and_bank_deadline_is_preserved(self):
        config = StationConfig(charging_points=1)
        captures = []
        actual = (request("visible", 0, 6, 60), request("hidden-realized", 15, 6, 90))
        simulate(actual, config, start_time=START,
                 queue_policy=lambda snapshot: (captures.append(snapshot), first_come_first_served(snapshot))[1])
        case = RolloutCase("hypothetical", (request("forecast", 15, 5, 180),), at(120))
        context = RolloutContext(captures[0], config, (case,))
        observed = []

        def queue(snapshot):
            observed.extend((snapshot.current_time, vehicle.vehicle_id) for vehicle in snapshot.waiting_vehicles)
            return first_come_first_served(snapshot)

        result = context.run(context.cases[0], queue, capped_equal_share)
        self.assertEqual(result.end_time, at(180))
        self.assertEqual({row.vehicle_id for row in result.vehicles}, {"visible", "forecast"})
        self.assertNotIn((START, "forecast"), observed)
        self.assertNotIn("hidden-realized", {item[1] for item in observed})

    def test_context_detaches_snapshot_and_validates_port_assignments(self):
        config = StationConfig(charging_points=1)
        captures = []
        simulate((request("A", 0, 3, 45),), config, start_time=START,
                 queue_policy=lambda snap: (captures.append(snap), first_come_first_served(snap))[1])
        snapshot = captures[1]
        context = RolloutContext(snapshot, config, (RolloutCase("case", (), at(45)),))
        changed_point = replace(snapshot.charging_points[0], connected_vehicle_id="ghost")
        with self.assertRaisesRegex(ValueError, "occupancy"):
            resume_simulation(replace(snapshot, charging_points=(changed_point,)), (), config)
        snapshot.connected_vehicles[0].delivered_energy_kwh = 0
        self.assertGreater(context.snapshot.connected_vehicles[0].delivered_energy_kwh, 0)


if __name__ == "__main__":
    unittest.main()
