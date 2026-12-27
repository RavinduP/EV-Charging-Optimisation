"""Exercise the integration at real simulator boundaries with small fixtures."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta
from random import Random
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.entities import ChargingPoint, StationConfig, VehicleRequest, VehicleState, VehicleStatus
from src.ga_policies import decode_policies
from src.genetic_algorithm import GAConfig
from src.metrics import audit_constraints
from src.rolling_controller import RollingController, search
from src.rolling_optimizer import GA_METHODS, ForecastCache, SearchBudget, stream_seed
from src.simulation import StationState, first_interval_decisions, simulate


START = datetime(2025, 1, 1)
BUDGET = SearchBudget(4, 1, 3, 1, 3)


def request(name, arrival=0, end=60, energy=5, power=11):
    return VehicleRequest(name, START + timedelta(minutes=arrival), energy,
                          START + timedelta(minutes=end), power)


class SeededForecast:
    def generate(self, issue, nominal, *, horizon_minutes, seed, scenario_count, mode):
        rng = Random(seed)
        arrival = issue + timedelta(minutes=horizon_minutes)
        deadline = arrival + timedelta(hours=3)
        return tuple(SimpleNamespace(
            issue_time=issue, weight=1 / scenario_count, scenario_id=f"forecast-{index}", end_time=deadline,
            requests=(VehicleRequest(f"forecast-{index}", arrival, rng.uniform(1, 8), deadline, 7),),
        ) for index in range(scenario_count))


def controller(station, method=GA_METHODS[0], *, stop=START + timedelta(days=1), seed=42):
    cache = ForecastCache(SeededForecast(), station, seed, 60, stop, 120)
    return RollingController(method, BUDGET.apply(GAConfig()), BUDGET.scenario_count, cache)


def run(rolling, requests, end=60):
    return simulate(requests, rolling.forecasts.station, start_time=START, end_time=START + timedelta(minutes=end),
                    queue_policy=rolling.queue, power_policy=rolling.power)


class RollingControllerTest(TestCase):
    def test_unambiguous_and_empty_station_skip_search(self):
        rolling = controller(StationConfig(charging_points=1, station_power_capacity_kw=2))
        with patch("src.rolling_controller.search") as optimiser:
            result = run(rolling, (request("A", energy=0.25),), end=30)
        optimiser.assert_not_called()
        self.assertEqual([row["reason"] for row in rolling.decisions], ["unambiguous_unconstrained", "empty"])
        self.assertEqual(rolling.decisions[0]["power_kw"], {"A": 1.0})
        self.assertEqual(audit_constraints(result), [])

    def test_projected_new_admissions_and_later_power_competition_without_queue(self):
        rolling = controller(StationConfig(charging_points=2, station_power_capacity_kw=8))
        result = run(rolling, (request("A"), request("B", power=6)))
        first, second = rolling.decisions[:2]
        self.assertEqual(first["reason"], "power_competition")
        self.assertEqual(first["projected_usable_kw"], 17)
        self.assertCountEqual(first["admissions"], ("A", "B"))
        self.assertEqual(second["reason"], "power_competition")
        self.assertEqual(second["waiting_before"], ())
        self.assertEqual(set(second["connected_before"]), {"A", "B"})
        self.assertEqual(audit_constraints(result), [])

    def test_one_search_and_decoded_actions_per_boundary(self):
        rolling = controller(StationConfig(charging_points=1, station_power_capacity_kw=4), GA_METHODS[5])
        actual = (request("A", energy=2), request("B", energy=2), request("later", arrival=30))
        with patch("src.rolling_controller.search", wraps=search) as optimiser:
            result = run(rolling, actual)
        expected = [row for row in rolling.decisions if row["triggered"]]
        self.assertEqual(optimiser.call_count, len(expected))
        self.assertEqual(rolling.decisions[0]["reason"], "queue_competition")
        for call, decision in zip(optimiser.call_args_list, expected, strict=True):
            context = call.args[0]
            snapshot = context.snapshot
            self.assertEqual(snapshot.current_time, decision["issue_time"])
            for vehicle in snapshot.waiting_vehicles + snapshot.connected_vehicles:
                self.assertLessEqual(vehicle.request.arrival_time, snapshot.current_time)
            self.assertTrue(all(item.vehicle_id.startswith("forecast-") for case in context.cases for item in case.requests))
            genes = tuple(decision[f"gene_{index}"] for index in range(1, 7))
            admissions, power = first_interval_decisions(snapshot, rolling.forecasts.station, *decode_policies(genes))
            self.assertEqual(admissions, decision["admissions"])
            self.assertEqual(power, decision["power_kw"])
        self.assertEqual({vehicle.vehicle_id for vehicle in result.vehicles}, {"A", "B", "later"})
        for allocation in result.allocations:
            index = int((allocation.interval_start - START).total_seconds() / 900)
            self.assertAlmostEqual(allocation.allocated_power_kw, rolling.decisions[index]["power_kw"][allocation.vehicle_id])
        self.assertEqual(audit_constraints(result), [])

    def test_future_request_changes_leave_earlier_actions_identical(self):
        station = StationConfig(charging_points=2, station_power_capacity_kw=7)
        common = (request("A"), request("B"))
        first = controller(station, GA_METHODS[5])
        second = controller(station, GA_METHODS[5])
        run(first, common + (request("late-1", arrival=30, energy=3),))
        run(second, common + (request("late-2", arrival=30, energy=7),))
        for left, right in zip(first.decisions[:2], second.decisions[:2], strict=True):
            for key in ("admissions", "power_kw", "bank_id", "forecast_seed", "forecast_fitness", "evolution_seed"):
                self.assertEqual(left[key], right[key])

    def test_connected_vehicle_retains_port_and_energy_before_deadline(self):
        rolling = controller(StationConfig(charging_points=1, station_power_capacity_kw=4))
        result = run(rolling, (request("A", end=45, energy=5), request("B", arrival=15, end=60, energy=1)))
        trace = result.allocations
        self.assertEqual([allocation.vehicle_id for allocation in trace], ["A", "A", "A", "B"])
        self.assertEqual([allocation.remaining_before_kwh for allocation in trace], [5, 4, 3, 1])
        self.assertEqual([allocation.charger_id for allocation in trace], ["CP-01"] * 4)
        self.assertEqual(rolling.decisions[3]["connected_before"], ())
        self.assertEqual(rolling.decisions[3]["admissions"], ("B",))
        self.assertEqual(audit_constraints(result), [])

    def test_wrong_callback_order_or_occupants_is_rejected(self):
        station = StationConfig(charging_points=1)
        point = ChargingPoint("CP-01", 11)
        rolling = controller(station)
        state = StationState(station, START, [point])
        with self.assertRaisesRegex(RuntimeError, "admission decision"):
            rolling.power(state.snapshot())
        rolling.queue(state.snapshot())
        with self.assertRaisesRegex(RuntimeError, "subsequent power callback"):
            rolling.queue(state.snapshot())
        point.connected_vehicle_id = "unexpected"
        state.vehicles["unexpected"] = VehicleState(request("unexpected"), current_status=VehicleStatus.CHARGING)
        with self.assertRaisesRegex(RuntimeError, "occupants differ"):
            rolling.power(state.snapshot())

    def test_shared_immutable_bank_and_deadlines_beyond_clipped_horizon(self):
        stop = START + timedelta(minutes=45)
        rolling = controller(StationConfig(), GA_METHODS[4], stop=stop)
        cache = rolling.forecasts
        issue = START + timedelta(minutes=15)
        first, _, hit = cache.get(issue, GA_METHODS[4].forecast_mode, 3)
        second, _, hit_second = cache.get(issue, GA_METHODS[5].forecast_mode, 3)
        regenerated, _, _ = controller(cache.station, stop=stop).forecasts.get(issue, GA_METHODS[5].forecast_mode, 3)
        self.assertFalse(hit)
        self.assertTrue(hit_second)
        self.assertIs(first, second)
        self.assertEqual(first, regenerated)
        with self.assertRaises(FrozenInstanceError):
            first.horizon_minutes = 90
        self.assertEqual(first.horizon_minutes, 15)
        for case in first.cases:
            self.assertLess(case.requests[0].arrival_time, stop)
            self.assertGreater(case.end_time, stop)
        closed, _, _ = cache.get(stop - cache.station.interval, GA_METHODS[5].forecast_mode, 3)
        self.assertIsNone(closed.seed)
        self.assertEqual(len(closed.cases), 1)
        self.assertEqual(closed.cases[0].requests, ())

    def test_both_stochastic_controllers_share_the_actual_cached_bank(self):
        station = StationConfig(charging_points=1, station_power_capacity_kw=4)
        neutral = controller(station, GA_METHODS[4])
        aware = RollingController(GA_METHODS[5], BUDGET.apply(GAConfig()), 3, neutral.forecasts)
        requests = (request("A"), request("B"))
        run(neutral, requests)
        run(aware, requests)
        self.assertEqual(neutral.decisions[0]["bank_id"], aware.decisions[0]["bank_id"])
        self.assertEqual(neutral.decisions[0]["evolution_seed"], aware.decisions[0]["evolution_seed"])
        self.assertTrue(aware.decisions[0]["forecast_cache_hit"])

    def test_local_streams_are_reproducible_and_separate(self):
        forecast = stream_seed("forecast", 42, START, 60)
        evolution = stream_seed("evolution", 42, START, 60)
        self.assertEqual(forecast, stream_seed("forecast", 42, START, 60))
        self.assertEqual(len({42, forecast, evolution, evolution ^ 0x5EED}), 4)
        self.assertNotEqual(forecast, stream_seed("forecast", 43, START, 60))
        self.assertNotEqual(forecast, stream_seed("forecast", 42, START, 40))
