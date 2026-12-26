"""Minimise forecast-bank waiting, unmet energy and incomplete requests."""

from dataclasses import dataclass
from math import ceil, fsum, isclose
from statistics import mean

import numpy as np

from src.entities import VehicleStatus, is_finite_real
from src.metrics import audit_constraints, vehicle_results
from src.rollout import RolloutContext


@dataclass(frozen=True)
class ObjectiveConfig:
    mean_wait_weight: float = 0.25
    tail_wait_weight: float = 0.15
    unmet_energy_weight: float = 0.40
    unsatisfied_weight: float = 0.20
    waiting_scale_minutes: float = 120.0
    tail_wait_scale_minutes: float = 120.0
    tail_fraction: float = 0.10
    risk_weight: float = 0.25

    def __post_init__(self):
        weights = (self.mean_wait_weight, self.tail_wait_weight, self.unmet_energy_weight, self.unsatisfied_weight)
        if any(not is_finite_real(weight) or weight < 0 for weight in weights) or not isclose(fsum(weights), 1):
            raise ValueError("Objective weights must be finite, nonnegative and sum to one.")
        if any(not is_finite_real(value) or value <= 0 for value in (self.waiting_scale_minutes, self.tail_wait_scale_minutes)):
            raise ValueError("Wait normalisation scales must be finite and positive.")
        if not is_finite_real(self.tail_fraction) or not 0 < self.tail_fraction <= 1:
            raise ValueError("The tail fraction must be in (0, 1].")
        if not is_finite_real(self.risk_weight) or not 0 <= self.risk_weight <= 1:
            raise ValueError("The risk weight must be in [0, 1].")

    def cost(self, mean_wait, p95_wait, unmet_fraction, unsatisfied_fraction) -> float:
        return fsum((self.mean_wait_weight * mean_wait / self.waiting_scale_minutes,
                     self.tail_wait_weight * p95_wait / self.tail_wait_scale_minutes,
                     self.unmet_energy_weight * unmet_fraction, self.unsatisfied_weight * unsatisfied_fraction))


@dataclass(frozen=True)
class ScenarioScore:
    scenario_id: str
    vehicles: int
    unsatisfied: int
    mean_wait_minutes: float
    p95_wait_minutes: float
    requested_kwh: float
    unmet_kwh: float
    unmet_fraction: float
    unsatisfied_fraction: float
    cost: float


@dataclass(frozen=True)
class BankScore:
    fitness: float
    mean_cost: float
    tail_cost: float
    scenarios: tuple[ScenarioScore, ...]


def aggregate_costs(costs, objective: ObjectiveConfig) -> tuple[float, float, float]:
    ordered = sorted(costs, reverse=True)
    if not ordered:
        raise ValueError("At least one case is required to compute forecast-bank fitness.")
    average = mean(ordered)
    worst = mean(ordered[:ceil(objective.tail_fraction * len(ordered))])
    return (1 - objective.risk_weight) * average + objective.risk_weight * worst, average, worst


def evaluate_policies(context: RolloutContext, queue_policy, power_policy, objective: ObjectiveConfig) -> BankScore:
    scores = []
    completed = context.already_completed
    for case in context.cases:
        result = context.run(case, queue_policy, power_policy)
        violations = audit_constraints(result)
        if violations:
            raise RuntimeError(f"Rollout {case.scenario_id} violated simulator constraints: {' | '.join(violations)}")
        rows = [row for row in vehicle_results(result) if row.vehicle_id not in completed]
        waits = [row.waiting_time_minutes for row in rows]
        average = mean(waits) if waits else 0.0
        p95 = float(np.percentile(waits, 95)) if waits else 0.0
        requested = fsum(row.requested_energy_kwh for row in rows)
        unmet = fsum(row.unmet_energy_kwh for row in rows)
        unsatisfied = sum(row.final_status != VehicleStatus.COMPLETED for row in rows)
        u, s = unmet / requested if requested else 0.0, unsatisfied / len(rows) if rows else 0.0
        scores.append(ScenarioScore(case.scenario_id, len(rows), unsatisfied, average, p95, requested, unmet, u, s,
                                    objective.cost(average, p95, u, s)))
    fitness, average, worst = aggregate_costs((score.cost for score in scores), objective)
    return BankScore(fitness, average, worst, tuple(scores))
