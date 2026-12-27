"""Configure rolling searches and cache immutable forecast banks by public issue context."""

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter

from src.entities import StationConfig, is_finite_real, validate_grid_time
from src.forecast_scenarios import ForecastGenerator, ForecastMode, validate_forecast_seed
from src.genetic_algorithm import GAConfig, optimise, random_search
from src.rollout import RolloutCase, RolloutContext


@dataclass(frozen=True)
class SearchBudget:
    population_size: int
    generations: int
    scenario_count: int
    elite_count: int
    tournament_size: int

    def __post_init__(self):
        if type(self.scenario_count) is not int or self.scenario_count < 1:
            raise ValueError("The scenario count must be a positive integer.")
        self.apply(GAConfig())

    def apply(self, base: GAConfig, *, seed=None, risk=None) -> GAConfig:
        return replace(base, population_size=self.population_size, generations=self.generations,
                       elite_count=self.elite_count, tournament_size=self.tournament_size,
                       random_seed=base.random_seed if seed is None else seed,
                       objective=replace(base.objective, risk_weight=base.objective.risk_weight if risk is None else risk))


@dataclass(frozen=True)
class RollingConfig:
    forecast_horizon_minutes: int
    risk_weight: float
    budgets: dict[str, SearchBudget]

    @classmethod
    def from_json(cls, path: Path):
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(raw["forecast_horizon_minutes"], raw["risk_weight"],
                   {name: SearchBudget(**values) for name, values in raw["budgets"].items()})

    def __post_init__(self):
        if type(self.forecast_horizon_minutes) is not int or self.forecast_horizon_minutes <= 0:
            raise ValueError("Forecast horizon must be a positive integer.")
        if not is_finite_real(self.risk_weight) or not 0 <= self.risk_weight <= 1:
            raise ValueError("The rolling risk weight must be in [0, 1].")


@dataclass(frozen=True)
class RollingMethod:
    name: str
    forecast_mode: ForecastMode | None
    risk_aware: bool = True
    random: bool = False


GA_METHODS = (
    RollingMethod("G0_GA_NO_FORECAST", None),
    RollingMethod("G1_GA_STATISTICAL", ForecastMode.STATISTICAL_REFERENCE_POINT),
    RollingMethod("G2_GA_RAW_POINT", ForecastMode.RAW_POINT),
    RollingMethod("G3_GA_CALIBRATED_POINT", ForecastMode.CALIBRATED_POINT),
    RollingMethod("G4_GA_UNCERTAINTY_NEUTRAL", ForecastMode.UNCERTAINTY_AWARE, risk_aware=False),
    RollingMethod("G5_GA_UNCERTAINTY_AWARE", ForecastMode.UNCERTAINTY_AWARE),
)
RANDOM_METHOD = RollingMethod("R5_ROLLING_RANDOM", ForecastMode.UNCERTAINTY_AWARE, random=True)


def stream_seed(namespace: str, case_seed: int, issue_time: datetime, nominal: float) -> int:
    """Derive local seeds from public inputs, with separate namespaces for each use."""
    validate_forecast_seed(case_seed)
    payload = f"phase8/{namespace}/{case_seed}/{issue_time.isoformat()}/{float(nominal).hex()}"
    return 1020 + int.from_bytes(hashlib.sha256(payload.encode()).digest()[:6], "big")


@dataclass(frozen=True)
class FixedBank:
    bank_id: str
    seed: int | None
    horizon_minutes: int
    cases: tuple[RolloutCase, ...]


@dataclass
class ForecastCache:
    """Scope forecasts to one matched case, independently of policy or vehicle state."""

    generator: ForecastGenerator | None
    station: StationConfig
    case_seed: int
    nominal: float
    admission_stop: datetime
    horizon_minutes: int
    _banks: dict = field(default_factory=dict, init=False, repr=False)
    builds: int = field(default=0, init=False)
    hits: int = field(default=0, init=False)

    def __post_init__(self):
        validate_forecast_seed(self.case_seed)
        validate_grid_time(self.admission_stop, self.station.interval_minutes, "admission stop")
        if not is_finite_real(self.nominal) or self.nominal < 0:
            raise ValueError("Nominal demand must be finite and nonnegative.")
        if (type(self.horizon_minutes) is not int or self.horizon_minutes <= 0
                or self.horizon_minutes % self.station.interval_minutes):
            raise ValueError("Forecast horizon must be a positive number of complete station intervals.")

    def get(self, issue: datetime, mode: ForecastMode | None, scenario_count: int) -> tuple[FixedBank, float, bool]:
        validate_grid_time(issue, self.station.interval_minutes, "forecast issue")
        latest = self.admission_stop - self.station.interval
        remaining = max(0, int((latest - issue).total_seconds() / 60))
        horizon = min(self.horizon_minutes, remaining) if mode is not None else 0
        count = scenario_count if mode == ForecastMode.UNCERTAINTY_AWARE else 1
        key = (issue, mode if horizon else None, count if horizon else 1, horizon)
        if key in self._banks:
            self.hits += 1
            return self._banks[key], 0.0, True

        start = perf_counter()
        seed = stream_seed("forecast", self.case_seed, issue, self.nominal) if horizon else None
        if horizon:
            if self.generator is None:
                raise ValueError("The selected forecast mode requires frozen forecast inputs.")
            forecast = self.generator.generate(issue, self.nominal, horizon_minutes=horizon, seed=seed,
                                               scenario_count=count, mode=mode)
            if len(forecast) != count or any(case.issue_time != issue or abs(case.weight - 1 / count) > 1e-9 for case in forecast):
                raise ValueError("Forecast cases must match the issue time and have equal weights.")
            cases = tuple(RolloutCase(case.scenario_id, case.requests, case.end_time) for case in forecast)
            if any(not issue < request.arrival_time <= issue + timedelta(minutes=horizon)
                   for case in cases for request in case.requests):
                raise ValueError("A forecast request is outside the public future arrival window.")
        else:
            cases = (RolloutCase(f"observed-only-{issue.isoformat()}", (), issue),)
        payload = {"issue": issue, "nominal": self.nominal, "mode": key[1], "seed": seed,
                   "cases": [asdict(case) for case in cases]}
        identifier = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
        bank = FixedBank(identifier, seed, horizon, cases)
        self._banks[key] = bank
        self.builds += int(bool(horizon))
        return bank, perf_counter() - start if horizon else 0.0, False

    @property
    def banks(self) -> tuple[FixedBank, ...]:
        return tuple(self._banks.values())


def search(context: RolloutContext, config: GAConfig, method: RollingMethod):
    """In the optional comparator, match a shadow GA on this exact decision context."""
    ga = optimise(context, config)
    if method.random:
        return random_search(context, config, ga.unique_evaluations), ga
    return ga, None
