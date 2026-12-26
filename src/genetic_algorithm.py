"""DEAP search and a matched unique-evaluation random-search comparison."""

import json
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter, process_time

from deap import base, tools

from src.entities import is_finite_real
from src.fitness import BankScore, ObjectiveConfig, evaluate_policies
from src.forecast_scenarios import validate_forecast_seed
from src.ga_policies import INITIAL_CHROMOSOME, decode_policies, repair_chromosome, validate_chromosome
from src.rollout import RolloutContext
from src.simulation import first_interval_decisions


@dataclass(frozen=True)
class GAConfig:
    population_size: int = 24
    generations: int = 12
    chromosome_length: int = 6
    gene_lower_bound: float = 0.0
    gene_upper_bound: float = 1.0
    tournament_size: int = 3
    crossover_probability: float = 0.8
    mutation_probability: float = 0.2
    gene_mutation_probability: float = 0.2
    mutation_sigma: float = 0.15
    elite_count: int = 2
    random_seed: int = 42
    objective: ObjectiveConfig = ObjectiveConfig()

    def __post_init__(self):
        if any(type(value) is not int for value in (self.population_size, self.generations, self.chromosome_length,
                                                     self.elite_count, self.tournament_size)):
            raise ValueError("GA sizes and generations must be integers.")
        if self.population_size < 2 or self.generations < 0 or not 0 <= self.elite_count < self.population_size:
            raise ValueError("Use at least two individuals, nonnegative generations and fewer elites than individuals.")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("Tournament size must be between one and the population size.")
        if (self.chromosome_length, self.gene_lower_bound, self.gene_upper_bound) != (6, 0, 1):
            raise ValueError("This policy representation requires six genes with bounds [0, 1].")
        if any(not is_finite_real(value) or not 0 <= value <= 1 for value in (
            self.crossover_probability, self.mutation_probability, self.gene_mutation_probability,
        )) or not is_finite_real(self.mutation_sigma) or self.mutation_sigma <= 0:
            raise ValueError("GA probabilities must be in [0, 1] and mutation sigma must be positive.")
        validate_forecast_seed(self.random_seed)

    @classmethod
    def from_json(cls, path: Path):
        values = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{**values, "objective": ObjectiveConfig(**values["objective"])})


class MinFitness(base.Fitness):
    weights = (-1.0,)


class Individual(list):
    def __init__(self, genes):
        super().__init__(genes)
        self.fitness = MinFitness()


@dataclass(frozen=True)
class GenerationStats:
    generation: int
    unique_evaluations: int
    best_fitness: float
    mean_fitness: float
    best_so_far: float


@dataclass(frozen=True)
class EvaluationStats:
    unique_evaluations: int
    fitness: float
    best_so_far: float


@dataclass(frozen=True)
class SearchResult:
    chromosome: tuple[float, ...]
    score: BankScore
    initial_score: BankScore
    history: tuple[GenerationStats, ...]
    evaluations: tuple[EvaluationStats, ...]
    cache_hits: int
    scenario_rollouts: int
    runtime_seconds: float
    cpu_seconds: float
    first_admissions: tuple[str, ...]
    first_power_kw: dict[str, float]

    @property
    def unique_evaluations(self) -> int:
        return len(self.evaluations)


class _Evaluator:
    def __init__(self, context: RolloutContext, objective: ObjectiveConfig):
        self.context, self.objective = context, objective
        self.cache: dict[tuple[float, ...], BankScore] = {}
        self.history: list[EvaluationStats] = []
        self.hits = 0

    def score(self, genes) -> BankScore:
        key = validate_chromosome(genes)
        if key in self.cache:
            self.hits += 1
        else:
            score = evaluate_policies(self.context, *decode_policies(key), self.objective)
            self.cache[key] = score
            previous = self.history[-1].best_so_far if self.history else score.fitness
            self.history.append(EvaluationStats(len(self.cache), score.fitness, min(previous, score.fitness)))
        return self.cache[key]

    def result(self, genes, initial, generation_history, runtime, cpu) -> SearchResult:
        key = validate_chromosome(genes)
        queue, power = decode_policies(key)
        admissions, allocation = first_interval_decisions(self.context.snapshot, self.context.station, queue, power)
        return SearchResult(key, self.cache[key], self.cache[initial], tuple(generation_history), tuple(self.history),
                            self.hits, len(self.cache) * len(self.context.cases), runtime, cpu, admissions, allocation)


def initial_candidates(config: GAConfig) -> tuple[tuple[float, ...], ...]:
    rng = Random(config.random_seed)
    return (INITIAL_CHROMOSOME, *(tuple(rng.random() for _ in range(6)) for _ in range(config.population_size - 1)))


def _crossover(left: Individual, right: Individual, rng: Random):
    """Arithmetic crossover with an independent mixing coefficient per gene."""
    for index, (x, y) in enumerate(zip(left, right, strict=True)):
        mix = rng.random()
        left[index] = mix * x + (1 - mix) * y
        right[index] = (1 - mix) * x + mix * y
    left[:], right[:] = repair_chromosome(left), repair_chromosome(right)


def _mutation(individual: Individual, config: GAConfig, rng: Random):
    for index in range(len(individual)):
        if rng.random() < config.gene_mutation_probability:
            individual[index] += rng.gauss(0, config.mutation_sigma)
    individual[:] = repair_chromosome(individual)


def optimise(context: RolloutContext, config: GAConfig) -> SearchResult:
    """Run elitist, real-valued evolution with local randomness and exact-tuple caching."""
    start, cpu_start = perf_counter(), process_time()
    evaluator = _Evaluator(context, config.objective)
    rng = Random(config.random_seed ^ 0x6A7)
    toolbox = base.Toolbox()
    toolbox.register("individual", Individual)
    toolbox.register("evaluate", lambda item: (evaluator.score(item).fitness,))
    toolbox.register("select", lambda population: tools.selBest(rng.choices(population, k=config.tournament_size), 1)[0])
    toolbox.register("mate", _crossover, rng=rng)
    toolbox.register("mutate", _mutation, config=config, rng=rng)
    statistics = tools.Statistics(lambda item: item.fitness.values[0])
    statistics.register("best", min)
    statistics.register("mean", mean)
    best = tools.HallOfFame(1)
    initial = initial_candidates(config)
    population = [toolbox.individual(genes) for genes in initial]
    history = []

    def evaluate_generation(generation):
        for individual in population:
            if not individual.fitness.valid:
                individual.fitness.values = toolbox.evaluate(individual)
        best.update(population)
        stats = statistics.compile(population)
        history.append(GenerationStats(generation, len(evaluator.history), stats["best"], stats["mean"], best[0].fitness.values[0]))

    evaluate_generation(0)
    for generation in range(1, config.generations + 1):
        elites = [toolbox.clone(item) for item in tools.selBest(population, config.elite_count)]
        children = [toolbox.individual(toolbox.select(population)) for _ in range(config.population_size - len(elites))]
        for left, right in zip(children[::2], children[1::2]):
            if rng.random() < config.crossover_probability:
                toolbox.mate(left, right)
        for child in children:
            if rng.random() < config.mutation_probability:
                toolbox.mutate(child)
        population = elites + children
        evaluate_generation(generation)
    return evaluator.result(best[0], initial[0], history, perf_counter() - start, process_time() - cpu_start)


def random_search(context: RolloutContext, config: GAConfig, evaluation_budget: int) -> SearchResult:
    """Start from the GA's generation-zero candidates and sample unique uniform genes."""
    start, cpu_start = perf_counter(), process_time()
    evaluator = _Evaluator(context, config.objective)
    initial = initial_candidates(config)
    if type(evaluation_budget) is not int or evaluation_budget < len(initial):
        raise ValueError("Random-search budget must cover the shared initial population.")
    for genes in initial:
        evaluator.score(genes)
    rng = Random(config.random_seed ^ 0x5EED)
    while len(evaluator.cache) < evaluation_budget:
        genes = tuple(rng.random() for _ in range(6))
        if genes not in evaluator.cache:
            evaluator.score(genes)
    best = min(evaluator.cache, key=lambda genes: evaluator.cache[genes].fitness)
    return evaluator.result(best, initial[0], (), perf_counter() - start, process_time() - cpu_start)
