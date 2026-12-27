"""Predeclare Phase 11B estimator and feature comparisons."""

from dataclasses import asdict, dataclass

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import HuberRegressor, PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ml_models import make_pipeline
from src.ml_experiments.feature_registry import ALL_TASKS, CATEGORIES, DEMAND, feature_blocks, inventory


ALIASES = dict(zip(ALL_TASKS, ("A1", "A2", "B", "C"), strict=True))
CONTROLS = dict(zip(ALL_TASKS, ("A1-04", "A2-03", "B-02", "C-02"), strict=True))
PROFILE_FEATURES = ("profile_weekday_hour_mean", "profile_weekday_slot_mean")
TEMPORAL_FEATURES = ("hour_weekend", "month_sin", "month_cos")


@dataclass(frozen=True)
class Candidate:
    task: str
    candidate_id: str
    algorithm: str
    feature_block: str
    features: tuple[str, ...]
    parameters: dict
    target_treatment: str
    role: str
    primary_metric: str
    secondary_metric: str
    simplicity: int
    fit_scale: str
    fold_budget: int
    seed: int
    workers: int
    deployment_compatible: bool
    compatibility: str
    preprocessing: str
    rationale: str

    @property
    def categorical(self):
        return tuple(name for name in self.features if name in CATEGORIES)


def build_manifest(original, frozen, forecast, config):
    """Choose contrasts before inspecting any Phase 11B predictions."""
    blocks = feature_blocks(forecast, config)
    budget = config["future_training_budget"]
    all_candidates = []
    shallow = {"n_estimators": 64, "max_depth": 8, "min_samples_leaf": 15}
    poisson = {"alpha": 0.02, "max_iter": 250}

    for task, alias in ALIASES.items():
        demand = task in DEMAND
        saved = frozen[task]
        source = original["demand_candidates" if demand else "session_candidates"][saved["model_id"]]
        original_family = source["family"]
        params = {key: value for key, value in source.items() if key != "family"}
        original_fields = blocks[task]["original"]
        if list(original_fields) != saved["input_features"] or any(
            saved["hyperparameters"].get(key) != value for key, value in params.items()
        ):
            raise ValueError(f"The manifest cannot reproduce the frozen {task} configuration.")
        if saved["random_seed"] != config["seed"]:
            raise ValueError(f"Use the original seed for the {task} control.")
        temporal = (*original_fields, *TEMPORAL_FEATURES)

        def add(number, algorithm, block, features, parameters, rationale, *, role="alternative",
                target="raw", fit_scale="direct", simplicity=2):
            compatibility = ("Observed-history benchmark. Future GA issues lack the required pooled lags."
                             if task == "demand_lag" else
                             "Clock and frozen development lookup tables suffice. A forecast adapter is needed."
                             if task == "demand_calendar" else
                             "Recorded-start clock and the existing virtual venue, charger class and operator suffice. "
                             "Group summaries, when used, must be frozen by an adapter before deployment.")
            if role == "reference":
                preprocessing = "Fold-training aggregate or observed seasonal offset; no fitted encoder"
            elif algorithm in ("poisson", "huber_linear"):
                preprocessing = "Fold-local numeric standardisation and one-hot encoding when applicable"
            else:
                preprocessing = "Fold-local one-hot encoding when applicable; numeric passthrough"
            all_candidates.append(Candidate(
                task, f"{alias}-{number:02}", algorithm, block, tuple(features), parameters, target, role,
                config["primary_metric"][task], config["secondary_tie_breaker"][task], simplicity, fit_scale,
                budget["max_search_folds_per_configuration"], config["seed"], budget["max_estimator_workers"],
                task != "demand_lag", compatibility, preprocessing, rationale,
            ))

        if task == "demand_lag":
            added = ("count_previous_sum_2", "count_previous_sum_8", "count_previous_sd_8",
                     "count_previous_zero_share_8", f"count_ewm_{config['ewm_span_intervals']}", "count_recent_trend")
            extended = (*original_fields, *added)
            add(1, "training_mean", "constant", (), {}, "Volume-only reference.", role="reference", simplicity=0)
            add(2, "weekday_slot_mean", "weekday-slot", ("day_of_week", "hour", "minute"), {},
                "Training weekday-slot mean.", role="reference", simplicity=0)
            add(3, "previous_week", "observed seasonal lag", ("count_lag_672",), {},
                "Same interval in the past week.", role="reference", simplicity=0)
            add(4, original_family, "original", original_fields, params, "Original Phase 5 settings.", role="control")
            add(5, original_family, "original + recent history", extended, params, "Isolate recent completed-count features.")
            add(6, "poisson", "original", original_fields, poisson, "Regularised model for nonnegative expected counts.")
            add(7, "poisson", "original", original_fields, {**poisson, "alpha": 0.2}, "Check stronger shrinkage.")
            add(8, "extra_trees", "original", original_fields, shallow, "Shallow randomised trees.")
            add(9, "extra_trees", "original + recent history", extended, shallow, "Isolate recent history with Extra Trees.")
        elif task == "demand_calendar":
            profiled = (*original_fields, *PROFILE_FEATURES)
            enhanced = (*temporal, *PROFILE_FEATURES)
            hourly = ("hour", "day_of_week", "is_weekend", "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos")
            add(1, "training_mean", "constant", (), {}, "Complete pre-origin volume reference.", role="reference", simplicity=0)
            add(2, "weekday_slot_mean", "weekday-slot", ("day_of_week", "hour", "minute"), {},
                "Complete pre-origin weekday-slot mean.", role="reference", simplicity=0)
            add(3, original_family, "original", original_fields, params, "Original Phase 5 settings.", role="control")
            add(4, original_family, "original + calendar + profiles", enhanced, params, "Joint calendar and profile ablation.")
            add(5, "poisson", "original", original_fields, poisson, "Regularised calendar count regression.")
            add(6, "poisson", "original + profiles", profiled, poisson, "Isolate frozen count profiles.")
            add(7, "extra_trees", "original", original_fields, shallow, "Shallow calendar regression trees.")
            add(8, "extra_trees", "original + calendar + profiles", enhanced, shallow, "Controlled feature block with Extra Trees.")
            add(9, "weekday_hour_mean", "hourly weekday-hour", ("day_of_week", "hour"), {},
                "Repeat the Phase 11A hourly statistical reference.", role="reference", fit_scale="hourly", simplicity=0)
            add(10, "poisson", "hourly calendar", hourly, {**poisson, "alpha": 0.1},
                "Regularised hourly regression with training quarter-hour shares.", fit_scale="hourly")
            add(11, original_family, "original + calendar", temporal, params, "Calendar-only feature ablation.")
            add(12, original_family, "original + profiles", profiled, params, "Historical-profile-only ablation.")
        else:
            grouped = (*original_fields, *blocks[task]["completed_session_history"])
            add(1, "training_median", "constant", (), {}, "Robust fold median.", role="reference", simplicity=0)
            add(2, original_family, "original", original_fields, params, "Original Phase 5 settings.", role="control")
            add(3, original_family, "original + completed group", grouped, params, "Isolate completed-session summaries.")
            add(4, "extra_trees", "original", original_fields, shallow, "Small-tabular randomised trees.")
            add(5, "extra_trees", "original + completed group", grouped, shallow, "Isolate completed summaries with Extra Trees.")
            add(6, original_family, "original", original_fields, {**params, "loss": "huber", "alpha": .9}, "Robust boosting loss.")
            add(7, original_family, "original", original_fields, params, "Isolate target transformation.", target="log1p")
            add(8, "extra_trees", "original", original_fields, shallow, "Isolate target transformation.", target="log1p")
            add(9, "huber_linear", "original", original_fields, {"alpha": 0.02, "max_iter": 350, "epsilon": 1.35},
                "Robust regularised linear regression.", simplicity=1)
            add(10, original_family, "original + calendar", temporal, params, "Calendar-only feature ablation.")
    validate_manifest(all_candidates, forecast, config)
    return tuple(all_candidates)


def validate_manifest(candidates, forecast, config):
    budget = config["future_training_budget"]
    if len({entry.candidate_id for entry in candidates}) != len(candidates):
        raise ValueError("Candidate IDs must be unique.")
    approved = inventory(forecast, config)
    exported = approved[(approved.status != "rejected") & (approved.feature != "predicted_energy")]
    size = {task: sum(entry.task == task for entry in candidates) for task in ALL_TASKS}
    if any(not 1 <= n <= budget["max_candidate_configurations_per_task"] for n in size.values()):
        raise ValueError("Candidate count exceeds the per-task budget or omits a task.")
    if sum(entry.fold_budget for entry in candidates) > budget["max_candidate_fit_attempts"]:
        raise ValueError("Manifest exceeds the global fit-attempt budget.")
    for task in ALL_TASKS:
        controls = [entry.candidate_id for entry in candidates if entry.task == task and entry.role == "control"]
        if controls != [CONTROLS[task]]:
            raise ValueError(f"Expected the named original {task} control.")
    algorithms = {"training_mean", "weekday_slot_mean", "previous_week", "training_median",
                  "weekday_hour_mean", "random_forest", "gradient_boosting", "extra_trees", "poisson", "huber_linear"}
    for entry in candidates:
        allowed = set(exported.loc[exported.task.eq(entry.task), "feature"])
        if len(set(entry.features)) != len(entry.features) or not set(entry.features) <= allowed:
            raise ValueError(f"{entry.candidate_id} requests duplicate, unavailable or leaking features.")
        if (entry.algorithm not in algorithms or entry.workers != 1 or entry.seed != config["seed"]
                or entry.primary_metric != config["primary_metric"][entry.task]
                or entry.secondary_metric != config["secondary_tie_breaker"][entry.task]
                or not 1 <= entry.fold_budget <= budget["max_search_folds_per_configuration"]
                or entry.fit_scale not in ("direct", "hourly")
                or (entry.fit_scale == "hourly" and entry.task != "demand_calendar")
                or entry.target_treatment not in ("raw", "log1p")
                or (entry.target_treatment == "log1p" and entry.task in DEMAND)):
            raise ValueError(f"{entry.candidate_id} exceeds its declared model contract.")


def build_estimator(candidate):
    """Keep every learned preprocessing stage inside the fold-fitted estimator."""
    params = candidate.parameters
    if candidate.algorithm in ("random_forest", "gradient_boosting"):
        return make_pipeline(candidate.algorithm, params, candidate.categorical, candidate.seed)
    numeric = [name for name in candidate.features if name not in candidate.categorical]
    transformations = []
    if candidate.categorical:
        transformations.append(("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(candidate.categorical)))
    if candidate.algorithm == "extra_trees":
        model = ExtraTreesRegressor(**params, random_state=candidate.seed, n_jobs=candidate.workers)
    elif candidate.algorithm in ("poisson", "huber_linear"):
        transformations.append(("scale", StandardScaler(), numeric))
        constructor = PoissonRegressor if candidate.algorithm == "poisson" else HuberRegressor
        model = constructor(**params)
    else:
        raise ValueError(f"{candidate.algorithm} uses its own statistical reference path.")
    preprocess = [("encoding", ColumnTransformer(transformations, remainder="passthrough"))] if transformations else []
    return Pipeline([*preprocess, ("regressor", model)])


def manifest_records(candidates):
    return [dict(**asdict(entry), categorical=list(entry.categorical)) for entry in candidates]
